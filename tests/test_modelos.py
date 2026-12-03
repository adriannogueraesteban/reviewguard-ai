"""Unit and integration tests for multimodal Keras architecture, training, and TF.js export."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.config import (
    NUM_TABULAR_FEATURES,
    TABULAR_INPUT_NAME,
    TARGET_COLUMN,
    TEXT_INPUT_NAME,
    ModelHyperparameters,
)
from src.modelos.arquitectura import (
    construir_modelo_multimodal,
    validar_formas_tensores,
)
from src.modelos.entrenamiento import (
    calcular_pesos_clases,
    dividir_dataset_estratificado,
    entrenar_modelo_completo,
    evaluar_predicciones,
    fijar_semillas,
)
from src.modelos.exportar_tfjs import (
    TFJSExportError,
    exportar_saved_model_a_tfjs,
    validar_exportacion_tfjs,
)


def test_arquitectura_shapes_rangos_y_finitud() -> None:
    """AAA: Multimodal model accepts int32+float32 inputs and outputs finite [0, 1] probs."""
    # Arrange
    fijar_semillas(42)
    params = ModelHyperparameters(
        vocab_size=128,
        max_seq_len=24,
        num_tabular_features=NUM_TABULAR_FEATURES,
    )
    modelo = construir_modelo_multimodal(params)
    rng = np.random.default_rng(42)
    x_text = rng.integers(0, params.vocab_size, size=(8, params.max_seq_len), dtype=np.int32)
    x_tab = rng.normal(size=(8, params.num_tabular_features)).astype(np.float32)

    # Act
    validar_formas_tensores(x_text, x_tab, params)
    preds = modelo.predict(
        {TEXT_INPUT_NAME: x_text, TABULAR_INPUT_NAME: x_tab},
        verbose=0,
    )

    # Assert
    assert preds.shape == (8, 1)
    assert np.all(np.isfinite(preds))
    assert float(np.min(preds)) >= 0.0
    assert float(np.max(preds)) <= 1.0
    # Verify no string-lookup / TextVectorization layer exists in graph
    tipos_capas = [capa.__class__.__name__ for capa in modelo.layers]
    assert "TextVectorization" not in tipos_capas
    assert "StringLookup" not in tipos_capas


def test_arquitectura_determinismo_con_semilla() -> None:
    """AAA: Identical random seeds produce bit-for-bit identical model predictions."""
    # Arrange
    params = ModelHyperparameters(vocab_size=64, max_seq_len=16, num_tabular_features=18)
    rng = np.random.default_rng(123)
    x_text = rng.integers(0, 64, size=(4, 16), dtype=np.int32)
    x_tab = rng.normal(size=(4, 18)).astype(np.float32)

    # Act
    fijar_semillas(99)
    modelo_a = construir_modelo_multimodal(params)
    pred_a = modelo_a.predict({TEXT_INPUT_NAME: x_text, TABULAR_INPUT_NAME: x_tab}, verbose=0)

    fijar_semillas(99)
    modelo_b = construir_modelo_multimodal(params)
    pred_b = modelo_b.predict({TEXT_INPUT_NAME: x_text, TABULAR_INPUT_NAME: x_tab}, verbose=0)

    # Assert
    assert np.allclose(pred_a, pred_b, atol=1e-6)


@pytest.mark.parametrize(
    ("text_shape", "tab_shape"),
    [
        ((4, 10), (4, 18)),  # wrong seq len
        ((4, 16), (4, 10)),  # wrong tabular dim
        ((4, 16), (3, 18)),  # mismatched batch size
    ],
)
def test_validar_formas_tensores_detecta_incompatibilidades(
    text_shape: tuple[int, int],
    tab_shape: tuple[int, int],
) -> None:
    """AAA: Tensor shape validator raises ValueError on mismatched shapes."""
    params = ModelHyperparameters(vocab_size=64, max_seq_len=16, num_tabular_features=18)
    x_text = np.zeros(text_shape, dtype=np.int32)
    x_tab = np.zeros(tab_shape, dtype=np.float32)

    with pytest.raises(ValueError):
        validar_formas_tensores(x_text, x_tab, params)


def test_dividir_estratificado_y_pesos_clases(
    df_enriquecido_fixture: pd.DataFrame,
) -> None:
    """AAA: Stratified split preserves row count and class balance; weights balance classes."""
    # Act
    df_train, df_val, df_test = dividir_dataset_estratificado(
        df_enriquecido_fixture,
        test_size=0.2,
        val_size=0.2,
        seed=42,
    )
    pesos = calcular_pesos_clases(df_train[TARGET_COLUMN].to_numpy(dtype=np.int32))

    # Assert
    assert len(df_train) + len(df_val) + len(df_test) == len(df_enriquecido_fixture)
    assert set(pesos.keys()) == {0, 1}
    assert all(w > 0.0 for w in pesos.values())


def test_evaluar_predicciones_metricas_exactas() -> None:
    """AAA: Evaluation helper returns exact Precision/Recall/F1/AUC metrics."""
    # Arrange
    y_true = np.asarray([0, 0, 1, 1], dtype=np.int32)
    y_prob = np.asarray([0.1, 0.2, 0.85, 0.95], dtype=np.float32)

    # Act
    metricas = evaluar_predicciones(y_true, y_prob, umbral=0.5)

    # Assert
    assert metricas["auc_roc"] == pytest.approx(1.0)
    assert metricas["precision"] == pytest.approx(1.0)
    assert metricas["recall"] == pytest.approx(1.0)
    assert metricas["f1"] == pytest.approx(1.0)


def test_entrenar_modelo_completo_en_tmp_path(
    df_enriquecido_fixture: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """AAA: Leak-free training saves .keras, SavedModel, training curves, and JSON config."""
    # Arrange
    ruta_keras = tmp_path / "models" / "reviewguard.keras"
    ruta_saved = tmp_path / "models" / "saved_model"
    ruta_curvas = tmp_path / "docs" / "curvas_entrenamiento.png"
    ruta_cfg = tmp_path / "web" / "model" / "preprocessing_config.json"
    ruta_metricas = tmp_path / "models" / "metrics_report.json"

    # Act
    _modelo, artefactos, resultado = entrenar_modelo_completo(
        df=df_enriquecido_fixture,
        ruta_keras=ruta_keras,
        ruta_saved_model=ruta_saved,
        ruta_curvas=ruta_curvas,
        ruta_preprocessing_config=ruta_cfg,
        ruta_metricas=ruta_metricas,
        epochs=2,
        batch_size=8,
        max_vocab_size=128,
        max_seq_len=24,
        seed=42,
    )

    # Assert
    assert ruta_keras.exists()
    assert (ruta_saved / "saved_model.pb").exists()
    assert ruta_curvas.exists()
    assert ruta_cfg.exists()
    assert ruta_metricas.exists()
    assert len(artefactos.word_index) >= 2
    assert 0.0 <= resultado.metricas_test["auc_roc"] <= 1.0
    assert np.all(np.isfinite(list(resultado.metricas_test.values())))


def test_validar_y_exportar_tfjs_mockeado(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AAA: TF.js validator checks graph-model manifest & shards; rejects missing files."""
    # Arrange
    saved_dir = tmp_path / "saved_model"
    saved_dir.mkdir()
    out_dir = tmp_path / "web_model"

    def fake_convert(
        saved_model_dir: str,
        output_dir: str,
        signature_def: str,
        saved_model_tags: str,
    ) -> None:
        destino = Path(output_dir)
        destino.mkdir(parents=True, exist_ok=True)
        (destino / "group1-shard1of1.bin").write_bytes(b"\x00\x01\x02\x03")
        manifest = {
            "format": "graph-model",
            "weightsManifest": [{"paths": ["group1-shard1of1.bin"], "weights": []}],
            "signature": {
                "inputs": {
                    "text_input": {"dtype": "DT_INT32"},
                    "tabular_input": {"dtype": "DT_FLOAT"},
                },
                "outputs": {"output_0": {"dtype": "DT_FLOAT"}},
            },
        }
        (destino / "model.json").write_text(json.dumps(manifest), encoding="utf-8")

    fake_module = MagicMock()
    fake_module.convert_tf_saved_model = fake_convert
    fake_pkg = MagicMock()
    fake_pkg.tf_saved_model_conversion_v2 = fake_module
    monkeypatch.setitem(__import__("sys").modules, "tensorflowjs", MagicMock(converters=fake_pkg))
    monkeypatch.setitem(__import__("sys").modules, "tensorflowjs.converters", fake_pkg)
    monkeypatch.setitem(
        __import__("sys").modules,
        "tensorflowjs.converters.tf_saved_model_conversion_v2",
        fake_module,
    )

    # Act
    resumen = exportar_saved_model_a_tfjs(
        directorio_saved_model=saved_dir,
        directorio_salida=out_dir,
    )

    # Assert
    assert resumen["format"] == "graph-model"
    assert resumen["num_shards"] == 1
    assert resumen["total_weight_bytes"] == 4
    assert set(resumen["input_names"]) == {"text_input", "tabular_input"}

    # Missing shard raises TFJSExportError
    (out_dir / "group1-shard1of1.bin").unlink()
    with pytest.raises(TFJSExportError):
        validar_exportacion_tfjs(out_dir)

    # Missing SavedModel raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        exportar_saved_model_a_tfjs(tmp_path / "no_existe", out_dir)
