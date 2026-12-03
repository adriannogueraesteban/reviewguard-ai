"""Unit and integration tests for the streaming ETL pipeline and SVD parity."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest
from pandas.errors import SettingWithCopyWarning

from src.config import (
    ALL_TABULAR_FEATURES,
    OOV_TOKEN_ID,
    PAD_TOKEN_ID,
    PCA_N_COMPONENTS,
    RAW_TABULAR_FEATURES,
    TARGET_COLUMN,
)
from src.ingesta.cliente_api import ClienteOpenMeteo
from src.ingesta.esquemas import NegocioYelp, RegistroClimaDiario, ResenaYelp
from src.procesamiento.etl_pipeline import (
    ajustar_preprocesamiento,
    ajustar_svd_manual,
    aplicar_preprocesamiento,
    cargar_config_preprocesamiento,
    codificar_secuencias,
    construir_dataframe_clima,
    construir_vocabulario,
    crear_muestra_real,
    ejecutar_etl,
    enriquecer_y_transformar,
    leer_negocios_ciudad_stream,
    leer_resenas_filtradas_stream,
    serializar_config_preprocesamiento,
    tokenizar_texto,
)


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("Hello, World! Don't stop 123.", ["hello", "world", "don't", "stop", "123"]),
        ("   ", []),
        ("REFUND!!! Cold-food.", ["refund", "cold", "food"]),
    ],
)
def test_tokenizar_texto_paridad_regex(texto: str, esperado: list[str]) -> None:
    """AAA: Tokenization matches shared Python/JS regex semantics."""
    # Act
    tokens = tokenizar_texto(texto)

    # Assert
    assert tokens == esperado


def test_vocabulario_y_codificacion_secuencias() -> None:
    """AAA: Vocabulary reserves PAD=0 and OOV=1 and pads/truncates to fixed int32 shape."""
    # Arrange
    corpus = ["great service great coffee", "terrible delay coffee"]
    vocab = construir_vocabulario(corpus, max_vocab_size=6)

    # Act
    secuencias = codificar_secuencias(
        ["great unknownword", "a b c d e f"],
        word_index=vocab,
        max_seq_len=4,
    )

    # Assert
    assert vocab["<PAD>"] == PAD_TOKEN_ID
    assert vocab["<OOV>"] == OOV_TOKEN_ID
    assert secuencias.dtype == np.int32
    assert secuencias.shape == (2, 4)
    assert secuencias[0, 1] == OOV_TOKEN_ID
    assert secuencias[0, 2] == PAD_TOKEN_ID
    assert secuencias[0, 3] == PAD_TOKEN_ID


def test_svd_manual_ortonormalidad_y_varianza() -> None:
    """AAA: Manual NumPy SVD produces unit-norm orthogonal components and finite ratios."""
    # Arrange
    rng = np.random.default_rng(7)
    matriz = rng.normal(loc=5.0, scale=2.5, size=(60, 10))

    # Act
    stats = ajustar_svd_manual(matriz, n_components=PCA_N_COMPONENTS)

    # Assert
    assert stats.components.shape == (PCA_N_COMPONENTS, 10)
    assert np.allclose(stats.component_norms, np.ones(PCA_N_COMPONENTS), atol=1e-6)
    assert np.all(np.isfinite(stats.explained_variance_ratio))
    assert 0.0 < float(np.sum(stats.explained_variance_ratio)) <= 1.0 + 1e-9


def test_streaming_generators_filtran_ciudad_y_errores(
    archivos_yelp_temporales: tuple[Path, Path],
) -> None:
    """AAA: Streaming generators skip malformed lines, other cities, and short reviews."""
    # Arrange
    ruta_neg, ruta_res = archivos_yelp_temporales

    # Act
    negocios = list(leer_negocios_ciudad_stream(ruta_neg, ciudad_objetivo="Philadelphia"))
    ids = {n.business_id for n in negocios}
    resenas = list(
        leer_resenas_filtradas_stream(
            ruta_res,
            business_ids_validos=ids,
            max_resenas=25,
        )
    )

    # Assert
    assert len(negocios) == 3
    assert "biz_other_99" not in ids
    assert len(resenas) == 25
    assert all(r.business_id in ids for r in resenas)


def test_enriquecer_sin_setting_with_copy_warning(
    negocios_fixture: list[NegocioYelp],
    resenas_fixture: list[ResenaYelp],
    clima_fixture: list[RegistroClimaDiario],
) -> None:
    """AAA: Full Pandas/NumPy enrichment emits zero SettingWithCopyWarning and imputes NaNs."""
    # Arrange & Act
    with warnings.catch_warnings():
        warnings.simplefilter("error", SettingWithCopyWarning)
        df, resumen = enriquecer_y_transformar(
            negocios=negocios_fixture,
            resenas=resenas_fixture,
            registros_clima=clima_fixture,
        )

    # Assert
    assert len(df) == len(resenas_fixture)
    assert str(df["city"].dtype) == "category"
    assert str(df["primary_category"].dtype) == "category"
    assert set(RAW_TABULAR_FEATURES).issubset(df.columns)
    assert set(ALL_TABULAR_FEATURES).issubset(df.columns)
    assert not df[list(ALL_TABULAR_FEATURES)].isna().any().any()
    assert set(df[TARGET_COLUMN].unique()).issubset({0, 1})
    assert np.all(
        (df["stars"] <= 2.0).to_numpy() == (df[TARGET_COLUMN] == 1).to_numpy()
    )
    assert resumen["total_resenas"] == len(resenas_fixture)


def test_construir_dataframe_clima_interpola_faltantes(
    clima_fixture: list[RegistroClimaDiario],
) -> None:
    """AAA: Missing daily weather values are linearly interpolated with zero NaNs."""
    # Act
    df_clima = construir_dataframe_clima(clima_fixture)

    # Assert
    assert len(df_clima) == len(clima_fixture)
    assert not df_clima[["temperature_2m_mean", "precipitation_sum", "wind_speed_10m_max"]].isna().any().any()


def test_roundtrip_serializacion_preprocesamiento(
    df_enriquecido_fixture: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """AAA: Serializing and reloading preprocessing_config.json yields identical tensors."""
    # Arrange
    artefactos = ajustar_preprocesamiento(
        df_enriquecido_fixture,
        max_vocab_size=200,
        max_seq_len=32,
    )
    ruta_cfg = tmp_path / "preprocessing_config.json"

    # Act
    serializar_config_preprocesamiento(artefactos, ruta_cfg)
    recargados = cargar_config_preprocesamiento(ruta_cfg)
    x_txt_1, x_tab_1 = aplicar_preprocesamiento(df_enriquecido_fixture, artefactos)
    x_txt_2, x_tab_2 = aplicar_preprocesamiento(df_enriquecido_fixture, recargados)

    # Assert
    assert np.array_equal(x_txt_1, x_txt_2)
    assert np.allclose(x_tab_1, x_tab_2, atol=1e-6)
    assert x_txt_1.dtype == np.int32
    assert x_tab_1.dtype == np.float32


def test_ejecutar_etl_completo_en_tmp_path(
    archivos_yelp_temporales: tuple[Path, Path],
    clima_fixture: list[RegistroClimaDiario],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AAA: End-to-end ETL writes processed Parquet, real sample, and JSON config."""
    # Arrange
    ruta_neg, ruta_res = archivos_yelp_temporales
    cliente_mock = ClienteOpenMeteo()
    monkeypatch.setattr(
        cliente_mock,
        "descargar_rango",
        AsyncMock(return_value=clima_fixture),
    )
    ruta_parquet = tmp_path / "processed" / "reviews_enriquecidas.parquet"
    ruta_muestra = tmp_path / "sample_data.parquet"
    ruta_cfg = tmp_path / "web" / "model" / "preprocessing_config.json"

    # Act
    df_out, resumen = ejecutar_etl(
        ruta_negocios=ruta_neg,
        ruta_resenas=ruta_res,
        ciudad_objetivo="Philadelphia",
        max_resenas=40,
        ruta_salida_parquet=ruta_parquet,
        ruta_muestra_parquet=ruta_muestra,
        ruta_config_preprocesamiento=ruta_cfg,
        cliente_clima=cliente_mock,
    )

    # Assert
    assert ruta_parquet.exists()
    assert ruta_muestra.exists()
    assert ruta_cfg.exists()
    assert len(df_out) == 40
    assert resumen["registros_clima_descargados"] == len(clima_fixture)

    muestra = crear_muestra_real(df_out, n_muestras=10)
    assert len(muestra) == 10
