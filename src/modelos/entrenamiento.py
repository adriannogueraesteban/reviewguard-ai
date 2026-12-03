"""Training, leak-free stratified evaluation, and artifact export for ReviewGuard AI.

Implements deterministic seeding, stratified train/validation/test splitting
where vocabulary, tabular scaler, and SVD components are fitted exclusively on
the training split (zero data leakage), balanced class weights, Keras callbacks,
ROC-AUC/Precision/Recall/F1 metrics, training curves visualization, and SavedModel
export for TensorFlow.js conversion.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from numpy.typing import NDArray
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_EPOCHS,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_SIZE,
    EARLY_STOPPING_PATIENCE,
    KERAS_MODEL_PATH,
    MAX_SEQ_LEN,
    MAX_VOCAB_SIZE,
    METRICS_REPORT_PATH,
    MIN_LEARNING_RATE,
    PCA_N_COMPONENTS,
    PREPROCESSING_CONFIG_PATH,
    PROCESSED_REVIEWS_PATH,
    RANDOM_SEED,
    REDUCE_LR_FACTOR,
    REDUCE_LR_PATIENCE,
    SAVED_MODEL_DIR,
    TABULAR_INPUT_NAME,
    TARGET_COLUMN,
    TEXT_INPUT_NAME,
    TRAINING_CURVES_PATH,
    ModelHyperparameters,
)
from src.modelos.arquitectura import construir_modelo_multimodal
from src.procesamiento.etl_pipeline import (
    PreprocesamientoArtefactos,
    ajustar_preprocesamiento,
    aplicar_preprocesamiento,
    serializar_config_preprocesamiento,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResultadoEntrenamiento:
    """Summary of model training, test metrics, and persisted artifacts.

    Attributes:
        metricas_test: Dictionary with ``auc_roc``, ``precision``, ``recall``, and ``f1``.
        historia: Keras training history metrics per epoch.
        ruta_keras: Saved ``.keras`` model path.
        ruta_saved_model: Exported TensorFlow SavedModel directory path.
        ruta_curvas: Path to the saved training curves PNG image.
        ruta_preprocessing_config: Path to train-fitted ``preprocessing_config.json``.
        num_muestras_train: Number of training samples.
        num_muestras_val: Number of validation samples.
        num_muestras_test: Number of held-out test samples.
    """

    metricas_test: dict[str, float]
    historia: dict[str, list[float]]
    ruta_keras: Path
    ruta_saved_model: Path
    ruta_curvas: Path
    ruta_preprocessing_config: Path
    num_muestras_train: int
    num_muestras_val: int
    num_muestras_test: int


def fijar_semillas(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and TensorFlow.

    Args:
        seed: Integer random seed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def dividir_dataset_estratificado(
    df: pd.DataFrame,
    columna_objetivo: str = TARGET_COLUMN,
    test_size: float = DEFAULT_TEST_SIZE,
    val_size: float = DEFAULT_VAL_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform stratified train / validation / test split with zero leakage.

    Args:
        df: Enriched reviews DataFrame containing ``columna_objetivo``.
        columna_objetivo: Binary target column name.
        test_size: Fraction of rows reserved for the final held-out test set.
        val_size: Fraction of total rows reserved for validation.
        seed: Random seed for reproducible stratification.

    Returns:
        Tuple ``(df_train, df_val, df_test)`` with reset indices.

    Raises:
        ValueError: If split fractions are invalid or target has < 2 classes.
    """
    if test_size <= 0.0 or val_size <= 0.0 or (test_size + val_size) >= 1.0:
        raise ValueError("test_size y val_size deben ser > 0 y sumar menos de 1.")
    if df[columna_objetivo].nunique() < 2:
        raise ValueError("La columna objetivo debe contener al menos 2 clases para estratificar.")

    df_train_val, df_test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[columna_objetivo],
    )
    proporcion_val_relativa = val_size / (1.0 - test_size)
    df_train, df_val = train_test_split(
        df_train_val,
        test_size=proporcion_val_relativa,
        random_state=seed,
        stratify=df_train_val[columna_objetivo],
    )
    return (
        df_train.reset_index(drop=True).copy(),
        df_val.reset_index(drop=True).copy(),
        df_test.reset_index(drop=True).copy(),
    )


def calcular_pesos_clases(y_train: NDArray[np.int32]) -> dict[int, float]:
    """Compute balanced class weights from training labels to counter imbalance.

    Args:
        y_train: 1D binary target array of shape ``(N_train,)``.

    Returns:
        Dictionary mapping integer class label (``0`` or ``1``) to weight.
    """
    clases = np.unique(y_train)
    pesos = compute_class_weight(
        class_weight="balanced",
        classes=clases,
        y=y_train,
    )
    return {int(clase): float(peso) for clase, peso in zip(clases, pesos)}


def evaluar_predicciones(
    y_true: NDArray[np.int32],
    y_prob: NDArray[np.float32],
    umbral: float = DEFAULT_DECISION_THRESHOLD,
) -> dict[str, float]:
    """Compute binary classification metrics on predicted probabilities.

    Args:
        y_true: Ground-truth binary labels of shape ``(N,)``.
        y_prob: Predicted probabilities in ``[0, 1]`` of shape ``(N,)`` or ``(N, 1)``.
        umbral: Decision probability cutoff.

    Returns:
        Dictionary with ``auc_roc``, ``precision``, ``recall``, and ``f1``.
    """
    probs_1d = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    y_bin = (probs_1d >= umbral).astype(np.int32)
    y_true_1d = np.asarray(y_true, dtype=np.int32).reshape(-1)

    auc = (
        float(roc_auc_score(y_true_1d, probs_1d))
        if len(np.unique(y_true_1d)) > 1
        else 0.0
    )
    return {
        "auc_roc": auc,
        "precision": float(precision_score(y_true_1d, y_bin, zero_division=0)),
        "recall": float(recall_score(y_true_1d, y_bin, zero_division=0)),
        "f1": float(f1_score(y_true_1d, y_bin, zero_division=0)),
    }


def graficar_curvas_entrenamiento(
    historia: dict[str, list[float]],
    ruta_salida: Path = TRAINING_CURVES_PATH,
) -> Path:
    """Plot and save training vs. validation loss and AUC curves.

    Args:
        historia: Keras training history dictionary.
        ruta_salida: Output PNG file path.

    Returns:
        Path to the written PNG figure.
    """
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    epocas = list(range(1, len(historia.get("loss", [])) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)

    axes[0].plot(epocas, historia.get("loss", []), marker="o", label="Train Loss")
    if "val_loss" in historia:
        axes[0].plot(epocas, historia["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Binary Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epocas, historia.get("auc", []), marker="o", label="Train AUC-ROC")
    if "val_auc" in historia:
        axes[1].plot(epocas, historia["val_auc"], marker="s", label="Val AUC-ROC")
    axes[1].set_title("ROC-AUC Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC-ROC")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("ReviewGuard AI - Curvas de Entrenamiento Multimodal", fontsize=13)
    fig.tight_layout()
    fig.savefig(ruta_salida, bbox_inches="tight")
    plt.close(fig)
    return ruta_salida


def _construir_callbacks(ruta_checkpoint: Path) -> list[keras.callbacks.Callback]:
    """Create standard Keras training callbacks for regularization and checkpointing.

    Args:
        ruta_checkpoint: Path where best model weights are saved.

    Returns:
        List containing ``EarlyStopping``, ``ModelCheckpoint``, and ``ReduceLROnPlateau``.
    """
    ruta_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ruta_checkpoint),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
            verbose=1,
        ),
    ]


def entrenar_modelo_completo(
    df: pd.DataFrame,
    ruta_keras: Path = KERAS_MODEL_PATH,
    ruta_saved_model: Path = SAVED_MODEL_DIR,
    ruta_curvas: Path = TRAINING_CURVES_PATH,
    ruta_preprocessing_config: Path = PREPROCESSING_CONFIG_PATH,
    ruta_metricas: Path = METRICS_REPORT_PATH,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_vocab_size: int = MAX_VOCAB_SIZE,
    max_seq_len: int = MAX_SEQ_LEN,
    seed: int = RANDOM_SEED,
) -> tuple[keras.Model, PreprocesamientoArtefactos, ResultadoEntrenamiento]:
    """Train, evaluate, and export the multimodal ReviewGuard AI model without leakage.

    Args:
        df: Enriched reviews DataFrame produced by ``src.procesamiento.etl_pipeline``.
        ruta_keras: Destination path for the native ``.keras`` archive.
        ruta_saved_model: Destination directory for ``model.export`` SavedModel.
        ruta_curvas: Destination path for ``docs/curvas_entrenamiento.png``.
        ruta_preprocessing_config: Destination path for train-fitted JSON config.
        ruta_metricas: Destination path for JSON evaluation report.
        epochs: Maximum number of training epochs.
        batch_size: Mini-batch size.
        max_vocab_size: Maximum token vocabulary size fitted on ``df_train``.
        max_seq_len: Fixed token sequence length.
        seed: Deterministic random seed.

    Returns:
        Tuple ``(modelo, artefactos_preprocesamiento, resultado_entrenamiento)``.
    """
    fijar_semillas(seed)

    df_train, df_val, df_test = dividir_dataset_estratificado(df, seed=seed)

    # Fit preprocessing strictly on training split (ZERO data leakage)
    artefactos = ajustar_preprocesamiento(
        df_train,
        max_vocab_size=max_vocab_size,
        max_seq_len=max_seq_len,
        n_components=PCA_N_COMPONENTS,
    )
    serializar_config_preprocesamiento(artefactos, ruta_preprocessing_config)

    x_text_train, x_tab_train = aplicar_preprocesamiento(df_train, artefactos)
    x_text_val, x_tab_val = aplicar_preprocesamiento(df_val, artefactos)
    x_text_test, x_tab_test = aplicar_preprocesamiento(df_test, artefactos)

    y_train: NDArray[np.int32] = df_train[TARGET_COLUMN].to_numpy(dtype=np.int32)
    y_val: NDArray[np.int32] = df_val[TARGET_COLUMN].to_numpy(dtype=np.int32)
    y_test: NDArray[np.int32] = df_test[TARGET_COLUMN].to_numpy(dtype=np.int32)

    params = ModelHyperparameters(
        vocab_size=len(artefactos.word_index),
        max_seq_len=artefactos.max_seq_len,
        num_tabular_features=int(x_tab_train.shape[1]),
    )
    modelo = construir_modelo_multimodal(params)
    pesos_clases = calcular_pesos_clases(y_train)
    callbacks = _construir_callbacks(ruta_keras)

    history_obj = modelo.fit(
        x={
            TEXT_INPUT_NAME: x_text_train,
            TABULAR_INPUT_NAME: x_tab_train,
        },
        y=y_train,
        validation_data=(
            {
                TEXT_INPUT_NAME: x_text_val,
                TABULAR_INPUT_NAME: x_tab_val,
            },
            y_val,
        ),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=pesos_clases,
        callbacks=callbacks,
        verbose=2,
    )

    historia: dict[str, list[float]] = {
        clave: [float(v) for v in valores]
        for clave, valores in history_obj.history.items()
    }

    y_prob_test: NDArray[np.float32] = np.asarray(
        modelo.predict(
            {
                TEXT_INPUT_NAME: x_text_test,
                TABULAR_INPUT_NAME: x_tab_test,
            },
            batch_size=batch_size,
            verbose=0,
        ),
        dtype=np.float32,
    )
    metricas_test = evaluar_predicciones(
        y_true=y_test,
        y_prob=y_prob_test,
        umbral=artefactos.decision_threshold,
    )

    ruta_keras.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(ruta_keras)

    ruta_saved_model.parent.mkdir(parents=True, exist_ok=True)
    modelo.export(str(ruta_saved_model))

    graficar_curvas_entrenamiento(historia, ruta_curvas)

    reporte_json: dict[str, Any] = {
        "metricas_test": metricas_test,
        "num_muestras_train": len(df_train),
        "num_muestras_val": len(df_val),
        "num_muestras_test": len(df_test),
        "vocab_size": len(artefactos.word_index),
        "num_tabular_features": int(x_tab_train.shape[1]),
        "class_weight": pesos_clases,
        "epochs_ejecutadas": len(historia.get("loss", [])),
    }
    ruta_metricas.parent.mkdir(parents=True, exist_ok=True)
    ruta_metricas.write_text(
        json.dumps(reporte_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    resultado = ResultadoEntrenamiento(
        metricas_test=metricas_test,
        historia=historia,
        ruta_keras=ruta_keras,
        ruta_saved_model=ruta_saved_model,
        ruta_curvas=ruta_curvas,
        ruta_preprocessing_config=ruta_preprocessing_config,
        num_muestras_train=len(df_train),
        num_muestras_val=len(df_val),
        num_muestras_test=len(df_test),
    )
    return modelo, artefactos, resultado


def main() -> None:
    """CLI entry point for training ReviewGuard AI on the real processed Parquet."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if not PROCESSED_REVIEWS_PATH.exists():
        raise FileNotFoundError(
            f"No existe el dataset procesado en '{PROCESSED_REVIEWS_PATH}'. "
            "Ejecuta primero: python src/procesamiento/etl_pipeline.py"
        )
    df = pd.read_parquet(PROCESSED_REVIEWS_PATH)
    _modelo, _artefactos, resultado = entrenar_modelo_completo(df)
    print(
        json.dumps(
            {
                "metricas_test": resultado.metricas_test,
                "num_muestras_train": resultado.num_muestras_train,
                "num_muestras_val": resultado.num_muestras_val,
                "num_muestras_test": resultado.num_muestras_test,
                "ruta_keras": str(resultado.ruta_keras),
                "ruta_saved_model": str(resultado.ruta_saved_model),
                "ruta_curvas": str(resultado.ruta_curvas),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
