"""Keras 3.x Functional API multimodal neural network for ReviewGuard AI.

Architecture strictly consumes numeric tensors (``int32`` token sequences and
``float32`` standardized tabular + SVD features) without string-lookup layers,
guaranteeing 100% exportability to TensorFlow.js GraphModel and numerical
parity between Python and the browser.
"""

from __future__ import annotations

from typing import Any

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import (
    TABULAR_INPUT_NAME,
    TEXT_INPUT_NAME,
    ModelHyperparameters,
)


def _construir_rama_texto(
    entrada_texto: Any,
    params: ModelHyperparameters,
) -> Any:
    """Build the 1D-CNN textual feature extractor branch.

    Tensor flow:
        - Input ``entrada_texto``: ``(N, max_seq_len)`` int32
        - ``Embedding``: ``(N, max_seq_len, embedding_dim)`` float32
        - ``SpatialDropout1D``: ``(N, max_seq_len, embedding_dim)`` float32
        - ``Conv1D``: ``(N, max_seq_len, conv_filters)`` float32
        - ``GlobalMaxPooling1D``: ``(N, conv_filters)`` float32
        - ``BatchNormalization`` + ``Dropout``: ``(N, conv_filters)`` float32

    Args:
        entrada_texto: Keras Input tensor of shape ``(None, max_seq_len)``.
        params: Immutable model hyperparameters.

    Returns:
        Output Keras tensor of shape ``(None, conv_filters)``.
    """
    x = layers.Embedding(
        input_dim=params.vocab_size,
        output_dim=params.embedding_dim,
        name="text_embedding",
    )(entrada_texto)
    x = layers.SpatialDropout1D(
        rate=params.spatial_dropout_rate,
        name="text_spatial_dropout",
    )(x)
    x = layers.Conv1D(
        filters=params.conv_filters,
        kernel_size=params.conv_kernel_size,
        padding="same",
        activation="relu",
        name="text_conv1d",
    )(x)
    x = layers.GlobalMaxPooling1D(name="text_global_max_pool")(x)
    x = layers.BatchNormalization(name="text_batch_norm")(x)
    x = layers.Dropout(rate=params.text_dropout_rate, name="text_dropout")(x)
    return x


def _construir_rama_tabular(
    entrada_tabular: Any,
    params: ModelHyperparameters,
) -> Any:
    """Build the tabular contextual branch with a residual Dense block.

    Tensor flow:
        - Input ``entrada_tabular``: ``(N, num_tabular_features)`` float32
        - ``Dense`` + ``BatchNormalization`` + ``Dropout``:
          ``(N, tabular_dense_units)`` float32
        - Residual block (``Dense`` + ``BatchNormalization`` + ``Dropout`` + ``Add``):
          ``(N, tabular_dense_units)`` float32

    Args:
        entrada_tabular: Keras Input tensor of shape ``(None, num_tabular_features)``.
        params: Immutable model hyperparameters.

    Returns:
        Output Keras tensor of shape ``(None, tabular_dense_units)``.
    """
    base = layers.Dense(
        units=params.tabular_dense_units,
        activation="relu",
        name="tabular_dense_in",
    )(entrada_tabular)
    base = layers.BatchNormalization(name="tabular_bn_in")(base)
    base = layers.Dropout(rate=params.tabular_dropout_rate, name="tabular_dropout_in")(
        base
    )

    residual = layers.Dense(
        units=params.tabular_dense_units,
        activation="relu",
        name="tabular_residual_dense",
    )(base)
    residual = layers.BatchNormalization(name="tabular_residual_bn")(residual)
    residual = layers.Dropout(
        rate=params.tabular_dropout_rate,
        name="tabular_residual_dropout",
    )(residual)

    return layers.Add(name="tabular_residual_add")([base, residual])


def construir_modelo_multimodal(
    params: ModelHyperparameters | None = None,
) -> keras.Model:
    """Construct and compile the ReviewGuard AI multimodal Keras 3.x model.

    Combines a text CNN branch receiving ``(N, max_seq_len)`` ``int32`` token
    sequences with a residual tabular MLP receiving ``(N, num_tabular_features)``
    ``float32`` standardized + SVD vectors, fused into a binary churn-risk head
    producing ``(N, 1)`` probabilities in ``[0, 1]``.

    Args:
        params: Optional ``ModelHyperparameters`` configuration. Uses defaults
            from ``src.config`` when omitted.

    Returns:
        Compiled ``keras.Model`` with named dictionary inputs
        ``{"text_input": ..., "tabular_input": ...}``.
    """
    cfg = params or ModelHyperparameters()

    entrada_texto = keras.Input(
        shape=(cfg.max_seq_len,),
        dtype="int32",
        name=TEXT_INPUT_NAME,
    )
    entrada_tabular = keras.Input(
        shape=(cfg.num_tabular_features,),
        dtype="float32",
        name=TABULAR_INPUT_NAME,
    )

    rama_texto = _construir_rama_texto(entrada_texto, cfg)
    rama_tabular = _construir_rama_tabular(entrada_tabular, cfg)

    fusion = layers.Concatenate(name="multimodal_concat")([rama_texto, rama_tabular])
    fusion = layers.Dense(
        units=cfg.fusion_dense_units,
        activation="relu",
        name="fusion_dense",
    )(fusion)
    fusion = layers.Dropout(rate=cfg.fusion_dropout_rate, name="fusion_dropout")(fusion)
    salida = layers.Dense(
        units=1,
        activation="sigmoid",
        name="churn_risk_prob",
    )(fusion)

    modelo = keras.Model(
        inputs={
            TEXT_INPUT_NAME: entrada_texto,
            TABULAR_INPUT_NAME: entrada_tabular,
        },
        outputs=salida,
        name="reviewguard_multimodal",
    )

    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return modelo


def validar_formas_tensores(
    x_text: tf.Tensor | Any,
    x_tabular: tf.Tensor | Any,
    params: ModelHyperparameters,
) -> None:
    """Validate multimodal input tensor ranks and feature dimensions before inference.

    Args:
        x_text: Text token tensor expected to have shape ``(N, max_seq_len)``.
        x_tabular: Tabular tensor expected to have shape ``(N, num_tabular_features)``.
        params: Model hyperparameters defining expected shapes.

    Raises:
        ValueError: If batch sizes differ or feature dimensions do not match.
    """
    if len(x_text.shape) != 2 or len(x_tabular.shape) != 2:
        raise ValueError("x_text y x_tabular deben ser tensores 2D.")
    if int(x_text.shape[0]) != int(x_tabular.shape[0]):
        raise ValueError("x_text y x_tabular deben tener el mismo tamaño de lote N.")
    if int(x_text.shape[1]) != params.max_seq_len:
        raise ValueError(
            f"x_text tiene longitud {x_text.shape[1]}, esperada {params.max_seq_len}."
        )
    if int(x_tabular.shape[1]) != params.num_tabular_features:
        raise ValueError(
            f"x_tabular tiene {x_tabular.shape[1]} columnas, esperadas {params.num_tabular_features}."
        )
