"""Streaming ETL pipeline and Python<->JS parity preprocessing for ReviewGuard AI.

Streams Yelp Open Dataset JSONL files using memory-bounded generators, enriches
reviews with real daily meteorological history from Open-Meteo Archive API,
performs vectorized Pandas/NumPy feature engineering with manual SVD/PCA, and
exports processed Parquet datasets plus ``web/model/preprocessing_config.json``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import math
import re
import sys
from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import ValidationError

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    ALL_TABULAR_FEATURES,
    COMFORT_TEMP_CELSIUS,
    CRITICAL_STARS_THRESHOLD,
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_MAX_REVIEWS,
    DEFAULT_PRECIP_MM,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_TARGET_CITY,
    DEFAULT_TEMP_CELSIUS,
    DEFAULT_WIND_KMH,
    EPSILON_STD,
    MAX_SEQ_LEN,
    MAX_VOCAB_SIZE,
    MIN_REVIEW_TEXT_LENGTH,
    MONTHS_PER_YEAR,
    OOV_TOKEN,
    OOV_TOKEN_ID,
    PAD_TOKEN,
    PAD_TOKEN_ID,
    PCA_N_COMPONENTS,
    PREPROCESSING_CONFIG_PATH,
    PROCESSED_REVIEWS_PATH,
    RANDOM_SEED,
    RAW_TABULAR_FEATURES,
    ROLLING_WINDOW_SIZE,
    SAMPLE_DATA_PATH,
    SVD_FEATURE_NAMES,
    TARGET_COLUMN,
    TOKEN_REGEX_PATTERN,
    WEATHER_PRECIP_SCALE,
    WEATHER_TEMP_SCALE,
    WEATHER_WIND_SCALE,
    WEEKEND_START_DAYOFWEEK,
    YELP_BUSINESS_JSON_PATH,
    YELP_REVIEW_JSON_PATH,
)
from src.ingesta.cliente_api import ClienteOpenMeteo
from src.ingesta.esquemas import NegocioYelp, RegistroClimaDiario, ResenaYelp

logger = logging.getLogger(__name__)
TOKEN_REGEX: re.Pattern[str] = re.compile(TOKEN_REGEX_PATTERN)


@dataclass(frozen=True)
class EstadisticasSVD:
    """Parameters of manual NumPy standardization and truncated SVD projection.

    Attributes:
        mean: Per-feature arithmetic mean vector with shape ``(F,)``.
        std: Per-feature standard deviation vector with shape ``(F,)``.
        components: Top ``k`` right singular vectors ``Vt[:k]`` with shape ``(k, F)``.
        explained_variance_ratio: Fraction of variance explained per component ``(k,)``.
        component_norms: L2 norms of the ``k`` component rows with shape ``(k,)``.
    """

    mean: NDArray[np.float64]
    std: NDArray[np.float64]
    components: NDArray[np.float64]
    explained_variance_ratio: NDArray[np.float64]
    component_norms: NDArray[np.float64]


@dataclass(frozen=True)
class PreprocesamientoArtefactos:
    """Serializable preprocessing state ensuring Python <-> JavaScript parity.

    Attributes:
        word_index: Mapping from normalized lowercase token to integer ID.
        max_seq_len: Fixed sequence length for text tensors ``(N, max_seq_len)``.
        raw_tabular_features: Ordered names of raw numeric tabular inputs ``(F,)``.
        all_tabular_features: Ordered names of standardized + SVD features ``(F + k,)``.
        svd_stats: Fitted standardization and truncated SVD projection parameters.
        decision_threshold: Binary classification probability cutoff.
    """

    word_index: dict[str, int]
    max_seq_len: int
    raw_tabular_features: tuple[str, ...]
    all_tabular_features: tuple[str, ...]
    svd_stats: EstadisticasSVD
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD


def tokenizar_texto(texto: str) -> list[str]:
    """Tokenize review text using the exact regex shared with JavaScript.

    Args:
        texto: Raw review string.

    Returns:
        List of lowercase alphanumeric/apostrophe tokens.
    """
    return TOKEN_REGEX.findall(texto.lower())


def construir_vocabulario(
    textos: Sequence[str],
    max_vocab_size: int = MAX_VOCAB_SIZE,
) -> dict[str, int]:
    """Build a deterministic token-to-ID vocabulary using ``collections.Counter``.

    Token ID ``0`` is reserved for ``<PAD>`` and ``1`` for ``<OOV>``.

    Args:
        textos: Sequence of review texts (fitted strictly on training split during training).
        max_vocab_size: Maximum total vocabulary size including special tokens.

    Returns:
        Dictionary mapping token strings to integer IDs in ``[0, max_vocab_size - 1]``.
    """
    if max_vocab_size < 2:
        raise ValueError("max_vocab_size debe ser al menos 2 para <PAD> y <OOV>.")

    contador: Counter[str] = Counter()
    for texto in textos:
        contador.update(tokenizar_texto(texto))

    vocab: dict[str, int] = {
        PAD_TOKEN: PAD_TOKEN_ID,
        OOV_TOKEN: OOV_TOKEN_ID,
    }
    limite_palabras = max_vocab_size - 2
    ordenados = sorted(contador.items(), key=lambda par: (-par[1], par[0]))
    for idx, (token, _frecuencia) in enumerate(ordenados[:limite_palabras], start=2):
        vocab[token] = idx
    return vocab


def codificar_secuencias(
    textos: Sequence[str],
    word_index: dict[str, int],
    max_seq_len: int = MAX_SEQ_LEN,
) -> NDArray[np.int32]:
    """Convert raw texts into fixed-length padded ``int32`` token ID sequences.

    Args:
        textos: Sequence of ``N`` review strings.
        word_index: Vocabulary dictionary mapping tokens to IDs.
        max_seq_len: Output sequence length (post-padding / post-truncation).

    Returns:
        Integer array of shape ``(N, max_seq_len)`` and dtype ``np.int32``.
    """
    matriz: NDArray[np.int32] = np.full(
        (len(textos), max_seq_len),
        fill_value=PAD_TOKEN_ID,
        dtype=np.int32,
    )
    for fila_idx, texto in enumerate(textos):
        tokens = tokenizar_texto(texto)[:max_seq_len]
        for col_idx, token in enumerate(tokens):
            matriz[fila_idx, col_idx] = word_index.get(token, OOV_TOKEN_ID)
    return matriz


def ajustar_svd_manual(
    matriz_raw: NDArray[np.float64],
    n_components: int = PCA_N_COMPONENTS,
) -> EstadisticasSVD:
    """Fit z-score standardization and manual truncated SVD via ``np.linalg.svd``.

    Args:
        matriz_raw: Raw numeric feature matrix of shape ``(N, F)``.
        n_components: Number of principal SVD components ``k`` to retain.

    Returns:
        Fitted ``EstadisticasSVD`` containing means, stds, components ``(k, F)``,
        explained variance ratios ``(k,)``, and L2 norms ``(k,)``.

    Raises:
        ValueError: If input is not 2D or has insufficient rows/columns.
    """
    if matriz_raw.ndim != 2 or matriz_raw.shape[0] < 2:
        raise ValueError("matriz_raw debe ser 2D con al menos 2 muestras.")

    num_features = matriz_raw.shape[1]
    k = min(n_components, num_features)

    medias: NDArray[np.float64] = np.mean(matriz_raw, axis=0)
    desviaciones_raw: NDArray[np.float64] = np.std(matriz_raw, axis=0)
    desviaciones: NDArray[np.float64] = np.where(
        desviaciones_raw < EPSILON_STD,
        1.0,
        desviaciones_raw,
    )

    # Vectorized broadcasting standardization: (N, F)
    estandarizada: NDArray[np.float64] = (matriz_raw - medias) / desviaciones

    _u, valores_singulares, vt = np.linalg.svd(estandarizada, full_matrices=False)
    componentes: NDArray[np.float64] = vt[:k, :].astype(np.float64)

    # Deterministic sign convention so SVD orientation is reproducible across BLAS backends
    for idx in range(k):
        col_max = int(np.argmax(np.abs(componentes[idx])))
        if componentes[idx, col_max] < 0.0:
            componentes[idx] = -componentes[idx]

    varianzas = np.square(valores_singulares)
    varianza_total = float(np.sum(varianzas))
    if varianza_total <= EPSILON_STD:
        ratio = np.zeros(k, dtype=np.float64)
    else:
        ratio = (varianzas[:k] / varianza_total).astype(np.float64)

    normas: NDArray[np.float64] = np.linalg.norm(componentes, axis=1).astype(np.float64)

    return EstadisticasSVD(
        mean=medias.astype(np.float64),
        std=desviaciones.astype(np.float64),
        components=componentes,
        explained_variance_ratio=ratio,
        component_norms=normas,
    )


def transformar_tabulares_con_svd(
    matriz_raw: NDArray[np.float64],
    svd_stats: EstadisticasSVD,
) -> NDArray[np.float32]:
    """Standardize raw tabular features and append manual SVD projections.

    Args:
        matriz_raw: Raw numeric feature matrix of shape ``(N, F)``.
        svd_stats: Fitted standardization and SVD parameters.

    Returns:
        Concatenated ``float32`` feature matrix of shape ``(N, F + k)``.
    """
    estandarizada: NDArray[np.float64] = (matriz_raw - svd_stats.mean) / svd_stats.std
    proyeccion: NDArray[np.float64] = estandarizada @ svd_stats.components.T
    combinada: NDArray[np.float64] = np.hstack([estandarizada, proyeccion])
    return combinada.astype(np.float32)


def ajustar_preprocesamiento(
    df: pd.DataFrame,
    max_vocab_size: int = MAX_VOCAB_SIZE,
    max_seq_len: int = MAX_SEQ_LEN,
    n_components: int = PCA_N_COMPONENTS,
) -> PreprocesamientoArtefactos:
    """Fit vocabulary, tabular scaler, and SVD components on a dataframe.

    Args:
        df: Training DataFrame containing ``text`` and ``RAW_TABULAR_FEATURES``.
        max_vocab_size: Maximum token vocabulary size.
        max_seq_len: Sequence length for padded text tensors.
        n_components: Number of truncated SVD components.

    Returns:
        Fitted ``PreprocesamientoArtefactos`` ready for inference and JSON export.
    """
    textos = df["text"].astype(str).tolist()
    word_index = construir_vocabulario(textos, max_vocab_size=max_vocab_size)
    matriz_raw: NDArray[np.float64] = df.loc[:, list(RAW_TABULAR_FEATURES)].to_numpy(
        dtype=np.float64
    )
    svd_stats = ajustar_svd_manual(matriz_raw, n_components=n_components)
    svd_names = tuple(f"svd_comp_{idx}" for idx in range(svd_stats.components.shape[0]))
    return PreprocesamientoArtefactos(
        word_index=word_index,
        max_seq_len=max_seq_len,
        raw_tabular_features=RAW_TABULAR_FEATURES,
        all_tabular_features=RAW_TABULAR_FEATURES + svd_names,
        svd_stats=svd_stats,
        decision_threshold=DEFAULT_DECISION_THRESHOLD,
    )


def aplicar_preprocesamiento(
    df: pd.DataFrame,
    artefactos: PreprocesamientoArtefactos,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Transform a DataFrame into multimodal input tensors matching JS logic.

    Args:
        df: DataFrame with ``text`` and ``artefactos.raw_tabular_features``.
        artefactos: Fitted ``PreprocesamientoArtefactos``.

    Returns:
        Tuple ``(x_text, x_tabular)`` where:
            - ``x_text`` has shape ``(N, max_seq_len)`` and dtype ``int32``.
            - ``x_tabular`` has shape ``(N, F + k)`` and dtype ``float32``.
    """
    textos = df["text"].astype(str).tolist()
    x_text = codificar_secuencias(
        textos,
        word_index=artefactos.word_index,
        max_seq_len=artefactos.max_seq_len,
    )
    matriz_raw: NDArray[np.float64] = df.loc[
        :, list(artefactos.raw_tabular_features)
    ].to_numpy(dtype=np.float64)
    x_tabular = transformar_tabulares_con_svd(matriz_raw, artefactos.svd_stats)
    return x_text, x_tabular


def serializar_config_preprocesamiento(
    artefactos: PreprocesamientoArtefactos,
    ruta_salida: Path = PREPROCESSING_CONFIG_PATH,
) -> dict[str, Any]:
    """Serialize preprocessing configuration to JSON for Python <-> JS parity.

    Args:
        artefactos: Fitted ``PreprocesamientoArtefactos``.
        ruta_salida: Destination path (typically ``web/model/preprocessing_config.json``).

    Returns:
        JSON-serializable dictionary written to disk.
    """
    payload: dict[str, Any] = {
        "version": "1.0.0",
        "token_regex": TOKEN_REGEX_PATTERN,
        "pad_token": PAD_TOKEN,
        "oov_token": OOV_TOKEN,
        "pad_token_id": PAD_TOKEN_ID,
        "oov_token_id": OOV_TOKEN_ID,
        "vocab_size": len(artefactos.word_index),
        "max_seq_len": artefactos.max_seq_len,
        "decision_threshold": artefactos.decision_threshold,
        "raw_tabular_features": list(artefactos.raw_tabular_features),
        "all_tabular_features": list(artefactos.all_tabular_features),
        "scaler_mean": [float(v) for v in artefactos.svd_stats.mean.tolist()],
        "scaler_std": [float(v) for v in artefactos.svd_stats.std.tolist()],
        "svd_components": [
            [float(val) for val in fila]
            for fila in artefactos.svd_stats.components.tolist()
        ],
        "svd_explained_variance_ratio": [
            float(v) for v in artefactos.svd_stats.explained_variance_ratio.tolist()
        ],
        "svd_component_norms": [
            float(v) for v in artefactos.svd_stats.component_norms.tolist()
        ],
        "word_index": artefactos.word_index,
    }
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return payload


def cargar_config_preprocesamiento(
    ruta_config: Path = PREPROCESSING_CONFIG_PATH,
) -> PreprocesamientoArtefactos:
    """Load serialized ``preprocessing_config.json`` back into artefacts.

    Args:
        ruta_config: Path to the JSON configuration file.

    Returns:
        Reconstructed ``PreprocesamientoArtefactos`` object.
    """
    data: dict[str, Any] = json.loads(ruta_config.read_text(encoding="utf-8"))
    svd_stats = EstadisticasSVD(
        mean=np.asarray(data["scaler_mean"], dtype=np.float64),
        std=np.asarray(data["scaler_std"], dtype=np.float64),
        components=np.asarray(data["svd_components"], dtype=np.float64),
        explained_variance_ratio=np.asarray(
            data["svd_explained_variance_ratio"], dtype=np.float64
        ),
        component_norms=np.asarray(data["svd_component_norms"], dtype=np.float64),
    )
    return PreprocesamientoArtefactos(
        word_index={str(k): int(v) for k, v in data["word_index"].items()},
        max_seq_len=int(data["max_seq_len"]),
        raw_tabular_features=tuple(str(col) for col in data["raw_tabular_features"]),
        all_tabular_features=tuple(str(col) for col in data["all_tabular_features"]),
        svd_stats=svd_stats,
        decision_threshold=float(data.get("decision_threshold", DEFAULT_DECISION_THRESHOLD)),
    )


def leer_negocios_ciudad_stream(
    ruta_negocios: Path,
    ciudad_objetivo: str = DEFAULT_TARGET_CITY,
) -> Iterator[NegocioYelp]:
    """Stream and validate Yelp businesses belonging to a target city.

    Uses a lazy generator (``yield``) to keep peak RAM usage bounded even on
    multi-gigabyte JSONL datasets.

    Args:
        ruta_negocios: Path to ``yelp_academic_dataset_business.json``.
        ciudad_objetivo: Case-insensitive city name to filter by.

    Yields:
        Validated ``NegocioYelp`` instances matching ``ciudad_objetivo``.
    """
    objetivo_norm = ciudad_objetivo.strip().lower()
    with ruta_negocios.open("r", encoding="utf-8") as archivo:
        for num_linea, linea in enumerate(archivo, start=1):
            contenido = linea.strip()
            if not contenido:
                continue
            try:
                registro = json.loads(contenido)
            except json.JSONDecodeError:
                logger.debug("JSON malformado en negocios línea %d; omitida.", num_linea)
                continue
            ciudad_raw = str(registro.get("city", "")).strip().lower()
            if ciudad_raw != objetivo_norm:
                continue
            try:
                yield NegocioYelp.model_validate(registro)
            except ValidationError:
                logger.debug("Negocio inválido en línea %d; omitido.", num_linea)


def leer_resenas_filtradas_stream(
    ruta_resenas: Path,
    business_ids_validos: set[str],
    max_resenas: int = DEFAULT_MAX_REVIEWS,
    min_text_len: int = MIN_REVIEW_TEXT_LENGTH,
) -> Iterator[ResenaYelp]:
    """Stream and validate Yelp reviews matching target business IDs.

    Args:
        ruta_resenas: Path to ``yelp_academic_dataset_review.json``.
        business_ids_validos: Set of business IDs belonging to the target city.
        max_resenas: Upper bound on yielded reviews (``>= 1``).
        min_text_len: Minimum character length for review body text.

    Yields:
        Up to ``max_resenas`` validated ``ResenaYelp`` instances.
    """
    emitidas = 0
    with ruta_resenas.open("r", encoding="utf-8") as archivo:
        for num_linea, linea in enumerate(archivo, start=1):
            if emitidas >= max_resenas:
                break
            contenido = linea.strip()
            if not contenido:
                continue
            try:
                registro = json.loads(contenido)
            except json.JSONDecodeError:
                logger.debug("JSON malformado en reseñas línea %d; omitida.", num_linea)
                continue

            if registro.get("business_id") not in business_ids_validos:
                continue
            texto_raw = str(registro.get("text", "")).strip()
            if len(texto_raw) < min_text_len:
                continue
            try:
                resena = ResenaYelp.model_validate(registro)
            except ValidationError:
                logger.debug("Reseña inválida en línea %d; omitida.", num_linea)
                continue
            emitidas += 1
            yield resena


def construir_dataframe_clima(
    registros_clima: Sequence[RegistroClimaDiario],
) -> pd.DataFrame:
    """Convert validated daily weather records into an interpolated DataFrame.

    Args:
        registros_clima: Sequence of ``RegistroClimaDiario`` objects.

    Returns:
        DataFrame indexed cleanly with column ``fecha_dia`` (datetime64 normalized)
        and imputed weather features without missing values.
    """
    if not registros_clima:
        return pd.DataFrame(
            columns=[
                "fecha_dia",
                "temperature_2m_mean",
                "precipitation_sum",
                "wind_speed_10m_max",
            ]
        )

    fechas_dt = pd.to_datetime(
        [reg.fecha.isoformat() for reg in registros_clima]
    ).normalize()
    df_clima = pd.DataFrame(
        {
            "fecha_dia": fechas_dt,
            "temperature_2m_mean": pd.Series(
                [reg.temperature_2m_mean for reg in registros_clima], dtype=np.float64
            ),
            "precipitation_sum": pd.Series(
                [reg.precipitation_sum for reg in registros_clima], dtype=np.float64
            ),
            "wind_speed_10m_max": pd.Series(
                [reg.wind_speed_10m_max for reg in registros_clima], dtype=np.float64
            ),
        }
    )
    df_clima = (
        df_clima.sort_values("fecha_dia")
        .drop_duplicates(subset=["fecha_dia"])
        .reset_index(drop=True)
        .copy()
    )

    defaults: dict[str, float] = {
        "temperature_2m_mean": DEFAULT_TEMP_CELSIUS,
        "precipitation_sum": DEFAULT_PRECIP_MM,
        "wind_speed_10m_max": DEFAULT_WIND_KMH,
    }
    for columna, valor_defecto in defaults.items():
        serie_interp = df_clima[columna].interpolate(method="linear").bfill().ffill()
        df_clima.loc[:, columna] = serie_interp.fillna(valor_defecto).astype(np.float64)

    return df_clima


def _extraer_categoria_principal(categorias: str | None) -> str:
    """Extract the first primary category label from a Yelp categories string.

    Args:
        categorias: Comma-separated category list or ``None``.

    Returns:
        Normalized primary category string.
    """
    if not categorias:
        return "Unknown"
    primera = categorias.split(",")[0].strip()
    return primera if primera else "Unknown"


def enriquecer_y_transformar(
    negocios: Sequence[NegocioYelp],
    resenas: Sequence[ResenaYelp],
    registros_clima: Sequence[RegistroClimaDiario],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge businesses, reviews, and weather, then compute all engineered features.

    Uses ``collections.Counter``, ``defaultdict``, and ``deque`` for streaming
    telemetry, strict Pandas ``.loc``/``.iloc`` access without
    ``SettingWithCopyWarning``, ``category`` dtypes, ``groupby`` summaries,
    and vectorized NumPy feature engineering.

    Args:
        negocios: Validated businesses in the target city.
        resenas: Validated reviews linked to those businesses.
        registros_clima: Daily weather history covering the review dates.

    Returns:
        Tuple ``(df_final, resumen_etl)`` where ``df_final`` contains all raw
        columns, engineered ``RAW_TABULAR_FEATURES``, manual SVD components,
        ``weather_severity_index``, and binary target ``riesgo_critico``.

    Raises:
        ValueError: If ``negocios`` or ``resenas`` is empty.
    """
    if not negocios or not resenas:
        raise ValueError("Se requieren negocios y reseñas no vacíos para ejecutar el ETL.")

    # Collections telemetry: Counter, defaultdict, and bounded deque sliding window
    conteo_categorias: Counter[str] = Counter()
    resenas_por_negocio: defaultdict[str, list[float]] = defaultdict(list)
    ventana_longitudes: deque[int] = deque(maxlen=ROLLING_WINDOW_SIZE)

    filas_negocios: list[dict[str, Any]] = []
    for neg in negocios:
        cat_principal = _extraer_categoria_principal(neg.categories)
        conteo_categorias[cat_principal] += 1
        filas_negocios.append(
            {
                "business_id": neg.business_id,
                "business_name": neg.name,
                "city": neg.city,
                "state": neg.state,
                "latitude": neg.latitude,
                "longitude": neg.longitude,
                "business_stars": neg.stars,
                "business_review_count": neg.review_count,
                "is_open": neg.is_open,
                "primary_category": cat_principal,
            }
        )

    filas_resenas: list[dict[str, Any]] = []
    for res in resenas:
        resenas_por_negocio[res.business_id].append(res.stars)
        ventana_longitudes.append(len(res.text))
        filas_resenas.append(
            {
                "review_id": res.review_id,
                "user_id": res.user_id,
                "business_id": res.business_id,
                "stars": res.stars,
                "useful": res.useful,
                "funny": res.funny,
                "cool": res.cool,
                "text": res.text,
                "date": res.date,
            }
        )

    df_negocios = pd.DataFrame(filas_negocios)
    df_resenas = pd.DataFrame(filas_resenas)

    # Strict merge: reviews + businesses
    df_merged = pd.merge(
        df_resenas,
        df_negocios,
        on="business_id",
        how="inner",
        validate="many_to_one",
    ).copy()

    # Datetime parsing & daily key
    df_merged.loc[:, "review_datetime"] = pd.to_datetime(
        df_merged["date"], errors="coerce"
    )
    df_merged = df_merged.dropna(subset=["review_datetime"]).copy()
    df_merged.loc[:, "fecha_dia"] = df_merged["review_datetime"].dt.normalize()

    # Weather merge + fallback fillna
    df_clima = construir_dataframe_clima(registros_clima)
    if not df_clima.empty:
        df_merged = pd.merge(
            df_merged,
            df_clima,
            on="fecha_dia",
            how="left",
        ).copy()
    else:
        df_merged.loc[:, "temperature_2m_mean"] = DEFAULT_TEMP_CELSIUS
        df_merged.loc[:, "precipitation_sum"] = DEFAULT_PRECIP_MM
        df_merged.loc[:, "wind_speed_10m_max"] = DEFAULT_WIND_KMH

    df_merged.loc[:, "temperature_2m_mean"] = (
        df_merged["temperature_2m_mean"].fillna(DEFAULT_TEMP_CELSIUS).astype(np.float64)
    )
    df_merged.loc[:, "precipitation_sum"] = (
        df_merged["precipitation_sum"].fillna(DEFAULT_PRECIP_MM).astype(np.float64)
    )
    df_merged.loc[:, "wind_speed_10m_max"] = (
        df_merged["wind_speed_10m_max"].fillna(DEFAULT_WIND_KMH).astype(np.float64)
    )

    # Categorical dtypes for memory efficiency (explicit assignment on owned copy)
    df_merged = df_merged.assign(
        city=df_merged["city"].astype("category"),
        state=df_merged["state"].astype("category"),
        primary_category=df_merged["primary_category"].astype("category"),
    )

    # Vectorized text statistics (exact parity with web/app.js)
    textos_series = df_merged["text"].astype(str)
    char_lens = textos_series.str.len().to_numpy(dtype=np.float64)
    safe_char_lens = np.maximum(char_lens, 1.0)
    word_counts = np.asarray(
        [len(tokenizar_texto(txt)) for txt in textos_series.tolist()],
        dtype=np.float64,
    )
    exclamations = textos_series.str.count("!").to_numpy(dtype=np.float64)
    upper_counts = np.asarray(
        [sum(1 for ch in txt if ch.isupper()) for txt in textos_series.tolist()],
        dtype=np.float64,
    )

    # Vectorized numeric & cyclical calendar transforms
    months = df_merged["review_datetime"].dt.month.to_numpy(dtype=np.float64)
    dayofweek = df_merged["review_datetime"].dt.dayofweek.to_numpy(dtype=np.int64)
    angulos = (2.0 * math.pi * months) / MONTHS_PER_YEAR

    df_merged.loc[:, "business_review_count_log"] = np.log1p(
        df_merged["business_review_count"].to_numpy(dtype=np.float64)
    )
    df_merged.loc[:, "useful_log"] = np.log1p(
        df_merged["useful"].to_numpy(dtype=np.float64)
    )
    df_merged.loc[:, "funny_log"] = np.log1p(
        df_merged["funny"].to_numpy(dtype=np.float64)
    )
    df_merged.loc[:, "cool_log"] = np.log1p(
        df_merged["cool"].to_numpy(dtype=np.float64)
    )
    df_merged.loc[:, "review_char_len_log"] = np.log1p(char_lens)
    df_merged.loc[:, "review_word_count_log"] = np.log1p(word_counts)
    df_merged.loc[:, "exclamation_ratio"] = exclamations / safe_char_lens
    df_merged.loc[:, "uppercase_ratio"] = upper_counts / safe_char_lens
    df_merged.loc[:, "is_weekend"] = (dayofweek >= WEEKEND_START_DAYOFWEEK).astype(
        np.float64
    )
    df_merged.loc[:, "month_sin"] = np.sin(angulos)
    df_merged.loc[:, "month_cos"] = np.cos(angulos)

    # Vectorized meteorological severity index (broadcasting)
    temps = df_merged["temperature_2m_mean"].to_numpy(dtype=np.float64)
    precips = df_merged["precipitation_sum"].to_numpy(dtype=np.float64)
    winds = df_merged["wind_speed_10m_max"].to_numpy(dtype=np.float64)
    df_merged.loc[:, "weather_severity_index"] = (
        np.abs(temps - COMFORT_TEMP_CELSIUS) / WEATHER_TEMP_SCALE
        + precips / WEATHER_PRECIP_SCALE
        + winds / WEATHER_WIND_SCALE
    )

    # Binary target: riesgo_critico = 1 if stars <= 2.0
    df_merged.loc[:, TARGET_COLUMN] = (
        df_merged["stars"].to_numpy(dtype=np.float64) <= CRITICAL_STARS_THRESHOLD
    ).astype(np.int32)

    # Groupby analytical summary (strictly observed=True for categorical columns)
    resumen_categorias = (
        df_merged.groupby("primary_category", observed=True)[TARGET_COLUMN]
        .agg(["count", "mean"])
        .sort_values("count", ascending=False)
    )
    top_categoria = (
        str(resumen_categorias.index[0]) if not resumen_categorias.empty else "Unknown"
    )

    # Manual SVD/PCA preview columns added to processed dataset
    matriz_raw: NDArray[np.float64] = df_merged.loc[
        :, list(RAW_TABULAR_FEATURES)
    ].to_numpy(dtype=np.float64)
    svd_stats = ajustar_svd_manual(matriz_raw, n_components=PCA_N_COMPONENTS)
    estandarizada = (matriz_raw - svd_stats.mean) / svd_stats.std
    proyeccion_svd = estandarizada @ svd_stats.components.T
    for idx, col_svd in enumerate(SVD_FEATURE_NAMES):
        if idx < proyeccion_svd.shape[1]:
            df_merged.loc[:, col_svd] = proyeccion_svd[:, idx].astype(np.float64)

    resumen_etl: dict[str, Any] = {
        "total_negocios": len(negocios),
        "total_resenas": int(len(df_merged)),
        "negocios_con_resenas": len(resenas_por_negocio),
        "tasa_riesgo_critico": float(df_merged[TARGET_COLUMN].mean()),
        "top_categoria": top_categoria,
        "top_5_categorias": conteo_categorias.most_common(5),
        "media_longitud_ventana_reciente": (
            float(sum(ventana_longitudes)) / len(ventana_longitudes)
            if ventana_longitudes
            else 0.0
        ),
        "svd_explained_variance_ratio": [
            float(v) for v in svd_stats.explained_variance_ratio.tolist()
        ],
    }

    return df_merged.reset_index(drop=True), resumen_etl


def crear_muestra_real(
    df: pd.DataFrame,
    n_muestras: int = DEFAULT_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Create a reproducible real-data sample preserving class distribution.

    Args:
        df: Full processed DataFrame.
        n_muestras: Target number of rows in the sample (default ``300``).
        seed: Random seed for reproducible sampling.

    Returns:
        DataFrame with ``min(n_muestras, len(df))`` real records.
    """
    if len(df) <= n_muestras:
        return df.copy()

    rng = np.random.default_rng(seed)
    indices_seleccionados: list[int] = []
    grupos = df.groupby(TARGET_COLUMN, observed=True)
    for _clase, sub_df in grupos:
        proporcion = len(sub_df) / len(df)
        cantidad = max(1, int(round(proporcion * n_muestras)))
        cantidad = min(cantidad, len(sub_df))
        elegidos = rng.choice(sub_df.index.to_numpy(), size=cantidad, replace=False)
        indices_seleccionados.extend(int(i) for i in elegidos.tolist())

    # Adjust exact row count if rounding differed by +/-1
    if len(indices_seleccionados) > n_muestras:
        indices_seleccionados = indices_seleccionados[:n_muestras]
    elif len(indices_seleccionados) < n_muestras:
        restantes = list(set(df.index.tolist()) - set(indices_seleccionados))
        faltantes = n_muestras - len(indices_seleccionados)
        extra = rng.choice(restantes, size=min(faltantes, len(restantes)), replace=False)
        indices_seleccionados.extend(int(i) for i in extra.tolist())

    return df.iloc[sorted(indices_seleccionados)].reset_index(drop=True).copy()


def ejecutar_etl(
    ruta_negocios: Path = YELP_BUSINESS_JSON_PATH,
    ruta_resenas: Path = YELP_REVIEW_JSON_PATH,
    ciudad_objetivo: str = DEFAULT_TARGET_CITY,
    max_resenas: int = DEFAULT_MAX_REVIEWS,
    ruta_salida_parquet: Path = PROCESSED_REVIEWS_PATH,
    ruta_muestra_parquet: Path = SAMPLE_DATA_PATH,
    ruta_config_preprocesamiento: Path = PREPROCESSING_CONFIG_PATH,
    cliente_clima: ClienteOpenMeteo | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the complete end-to-end streaming ETL pipeline on real Yelp + Open-Meteo data.

    Args:
        ruta_negocios: Path to ``yelp_academic_dataset_business.json``.
        ruta_resenas: Path to ``yelp_academic_dataset_review.json``.
        ciudad_objetivo: High-volume Yelp city to filter (e.g. ``Philadelphia``).
        max_resenas: Maximum reviews to extract (recommended 30,000 - 50,000).
        ruta_salida_parquet: Output path for enriched Parquet dataset.
        ruta_muestra_parquet: Output path for the 300-row real sample Parquet.
        ruta_config_preprocesamiento: Output path for ``preprocessing_config.json``.
        cliente_clima: Optional injected ``ClienteOpenMeteo`` instance.

    Returns:
        Tuple ``(df_enriquecido, resumen_etl)``.

    Raises:
        FileNotFoundError: If required raw Yelp JSON files are missing.
        ValueError: If no matching businesses or reviews are found.
    """
    if not ruta_negocios.exists() or not ruta_resenas.exists():
        raise FileNotFoundError(
            f"Archivos crudos de Yelp no encontrados en '{ruta_negocios.parent}'. "
            "Descarga yelp_academic_dataset_business.json y yelp_academic_dataset_review.json."
        )

    logger.info("Iniciando lectura streaming de negocios en '%s'...", ciudad_objetivo)
    negocios = list(leer_negocios_ciudad_stream(ruta_negocios, ciudad_objetivo))
    if not negocios:
        raise ValueError(f"No se encontraron negocios válidos en '{ciudad_objetivo}'.")

    business_ids = {neg.business_id for neg in negocios}
    logger.info(
        "Negocios válidos en %s: %d. Extrayendo hasta %d reseñas...",
        ciudad_objetivo,
        len(negocios),
        max_resenas,
    )

    resenas = list(
        leer_resenas_filtradas_stream(
            ruta_resenas=ruta_resenas,
            business_ids_validos=business_ids,
            max_resenas=max_resenas,
        )
    )
    if not resenas:
        raise ValueError(f"No se encontraron reseñas válidas para '{ciudad_objetivo}'.")

    lat_media = float(np.mean([neg.latitude for neg in negocios]))
    lon_media = float(np.mean([neg.longitude for neg in negocios]))
    fechas_iso = [dt.date.fromisoformat(res.date[:10]) for res in resenas]
    fecha_min = min(fechas_iso)
    fecha_max = max(fechas_iso)

    logger.info(
        "Descargando clima histórico Open-Meteo (%.4f, %.4f) de %s a %s...",
        lat_media,
        lon_media,
        fecha_min,
        fecha_max,
    )
    api_client = cliente_clima or ClienteOpenMeteo()
    registros_clima = asyncio.run(
        api_client.descargar_rango(
            latitud=lat_media,
            longitud=lon_media,
            fecha_inicio=fecha_min,
            fecha_fin=fecha_max,
        )
    )

    df_final, resumen = enriquecer_y_transformar(
        negocios=negocios,
        resenas=resenas,
        registros_clima=registros_clima,
    )

    ruta_salida_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(ruta_salida_parquet, index=False)

    df_muestra = crear_muestra_real(df_final, n_muestras=DEFAULT_SAMPLE_SIZE)
    ruta_muestra_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_muestra.to_parquet(ruta_muestra_parquet, index=False)

    artefactos = ajustar_preprocesamiento(df_final)
    serializar_config_preprocesamiento(artefactos, ruta_config_preprocesamiento)

    resumen["ruta_parquet"] = str(ruta_salida_parquet)
    resumen["ruta_muestra"] = str(ruta_muestra_parquet)
    resumen["ruta_preprocessing_config"] = str(ruta_config_preprocesamiento)
    resumen["registros_clima_descargados"] = len(registros_clima)
    return df_final, resumen


def main() -> None:
    """CLI entry point for executing the ReviewGuard AI ETL pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _df, resumen = ejecutar_etl()
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
