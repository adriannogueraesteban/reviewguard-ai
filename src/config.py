"""Centralized configuration and constants for ReviewGuard AI.

All filesystem paths, ETL parameters, Open-Meteo API settings, preprocessing
specifications, and deep learning hyperparameters are defined here to avoid
magic numbers across the codebase.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Directory paths
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
WEB_DIR: Path = PROJECT_ROOT / "web"
WEB_MODEL_DIR: Path = WEB_DIR / "model"

# File paths
YELP_BUSINESS_JSON_PATH: Path = DATA_RAW_DIR / "yelp_academic_dataset_business.json"
YELP_REVIEW_JSON_PATH: Path = DATA_RAW_DIR / "yelp_academic_dataset_review.json"
PROCESSED_REVIEWS_PATH: Path = DATA_PROCESSED_DIR / "reviews_enriquecidas.parquet"
SAMPLE_DATA_PATH: Path = DATA_DIR / "sample_data.parquet"
DIAGNOSTICO_ENTORNO_PATH: Path = DOCS_DIR / "diagnostico_entorno.json"
TRAINING_CURVES_PATH: Path = DOCS_DIR / "curvas_entrenamiento.png"
PREPROCESSING_CONFIG_PATH: Path = WEB_MODEL_DIR / "preprocessing_config.json"
KERAS_MODEL_PATH: Path = MODELS_DIR / "reviewguard.keras"
SAVED_MODEL_DIR: Path = MODELS_DIR / "saved_model"
METRICS_REPORT_PATH: Path = MODELS_DIR / "metrics_report.json"

# Vocabulary & tokenization constants (shared across Python and JS)
PAD_TOKEN: str = "<PAD>"
OOV_TOKEN: str = "<OOV>"
PAD_TOKEN_ID: int = 0
OOV_TOKEN_ID: int = 1
TOKEN_REGEX_PATTERN: str = r"[a-z0-9']+"

# Tabular feature schema (strictly ordered for Python <-> JS parity)
RAW_TABULAR_FEATURES: tuple[str, ...] = (
    "business_stars",
    "business_review_count_log",
    "useful_log",
    "funny_log",
    "cool_log",
    "review_char_len_log",
    "review_word_count_log",
    "exclamation_ratio",
    "uppercase_ratio",
    "is_weekend",
    "month_sin",
    "month_cos",
    "temperature_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
)

PCA_N_COMPONENTS: int = 3
SVD_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"svd_comp_{idx}" for idx in range(PCA_N_COMPONENTS)
)
ALL_TABULAR_FEATURES: tuple[str, ...] = RAW_TABULAR_FEATURES + SVD_FEATURE_NAMES
NUM_RAW_TABULAR_FEATURES: int = len(RAW_TABULAR_FEATURES)
NUM_TABULAR_FEATURES: int = len(ALL_TABULAR_FEATURES)

# Target & domain constants
TARGET_COLUMN: str = "riesgo_critico"
CRITICAL_STARS_THRESHOLD: float = 2.0
MONTHS_PER_YEAR: float = 12.0
WEEKEND_START_DAYOFWEEK: int = 5
EPSILON_STD: float = 1e-6
COMFORT_TEMP_CELSIUS: float = 20.0
WEATHER_TEMP_SCALE: float = 15.0
WEATHER_PRECIP_SCALE: float = 20.0
WEATHER_WIND_SCALE: float = 40.0
DEFAULT_TEMP_CELSIUS: float = 15.0
DEFAULT_PRECIP_MM: float = 0.0
DEFAULT_WIND_KMH: float = 12.0

# ETL constants
DEFAULT_TARGET_CITY: str = os.getenv("REVIEWGUARD_TARGET_CITY", "Philadelphia")
DEFAULT_MAX_REVIEWS: int = int(os.getenv("REVIEWGUARD_MAX_REVIEWS", "40000"))
DEFAULT_SAMPLE_SIZE: int = 300
MIN_REVIEW_TEXT_LENGTH: int = 5
ROLLING_WINDOW_SIZE: int = 50
MAX_VOCAB_SIZE: int = 10000
MAX_SEQ_LEN: int = 128

# Open-Meteo Archive API constants
OPEN_METEO_ARCHIVE_URL: str = os.getenv(
    "OPEN_METEO_ARCHIVE_URL",
    "https://archive-api.open-meteo.com/v1/archive",
)
OPEN_METEO_DAILY_VARIABLES: tuple[str, ...] = (
    "temperature_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
)
OPEN_METEO_MAX_CONCURRENCY: int = int(os.getenv("OPEN_METEO_MAX_CONCURRENCY", "4"))
OPEN_METEO_TIMEOUT_SECONDS: float = float(
    os.getenv("OPEN_METEO_TIMEOUT_SECONDS", "30.0")
)
OPEN_METEO_RETRY_ATTEMPTS: int = 4
OPEN_METEO_RETRY_MIN_WAIT_SECONDS: float = 1.0
OPEN_METEO_RETRY_MAX_WAIT_SECONDS: float = 16.0
OPEN_METEO_CHUNK_DAYS: int = 365
HTTP_TOO_MANY_REQUESTS: int = 429
HTTP_SERVER_ERROR_MIN: int = 500
HTTP_SERVER_ERROR_MAX: int = 599
RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset(
    {HTTP_TOO_MANY_REQUESTS, 500, 502, 503, 504}
)

# Model & training constants
RANDOM_SEED: int = int(os.getenv("REVIEWGUARD_RANDOM_SEED", "42"))
DEFAULT_TEST_SIZE: float = 0.15
DEFAULT_VAL_SIZE: float = 0.15
DEFAULT_DECISION_THRESHOLD: float = 0.5
EMBEDDING_DIM: int = 64
CONV_FILTERS: int = 64
CONV_KERNEL_SIZE: int = 5
SPATIAL_DROPOUT_RATE: float = 0.25
TEXT_DROPOUT_RATE: float = 0.35
TABULAR_DENSE_UNITS: int = 32
TABULAR_DROPOUT_RATE: float = 0.25
FUSION_DENSE_UNITS: int = 64
FUSION_DROPOUT_RATE: float = 0.35
DEFAULT_LEARNING_RATE: float = float(os.getenv("REVIEWGUARD_LEARNING_RATE", "0.001"))
DEFAULT_BATCH_SIZE: int = int(os.getenv("REVIEWGUARD_BATCH_SIZE", "128"))
DEFAULT_EPOCHS: int = int(os.getenv("REVIEWGUARD_EPOCHS", "15"))
EARLY_STOPPING_PATIENCE: int = 4
REDUCE_LR_PATIENCE: int = 2
REDUCE_LR_FACTOR: float = 0.5
MIN_LEARNING_RATE: float = 1e-5
TEXT_INPUT_NAME: str = "text_input"
TABULAR_INPUT_NAME: str = "tabular_input"


@dataclass(frozen=True)
class ModelHyperparameters:
    """Immutable container for ReviewGuard multimodal network hyperparameters.

    Attributes:
        vocab_size: Total size of the token vocabulary including PAD and OOV.
        max_seq_len: Fixed length of each integer token sequence.
        num_tabular_features: Number of standardized tabular + SVD features.
        embedding_dim: Dimensionality of dense token embeddings.
        conv_filters: Number of 1D convolutional filters in the text branch.
        conv_kernel_size: Kernel width for the 1D convolutional layer.
        spatial_dropout_rate: Spatial dropout rate applied after Embedding.
        text_dropout_rate: Dropout rate at the end of the text branch.
        tabular_dense_units: Hidden width of the tabular dense & residual block.
        tabular_dropout_rate: Dropout rate inside the tabular branch.
        fusion_dense_units: Hidden width of the multimodal fusion dense layer.
        fusion_dropout_rate: Dropout rate inside the fusion head.
        learning_rate: Initial learning rate for the Adam optimizer.
    """

    vocab_size: int = MAX_VOCAB_SIZE
    max_seq_len: int = MAX_SEQ_LEN
    num_tabular_features: int = NUM_TABULAR_FEATURES
    embedding_dim: int = EMBEDDING_DIM
    conv_filters: int = CONV_FILTERS
    conv_kernel_size: int = CONV_KERNEL_SIZE
    spatial_dropout_rate: float = SPATIAL_DROPOUT_RATE
    text_dropout_rate: float = TEXT_DROPOUT_RATE
    tabular_dense_units: int = TABULAR_DENSE_UNITS
    tabular_dropout_rate: float = TABULAR_DROPOUT_RATE
    fusion_dense_units: int = FUSION_DENSE_UNITS
    fusion_dropout_rate: float = FUSION_DROPOUT_RATE
    learning_rate: float = DEFAULT_LEARNING_RATE
