"""Pydantic v2 data validation schemas for Yelp entities and Open-Meteo records.

Defines strongly-typed schemas for businesses, customer reviews, and daily
meteorological records with domain bounds and custom field validators.
"""

from __future__ import annotations

import datetime as dt
import math

from pydantic import BaseModel, ConfigDict, Field, field_validator

MIN_STAR_RATING: float = 1.0
MAX_STAR_RATING: float = 5.0
MIN_LATITUDE: float = -90.0
MAX_LATITUDE: float = 90.0
MIN_LONGITUDE: float = -180.0
MAX_LONGITUDE: float = 180.0
MIN_TEMP_CELSIUS: float = -90.0
MAX_TEMP_CELSIUS: float = 65.0
MAX_PRECIPITATION_MM: float = 2000.0
MAX_WIND_SPEED_KMH: float = 450.0
MIN_VALID_YEAR: int = 2004


class NegocioYelp(BaseModel):
    """Validated schema representing a Yelp business record.

    Attributes:
        business_id: Unique Yelp business identifier.
        name: Business display name.
        city: Normalized city name.
        state: Two-letter or short state/region code.
        latitude: Geographic latitude in decimal degrees ``[-90, 90]``.
        longitude: Geographic longitude in decimal degrees ``[-180, 180]``.
        stars: Aggregate business rating in ``[1.0, 5.0]``.
        review_count: Total historical review count (``>= 0``).
        is_open: Operational status flag (``0`` closed, ``1`` open).
        categories: Comma-separated business categories, if available.
    """

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    business_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    city: str = Field(..., min_length=1)
    state: str = Field(..., min_length=1)
    latitude: float = Field(..., ge=MIN_LATITUDE, le=MAX_LATITUDE)
    longitude: float = Field(..., ge=MIN_LONGITUDE, le=MAX_LONGITUDE)
    stars: float = Field(..., ge=MIN_STAR_RATING, le=MAX_STAR_RATING)
    review_count: int = Field(..., ge=0)
    is_open: int = Field(default=1, ge=0, le=1)
    categories: str | None = Field(default=None)

    @field_validator("city")
    @classmethod
    def normalizar_ciudad(cls, valor: str) -> str:
        """Normalize city names by collapsing inner whitespace.

        Args:
            valor: Raw city string from JSON.

        Returns:
            Whitespace-normalized non-empty city name.

        Raises:
            ValueError: If city is empty after collapsing whitespace.
        """
        limpio = " ".join(valor.split())
        if not limpio:
            raise ValueError("El nombre de la ciudad no puede estar vacío.")
        return limpio

    @field_validator("latitude", "longitude")
    @classmethod
    def validar_coordenada_finita(cls, valor: float) -> float:
        """Ensure geographic coordinates are finite numbers (not NaN/Inf).

        Args:
            valor: Latitude or longitude value.

        Returns:
            Validated finite coordinate.

        Raises:
            ValueError: If the coordinate is NaN or infinite.
        """
        if not math.isfinite(valor):
            raise ValueError("Las coordenadas geográficas deben ser valores finitos.")
        return valor


class ResenaYelp(BaseModel):
    """Validated schema representing a single Yelp customer review.

    Attributes:
        review_id: Unique review identifier.
        user_id: Unique author identifier.
        business_id: Foreign key linking to ``NegocioYelp.business_id``.
        stars: Review star rating in ``[1.0, 5.0]``.
        useful: Count of helpful votes (``>= 0``).
        funny: Count of funny votes (``>= 0``).
        cool: Count of cool votes (``>= 0``).
        text: Customer review text body (non-empty).
        date: Review timestamp string parseable as ISO datetime or date.
    """

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    review_id: str = Field(..., min_length=1)
    user_id: str = Field(..., min_length=1)
    business_id: str = Field(..., min_length=1)
    stars: float = Field(..., ge=MIN_STAR_RATING, le=MAX_STAR_RATING)
    useful: int = Field(default=0, ge=0)
    funny: int = Field(default=0, ge=0)
    cool: int = Field(default=0, ge=0)
    text: str = Field(..., min_length=1)
    date: str = Field(..., min_length=10)

    @field_validator("text")
    @classmethod
    def validar_texto_no_vacio(cls, valor: str) -> str:
        """Collapse excessive whitespace and verify review text has content.

        Args:
            valor: Raw review text.

        Returns:
            Cleaned review text string.

        Raises:
            ValueError: If cleaned text is empty.
        """
        limpio = " ".join(valor.split())
        if not limpio:
            raise ValueError("El texto de la reseña no puede estar vacío.")
        return limpio

    @field_validator("date")
    @classmethod
    def validar_fecha_resena(cls, valor: str) -> str:
        """Validate that the review timestamp is parseable and within Yelp's era.

        Args:
            valor: Date or datetime string (e.g., ``YYYY-MM-DD HH:MM:SS``).

        Returns:
            Validated timestamp string.

        Raises:
            ValueError: If format is invalid or year precedes ``MIN_VALID_YEAR``.
        """
        fecha_parte = valor[:10]
        try:
            parsed = dt.date.fromisoformat(fecha_parte)
        except ValueError as exc:
            raise ValueError(
                f"Fecha de reseña inválida '{valor}'; se esperaba formato ISO YYYY-MM-DD."
            ) from exc
        if parsed.year < MIN_VALID_YEAR:
            raise ValueError(
                f"Año de reseña {parsed.year} anterior al mínimo permitido ({MIN_VALID_YEAR})."
            )
        return valor


class RegistroClimaDiario(BaseModel):
    """Validated schema for a single daily Open-Meteo Archive weather record.

    Attributes:
        fecha: ISO calendar date (``YYYY-MM-DD``).
        temperature_2m_mean: Daily mean 2m air temperature in degrees Celsius.
        precipitation_sum: Daily total precipitation in millimeters (``>= 0``).
        wind_speed_10m_max: Daily maximum 10m wind speed in km/h (``>= 0``).
    """

    model_config = ConfigDict(extra="ignore")

    fecha: dt.date
    temperature_2m_mean: float | None = Field(
        default=None,
        ge=MIN_TEMP_CELSIUS,
        le=MAX_TEMP_CELSIUS,
    )
    precipitation_sum: float | None = Field(
        default=None,
        ge=0.0,
        le=MAX_PRECIPITATION_MM,
    )
    wind_speed_10m_max: float | None = Field(
        default=None,
        ge=0.0,
        le=MAX_WIND_SPEED_KMH,
    )

    @field_validator("temperature_2m_mean", "precipitation_sum", "wind_speed_10m_max")
    @classmethod
    def validar_medicion_finita(cls, valor: float | None) -> float | None:
        """Ensure optional meteorological measurements are finite when provided.

        Args:
            valor: Numeric measurement or ``None`` for missing station readings.

        Returns:
            Validated finite value or ``None``.

        Raises:
            ValueError: If value is NaN or infinite.
        """
        if valor is not None and not math.isfinite(valor):
            raise ValueError("Las mediciones climáticas deben ser finitas o nulas.")
        return valor
