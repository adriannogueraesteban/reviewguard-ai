"""Data ingestion package: Pydantic schemas and Open-Meteo async API client."""

from src.ingesta.cliente_api import (
    ClienteOpenMeteo,
    OpenMeteoClientError,
    OpenMeteoRetryableError,
    dividir_rango_fechas,
    obtener_clima_historico,
)
from src.ingesta.esquemas import NegocioYelp, RegistroClimaDiario, ResenaYelp

__all__ = [
    "ClienteOpenMeteo",
    "NegocioYelp",
    "OpenMeteoClientError",
    "OpenMeteoRetryableError",
    "RegistroClimaDiario",
    "ResenaYelp",
    "dividir_rango_fechas",
    "obtener_clima_historico",
]
