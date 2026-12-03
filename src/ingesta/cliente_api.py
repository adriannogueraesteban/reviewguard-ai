"""Asynchronous HTTP client for the Open-Meteo Historical Weather Archive API.

Uses ``httpx.AsyncClient``, ``asyncio.Semaphore`` for bounded concurrency,
``asyncio.gather`` for parallel chunk retrieval, and ``tenacity`` exponential
backoff for resilient handling of HTTP 429, 5xx responses, and timeouts.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import ssl
from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import ValidationError
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import (
    HTTP_SERVER_ERROR_MAX,
    HTTP_SERVER_ERROR_MIN,
    HTTP_TOO_MANY_REQUESTS,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_CHUNK_DAYS,
    OPEN_METEO_DAILY_VARIABLES,
    OPEN_METEO_MAX_CONCURRENCY,
    OPEN_METEO_RETRY_ATTEMPTS,
    OPEN_METEO_RETRY_MAX_WAIT_SECONDS,
    OPEN_METEO_RETRY_MIN_WAIT_SECONDS,
    OPEN_METEO_TIMEOUT_SECONDS,
)
from src.ingesta.esquemas import RegistroClimaDiario

logger = logging.getLogger(__name__)


class OpenMeteoClientError(RuntimeError):
    """Non-retryable client error raised when Open-Meteo returns invalid data."""


class OpenMeteoRetryableError(RuntimeError):
    """Retryable transient error raised on HTTP 429, 5xx, or network timeouts."""


def dividir_rango_fechas(
    fecha_inicio: dt.date,
    fecha_fin: dt.date,
    dias_por_bloque: int = OPEN_METEO_CHUNK_DAYS,
) -> list[tuple[dt.date, dt.date]]:
    """Split an inclusive date range into bounded contiguous sub-intervals.

    Args:
        fecha_inicio: First calendar date (inclusive).
        fecha_fin: Last calendar date (inclusive).
        dias_por_bloque: Maximum number of days per API chunk (must be ``>= 1``).

    Returns:
        Ordered list of ``(chunk_start, chunk_end)`` date tuples.

    Raises:
        ValueError: If ``fecha_inicio > fecha_fin`` or ``dias_por_bloque < 1``.
    """
    if fecha_inicio > fecha_fin:
        raise ValueError(
            f"fecha_inicio ({fecha_inicio}) no puede ser posterior a fecha_fin ({fecha_fin})."
        )
    if dias_por_bloque < 1:
        raise ValueError("dias_por_bloque debe ser al menos 1.")

    bloques: list[tuple[dt.date, dt.date]] = []
    cursor = fecha_inicio
    paso = dt.timedelta(days=dias_por_bloque - 1)
    while cursor <= fecha_fin:
        fin_bloque = min(cursor + paso, fecha_fin)
        bloques.append((cursor, fin_bloque))
        cursor = fin_bloque + dt.timedelta(days=1)
    return bloques


def _crear_contexto_ssl() -> ssl.SSLContext:
    """Create a strict TLS client context using the OS native certificate store.

    Using ``load_default_certs()`` ensures Windows/macOS/Linux system root CAs
    are honored alongside strict hostname & certificate verification.

    Returns:
        Configured ``ssl.SSLContext`` with ``CERT_REQUIRED`` and hostname checks.
    """
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_default_certs()
    return ctx


def _es_estado_reintentable(status_code: int) -> bool:
    """Return True if an HTTP status code warrants exponential backoff retry.

    Args:
        status_code: HTTP response status code.

    Returns:
        ``True`` for HTTP 429 or any 5xx status code; ``False`` otherwise.
    """
    return (
        status_code == HTTP_TOO_MANY_REQUESTS
        or HTTP_SERVER_ERROR_MIN <= status_code <= HTTP_SERVER_ERROR_MAX
    )


def parsear_respuesta_diaria(payload: dict[str, Any]) -> list[RegistroClimaDiario]:
    """Parse and validate an Open-Meteo ``daily`` JSON response payload.

    Args:
        payload: Decoded JSON object returned by Open-Meteo Archive API.

    Returns:
        List of validated ``RegistroClimaDiario`` instances.

    Raises:
        OpenMeteoClientError: If required keys are missing or schemas fail.
    """
    daily_raw = payload.get("daily")
    if not isinstance(daily_raw, dict):
        raise OpenMeteoClientError("La respuesta de Open-Meteo no contiene el objeto 'daily'.")

    fechas = daily_raw.get("time")
    temperaturas = daily_raw.get("temperature_2m_mean")
    precipitaciones = daily_raw.get("precipitation_sum")
    vientos = daily_raw.get("wind_speed_10m_max")

    if not isinstance(fechas, list):
        raise OpenMeteoClientError("El campo 'daily.time' es obligatorio y debe ser una lista.")

    total = len(fechas)
    temps_seq: Sequence[float | None] = (
        temperaturas if isinstance(temperaturas, list) else [None] * total
    )
    precip_seq: Sequence[float | None] = (
        precipitaciones if isinstance(precipitaciones, list) else [None] * total
    )
    wind_seq: Sequence[float | None] = (
        vientos if isinstance(vientos, list) else [None] * total
    )

    registros: list[RegistroClimaDiario] = []
    for idx, fecha_str in enumerate(fechas):
        try:
            registro = RegistroClimaDiario(
                fecha=fecha_str,
                temperature_2m_mean=temps_seq[idx] if idx < len(temps_seq) else None,
                precipitation_sum=precip_seq[idx] if idx < len(precip_seq) else None,
                wind_speed_10m_max=wind_seq[idx] if idx < len(wind_seq) else None,
            )
        except ValidationError as exc:
            raise OpenMeteoClientError(
                f"Error de validación en registro climático índice {idx}: {exc}"
            ) from exc
        registros.append(registro)

    return registros


class ClienteOpenMeteo:
    """Async resilient client for fetching daily weather history from Open-Meteo.

    Attributes:
        base_url: Open-Meteo archive endpoint URL.
        max_concurrency: Maximum number of concurrent HTTP requests.
        timeout_seconds: Per-request HTTP timeout in seconds.
        retry_attempts: Total attempts per chunk before failing.
        retry_min_wait: Minimum exponential backoff wait in seconds.
        retry_max_wait: Maximum exponential backoff wait in seconds.
    """

    def __init__(
        self,
        base_url: str = OPEN_METEO_ARCHIVE_URL,
        max_concurrency: int = OPEN_METEO_MAX_CONCURRENCY,
        timeout_seconds: float = OPEN_METEO_TIMEOUT_SECONDS,
        retry_attempts: int = OPEN_METEO_RETRY_ATTEMPTS,
        retry_min_wait: float = OPEN_METEO_RETRY_MIN_WAIT_SECONDS,
        retry_max_wait: float = OPEN_METEO_RETRY_MAX_WAIT_SECONDS,
    ) -> None:
        """Initialize the Open-Meteo asynchronous client.

        Args:
            base_url: Base endpoint URL for Open-Meteo Archive API.
            max_concurrency: Maximum simultaneous in-flight requests.
            timeout_seconds: Request timeout in seconds.
            retry_attempts: Maximum attempts on transient HTTP errors.
            retry_min_wait: Lower bound for exponential backoff wait.
            retry_max_wait: Upper bound for exponential backoff wait.
        """
        if max_concurrency < 1:
            raise ValueError("max_concurrency debe ser >= 1.")
        if retry_attempts < 1:
            raise ValueError("retry_attempts debe ser >= 1.")

        self.base_url = base_url
        self.max_concurrency = max_concurrency
        self.timeout_seconds = timeout_seconds
        self.retry_attempts = retry_attempts
        self.retry_min_wait = retry_min_wait
        self.retry_max_wait = retry_max_wait

    async def _solicitar_bloque_con_reintento(
        self,
        client: httpx.AsyncClient,
        semaforo: asyncio.Semaphore,
        latitud: float,
        longitud: float,
        fecha_inicio: dt.date,
        fecha_fin: dt.date,
    ) -> list[RegistroClimaDiario]:
        """Fetch a single date chunk using semaphore gating and tenacity retries.

        Args:
            client: Shared ``httpx.AsyncClient`` session.
            semaforo: Concurrency limiter across parallel chunk tasks.
            latitud: Target latitude in decimal degrees.
            longitud: Target longitude in decimal degrees.
            fecha_inicio: Start date of the chunk (inclusive).
            fecha_fin: End date of the chunk (inclusive).

        Returns:
            Validated list of daily weather records for the requested chunk.

        Raises:
            OpenMeteoRetryableError: If transient errors persist past retries.
            OpenMeteoClientError: If a non-retryable HTTP 4xx or schema error occurs.
        """
        params: dict[str, str | float] = {
            "latitude": round(latitud, 4),
            "longitude": round(longitud, 4),
            "start_date": fecha_inicio.isoformat(),
            "end_date": fecha_fin.isoformat(),
            "daily": ",".join(OPEN_METEO_DAILY_VARIABLES),
            "timezone": "UTC",
        }

        retrying = AsyncRetrying(
            retry=retry_if_exception_type(OpenMeteoRetryableError),
            stop=stop_after_attempt(self.retry_attempts),
            wait=wait_exponential(
                multiplier=1.0,
                min=self.retry_min_wait,
                max=self.retry_max_wait,
            ),
            reraise=True,
        )

        async for intento in retrying:
            with intento:
                async with semaforo:
                    try:
                        respuesta = await client.get(
                            self.base_url,
                            params=params,
                            timeout=self.timeout_seconds,
                        )
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        logger.warning(
                            "Error transitorio de red/timeout en Open-Meteo (%s..%s): %s",
                            fecha_inicio,
                            fecha_fin,
                            exc,
                        )
                        raise OpenMeteoRetryableError(
                            f"Timeout o error de transporte al consultar Open-Meteo: {exc}"
                        ) from exc

                if _es_estado_reintentable(respuesta.status_code):
                    logger.warning(
                        "HTTP %d reintentable desde Open-Meteo (%s..%s).",
                        respuesta.status_code,
                        fecha_inicio,
                        fecha_fin,
                    )
                    raise OpenMeteoRetryableError(
                        f"HTTP {respuesta.status_code} transitorio desde Open-Meteo."
                    )

                try:
                    respuesta.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise OpenMeteoClientError(
                        f"Error HTTP no reintentable ({respuesta.status_code}): {exc}"
                    ) from exc

                payload_raw: Any = respuesta.json()
                if not isinstance(payload_raw, dict):
                    raise OpenMeteoClientError(
                        "Open-Meteo devolvió un JSON inesperado (se esperaba un objeto)."
                    )
                return parsear_respuesta_diaria(payload_raw)

        raise OpenMeteoRetryableError("Se agotaron los reintentos contra Open-Meteo.")

    async def descargar_rango(
        self,
        latitud: float,
        longitud: float,
        fecha_inicio: dt.date,
        fecha_fin: dt.date,
        dias_por_bloque: int = OPEN_METEO_CHUNK_DAYS,
        client: httpx.AsyncClient | None = None,
    ) -> list[RegistroClimaDiario]:
        """Download daily weather records across an arbitrary date interval.

        Splits large historical windows into annual chunks and downloads them
        concurrently via ``asyncio.gather`` bounded by ``asyncio.Semaphore``.

        Args:
            latitud: City centroid latitude in decimal degrees.
            longitud: City centroid longitude in decimal degrees.
            fecha_inicio: First calendar date to query (inclusive).
            fecha_fin: Last calendar date to query (inclusive).
            dias_por_bloque: Maximum days per HTTP request chunk.
            client: Optional pre-configured ``httpx.AsyncClient`` (useful for tests).

        Returns:
            Chronologically sorted deduplicated list of ``RegistroClimaDiario``.
        """
        bloques = dividir_rango_fechas(fecha_inicio, fecha_fin, dias_por_bloque)
        semaforo = asyncio.Semaphore(self.max_concurrency)

        if client is not None:
            tareas = [
                self._solicitar_bloque_con_reintento(
                    client, semaforo, latitud, longitud, ini, fin
                )
                for ini, fin in bloques
            ]
            resultados_bloques = await asyncio.gather(*tareas)
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                verify=_crear_contexto_ssl(),
            ) as sesion:
                tareas = [
                    self._solicitar_bloque_con_reintento(
                        sesion, semaforo, latitud, longitud, ini, fin
                    )
                    for ini, fin in bloques
                ]
                resultados_bloques = await asyncio.gather(*tareas)

        por_fecha: dict[dt.date, RegistroClimaDiario] = {}
        for bloque in resultados_bloques:
            for registro in bloque:
                por_fecha[registro.fecha] = registro

        return [por_fecha[fecha] for fecha in sorted(por_fecha)]


async def obtener_clima_historico(
    latitud: float,
    longitud: float,
    fecha_inicio: dt.date,
    fecha_fin: dt.date,
    cliente: ClienteOpenMeteo | None = None,
) -> list[RegistroClimaDiario]:
    """Convenience coroutine to fetch validated historical weather records.

    Args:
        latitud: Target latitude.
        longitud: Target longitude.
        fecha_inicio: Inclusive start date.
        fecha_fin: Inclusive end date.
        cliente: Optional ``ClienteOpenMeteo`` instance.

    Returns:
        Chronologically sorted list of ``RegistroClimaDiario`` records.
    """
    instancia = cliente or ClienteOpenMeteo()
    return await instancia.descargar_rango(
        latitud=latitud,
        longitud=longitud,
        fecha_inicio=fecha_inicio,
        fecha_fin=fecha_fin,
    )
