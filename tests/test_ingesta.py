"""Unit tests for Pydantic v2 schemas and resilient Open-Meteo async client."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import ValidationError

from src.diagnostico_entorno import generar_diagnostico_entorno
from src.ingesta.cliente_api import (
    ClienteOpenMeteo,
    OpenMeteoClientError,
    OpenMeteoRetryableError,
    dividir_rango_fechas,
    obtener_clima_historico,
    parsear_respuesta_diaria,
)
from src.ingesta.esquemas import NegocioYelp, RegistroClimaDiario, ResenaYelp


def _construir_respuesta_mock(
    status_code: int,
    payload: dict[str, Any] | None = None,
) -> MagicMock:
    """Create a MagicMock simulating an ``httpx.Response`` object."""
    respuesta = MagicMock(spec=httpx.Response)
    respuesta.status_code = status_code
    respuesta.json.return_value = payload if payload is not None else {}

    if status_code >= 400:
        req = httpx.Request("GET", "https://archive-api.open-meteo.com/v1/archive")
        resp_real = httpx.Response(status_code=status_code, request=req)
        respuesta.raise_for_status.side_effect = httpx.HTTPStatusError(
            message=f"HTTP {status_code}",
            request=req,
            response=resp_real,
        )
    else:
        respuesta.raise_for_status.return_value = None
    return respuesta


@pytest.mark.parametrize(
    ("campo", "valor_invalido"),
    [
        ("stars", 0.5),
        ("stars", 5.5),
        ("latitude", 95.0),
        ("longitude", -190.0),
        ("review_count", -1),
        ("city", "   "),
    ],
)
def test_negocio_yelp_rechaza_valores_invalidos(
    campo: str,
    valor_invalido: Any,
) -> None:
    """AAA: NegocioYelp must reject out-of-range fields and blank city names."""
    # Arrange
    datos: dict[str, Any] = {
        "business_id": "b1",
        "name": "Shop",
        "city": "Philadelphia",
        "state": "PA",
        "latitude": 39.95,
        "longitude": -75.16,
        "stars": 4.0,
        "review_count": 10,
    }
    datos[campo] = valor_invalido

    # Act & Assert
    with pytest.raises(ValidationError):
        NegocioYelp.model_validate(datos)


def test_negocio_yelp_normaliza_ciudad() -> None:
    """AAA: Custom city validator collapses duplicate inner spaces."""
    # Arrange & Act
    neg = NegocioYelp(
        business_id="b1",
        name="Shop",
        city="  New   York  ",
        state="NY",
        latitude=40.71,
        longitude=-74.00,
        stars=4.5,
        review_count=12,
    )

    # Assert
    assert neg.city == "New York"


@pytest.mark.parametrize(
    ("fecha_invalida", "texto_invalido"),
    [
        ("not-a-date", "Valid text"),
        ("1999-05-01 10:00:00", "Valid text"),
        ("2021-06-01 10:00:00", "    "),
    ],
)
def test_resena_yelp_validadores_personalizados(
    fecha_invalida: str,
    texto_invalido: str,
) -> None:
    """AAA: ResenaYelp validators reject malformed/pre-2004 dates and blank text."""
    # Arrange & Act & Assert
    with pytest.raises(ValidationError):
        ResenaYelp(
            review_id="r1",
            user_id="u1",
            business_id="b1",
            stars=3.0,
            text=texto_invalido,
            date=fecha_invalida,
        )


def test_registro_clima_rechaza_valores_no_finitos() -> None:
    """AAA: RegistroClimaDiario rejects NaN or negative precipitation."""
    # Arrange & Act & Assert
    with pytest.raises(ValidationError):
        RegistroClimaDiario(
            fecha=dt.date(2021, 6, 1),
            temperature_2m_mean=float("nan"),
        )
    with pytest.raises(ValidationError):
        RegistroClimaDiario(
            fecha=dt.date(2021, 6, 1),
            precipitation_sum=-1.5,
        )


def test_dividir_rango_fechas_crea_bloques_contiguos() -> None:
    """AAA: Date range chunking covers exact inclusive boundaries without gaps."""
    # Arrange
    inicio = dt.date(2020, 1, 1)
    fin = dt.date(2020, 1, 10)

    # Act
    bloques = dividir_rango_fechas(inicio, fin, dias_por_bloque=4)

    # Assert
    assert bloques == [
        (dt.date(2020, 1, 1), dt.date(2020, 1, 4)),
        (dt.date(2020, 1, 5), dt.date(2020, 1, 8)),
        (dt.date(2020, 1, 9), dt.date(2020, 1, 10)),
    ]


def test_dividir_rango_fechas_errores_validacion() -> None:
    """AAA: Invalid date order or block size raises ValueError."""
    with pytest.raises(ValueError):
        dividir_rango_fechas(dt.date(2021, 2, 1), dt.date(2021, 1, 1))
    with pytest.raises(ValueError):
        dividir_rango_fechas(dt.date(2021, 1, 1), dt.date(2021, 1, 5), dias_por_bloque=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("codigo_transitorio", [429, 503])
async def test_cliente_open_meteo_reintenta_429_y_503(
    codigo_transitorio: int,
) -> None:
    """AAA: Client retries transient HTTP 429/503 responses and succeeds on recovery."""
    # Arrange
    payload_ok = {
        "daily": {
            "time": ["2021-06-01", "2021-06-02"],
            "temperature_2m_mean": [21.5, 22.0],
            "precipitation_sum": [0.0, 4.2],
            "wind_speed_10m_max": [12.0, 18.5],
        }
    }
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.get.side_effect = [
        _construir_respuesta_mock(codigo_transitorio),
        _construir_respuesta_mock(codigo_transitorio),
        _construir_respuesta_mock(200, payload_ok),
    ]
    cliente = ClienteOpenMeteo(
        max_concurrency=2,
        retry_attempts=4,
        retry_min_wait=0.0,
        retry_max_wait=0.01,
    )

    # Act
    registros = await cliente.descargar_rango(
        latitud=39.95,
        longitud=-75.16,
        fecha_inicio=dt.date(2021, 6, 1),
        fecha_fin=dt.date(2021, 6, 2),
        client=mock_http,
    )

    # Assert
    assert mock_http.get.await_count == 3
    assert len(registros) == 2
    assert registros[0].temperature_2m_mean == 21.5
    assert registros[1].precipitation_sum == 4.2


@pytest.mark.asyncio
async def test_cliente_open_meteo_reintenta_timeout_y_falla_en_400() -> None:
    """AAA: Client retries ReadTimeout but fails immediately on non-retryable HTTP 400."""
    # Arrange
    payload_ok = {
        "daily": {
            "time": ["2021-06-01"],
            "temperature_2m_mean": [20.0],
            "precipitation_sum": [0.0],
            "wind_speed_10m_max": [10.0],
        }
    }
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_http.get.side_effect = [
        httpx.ReadTimeout("timeout simulado"),
        _construir_respuesta_mock(200, payload_ok),
    ]
    cliente = ClienteOpenMeteo(
        retry_attempts=3,
        retry_min_wait=0.0,
        retry_max_wait=0.01,
    )

    # Act
    registros = await cliente.descargar_rango(
        latitud=39.95,
        longitud=-75.16,
        fecha_inicio=dt.date(2021, 6, 1),
        fecha_fin=dt.date(2021, 6, 1),
        client=mock_http,
    )

    # Assert
    assert len(registros) == 1
    assert mock_http.get.await_count == 2

    # Non-retryable 400 must fail on attempt 1
    mock_400 = AsyncMock(spec=httpx.AsyncClient)
    mock_400.get.return_value = _construir_respuesta_mock(400)
    with pytest.raises(OpenMeteoClientError):
        await cliente.descargar_rango(
            latitud=39.95,
            longitud=-75.16,
            fecha_inicio=dt.date(2021, 6, 1),
            fecha_fin=dt.date(2021, 6, 1),
            client=mock_400,
        )
    assert mock_400.get.await_count == 1


@pytest.mark.asyncio
async def test_cliente_open_meteo_agota_reintentos_y_wrapper_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AAA: Persistent 503 raises OpenMeteoRetryableError; helper delegates cleanly."""
    # Arrange
    mock_503 = AsyncMock(spec=httpx.AsyncClient)
    mock_503.get.return_value = _construir_respuesta_mock(503)
    cliente = ClienteOpenMeteo(
        retry_attempts=2,
        retry_min_wait=0.0,
        retry_max_wait=0.01,
    )

    # Act & Assert
    with pytest.raises(OpenMeteoRetryableError):
        await cliente.descargar_rango(
            latitud=39.95,
            longitud=-75.16,
            fecha_inicio=dt.date(2021, 6, 1),
            fecha_fin=dt.date(2021, 6, 1),
            client=mock_503,
        )
    assert mock_503.get.await_count == 2

    # Monkeypatch descargar_rango to test obtener_clima_historico helper
    esperado = [RegistroClimaDiario(fecha=dt.date(2021, 6, 1), temperature_2m_mean=19.0)]
    monkeypatch.setattr(
        cliente,
        "descargar_rango",
        AsyncMock(return_value=esperado),
    )
    resultado = await obtener_clima_historico(
        39.95, -75.16, dt.date(2021, 6, 1), dt.date(2021, 6, 1), cliente=cliente
    )
    assert resultado == esperado


def test_parsear_respuesta_diaria_errores_estructura() -> None:
    """AAA: Malformed Open-Meteo payloads raise OpenMeteoClientError."""
    with pytest.raises(OpenMeteoClientError):
        parsear_respuesta_diaria({})
    with pytest.raises(OpenMeteoClientError):
        parsear_respuesta_diaria({"daily": {"time": "invalid"}})


def test_diagnostico_entorno_exporta_json_valido(tmp_path: Path) -> None:
    """AAA: Environment diagnostic script writes expected hardware/package schema."""
    # Arrange
    destino = tmp_path / "diagnostico_entorno.json"

    # Act
    reporte = generar_diagnostico_entorno(ruta_salida=destino)

    # Assert
    assert destino.exists()
    assert reporte["proyecto"] == "ReviewGuard AI"
    assert reporte["hardware"]["backend"] in {"CPU", "CUDA", "MPS"}
    assert reporte["hardware"]["cpus_logicas"] >= 1
    assert "tensorflow" in reporte["librerias"]
