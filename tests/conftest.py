"""Shared pytest fixtures for ReviewGuard AI unit and integration tests.

All test data is isolated strictly inside ``tests/`` and ``tmp_path`` and is
never written to ``data/processed/`` or used for production model training.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.ingesta.esquemas import NegocioYelp, RegistroClimaDiario, ResenaYelp
from src.procesamiento.etl_pipeline import enriquecer_y_transformar


@pytest.fixture(scope="session")
def negocios_fixture() -> list[NegocioYelp]:
    """Session-scoped validated Yelp business records for isolated tests."""
    return [
        NegocioYelp(
            business_id="biz_phl_01",
            name="Market Street Roasters",
            city="Philadelphia",
            state="PA",
            latitude=39.9526,
            longitude=-75.1652,
            stars=4.5,
            review_count=320,
            is_open=1,
            categories="Coffee & Tea, Cafes, Bakeries",
        ),
        NegocioYelp(
            business_id="biz_phl_02",
            name="Liberty Express Logistics",
            city="Philadelphia",
            state="PA",
            latitude=39.9511,
            longitude=-75.1610,
            stars=2.5,
            review_count=85,
            is_open=1,
            categories="Shopping, Local Services, Shipping Centers",
        ),
        NegocioYelp(
            business_id="biz_phl_03",
            name="Center City Bistro",
            city="Philadelphia",
            state="PA",
            latitude=39.9498,
            longitude=-75.1702,
            stars=3.5,
            review_count=190,
            is_open=1,
            categories="Restaurants, American (New)",
        ),
    ]


@pytest.fixture(scope="session")
def clima_fixture() -> list[RegistroClimaDiario]:
    """Session-scoped daily weather records including one missing value for interpolation."""
    base_date = dt.date(2021, 6, 1)
    registros: list[RegistroClimaDiario] = []
    for offset in range(12):
        fecha = base_date + dt.timedelta(days=offset)
        temp: float | None = None if offset == 5 else round(18.0 + offset * 0.7, 2)
        precip: float | None = None if offset == 7 else (8.5 if offset % 3 == 0 else 0.0)
        wind: float | None = round(10.0 + (offset % 4) * 3.5, 2)
        registros.append(
            RegistroClimaDiario(
                fecha=fecha,
                temperature_2m_mean=temp,
                precipitation_sum=precip,
                wind_speed_10m_max=wind,
            )
        )
    return registros


@pytest.fixture(scope="session")
def resenas_fixture() -> list[ResenaYelp]:
    """Session-scoped balanced set of 40 Yelp review records for fast tests."""
    plantillas_negativas = [
        "Terrible delivery delay! Order arrived cold and missing items. Never ordering again!",
        "AWFUL customer support. Waited two hours and they refused a refund!",
        "Worst retail experience in Philadelphia. Broken packaging and rude staff.",
        "Completely unacceptable service. Overcharged my card and ignored my emails!",
    ]
    plantillas_positivas = [
        "Fast shipping, clean packaging, and super helpful team. Highly recommend!",
        "Excellent quality coffee and attentive service every single morning.",
        "Order arrived ahead of schedule and tasted fresh. Will definitely return.",
        "Great neighborhood store with fair prices and friendly staff.",
    ]

    business_ids = ("biz_phl_01", "biz_phl_02", "biz_phl_03")
    resenas: list[ResenaYelp] = []
    for idx in range(40):
        es_negativa = idx % 2 == 0
        dia = (idx % 12) + 1
        texto = (
            plantillas_negativas[idx % len(plantillas_negativas)]
            if es_negativa
            else plantillas_positivas[idx % len(plantillas_positivas)]
        )
        resenas.append(
            ResenaYelp(
                review_id=f"rev_{idx:03d}",
                user_id=f"usr_{idx % 10:02d}",
                business_id=business_ids[idx % len(business_ids)],
                stars=1.0 if es_negativa and idx % 4 == 0 else (2.0 if es_negativa else 5.0),
                useful=idx % 5,
                funny=idx % 2,
                cool=0 if es_negativa else (idx % 3),
                text=f"{texto} Ref {idx}.",
                date=f"2021-06-{dia:02d} 14:20:00",
            )
        )
    return resenas


@pytest.fixture(scope="session")
def df_enriquecido_fixture(
    negocios_fixture: list[NegocioYelp],
    resenas_fixture: list[ResenaYelp],
    clima_fixture: list[RegistroClimaDiario],
) -> pd.DataFrame:
    """Session-scoped enriched DataFrame produced by the real ETL transform."""
    df, _resumen = enriquecer_y_transformar(
        negocios=negocios_fixture,
        resenas=resenas_fixture,
        registros_clima=clima_fixture,
    )
    return df


@pytest.fixture()
def archivos_yelp_temporales(
    tmp_path: Path,
    negocios_fixture: list[NegocioYelp],
    resenas_fixture: list[ResenaYelp],
) -> tuple[Path, Path]:
    """Create isolated raw JSONL files in ``tmp_path`` including noise lines."""
    ruta_negocios = tmp_path / "yelp_academic_dataset_business.json"
    ruta_resenas = tmp_path / "yelp_academic_dataset_review.json"

    lineas_neg: list[str] = [neg.model_dump_json() for neg in negocios_fixture]
    # Add an out-of-city business and a malformed JSON line to verify filtering
    otro_ciudad: dict[str, Any] = {
        "business_id": "biz_other_99",
        "name": "Desert Shop",
        "city": "Tucson",
        "state": "AZ",
        "latitude": 32.22,
        "longitude": -110.97,
        "stars": 4.0,
        "review_count": 10,
        "is_open": 1,
        "categories": "Shopping",
    }
    lineas_neg.append(json.dumps(otro_ciudad))
    lineas_neg.append("{malformed json line")
    ruta_negocios.write_text("\n".join(lineas_neg) + "\n", encoding="utf-8")

    lineas_res: list[str] = [res.model_dump_json() for res in resenas_fixture]
    # Add a review for another city and a too-short review to verify filters
    lineas_res.append(
        json.dumps(
            {
                "review_id": "rev_other",
                "user_id": "u_other",
                "business_id": "biz_other_99",
                "stars": 5.0,
                "useful": 0,
                "funny": 0,
                "cool": 0,
                "text": "Good store in Tucson.",
                "date": "2021-06-05 10:00:00",
            }
        )
    )
    lineas_res.append(
        json.dumps(
            {
                "review_id": "rev_short",
                "user_id": "u_short",
                "business_id": "biz_phl_01",
                "stars": 5.0,
                "useful": 0,
                "funny": 0,
                "cool": 0,
                "text": "Ok",
                "date": "2021-06-05 10:00:00",
            }
        )
    )
    lineas_res.append("{broken_review_json")
    ruta_resenas.write_text("\n".join(lineas_res) + "\n", encoding="utf-8")

    return ruta_negocios, ruta_resenas
