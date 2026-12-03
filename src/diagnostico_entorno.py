"""Environment hardware and library diagnostics for ReviewGuard AI.

Inspects available compute accelerators (CUDA/MPS/CPU), logical CPU count,
OS/Python runtime metadata, and installed package versions via
``importlib.metadata``, exporting the report to ``docs/diagnostico_entorno.json``.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import DIAGNOSTICO_ENTORNO_PATH

MONITORED_PACKAGES: tuple[str, ...] = (
    "httpx",
    "tenacity",
    "pydantic",
    "python-dotenv",
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "tensorflow",
    "matplotlib",
    "mypy",
    "pytest",
    "pytest-cov",
    "pytest-asyncio",
)


def obtener_versiones_paquetes(
    paquetes: tuple[str, ...] = MONITORED_PACKAGES,
) -> dict[str, str]:
    """Collect installed versions for monitored Python packages.

    Args:
        paquetes: Tuple of PyPI distribution names to inspect.

    Returns:
        Dictionary mapping each package name to its installed version string
        or ``"not_installed"`` if unavailable.
    """
    versiones: dict[str, str] = {}
    for paquete in paquetes:
        try:
            versiones[paquete] = metadata.version(paquete)
        except metadata.PackageNotFoundError:
            versiones[paquete] = "not_installed"
    return versiones


def detectar_acelerador() -> dict[str, Any]:
    """Detect active deep learning compute backend (CUDA, MPS, or CPU).

    Returns:
        Dictionary containing ``backend``, ``gpu_disponible``, ``dispositivos_gpu``,
        and ``cpus_logicas``.
    """
    cpus_logicas: int = os.cpu_count() or 1
    dispositivos_gpu: list[str] = []
    backend: str = "CPU"

    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        dispositivos_gpu = [gpu.name for gpu in gpus]
        if dispositivos_gpu:
            if platform.system() == "Darwin":
                backend = "MPS"
            else:
                backend = "CUDA"
    except ImportError:
        backend = "CPU"

    return {
        "backend": backend,
        "gpu_disponible": bool(dispositivos_gpu),
        "dispositivos_gpu": dispositivos_gpu,
        "cpus_logicas": cpus_logicas,
    }


def generar_diagnostico_entorno(
    ruta_salida: Path = DIAGNOSTICO_ENTORNO_PATH,
) -> dict[str, Any]:
    """Build and persist the full environment diagnostic JSON report.

    Args:
        ruta_salida: Destination path for the JSON diagnostic artifact.

    Returns:
        Structured dictionary with system, hardware, and library metadata.
    """
    reporte: dict[str, Any] = {
        "proyecto": "ReviewGuard AI",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sistema": {
            "os": platform.system(),
            "os_release": platform.release(),
            "arquitectura": platform.machine(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
        },
        "hardware": detectar_acelerador(),
        "librerias": obtener_versiones_paquetes(),
    }

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return reporte


def main() -> None:
    """CLI entry point for generating the environment diagnostic report."""
    reporte = generar_diagnostico_entorno()
    print(json.dumps(reporte, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
