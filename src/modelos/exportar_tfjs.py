"""Export trained TensorFlow SavedModel to TensorFlow.js GraphModel format.

Converts ``models/saved_model`` into ``web/model/model.json`` plus binary weight
shards (``*.bin``) while preserving ``web/model/preprocessing_config.json`` so
the browser executes the exact same neural network trained in Python.
"""

from __future__ import annotations

import json
import logging
import sys
import types
from importlib.util import find_spec
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import SAVED_MODEL_DIR, WEB_MODEL_DIR

logger = logging.getLogger(__name__)


class TFJSExportError(RuntimeError):
    """Raised when TensorFlow.js GraphModel export or validation fails."""


def validar_exportacion_tfjs(directorio_salida: Path = WEB_MODEL_DIR) -> dict[str, Any]:
    """Validate that ``model.json`` and all referenced binary shards exist.

    Args:
        directorio_salida: Directory containing exported TF.js artifacts.

    Returns:
        Summary dictionary with model format, signature input/output names,
        and total shard size in bytes.

    Raises:
        TFJSExportError: If ``model.json`` is missing, malformed, or lacks shards.
    """
    ruta_model_json = directorio_salida / "model.json"
    if not ruta_model_json.exists():
        raise TFJSExportError(f"No se encontró '{ruta_model_json}' tras la exportación.")

    try:
        manifest: dict[str, Any] = json.loads(
            ruta_model_json.read_text(encoding="utf-8")
        )
    except json.JSONDecodeError as exc:
        raise TFJSExportError(f"model.json corrupto: {exc}") from exc

    formato = str(manifest.get("format", ""))
    if formato != "graph-model":
        raise TFJSExportError(
            f"Formato TF.js inesperado '{formato}'; se esperaba 'graph-model'."
        )

    weights_manifest = manifest.get("weightsManifest", [])
    archivos_bin: list[str] = []
    for grupo in weights_manifest:
        if isinstance(grupo, dict):
            rutas = grupo.get("paths", [])
            if isinstance(rutas, list):
                archivos_bin.extend(str(p) for p in rutas)

    if not archivos_bin:
        raise TFJSExportError("weightsManifest no referencia ningún shard .bin.")

    total_bytes = 0
    for nombre_bin in archivos_bin:
        ruta_bin = directorio_salida / nombre_bin
        if not ruta_bin.exists():
            raise TFJSExportError(f"Falta el shard binario '{ruta_bin}'.")
        total_bytes += ruta_bin.stat().st_size

    firma = manifest.get("signature", {})
    entradas = list(firma.get("inputs", {}).keys()) if isinstance(firma, dict) else []
    salidas = list(firma.get("outputs", {}).keys()) if isinstance(firma, dict) else []

    return {
        "format": formato,
        "model_json": str(ruta_model_json),
        "num_shards": len(archivos_bin),
        "total_weight_bytes": total_bytes,
        "input_names": entradas,
        "output_names": salidas,
    }


def _asegurar_compatibilidad_tfjs_windows() -> None:
    """Register compatibility shims for TFJS optional imports on Windows/modern setuptools.

    - ``tensorflowjs`` unconditionally imports ``tensorflow_decision_forests``
      even for standard Keras SavedModels, despite TFDF having no Windows wheel.
    - ``tensorflow_hub`` calls ``pkg_resources.parse_version``, removed in
      ``setuptools>=81``; we delegate cleanly to ``packaging.version.parse``.
    """
    if (
        "tensorflow_decision_forests" not in sys.modules
        and find_spec("tensorflow_decision_forests") is None
    ):
        tfdf_stub = types.ModuleType("tensorflow_decision_forests")
        tfdf_stub.__path__ = []
        sys.modules["tensorflow_decision_forests"] = tfdf_stub

    if "pkg_resources" not in sys.modules and find_spec("pkg_resources") is None:
        from packaging.version import parse as parse_version

        pkg_stub = types.ModuleType("pkg_resources")
        pkg_stub.__dict__["parse_version"] = parse_version
        sys.modules["pkg_resources"] = pkg_stub

    if "jax" not in sys.modules and find_spec("jax") is None:
        jax_stub = types.ModuleType("jax")
        jax_stub.__path__ = []
        jax_exp_stub = types.ModuleType("jax.experimental")
        jax_exp_stub.__path__ = []
        jax2tf_stub = types.ModuleType("jax.experimental.jax2tf")
        jax_exp_stub.__dict__["jax2tf"] = jax2tf_stub
        jax_stub.__dict__["experimental"] = jax_exp_stub
        sys.modules["jax"] = jax_stub
        sys.modules["jax.experimental"] = jax_exp_stub
        sys.modules["jax.experimental.jax2tf"] = jax2tf_stub


def exportar_saved_model_a_tfjs(
    directorio_saved_model: Path = SAVED_MODEL_DIR,
    directorio_salida: Path = WEB_MODEL_DIR,
) -> dict[str, Any]:
    """Convert a TensorFlow SavedModel into a TensorFlow.js GraphModel.

    Args:
        directorio_saved_model: Path to directory exported by ``model.export``.
        directorio_salida: Target directory for ``model.json`` and ``*.bin``.

    Returns:
        Validation summary dictionary from ``validar_exportacion_tfjs``.

    Raises:
        FileNotFoundError: If ``directorio_saved_model`` does not exist.
        TFJSExportError: If ``tensorflowjs`` is unavailable or conversion fails.
    """
    if not directorio_saved_model.exists():
        raise FileNotFoundError(
            f"No se encontró el SavedModel en '{directorio_saved_model}'. "
            "Ejecuta primero src/modelos/entrenamiento.py."
        )

    directorio_salida.mkdir(parents=True, exist_ok=True)
    _asegurar_compatibilidad_tfjs_windows()

    try:
        from tensorflowjs.converters import (
            tf_saved_model_conversion_v2 as tfjs_converter,
        )
    except ImportError as exc:
        raise TFJSExportError(
            "El paquete 'tensorflowjs' no está instalado en el entorno actual. "
            "Instálalo para exportar el SavedModel a web/model/."
        ) from exc

    logger.info(
        "Convirtiendo SavedModel '%s' a TensorFlow.js GraphModel en '%s'...",
        directorio_saved_model,
        directorio_salida,
    )
    tfjs_converter.convert_tf_saved_model(
        saved_model_dir=str(directorio_saved_model),
        output_dir=str(directorio_salida),
        signature_def="serving_default",
        saved_model_tags="serve",
    )

    return validar_exportacion_tfjs(directorio_salida)


def main() -> None:
    """CLI entry point for exporting the trained model to TensorFlow.js."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    resumen = exportar_saved_model_a_tfjs()
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
