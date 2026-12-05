"""
3D Visual Simulation component (SIMULATED content only).

Embeds a self-contained page: the locally bundled Three.js files, the
MakeHuman-derived model and the simulation code in simulation_3d.html.
Nothing is fetched from the internet at runtime, and nothing here reads or
writes the research data.

Assets
------
app/vendor/three/                     Three.js 0.187.0 (MIT), unmodified
app/assets/simulation_human_outfit.glb  primary model (clothed, CC0)
app/assets/simulation_human.glb         fallback model (unclothed, CC0)

If neither model file nor the Three.js files are present, the page shows an
error message. No substitute figure is drawn.
"""

import base64
import json
from functools import lru_cache
from pathlib import Path

import streamlit as st

APP_DIRECTORY = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("simulation_3d.html")
THREE = APP_DIRECTORY / "vendor" / "three"
ASSETS = APP_DIRECTORY / "assets"

# Tried in order: the clothed model first, the unclothed model as fallback.
MODEL_FILES = ["simulation_human_outfit.glb", "simulation_human.glb"]

THREE_FILES = {
    "core": "build/three.core.js",
    "three": "build/three.module.js",
    "geometryUtils": "examples/jsm/utils/BufferGeometryUtils.js",
    "skeletonUtils": "examples/jsm/utils/SkeletonUtils.js",
    "gltfLoader": "examples/jsm/loaders/GLTFLoader.js",
    "orbitControls": "examples/jsm/controls/OrbitControls.js",
}


def _encode(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def missing_files():
    """Paths the simulation needs that are not on disk."""
    missing = [THREE / name for name in THREE_FILES.values()
               if not (THREE / name).exists()]
    if not any((ASSETS / name).exists() for name in MODEL_FILES):
        missing.append(ASSETS / MODEL_FILES[0])
    if not TEMPLATE.exists():
        missing.append(TEMPLATE)
    return missing


def selected_model():
    """The first model file that exists."""
    return next(ASSETS / name for name in MODEL_FILES
                if (ASSETS / name).exists())


@lru_cache(maxsize=2)
def _build(model_path, _stamp):
    modules = {key: _encode(THREE / name)
               for key, name in THREE_FILES.items()}
    return (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("__MODULES__", json.dumps(modules))
        .replace("__MODEL_NAME__", model_path.name)
        .replace("__MODEL__", _encode(model_path))
    )


def simulation_3d(height=1120):
    """Render the simulation, or a clear error if its files are missing."""
    missing = missing_files()
    if missing:
        listing = "\n".join(
            f"- `{path.relative_to(APP_DIRECTORY.parent)}`" for path in missing
        )
        st.error(
            "**The 3D simulation cannot be shown because required files are "
            "missing.**\n\n" + listing + "\n\nThe model can be regenerated "
            "with `app/tools/export_simulation_model.py`; the Three.js files "
            "come from the `three` 0.187.0 package. No substitute figure is "
            "displayed."
        )
        return None

    model = selected_model()
    # The modification times make the cache refresh if a file is replaced.
    stamp = (model.stat().st_mtime_ns, TEMPLATE.stat().st_mtime_ns)
    st.iframe(_build(model, stamp), height=height)
    return model.name
