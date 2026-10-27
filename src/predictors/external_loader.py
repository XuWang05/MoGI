"""Load the two bundled OpenMAG model definitions without machine-local paths."""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=None)
def load_openmag_model_module(filename: str):
    path = Path(__file__).resolve().parent / "vendor" / filename
    if not path.is_file():
        raise FileNotFoundError(f"missing bundled model definition: {filename}")
    name = f"mogi_openmag_{path.stem.lower()}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load bundled model definition: {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
