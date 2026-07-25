from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="session")
def legacy_module() -> Any:
    path = PROJECT_ROOT / "src/territori/runtime/legacy_engine.py"
    name = "generatore_territori_legacy_v13"
    specification = importlib.util.spec_from_file_location(name, path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module

