"""Load okawhisp.py as a module for testing.

okawhisp is a single-file script (not a package), so it is imported by path.
Importing it has no side effects: logging and the parec check only run in main().
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ow():
    """Fresh okawhisp module per test, so global state never leaks between tests."""
    return _load("okawhisp", "okawhisp.py")


@pytest.fixture
def root():
    return ROOT
