"""Refuse, never skip, when the data standard's example specifications are absent.

They are not package data, so a sibling checkout of `tcat-data-standard` exists locally
and need not exist in CI; a test that silently skipped without them would report
success without running. Point `TCAT_STANDARD_EXAMPLES` at its `examples/` directory
when it is not a sibling checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

SPECS = Path(os.environ.get(
    "TCAT_STANDARD_EXAMPLES",
    Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"))


def pytest_sessionstart(session):
    if not (SPECS / "model-spec-co-ox-irreversible.json").exists():
        raise pytest.UsageError(
            f"the data standard's example specifications are not at {SPECS}; check out "
            "tcat-data-standard beside this repository or set TCAT_STANDARD_EXAMPLES to "
            "its examples/ directory. These tests refuse rather than skip without them.")
