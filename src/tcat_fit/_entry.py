"""The `tcat-fit` console script: refuse, by name, when the `[fit]` extra is absent.

`tcat_fit.cli` imports the fitters, and the fitters import jax at module level,
so a plain `pip install tcat-fit` -- which is a reasonable thing to do for the
numpy-only modules `derivcheck`, `estimability` and `threshold` -- used to crash
the command with a bare `ModuleNotFoundError: No module named 'jax'`
(tcat-fit#15). The refusal belongs at the tool boundary, like every other one:
one line naming what to install, exit code 2, nothing minted.

Kept out of `cli.py` on purpose: that module cannot be imported without jax,
so the check has to run before it is.
"""

from __future__ import annotations

import importlib.util
import sys

#: What `tcat-fit` needs beyond the base install, and the extra that provides it.
FIT_EXTRA = "tcat-fit[fit]"
FIT_EXTRA_MODULES = ("jax", "scipy", "discopt")


def missing_fit_modules() -> list[str]:
    """The `[fit]` extra's modules that cannot be imported here, by name."""
    return [name for name in FIT_EXTRA_MODULES if importlib.util.find_spec(name) is None]


def fit_main() -> int:
    missing = missing_fit_modules()
    if missing:
        print(
            f"tcat-fit: the fitters need {', '.join(missing)}, which this install lacks. "
            f"Install the extra: pip install '{FIT_EXTRA}'. The numpy-only modules "
            "(tcat_fit.derivcheck, estimability, threshold) work without it.",
            file=sys.stderr,
        )
        return 2
    from .cli import fit_main as _main

    return _main()
