"""tcat-fit#15: a plain install (no `[fit]` extra) gets a refusal, not a traceback.

The numpy-only modules are the reason someone installs without the extra, so
they must keep importing; the command must say what to install and exit 2.
"""

from __future__ import annotations

import subprocess
import sys

from tcat_fit import _entry


def test_the_command_refuses_by_name_when_jax_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(_entry, "missing_fit_modules", lambda: ["jax"])
    assert _entry.fit_main() == 2
    err = capsys.readouterr().err
    assert "pip install 'tcat-fit[fit]'" in err and "jax" in err
    assert "Traceback" not in err


def test_with_the_extra_present_the_command_is_the_cli(monkeypatch):
    monkeypatch.setattr(_entry, "missing_fit_modules", lambda: [])
    import tcat_fit.cli as cli
    monkeypatch.setattr(cli, "fit_main", lambda: 7)
    assert _entry.fit_main() == 7


def test_the_numpy_only_modules_import_without_jax():
    """In a fresh interpreter with jax blocked (sys.modules[name] = None makes
    `import jax` raise ImportError), as a plain install would see it."""
    code = (
        "import sys\n"
        "for m in ('jax', 'jaxlib', 'discopt'):\n"
        "    sys.modules[m] = None\n"
        "import tcat_fit, tcat_fit.derivcheck, tcat_fit.estimability, tcat_fit.threshold, tcat_fit._entry\n"
        "print('ok')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_the_refusal_names_what_the_extra_actually_installs():
    """The message must not drift from pyproject's extra."""
    import tomllib
    from pathlib import Path

    extra = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    declared = {dep.split(">")[0].split("=")[0].strip() for dep in extra["project"]["optional-dependencies"]["fit"]}
    assert set(_entry.FIT_EXTRA_MODULES) <= declared | {"jax"}
    assert extra["project"]["scripts"]["tcat-fit"] == "tcat_fit._entry:fit_main"
