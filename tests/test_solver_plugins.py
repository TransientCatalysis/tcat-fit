"""External bed solvers through the `tcat_fit.axial_solvers` entry-point group.

A plugin is installed here the way pip would leave it: a package plus a
`.dist-info` directory carrying `entry_points.txt`, on `sys.path`. The plugin
delegates to the built-in default, so the trajectory it produces must be the
built-in's to the bit -- the hook adds a route to a compiler, never a change to
what a compiler computes.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tcat_fit import axial_fit as af
from tcat_fit import cli
from tcat_fit import solver_plugins as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_axial_window import SEED, SPEC, _mech_and_reactor, _synthetic_run  # noqa: E402

PLUGIN_SOURCE = '''
"""A test plugin: the built-in default solver behind an entry point."""
from tcat_kinetics import axial as _ax


def compile_delegate(mech, bed, grid, operators, *, velocity, rate_basis):
    return _ax.compile_axial_integrator(mech, bed, grid, operators,
                                        velocity=velocity, rate_basis=rate_basis)


compile_delegate.tcat_libraries = ("tcat_kinetics",)


def not_a_pair(mech, bed, grid, operators, *, velocity, rate_basis):
    return None
'''


def _install(root: Path, package: str, entries: dict[str, str], version: str = "0.1.0"):
    pkg = root / package
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f'__version__ = "{version}"\n')
    (pkg / "solvers.py").write_text(PLUGIN_SOURCE)
    info = root / f"{package}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {package.replace('_', '-')}\nVersion: {version}\n")
    lines = "\n".join(f"{name} = {package}.solvers:{obj}" for name, obj in entries.items())
    (info / "entry_points.txt").write_text(f"[{sp.ENTRY_POINT_GROUP}]\n{lines}\n")
    return pkg


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    package = f"fake_bed_solver_{tmp_path.name.replace('-', '_')}"
    pkg = _install(tmp_path, package, {"delegate": "compile_delegate",
                                       "broken": "not_a_pair"})
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    yield pkg
    for name in [m for m in sys.modules if m.startswith(package)]:
        del sys.modules[name]


def test_a_plugin_value_is_pinned_to_its_version_and_source_digest(plugin):
    solver = sp.resolve("plugin:delegate")
    assert solver.identity.startswith("plugin:delegate@0.1.0+")
    assert len(solver.identity.rsplit("+", 1)[1]) == sp.DIGEST_CHARS
    assert [lib for lib, _v, _d in solver.libraries] == ["tcat_kinetics"]
    assert sp.canonical(solver.identity) == solver.identity


def test_a_code_edit_moves_the_pin_and_a_comment_edit_does_not(plugin):
    before = sp.canonical("plugin:delegate")
    source = plugin / "solvers.py"
    source.write_text(source.read_text() + "\n# a comment is not behaviour\n")
    assert sp.canonical("plugin:delegate") == before
    source.write_text(source.read_text() + "\nCONSTANT = 2\n")
    after = sp.canonical("plugin:delegate")
    assert after != before
    with pytest.raises(ValueError, match="replays only on the code it was recorded with"):
        sp.resolve(before)


def test_an_unknown_plugin_is_refused_naming_the_entry_point_group(plugin):
    with pytest.raises(ValueError, match=sp.ENTRY_POINT_GROUP):
        sp.resolve("plugin:nonexistent")


def test_the_cli_hashes_the_pinned_spelling(plugin):
    args = SimpleNamespace(model="microkinetic", method="laplace", solver="plugin:delegate",
                           rtol=None, dt=0.05, multistart=8, max_nfev=600, censoring="ignore")
    hashed = cli._fit_hashed(args, {})
    assert hashed["solver"] == sp.canonical("plugin:delegate")
    missing = SimpleNamespace(**{**vars(args), "solver": "plugin:nonexistent"})
    with pytest.raises(cli.ToolError, match="no installed package declares"):
        cli._fit_hashed(missing, {})


def test_a_built_in_name_is_never_routed_to_a_plugin():
    args = SimpleNamespace(model="microkinetic", method="laplace", solver="backward-euler-damped",
                           rtol=None, dt=0.05, multistart=8, max_nfev=600, censoring="ignore")
    assert cli._fit_hashed(args, {})["solver"] == "backward-euler-damped"


@pytest.mark.skipif(not SPEC.exists(), reason="spec examples not generated")
def test_a_plugin_that_delegates_to_the_default_reproduces_it_bit_for_bit(plugin):
    mech, reactor = _mech_and_reactor()
    run = _synthetic_run()
    built_in = af.prepare(mech, reactor, run, dt=0.008)
    external = af.prepare(mech, reactor, run, dt=0.008, solver="plugin:delegate")
    assert external.solver == sp.canonical("plugin:delegate")
    k = 10.0 ** SEED
    a = np.asarray(built_in.outlet.all(k, built_in.inlet, built_in.theta0, built_in.c0))
    b = np.asarray(external.outlet.all(k, external.inlet, external.theta0, external.c0))
    assert np.array_equal(a, b)
    assert af.certificate_at(external, k) == af.certificate_at(built_in, k) <= 1e-6


@pytest.mark.skipif(not SPEC.exists(), reason="spec examples not generated")
def test_a_compiler_that_breaks_the_contract_is_refused_naming_it(plugin):
    mech, reactor = _mech_and_reactor()
    with pytest.raises(ValueError, match=r"must return \(integrate, outlet\)"):
        af.prepare(mech, reactor, _synthetic_run(), dt=0.008, solver="plugin:broken")
