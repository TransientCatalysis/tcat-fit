"""Independent units of one call run concurrently and give the serial answer.

`tcat_fit.parallel` (2026-10-12): multistart descents, jitter-probe descents
and profile chains run in worker processes, gathered in unit order. The worker
count is not hashed, so it must not change a single byte of the result.
"""

from __future__ import annotations

import functools
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import test_hardening_2026_09_29 as H                     # noqa: E402  (the synthetic fixtures)
from tcat_kinetics import mechanism as mech_mod            # noqa: E402

from tcat_fit import fit as F                              # noqa: E402
from tcat_fit import joint, parallel, probe                # noqa: E402
from tcat_fit.cli import _probe_descend_run                # noqa: E402


def _irrev():
    if not H.IRREV.exists():
        pytest.skip("spec examples not generated")
    mech = mech_mod.from_document(json.loads(H.IRREV.read_text("utf-8")))
    return mech, H._run(mech)


def _square(_problem, unit):
    return unit * unit


def test_workers_follow_the_environment_and_never_exceed_the_units(monkeypatch):
    monkeypatch.setenv(parallel.ENV, "4")
    assert parallel.workers_for(10) == 4 and parallel.workers_for(2) == 2
    monkeypatch.setenv(parallel.ENV, "1")
    assert parallel.workers_for(10) == 1
    monkeypatch.setenv(parallel.ENV, "many")
    with pytest.raises(ValueError, match="not an integer"):
        parallel.workers_for(3)


def _workers_seen(_problem, unit):
    import os

    from tcat_fit import parallel as p
    os.environ.pop(p.ENV, None)                    # as in a pool another tool started
    return p.workers_for(unit)


def test_a_pool_worker_defaults_to_serial_so_pools_never_nest(monkeypatch):
    monkeypatch.setenv(parallel.ENV, "2")
    assert parallel.map_units(_workers_seen, [8, 8]) == [1, 1]


def test_one_worker_is_the_serial_path_with_no_pool(monkeypatch):
    import concurrent.futures as cf

    def refuse(*a, **k):
        raise AssertionError("a pool was started on the serial path")

    monkeypatch.setattr(cf, "ProcessPoolExecutor", refuse)
    monkeypatch.setenv(parallel.ENV, "1")
    assert parallel.map_units(_square, [3, 1, 2]) == [9, 1, 4]


def test_results_come_back_in_unit_order(monkeypatch):
    monkeypatch.setenv(parallel.ENV, "2")
    assert parallel.map_units(_square, list(range(7))) == [i * i for i in range(7)]


def test_a_pool_that_cannot_start_falls_back_to_serial(monkeypatch):
    import concurrent.futures as cf

    def broken(*a, **k):
        raise OSError("no processes in this sandbox")

    monkeypatch.setattr(cf, "ProcessPoolExecutor", broken)
    monkeypatch.setenv(parallel.ENV, "3")
    said = []
    assert parallel.map_units(_square, [2, 3], log=said.append) == [4, 9]
    assert said and "serially" in said[0]


def _fit_bytes(r):
    return [np.asarray(v, dtype=float).tobytes() for v in
            (r.log10_k, [r.log10_scale], r.log10_k_stderr, r.covariance)]


def test_a_multistart_fit_is_byte_identical_serial_and_parallel(monkeypatch):
    mech, run = _irrev()
    monkeypatch.setenv(parallel.ENV, "1")
    serial = F.fit_run(mech, run, n_multistart=3, max_nfev=30, seed_label="par")
    monkeypatch.setenv(parallel.ENV, "3")
    pooled = F.fit_run(mech, run, n_multistart=3, max_nfev=30, seed_label="par")
    assert _fit_bytes(serial) == _fit_bytes(pooled)
    assert serial.descent == pooled.descent


def test_a_joint_multistart_is_byte_identical_serial_and_parallel(monkeypatch):
    model = H._joint_model()
    x0 = joint.default_start(model)
    monkeypatch.setenv(parallel.ENV, "1")
    serial = joint.fit_joint(model, x0, n_multistart=2, max_nfev=6, guards=False)
    monkeypatch.setenv(parallel.ENV, "2")
    pooled = joint.fit_joint(model, x0, n_multistart=2, max_nfev=6, guards=False)
    assert np.asarray(serial.theta).tobytes() == np.asarray(pooled.theta).tobytes()
    assert np.asarray(serial.start_costs).tobytes() == np.asarray(pooled.start_costs).tobytes()
    assert serial.rejected_steps == pooled.rejected_steps
    assert serial.descent == pooled.descent


def test_the_jitter_probe_gives_one_block_serial_and_parallel(monkeypatch):
    mech, run = _irrev()
    x0 = np.concatenate([H.TRUE, [H.LOG10_SCALE]])
    base = F.fit_run(mech, run, n_multistart=1, max_nfev=40, x0=x0)
    kb = F.constant_bounds(mech)
    lower, upper = np.concatenate([kb[:, 0], [-np.inf]]), np.concatenate([kb[:, 1], [np.inf]])
    x = np.concatenate([base.log10_k, [base.log10_scale]])
    summary = probe.summary(base.geometry, dict(zip(base.free_parameter_names, base.identifiable)))
    descend = functools.partial(_probe_descend_run, mech=mech, run=run, fit_kwargs=dict(
        max_nfev=40, fix_log10_scale=None, censoring="ignore", solver=None,
        simultaneous_options=None, seed_label="par:probe"))
    blocks = []
    for workers in ("1", "2"):
        monkeypatch.setenv(parallel.ENV, workers)
        blocks.append(probe.run(2, x, summary, descend, "par", lower, upper))
    assert blocks[0] == blocks[1]


def _guard_bytes(r):
    return [np.asarray(r.covariance).tobytes(),
            json.dumps(r.derivative_audit, sort_keys=True, default=str),
            np.asarray(r.direction_rises, dtype=float).tobytes(),
            json.dumps(r.geometry, sort_keys=True, default=str)]


def test_the_guards_are_byte_identical_serial_and_parallel(monkeypatch):
    """The derivative audit's finite differences and the rise test's steps run
    through the same pool (`parallel.evaluator`): same bytes, same rejected count."""
    mech, run = _irrev()
    monkeypatch.setenv(parallel.ENV, "1")
    serial = F.fit_run(mech, run, n_multistart=1, max_nfev=30, seed_label="par-g")
    monkeypatch.setenv(parallel.ENV, "3")
    pooled = F.fit_run(mech, run, n_multistart=1, max_nfev=30, seed_label="par-g")
    assert _fit_bytes(serial) == _fit_bytes(pooled)
    assert _guard_bytes(serial) == _guard_bytes(pooled)
    model = H._joint_model()
    x0 = joint.default_start(model)
    monkeypatch.setenv(parallel.ENV, "1")
    js = joint.fit_joint(model, x0, n_multistart=2, max_nfev=6)
    monkeypatch.setenv(parallel.ENV, "2")
    jp = joint.fit_joint(model, x0, n_multistart=2, max_nfev=6)
    assert np.asarray(js.covariance).tobytes() == np.asarray(jp.covariance).tobytes()
    assert js.rejected_steps == jp.rejected_steps
    assert js.beyond_linearization == jp.beyond_linearization
    assert json.dumps(js.derivative_audit, sort_keys=True, default=str) == \
        json.dumps(jp.derivative_audit, sort_keys=True, default=str)


class _Counting:
    """A residual that refuses x[0] > 1 and counts it, like the joint residual."""

    def __init__(self):
        self.rejected = [0]

    def residual_np(self, x):
        if x[0] > 1.0:
            self.rejected[0] += 1
            return np.full(2, np.nan)
        return np.array([x[0], 2.0 * x[0]])


def _counting_problem():
    return _Counting()


def test_the_evaluator_keeps_point_order_and_reconciles_rejections(monkeypatch):
    points = [np.array([v]) for v in (0.5, 2.0, 0.25, 3.0, 1.5)]
    seen = {}
    for workers in ("1", "2"):
        monkeypatch.setenv(parallel.ENV, workers)
        problem = _counting_problem()
        rs = parallel.evaluator(_counting_problem, (), problem)(points)
        seen[workers] = ([r.tobytes() for r in rs], problem.rejected[0])
    assert seen["1"] == seen["2"]
    assert seen["1"][1] == 3


_DIES_AT_START = '''
import sys
ARGV = sys.argv[sys.argv.index("--") + 1:]     # a spawned child gets the argv below: no "--"
sys.argv = ["tool"]
import os
os.environ["TCAT_WORKERS"] = "2"
import numpy as np
from tcat_fit import parallel
def setup(blob): return float(blob.sum())
def solve(problem, u): return u * 2
print(parallel.map_units(solve, [1, 2, 3, 4], setup=setup,
                         setup_args=(np.ones(int(ARGV[0])),)), flush=True)
'''


@pytest.mark.parametrize("n_floats", [1_000, 1_000_000])
def test_workers_that_die_at_start_up_fall_back_to_serial_instead_of_hanging(tmp_path, n_floats):
    """tcat-fit#26. A worker that dies while its main module re-runs never reads its
    initializer arguments; with those in the start-up pipe and larger than the pipe
    buffer (8 MB here, a joint problem ~216 KB), the parent's write blocked forever.
    The payload now travels as a file, so the death is reported, the units run
    serially, and the fallback is said on stderr. Run in a subprocess under a timeout:
    the failure being guarded against is a hang, which must fail the test, not stall it."""
    import subprocess
    import sys

    script = tmp_path / "dies_at_start.py"
    script.write_text(_DIES_AT_START)
    env = {**__import__("os").environ, "PYTHONPATH": __import__("os").pathsep.join(sys.path)}
    try:
        done = subprocess.run([sys.executable, str(script), "--", str(n_floats)], cwd=tmp_path,
                              capture_output=True, text=True, timeout=120, env=env)
    except subprocess.TimeoutExpired:
        pytest.fail(f"map_units hung with a {8 * n_floats}-byte setup payload (tcat-fit#26)")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[2, 4, 6, 8]"
    assert "running 4 serially" in done.stderr
