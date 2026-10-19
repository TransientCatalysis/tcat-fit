"""Run the independent units of ONE tool call concurrently, byte-identical to serial.

A fit's multistart descents, its jitter-probe descents and a profile's
direction chains are independent of each other, and until 2026-10-12 they ran
one after another: the notebook-03/04 record run on genesis-agent spent 7.0 h
of compute at a load average of 1.1 on 8 cores (tcat-campaign-coox#34).

`map_units` runs them in worker processes and gives back the results in UNIT
ORDER, never completion order, so every reduction the caller already does
(lowest cost wins, ties to the earlier start; a running minimum over walks)
sees exactly the sequence it saw serially. Nothing here is hashed: the worker
count changes how long a call takes, not what it returns, so it never enters an
artifact id. Measured 2026-10-12 on arm64 (and on x86 on 2026-10-10, for thread
counts): a descent compiled and run in a spawned single-threaded worker is
bit-identical to the same descent in the parent at default threads.

Choices mirror `tcat_reduce.score.score_candidates_parallel`, the org's first
process pool: `spawn` (a forked JAX runtime is not safe), each worker imports
JAX afresh, and a pool that cannot start (a sandboxed runner) falls back to the
serial path rather than failing the call.

`TCAT_WORKERS` sets the worker count (default: one per CPU, capped at the
number of units). `TCAT_WORKERS=1` is the serial path exactly: no pool, the
units run in this process, in order.
"""

from __future__ import annotations

import contextlib
import math
import os
from typing import Any, Callable, Sequence

import numpy as np

#: The environment variable that sets the worker count; unset = one per CPU.
ENV = "TCAT_WORKERS"


def sum_of_squares(v) -> float:
    """sum(v_i^2), exactly rounded (`math.fsum`): the same bytes whatever the
    buffer's alignment.

    A BLAS dot product's last bit depends on where the array sits in memory,
    and an array that crossed a process boundary (unpickled from a worker) sits
    differently from one XLA allocated in this process. Measured 2026-10-16 on
    the joint TST fit: residual vectors identical to the byte in parent and
    worker, `r @ r` differing by one ULP, and that ULP the only byte that
    differed between the pooled and the serial fit. So every REPORTED sum of
    squares, and every cost a winner is chosen by, goes through this. Non-finite
    input keeps numpy's nan/inf semantics.
    """
    v = np.asarray(v, dtype=float).ravel()
    if not v.size:
        return 0.0
    if not np.isfinite(v).all():
        return float(np.dot(v, v))
    return math.fsum(v * v)

#: One thread per worker for XLA and every BLAS a worker may load, so N workers
#: use N cores instead of N x (cores) threads fighting over them. Set before the
#: worker imports JAX: XLA reads its flags once, at backend initialisation.
SINGLE_THREAD = {
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

# Per-worker state: the problem a unit runs against, built once per process.
_PROBLEM: Any = None


def workers_for(n_units: int) -> int:
    """How many workers a call with `n_units` independent units gets.

    Unset `TCAT_WORKERS` means one per CPU -- except inside a process that is
    itself a multiprocessing child (tcat-reduce scores candidates in its own
    pool, and each candidate calls the fitter): there the default is serial, so
    pools never nest and N workers never become N x CPUs processes.
    """
    import multiprocessing

    raw = os.environ.get(ENV, "").strip()
    try:
        if raw:
            wanted = int(raw)
        elif multiprocessing.parent_process() is not None:
            wanted = 1
        else:
            wanted = os.cpu_count() or 1
    except ValueError:
        raise ValueError(f"{ENV}={raw!r} is not an integer") from None
    return max(1, min(wanted, int(n_units)))


@contextlib.contextmanager
def _single_threaded_children():
    """Spawned children inherit the parent's environment at spawn time; this
    parent has initialised its own runtime already, so changing the variables
    here affects only the children."""
    saved = {k: os.environ.get(k) for k in (*SINGLE_THREAD, ENV)}
    os.environ.update(SINGLE_THREAD)
    # A unit that itself calls a parallel function (a probe descent calling
    # fit_run) runs it serially inside the worker: no pools inside pools.
    os.environ[ENV] = "1"
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _init_worker(payload_path) -> None:
    global _PROBLEM
    os.environ.update(SINGLE_THREAD)
    os.environ[ENV] = "1"
    import pickle
    with open(payload_path, "rb") as f:
        setup, setup_args = pickle.load(f)
    _PROBLEM = setup(*setup_args) if setup is not None else None


def _write_payload(directory, setup, setup_args) -> str:
    """Pickle `(setup, setup_args)` to a file a worker loads in its initializer.

    WHY A FILE (tcat-fit#26). `ProcessPoolExecutor` hands each spawned worker its
    initializer arguments down the start-up pipe, after the preparation data. A
    worker that dies while preparing (it re-runs a main module that fails, a
    package missing on a VM) never reads them, and the parent keeps its own copy
    of the pipe's read end open until the write returns, so it gets no broken
    pipe: once the payload exceeds the pipe buffer (~64 KB; a joint problem is
    ~216 KB) the write blocks forever and the call hangs with no error. Measured
    2026-10-19: 8 KB fell back to serial in 0.1 s, 800 KB hung. With only a path
    in the pipe, a dead worker is reported as `BrokenProcessPool` and the call
    falls back to serial. `ForkingPickler` is the pickler the pipe used, so a
    worker unpickles the same bytes it did before.
    """
    from multiprocessing.reduction import ForkingPickler

    path = os.path.join(directory, "setup.pkl")
    with open(path, "wb") as f:
        f.write(ForkingPickler.dumps((setup, setup_args)))
    return path


def _run_unit(solve, unit):
    return solve(_PROBLEM, unit)


def map_units(solve: Callable[[Any, Any], Any], units: Sequence[Any], *,
              setup: Callable[..., Any] | None = None, setup_args: tuple = (),
              problem: Any = None, log: Callable[[str], None] | None = None) -> list:
    """`[solve(problem, u) for u in units]`, concurrently when that pays.

    `solve(problem, unit)` must be a module-level function (it is pickled), a
    pure function of its arguments, and must not raise for an expected failure:
    return a tagged outcome instead, so a failed unit is data in the reduction,
    not an exception that ends the call.

    The problem a unit runs against (a residual and its Jacobian closure, which
    cannot be pickled) is built by `setup(*setup_args)`, once per worker. On the
    serial path the caller's own `problem` is used if given (no rebuild), else
    `setup` runs once here.
    """
    units = list(units)
    n = workers_for(len(units))
    if n <= 1:
        here = problem if problem is not None or setup is None else setup(*setup_args)
        return [solve(here, u) for u in units]
    import concurrent.futures as cf
    import multiprocessing
    import sys
    import tempfile

    try:
        with _single_threaded_children(), tempfile.TemporaryDirectory(prefix="tcat-units-") as tmp:
            payload = _write_payload(tmp, setup, setup_args)
            ctx = multiprocessing.get_context("spawn")
            with cf.ProcessPoolExecutor(max_workers=n, mp_context=ctx, initializer=_init_worker,
                                        initargs=(payload,)) as pool:
                futures = [pool.submit(_run_unit, solve, u) for u in units]
                return [f.result() for f in futures]          # unit order, not completion order
    except Exception as exc:                          # noqa: BLE001 -- serial is always available
        # Said on stderr even with no logger: a pool that never ran (workers that
        # died at start-up) costs N-fold walltime, and silence hid it (#26).
        msg = (f"parallel units unavailable ({type(exc).__name__}: {str(exc)[:200]}); "
               f"running {len(units)} serially")
        (log or (lambda m: print(m, file=sys.stderr)))(msg)
        here = problem if problem is not None or setup is None else setup(*setup_args)
        return [solve(here, u) for u in units]


def _evaluate_unit(problem, x):
    """One residual evaluation as a unit, with the steps it rejected."""
    counter = getattr(problem, "rejected", None)
    before = counter[0] if counter is not None else 0
    r = np.asarray(problem.residual_np(x))
    return r, (counter[0] - before) if counter is not None else 0


def evaluator(setup, setup_args, problem, log=None):
    """`evaluate(points) -> [problem.residual_np(p) for p in points]`, concurrently.

    For the guards: the derivative audit's 4p central differences and the rise
    test's 2p steps are independent evaluations, 85-100 s serial per guard pass
    on the joint fit (2026-10-16), and three passes per fit once the jitter probe
    runs. The joint residual refuses a non-solution and counts it
    (`problem.rejected`); a worker's count is added to the parent's here, so
    `rejected_steps` does not depend on the worker count. On the serial path the
    units increment the parent's counter themselves and the sum is the same.
    """
    def evaluate(points):
        counter = getattr(problem, "rejected", None)
        before = counter[0] if counter is not None else 0
        out = map_units(_evaluate_unit, [np.asarray(p, dtype=float) for p in points],
                        setup=setup, setup_args=setup_args, problem=problem, log=log)
        if counter is not None:
            counter[0] = before + sum(d for _r, d in out)
        return [r for r, _d in out]
    return evaluate
