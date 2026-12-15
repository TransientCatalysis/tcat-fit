"""External axial-bed solvers, registered by installed packages (contract 0.12.0).

A package outside this spoke offers a bed solver by declaring an entry point in
the group ``tcat_fit.axial_solvers``::

    [project.entry-points."tcat_fit.axial_solvers"]
    coox-inventory = "my_adapter.solvers:compile_inventory"

and a fit selects it with ``solver=plugin:coox-inventory``. The object the entry
point names is a COMPILER with the built-in solvers' signature::

    compiler(mech, bed, grid, operators, *, velocity, rate_basis) -> (integrate, outlet)

`integrate(k, inlet, theta0, c0)` returns ``(gas, theta, worst)`` -- the
trajectory and its worst per-step residual, the certificate every start is gated
on -- and `outlet` must carry ``outlet.all(k, inlet, theta0, c0)`` (every
species' outlet trace from one trajectory, fragile 37). An optional
``outlet.with_certificate`` returns the traces and the certificate together.

Why the value is rewritten before it is hashed (fragile 2). The name alone says
nothing about the code behind it: two installs of one plugin at different
commits would mint one artifact id for two computations, silently. So
``plugin:<name>`` is canonicalised to ``plugin:<name>@<version>+<digest8>``,
where the digest is the same normalised-source digest a tool's identity uses
(prose-invariant, code-sensitive), over the package that defines the entry point
plus every import package it lists in an optional ``tcat_libraries`` attribute on
the compiler (circx, for a circx adapter). That pinned spelling is what enters the
artifact id and the report. Passing the pinned spelling back REFUSES when the
installed code no longer matches it, so a recorded fit can never be replayed on
different code under its old name.

Why a prefix rather than bare names: the `solvers` capability registry is a
shared vocabulary (fragile 12), and a plugin's name is not in it. ``plugin:``
keeps the two namespaces apart, so a plugin can never shadow a built-in solver
and a reader of a report sees at once that the integrator came from outside.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import metadata
from typing import Any, Callable

PREFIX = "plugin:"
ENTRY_POINT_GROUP = "tcat_fit.axial_solvers"
#: Hex digits of the combined digest kept in the pinned spelling; the tool
#: identity uses the same length (`<name>@<version>+<digest8>`).
DIGEST_CHARS = 8


@dataclass(frozen=True)
class PluginSolver:
    name: str
    compiler: Callable[..., Any]
    version: str
    digest: str
    distribution: str | None
    libraries: tuple[tuple[str, str, str], ...]

    @property
    def identity(self) -> str:
        """The pinned spelling that is hashed and reported."""
        return f"{PREFIX}{self.name}@{self.version}+{self.digest[:DIGEST_CHARS]}"


def is_plugin(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(PREFIX)


def _parse(value: str) -> tuple[str, str | None]:
    body = value[len(PREFIX):]
    name, sep, pin = body.partition("@")
    if not name:
        raise ValueError(f"solver={value!r}: expected {PREFIX}<entry-point name>")
    return name, (pin if sep else None)


def _entry_point(name: str):
    found = [ep for ep in metadata.entry_points(group=ENTRY_POINT_GROUP) if ep.name == name]
    if not found:
        installed = sorted({ep.name for ep in metadata.entry_points(group=ENTRY_POINT_GROUP)})
        raise ValueError(
            f"solver={PREFIX}{name}: no installed package declares {name!r} in the entry-point "
            f"group {ENTRY_POINT_GROUP!r}; installed plugin solvers: {installed or 'none'}")
    owners = {getattr(ep.dist, "name", None) for ep in found}
    if len(found) > 1 and len(owners) > 1:
        raise ValueError(
            f"solver={PREFIX}{name}: claimed by more than one installed distribution "
            f"({sorted(str(o) for o in owners)}); uninstall one, since which would run is "
            "not something a fit may leave to import order")
    return found[0]


def _source_digest(package: str) -> tuple[str, str]:
    """(version, normalised-source digest) of an import package, read without
    importing anything new -- the tool identity's own rule."""
    from tcat_data.spoke import normalised_source_digest, package_version
    from tcat_tool.sdk.identity import package_dir

    location = package_dir(package)
    digest, _n = normalised_source_digest(location)
    return package_version(location) or "unknown", digest


def resolve(value: str) -> PluginSolver:
    """Load the plugin a `solver` value names and compute its identity.

    Refuses an unknown name, a name two distributions claim, a compiler that is
    not callable, and a pinned spelling the installed code no longer matches.
    """
    name, pin = _parse(value)
    ep = _entry_point(name)
    compiler = ep.load()
    if not callable(compiler):
        raise ValueError(
            f"solver={PREFIX}{name}: the entry point {ep.value!r} is not callable; it must "
            "name a compiler (mech, bed, grid, operators, *, velocity, rate_basis)")
    package = ep.module.split(".")[0]
    own_version, own_digest = _source_digest(package)
    dist = getattr(ep, "dist", None)
    version = getattr(dist, "version", None) or own_version
    libraries = []
    for lib in sorted(set(getattr(compiler, "tcat_libraries", ())) - {package}):
        lib_version, lib_digest = _source_digest(lib)
        libraries.append((lib, lib_version, lib_digest))
    combined = hashlib.sha256()
    combined.update(f"{package}:{own_digest}\n".encode())
    for lib, lib_version, lib_digest in libraries:
        combined.update(f"{lib}@{lib_version}:{lib_digest}\n".encode())
    solver = PluginSolver(name=name, compiler=compiler, version=version,
                          digest=combined.hexdigest(),
                          distribution=getattr(dist, "name", None),
                          libraries=tuple(libraries))
    if pin is not None and pin != solver.identity[len(PREFIX) + len(name) + 1:]:
        raise ValueError(
            f"solver={value}: the installed plugin is {solver.identity}; a pinned solver "
            "value replays only on the code it was recorded with. Install that version, or "
            f"pass {PREFIX}{name} to fit with what is installed (a different artifact)")
    return solver


def canonical(value: str) -> str:
    """The hashed spelling of a plugin `solver` value."""
    return resolve(value).identity


def compile_with(solver: PluginSolver, mech, bed, grid, operators, **keywords):
    """Run a plugin's compiler and check the returned pair honours the contract."""
    pair = solver.compiler(mech, bed, grid, operators, **keywords)
    try:
        integrate, outlet = pair
    except (TypeError, ValueError):
        raise ValueError(
            f"{solver.identity}: the compiler must return (integrate, outlet), "
            f"got {type(pair).__name__}") from None
    if not callable(integrate) or not callable(getattr(outlet, "all", None)):
        raise ValueError(
            f"{solver.identity}: `integrate` must be callable and `outlet` must carry "
            "`outlet.all(k, inlet, theta0, c0)` (every species from one trajectory)")
    return integrate, outlet
