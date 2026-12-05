"""Where every fitter's multistart begins, and what it says when no start works.

ONE sampling rule for every path (per temperature, joint, bed, simultaneous). The
starts are the deterministic vectors the caller has (a seed, a warm start, an
embedding point) followed by draws around a CENTRE: uniform within a declared
half-width of it in each coordinate, clipped to the box. The centre is the first
deterministic vector when there is one and the box midpoint otherwise (the physical
value for the site-count scale, when the record states it); the first start is the
centre itself.

Until this module each path had its own rule, and the per-temperature one drew
UNIFORMLY OVER THE WHOLE BOX. On a specification with 20-30 decade boxes that is a
cold search over a space where almost every point is a trajectory that does not
respond to the data, which is how a wide-box specification came to give "no usable
start". A start a decade from the centre is a local exploration; a start 15 decades
away is a different hypothesis.

The half-width is a CONSTANT OF THE METHOD, recorded in every report: changing it
changes which optimum a fit can find, so it is part of what the tool computes.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

#: Half-width of the start cloud in log10 coordinates (decades).
START_HALF_WIDTH_DECADES = 1.0
#: Half-widths for the joint fit's linear coordinates: energies (Ea, dH, dH#) in
#: kJ/mol and entropies (dS, dS#) in J/(mol K).
START_HALF_WIDTH_KJ_PER_MOL = 20.0
START_HALF_WIDTH_J_PER_MOL_K = 20.0

RULE = ("deterministic starts first (the centre is the first); then uniform draws "
        "within the half-width of the centre in each coordinate, clipped to the box; "
        "the centre is the first deterministic start, else the box midpoint (the "
        "physical value for a scale whose record states it)")


def joint_half_widths(names) -> np.ndarray:
    """Per-parameter half-width for a joint model, read from each name's family.

    Includes the transition-state coordinates tcat-reduce writes for a reduced
    TST model (`H_TS<n>` kJ/mol, `S_TS<n>` J/(mol K), `logA_TS<n>` decades):
    without them every joint refit of a reduced child was refused before it
    started (0.2.0; found by tcat-campaign-coox notebook 5).
    """
    out = []
    for name in names:
        name = str(name)
        if name.startswith(("log10", "logA_TS", "K")) or name.startswith("k"):
            out.append(START_HALF_WIDTH_DECADES)
        elif name.startswith(("Ea_", "dH", "H_TS")):
            out.append(START_HALF_WIDTH_KJ_PER_MOL)
        elif name.startswith(("dS", "S_TS")):
            out.append(START_HALF_WIDTH_J_PER_MOL_K)
        else:
            raise ValueError(f"no start half-width is declared for joint parameter {name!r}")
    return np.asarray(out, dtype=float)


def draw(lower, upper, n, seed_text: str, *, deterministic=(), centre=None,
         half_width=START_HALF_WIDTH_DECADES) -> list[np.ndarray]:
    """The starts of one multistart: `deterministic` (each clipped), then draws.

    `centre` is used when no deterministic start is given (default: the box
    midpoint) and becomes the first start. Draws are seeded with crc32 of
    `seed_text`, never `hash()`, which Python salts per process. Always returns at
    least one start, and at least `n`.
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    width = np.broadcast_to(np.asarray(half_width, dtype=float), lower.shape)
    starts = [np.clip(np.asarray(s, dtype=float), lower, upper) for s in deterministic]
    if not starts:
        c = 0.5 * (lower + upper) if centre is None else np.asarray(centre, dtype=float)
        starts.append(np.clip(c, lower, upper))
    middle = starts[0]
    rng = np.random.default_rng(zlib.crc32(seed_text.encode()))
    while len(starts) < n:
        starts.append(np.clip(middle + rng.uniform(-1.0, 1.0, size=middle.shape) * width,
                              lower, upper))
    return starts


@dataclass
class Tally:
    """How the starts of one multistart fared. Written into every report."""

    tried: int = 0
    refused: int = 0              #: reached a trajectory that is not a solution
    failed: int = 0               #: raised, or returned a non-finite cost
    half_width: object = START_HALF_WIDTH_DECADES
    reasons: list = field(default_factory=list)

    def as_dict(self) -> dict:
        width = self.half_width
        if isinstance(width, np.ndarray):
            width = [float(w) for w in width]
        return {"tried": int(self.tried), "refused": int(self.refused),
                "failed": int(self.failed), "admissible": int(self.tried - self.refused - self.failed),
                "rule": RULE, "half_width": width}


class NoAdmissibleStart(RuntimeError):
    """Every start of a multistart failed or reached a non-solution."""


def refuse(where: str, tally: Tally) -> NoAdmissibleStart:
    """The refusal when no start is usable, naming what to try with the CLI."""
    if tally.refused and not tally.failed:
        why = (f"all {tally.tried} starts reached trajectories that are not solutions of "
               "the model (the integrator's certificate missed its threshold)")
        advice = ("try a solver with a larger Newton budget (--solver), a smaller --dt, "
                  "or narrower bounds in the specification")
    else:
        why = (f"{tally.failed} of {tally.tried} starts failed and {tally.refused} reached "
               "non-solutions")
        advice = ("try more starts (--multistart), seed the fit with an anchor (a fit "
                  "artifact passed as an extra --in), or narrower bounds in the "
                  "specification")
    detail = "; ".join(tally.reasons[:6])
    return NoAdmissibleStart(f"{where}: {why}. {advice}." + (f" ({detail})" if detail else ""))
