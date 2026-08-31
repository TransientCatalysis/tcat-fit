"""Which parameters can this experiment estimate, and which must be held?

The alternative this module replaces is a hand-pin: someone notices a constant
running to its ceiling, fixes it at a round number, and every interval reported
afterwards is silently conditional on that choice. The choice is usually
defensible and the arithmetic is usually right, but the *decision* is not
recorded, not reproducible, and not separable from the numerical necessity that
prompted it. Two published algorithms turn the same decision into a computation
with a table behind it.

**Ranking -- Yao, Shaw, Kou, McAuley & Bacon (2003).** Order the parameters by
how much *new* output motion each one buys. Pick the column of the scaled
sensitivity matrix with the largest norm; project every remaining column onto
the orthogonal complement of what is already picked; pick the largest residual;
repeat. A parameter loses rank either because it moves the output very little
or because whatever it does move is already done by an earlier pick -- low
sensitivity and collinearity penalised by one mechanism, which is the point of
the orthogonalisation. A column whose residual falls below
``NEGLIGIBLE_RESIDUAL_FRACTION`` of the largest original column is reported
``unrankable`` rather than ranked: at that point the ordering is reporting
round-off.

**How many to keep -- Wu, McAuley & Harris (2011).** Estimating a parameter the
data barely sees costs variance in everything correlated with it; fixing it at
a nominal value costs bias. The criterion is the expected mean square
prediction error of the two, and it is computed by refitting with the top ``k``
ranked parameters for each ``k``. ``r_CC,k`` is negative exactly where the
simplified model is expected to predict better than the full one, so
``k* = argmin_k r_CC,k`` -- and where nothing is negative, the answer is to
estimate everything. The paper explicitly sanctions approximating the full-fit
objective by "estimating a sufficiently large number of parameters" when the
full fit is not numerically attainable, which is the situation here: two of
these constants make the implicit solve diverge before they make the residual
move.

**Two deviations from the published forms, both deliberate.**

1. *Studentisation.* The published ``r_C,k`` divides by a known ``sigma_y``;
   these channels are range-weighted rather than ``1/sigma_y``-weighted, so the
   ratio is formed against the reference fit's own residual variance --
   ``[(RSS_k - RSS_ref)/(p - k)] / [RSS_ref/(N - p)]``. That is the
   extra-sum-of-squares F statistic, and it is identical to the published form
   when the weights are the true inverse standard deviations.

2. *Autocorrelation.* ``N`` is the number of observations the criterion counts,
   and PRBS residuals are not independent -- tau is about 14 on the CO2 channel
   of this campaign. Pass ``n_eff`` (``profile.effective_n``) and EVERY
   appearance of ``N`` becomes the effective count, which divides ``r_C,k`` by
   tau and can move ``k*``. Leaving it out reproduces the published raw-N
   answer, which is the module default. The same discipline is already applied
   to the profile threshold in ``profile.f_form_threshold``.

**The criterion needs a prior, and says so when it has not got one.** Its whole
discriminating power is the bias term -- what holding a parameter at its
nominal costs -- so the nominals must be values held before the data was fitted.
Nominals taken from the fitted optimum give bias identically zero and a
criterion that always answers "estimate one parameter"; a prior that already
sits inside what the data resolves gives the same answer more slowly. Both are
detectable (``SelectionResult.degenerate_nominals``; ``r_CC`` negative at every
k), and where they happen ``magnitude_break`` is the prior-free reading to fall
back to -- Yao's original stopping rule, which Wu's criterion was written to
improve on and which survives exactly the case where that improvement cannot be
had.

Nothing here knows what a rate constant is or how to integrate anything: the
caller supplies a Jacobian and a ``fit_k`` closure, so the same module ranks a
differential fit, an axial bed, or a joint thermodynamic model.

References
----------
Yao, Shaw, Kou, McAuley & Bacon, *Polym. React. Eng.* **11**, 563 (2003),
doi:10.1081/PRE-120024426 -- the orthogonalisation ranking.
Wu, McAuley & Harris, *Can. J. Chem. Eng.* **89**, 148 and 325 (2011),
doi:10.1002/cjce.20406 and doi:10.1002/cjce.20479 -- the MSE-based cutoff.
McLean & McAuley, *Can. J. Chem. Eng.* **90**, 351 (2012),
doi:10.1002/cjce.20660 -- the review both algorithms are codified in
(Tables 3.1-3.2, eqs 3.5-3.9), and the source of the warning that a ranking is
sensitive to the point it is computed at.
Raue et al., *Bioinformatics* **25**, 1923 (2009),
doi:10.1093/bioinformatics/btp358 -- practical non-identifiability, and why a
one-sided bound rather than a pin is the honest REPORT of one.
Straznicky, Gibson, Celse & McAuley, *Chem. Eng. Res. Des.* **216**, 293
(2025), doi:10.1016/j.cherd.2025.02.037 -- subset-selection intervals "are
conditional on the values of the fixed parameters", which is the sentence
``conditional_statement`` exists to print.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: A projected column below this fraction of the largest original column adds
#: nothing a refit could measure. Deliberately not a round-off tolerance
#: (1e-12): the question this threshold answers is "is this parameter worth
#: estimating at all", not "is this number numerically zero", and a column six
#: orders below the leading one is already past the point where the ranking is
#: describing the data rather than the arithmetic.
NEGLIGIBLE_RESIDUAL_FRACTION = 1e-9

#: Refits that raise for the usual reasons -- a start the model cannot be
#: integrated from, a singular reduced problem -- are recorded and skipped, the
#: same treatment the fitters' own multistart loops give them. Anything else
#: propagates, because a new failure mode masquerading as a normal one is how a
#: sweep quietly selects the wrong subset.
REFIT_FAILURES = (ValueError, FloatingPointError, RuntimeError,
                  np.linalg.LinAlgError)

#: An extra-sum-of-squares ratio below this is no cost at all. Every subset
#: scoring below it means the bias term is identically zero -- see
#: Relative change in the objective below which a sweep row counts as a STALL
#: rather than as an improvement. Loose enough to catch an optimiser returning
#: its own start, tight enough that a real fourth-decimal improvement survives.
STALL_TOLERANCE = 1e-9

#: `SelectionResult.degenerate_nominals`.
DEGENERATE_RATIO = 1e-8


@dataclass
class RankResult:
    """The orthogonalisation ranking, and the evidence for where it stops."""

    names: tuple
    #: Parameter indices, most estimable first. Shorter than ``names`` when
    #: some columns were unrankable.
    order: list
    ranked_names: list
    #: Norm of each picked column AFTER projecting out the ones picked before
    #: it -- Yao's magnitude, and the quantity the stopping rule reads.
    residual_norms: list
    #: Fraction of the scaled sensitivity matrix's squared Frobenius norm
    #: explained by the parameters picked so far. Monotone, and what the bar
    #: chart in a report should carry: it says how much of the output motion is
    #: accounted for, which a per-column norm on its own does not.
    cumulative_fraction: list
    #: Parameters whose residual column never rose above the negligible floor.
    #: They cannot be estimated from this Jacobian at all, whatever the subset
    #: criterion decides about the rest.
    unrankable: list
    scales: list = None

    def as_dict(self) -> dict:
        return {
            "names": list(self.names),
            "order": [int(i) for i in self.order],
            "ranked_names": list(self.ranked_names),
            "residual_norms": [float(v) for v in self.residual_norms],
            "cumulative_fraction": [float(v) for v in self.cumulative_fraction],
            "unrankable": list(self.unrankable),
            "scales": None if self.scales is None
            else [float(v) for v in self.scales],
        }


@dataclass
class SelectionResult:
    """The subset the MSE criterion chose, with the whole sweep behind it."""

    ranking: RankResult
    k_star: int
    estimated: list
    #: name -> nominal value it is held at. Includes the unrankable
    #: parameters, which are fixed by the ranking rather than by the criterion.
    fixed: dict
    #: One row per k: the objective, the three ratios, and whether the refit
    #: came from the cache. This table IS the deliverable -- k* on its own is
    #: an assertion, the sweep is the evidence.
    rows: list
    rss_reference: float
    rss_source: str
    reference_moved: float
    n: float
    n_eff_used: float = None
    conditional_statement: str = ""
    failed: list = field(default_factory=list)
    #: True when NO subset costs any objective at all -- the signature of
    #: nominals taken from the full-fit optimum, which makes the bias term
    #: identically zero and the criterion meaningless. It is reported rather
    #: than raised because the same signature, on a well-posed problem, means
    #: no parameter matters; the caller knows which it is looking at.
    degenerate_nominals: bool = False
    #: The smallest k from which the objective stops moving AND never moves
    #: again, or None. `search_regressed` catches a sweep whose objective goes
    #: UP; this catches one that goes exactly FLAT, which is the same defect
    #: wearing a plausible face -- freeing a parameter cannot raise the
    #: objective, so a stall reads as "this parameter carries no information"
    #: when it may equally mean "the search could not use it". Measured
    #: 2026-08-31 on the TST bed sweep: eight consecutive additions returned
    #: rss 1.43612 to six figures while the fitter's own derivative audit
    #: reported `none` at every one of them, so the flat rows were a stalled
    #: optimiser on unusable tangents, not a statement about the data.
    stalled_from: int = None

    @property
    def stalled_rows(self) -> int:
        return (0 if self.stalled_from is None
                else sum(1 for r in self.rows if r["k"] >= self.stalled_from))

    def as_dict(self) -> dict:
        return {
            "ranking": self.ranking.as_dict(),
            "k_star": int(self.k_star),
            "estimated": list(self.estimated),
            "fixed": {k: (None if v is None else float(v))
                      for k, v in self.fixed.items()},
            "rows": [dict(r) for r in self.rows],
            "rss_reference": float(self.rss_reference),
            "rss_source": self.rss_source,
            "reference_moved": float(self.reference_moved),
            "n": float(self.n),
            "n_eff_used": None if self.n_eff_used is None
            else float(self.n_eff_used),
            "conditional_statement": self.conditional_statement,
            "failed": [dict(f) for f in self.failed],
            "degenerate_nominals": bool(self.degenerate_nominals),
            "stalled_from": (None if self.stalled_from is None
                             else int(self.stalled_from)),
            "stalled_rows": int(self.stalled_rows),
        }


def rank_parameters(jacobian, names, *, scales=None,
                    negligible=NEGLIGIBLE_RESIDUAL_FRACTION) -> RankResult:
    """Rank parameters by orthogonalised sensitivity (Yao et al. 2003).

    ``jacobian`` is the fit's own WEIGHTED, AUDITED Jacobian at the point of
    interest (``derivcheck.DerivativeAudit.jacobian``). That is not a
    convenience: Yao's scaled sensitivity matrix Z divides each row by the
    measurement's own ``sigma_y`` and multiplies each column by the parameter's
    natural scale ``s_theta``, and both are already present here -- the channel
    weights play the first role, and a log10 parameterisation makes one decade
    the uniform natural scale for every constant. So ``scales=None`` means
    ``Z == jacobian``, deliberately, rather than by omission.

    Pass ``scales`` (one positive width per parameter, in the parameter's own
    units) when that uniformity does not hold -- a joint model mixing barriers
    in kJ/mol with entropies in J/mol/K, say, where a decade means nothing.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    if jacobian.ndim != 2:
        raise ValueError(
            f"jacobian must be 2-D (observations x parameters); got shape "
            f"{jacobian.shape}")
    if not np.isfinite(jacobian).all():
        raise ValueError(
            "jacobian carries non-finite entries; a ranking computed from them "
            "would order the parameters by where the integrator failed")
    names = tuple(str(n) for n in names)
    if len(names) != jacobian.shape[1]:
        raise ValueError(
            f"names has {len(names)} entries for {jacobian.shape[1]} jacobian "
            f"columns")

    z = jacobian
    if scales is not None:
        scales = np.asarray(scales, dtype=float)
        if scales.shape != (len(names),):
            raise ValueError(
                f"scales has shape {scales.shape} for {len(names)} parameters")
        if not np.isfinite(scales).all() or (scales <= 0).any():
            bad = [names[i] for i in np.where(~(scales > 0)
                                              | ~np.isfinite(scales))[0]]
            raise ValueError(
                f"scales must be positive and finite; offending: {bad}")
        z = jacobian * scales

    original = np.linalg.norm(z, axis=0)
    largest = float(original.max(initial=0.0))
    if not np.isfinite(largest) or largest <= 0.0:
        raise ValueError(
            "jacobian has no measurable column -- every scaled sensitivity is "
            "zero at this point, so there is nothing to rank")
    total = float((z ** 2).sum())
    floor = float(negligible) * largest

    order, norms, cumulative = [], [], []
    remaining = list(range(len(names)))
    residual = z.copy()
    while remaining:
        current = np.linalg.norm(residual[:, remaining], axis=0)
        best = int(np.argmax(current))
        if float(current[best]) < floor:
            break
        norms.append(float(current[best]))
        order.append(remaining.pop(best))
        # Re-orthogonalise from scratch against everything picked so far. p is
        # small here and a fresh QR cannot drift the way an updated basis can.
        q, _r = np.linalg.qr(z[:, order])
        residual = z - q @ (q.T @ z)
        cumulative.append(float(1.0 - (residual ** 2).sum() / total))

    return RankResult(
        names=names, order=order, ranked_names=[names[j] for j in order],
        residual_norms=norms, cumulative_fraction=cumulative,
        unrankable=[names[j] for j in remaining],
        scales=None if scales is None else [float(v) for v in scales])


#: Yao's original stopping rule: keep a parameter while its orthogonalised
#: sensitivity stays above this fraction of the leading one. The value is a
#: convention and the paper says so -- it is exactly the arbitrariness Wu's MSE
#: criterion was written to remove. It is kept here as a PRIOR-FREE
#: cross-check, because the MSE criterion's discriminating power comes entirely
#: from how far the nominals sit from the optimum, and a study with no
#: independent prior has none.
MAGNITUDE_CUTOFF_FRACTION = 0.05


def magnitude_break(ranking: RankResult, *,
                    fraction=MAGNITUDE_CUTOFF_FRACTION) -> dict:
    """Where the ranking itself falls off, with no nominals involved.

    Two readings, both cheap and both independent of any prior:

    ``k_cutoff`` applies Yao's convention -- the last parameter whose
    orthogonalised sensitivity is at least ``fraction`` of the leading one.

    ``k_gap`` is cutoff-free: the position after which consecutive sensitivities
    drop by the largest factor. Where the ranking has a clean break, this finds
    it and ``gap_ratio`` says how clean; where it does not, ``gap_ratio`` is
    near one and the reading should not be leaned on.
    """
    norms = np.asarray(ranking.residual_norms, dtype=float)
    if len(norms) == 0:
        raise ValueError("ranking has no ranked parameters to break")
    leading = float(norms[0])
    keep = norms >= fraction * leading
    k_cutoff = int(np.argmin(keep)) if not keep.all() else len(norms)

    ratios = norms[:-1] / np.maximum(norms[1:], 1e-300)
    k_gap = int(np.argmax(ratios)) + 1 if len(ratios) else len(norms)
    return {"k_cutoff": max(k_cutoff, 1), "fraction": float(fraction),
            "k_gap": k_gap,
            "gap_ratio": float(ratios.max()) if len(ratios) else 1.0,
            "ratios": [float(r) for r in ratios]}


def select_subset(fit_k, ranking: RankResult, *, rss_full=None, n=None,
                  n_eff=None, k_max=None, nominal_values=None, cache=None,
                  log=lambda s: None) -> SelectionResult:
    """Choose how many ranked parameters to estimate (Wu et al. 2011).

    ``fit_k(estimated_names: tuple) -> (rss, n_points)`` refits the model with
    exactly those parameters free and everything else held at its nominal
    value. It is supplied by the caller so this module stays ignorant of
    integrators, stores, and reactor models; the caller is also where a refit
    budget belongs, since the sweep calls it once per k.

    ``cache`` is any mutable mapping, keyed by the sorted estimated-name tuple
    joined with commas, holding ``[rss, n_points]``. It is the caller's job to
    persist it -- these refits cost minutes each, and the sweep is re-run every
    time the document is rebuilt.

    ``p`` in every formula is the number of RANKABLE parameters. An unrankable
    one is not a candidate the criterion declined to estimate; it is a
    parameter this Jacobian cannot see at all, and counting it would credit
    fixing it with a variance saving it never cost.

    **The nominal values must be a PRIOR, independent of the full fit.** The
    bias half of the trade is what fixing a parameter at its nominal costs, so
    nominals taken from the full-fit optimum make that cost identically zero:
    the full optimum is feasible in every subset problem, ``RSS_k == RSS_p``
    for every k, and the criterion degenerates to "estimate as few parameters
    as possible" -- consistently, and with no error anywhere. Measured, and the
    reason ``degenerate_nominals`` exists: it is the one failure of this method
    that looks exactly like a result. Use the values held before the data was
    seen (a published fit, a literature estimate, the analysis's own stated
    starting guess) and say in the report which they were.
    """
    if not ranking.order:
        raise ValueError(
            "ranking has no ranked parameters; there is no subset to select")
    ranked = list(ranking.ranked_names)
    p = len(ranked)
    limit = p if k_max is None else min(int(k_max), p)
    if limit < 1:
        raise ValueError(f"k_max must be at least 1; got {k_max}")
    nominal_values = dict(nominal_values or {})
    cache = {} if cache is None else cache

    def evaluate(subset):
        key = ",".join(sorted(subset))
        if key in cache:
            rss, n_pts = cache[key]
            if rss is None:
                # A refit that failed is cached as such. These failures are
                # deterministic -- same start, same settings, same divergent
                # trajectory -- and re-running them costs as much as the
                # successes, on every pass over the same sweep.
                raise RuntimeError(f"cached failure: {n_pts}")
            return float(rss), float(n_pts), True
        try:
            rss, n_pts = fit_k(tuple(subset))
        except REFIT_FAILURES as exc:
            cache[key] = [None, f"{type(exc).__name__}: {exc}"]
            raise
        cache[key] = [float(rss), float(n_pts)]
        return float(rss), float(n_pts), False

    sweep, failed = [], []
    for k in range(1, limit + 1):
        subset = ranked[:k]
        try:
            rss, n_pts, cached = evaluate(subset)
        except REFIT_FAILURES as exc:
            failed.append({"k": k, "added": ranked[k - 1],
                           "reason": f"{type(exc).__name__}: {exc}"})
            log(f"k={k} ({ranked[k - 1]}): refit failed -- {type(exc).__name__}")
            continue
        if not np.isfinite(rss):
            failed.append({"k": k, "added": ranked[k - 1],
                           "reason": "non-finite objective"})
            log(f"k={k} ({ranked[k - 1]}): non-finite objective")
            continue
        # A k-parameter subset CONTAINS the (k-1)-parameter one, so its
        # objective cannot honestly be worse. Where it is, the larger search
        # failed -- a cold multistart routinely reports the richer model
        # fitting worse than the one it nests, which is an optimiser artifact
        # a reader has no way to see. The caller should warm-start each k at
        # the previous optimum; this flag says whether it worked.
        regressed = bool(sweep and rss > sweep[-1]["rss"] * (1 + 1e-9))
        if regressed:
            log(f"k={k} ({ranked[k - 1]}): rss {rss:.6g} EXCEEDS the k={k - 1} "
                f"value {sweep[-1]['rss']:.6g}; the larger search did not "
                f"converge, and its row is evidence about the optimiser")
        # Exactly flat is the other half of the same defect. Freeing a parameter
        # cannot RAISE the objective, so a stall is indistinguishable from "no
        # information here" by the objective alone -- and the criterion happily
        # reads it as the latter. Flagged per row; the run of them is what
        # `stalled_from` reports.
        stalled = bool(sweep and abs(rss - sweep[-1]["rss"])
                       <= STALL_TOLERANCE * max(abs(rss), 1e-300))
        if stalled:
            log(f"k={k} ({ranked[k - 1]}): rss unchanged from k={k - 1}; "
                f"freeing it bought nothing, which is either no information or "
                f"a search that could not move -- check the fit's derivative "
                f"verdict before reading it as the first")
        sweep.append({"k": k, "added": ranked[k - 1], "estimated": list(subset),
                      "rss": float(rss), "n_points": float(n_pts),
                      "cached": bool(cached), "search_regressed": regressed,
                      "search_stalled": stalled})
        log(f"k={k} ({ranked[k - 1]}): rss {rss:.6g}"
            + (" [cached]" if cached else ""))
    if not sweep:
        raise ValueError(
            "every refit in the sweep failed; there is no evidence to select "
            f"on ({len(failed)} failures recorded)")

    # The reference objective. Wu's criterion measures every subset against the
    # full fit; where the full fit is not attainable the paper sanctions the
    # largest attainable one. Either way the reference is floored by the best
    # value the sweep itself found -- a ratio against a reference the study
    # undercut is not a ratio (the same discipline profile.py applies, and for
    # the same measured reason).
    best_seen = min(row["rss"] for row in sweep)
    top = max(sweep, key=lambda row: row["k"])
    if rss_full is not None:
        reference, source = float(rss_full), "full-fit"
    else:
        reference, source = top["rss"], f"sweep-k={top['k']}"
    moved = 0.0
    if best_seen < reference:
        moved = (reference - best_seen) / reference
        reference, source = best_seen, f"{source}+best-seen"

    n_obs = float(n) if n is not None else float(top["n_points"])
    count = float(n_eff) if n_eff is not None else n_obs
    dof = max(count - p, 1.0)
    s2 = reference / dof

    # The k = limit row is the reference itself whenever the reference came
    # from the sweep, so its r_C is zero by construction rather than by
    # evidence. At k = p that is the correct "no simplification" baseline
    # (r_CC = 0, which is what the argmin compares against). At a truncated
    # k_max it is an artifact, and including it would make the truncation look
    # like a finding.
    truncated = limit < p and rss_full is None

    rows = []
    for row in sweep:
        k = row["k"]
        gap = p - k
        r_c = 0.0 if gap <= 0 else ((row["rss"] - reference) / gap) / s2
        r_ckub = max(r_c - 1.0, 2.0 * r_c / (gap + 2))
        r_cc = (gap / count) * (r_ckub - 1.0)
        rows.append({**row, "r_c": float(r_c), "r_ckub": float(r_ckub),
                     "r_cc": float(r_cc),
                     "in_argmin": not (truncated and k == limit)})

    degenerate = all(r["r_c"] <= DEGENERATE_RATIO for r in rows)
    if degenerate:
        log("every subset reproduces the reference objective exactly: either "
            "no parameter matters, or the nominals came from the full fit and "
            "the bias term is identically zero")

    # The tail stall: the smallest k from which the objective never moves again.
    # Read from the end so an isolated flat row mid-sweep -- which happens on a
    # genuinely uninformative parameter -- is not mistaken for a stalled search.
    stalled_from = None
    for row in reversed(sweep):
        if row.get("search_stalled"):
            stalled_from = int(row["k"])
        else:
            break
    if stalled_from is not None:
        log(f"the objective stops moving at k={stalled_from} and never moves "
            f"again ({sum(1 for r in sweep if r['k'] >= stalled_from)} rows). "
            f"Every r_C above it is zero by construction, so the criterion's "
            f"choice there is a statement about the search, not the data.")

    candidates = [r for r in rows if r["in_argmin"]]
    if not candidates:                       # only the truncated row survived
        candidates = rows
    chosen = min(candidates, key=lambda r: r["r_cc"])
    k_star = int(chosen["k"])
    estimated = ranked[:k_star]
    fixed = {name: nominal_values.get(name)
             for name in ranked[k_star:] + list(ranking.unrankable)}

    if fixed:
        held = ", ".join(
            f"{name}" + ("" if fixed[name] is None else f" = {fixed[name]:.4g}")
            for name in fixed)
        statement = (
            f"{k_star} of {len(ranking.names)} parameters are estimated; "
            f"{held} held at nominal values. Every interval reported from this "
            f"fit is CONDITIONAL on them: subset-selection intervals do not "
            f"account for the uncertainty in the fixed parameters "
            f"(Wu, McAuley & Harris 2011; Straznicky et al. 2025).")
    else:
        statement = (
            f"All {k_star} parameters are estimated: no simplification lowers "
            f"the expected prediction error, so no interval here is "
            f"conditional on a held value.")

    return SelectionResult(
        ranking=ranking, k_star=k_star, estimated=estimated, fixed=fixed,
        rows=rows, rss_reference=float(reference), rss_source=source,
        reference_moved=float(moved), n=n_obs,
        n_eff_used=None if n_eff is None else float(n_eff),
        conditional_statement=statement, failed=failed,
        degenerate_nominals=bool(degenerate),
        stalled_from=stalled_from)
