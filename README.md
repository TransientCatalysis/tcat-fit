# tcat-fit

tcat-fit: fit a specified microkinetic model to concentration traces and mint the fit with its uncertainty ensemble.

A **tool spoke**: one CLI, `tcat-fit`, implementing the declared tool `tcat-fit` in [`tcat-tool-standard`](https://github.com/TransientCatalysis/tcat-tool-standard). Its identity is `tcat-fit@<version>+<digest8>` -- the contract version plus a digest of this package's source and its declared libraries -- and `tcat-fit --version` prints it, which is what a campaign record pins.

## Install

```bash
pip install "git+https://github.com/TransientCatalysis/tcat-data-standard.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-tool-standard.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-kinetics.git@main"   # [adaptive] for kvaerno5-diffrax
pip install -e ".[fit,dev]"
pip install "git+https://github.com/jkitchin/discopt-mkm"
```

```bash
tcat-fit --version
tcat-conform tcat-fit --as tcat-fit   # the gate
```

## Inputs, in order

| position | what | notes |
|---|---|---|
| 0 | a `model-spec` artifact (`tcat-spec`) | WHAT is fitted. Its `reactor` and `thermodynamics` blocks select the path below. |
| 1.. | concentration `dataset` artifacts | one per run; the observed product channel and the driving channels |
| any one of 1.. | a seed: a prior fit artifact, or a `tcat-reduce` artifact carrying `parent-seed.json` | optional; routed by document kind, at most one |

## Paths, and which parameters each reads

The specification picks the path; a parameter the path does not read is **refused by
name** (a hashed parameter nothing reads would mint a new id for an unchanged
computation). Every path reads `model` (`microkinetic`), `method` (`laplace`), `dt`,
`multistart`, `max_nfev`, `censoring` and `weighting`.

| path (spec blocks) | `solver` (default first) | also reads |
|---|---|---|
| per-temperature, gradientless (neither) | `sdirk2-damped-20x40`, `sdirk2-gated-20x40`, `backward-euler-damped-20x20`; experimental `kvaerno3-diffrax-rtol1e-3` | `scale`, `start_time`, `end_time`, `jitter_probe` |
| per-temperature, simultaneous (neither) | experimental `collocation-simultaneous` | `scale`, `element_s`, `ncp`, `window_s`, `nlp_backend`, `jitter_probe` |
| joint across temperature (`thermodynamics`) | as the gradientless path, marching only | `scale`, `start`, `start_time`, `end_time`, `jitter_probe` (`censoring=ignore` only) |
| bed, per temperature (`reactor`) | `backward-euler-damped`, `kvaerno5-diffrax`, `plugin:<name>`; experimental `collocation-simultaneous` | `channels`, `start_time`, `end_time`; `bed_start` under `backward-euler-damped`; `rtol` under `kvaerno5-diffrax`; `element_s`, `ncp`, `window_s` under collocation |
| joint bed (`reactor` + `thermodynamics`) | `backward-euler-damped`, `kvaerno5-diffrax`, `plugin:<name>` | `channels`, `start`, `start_time`, `end_time`; `bed_start` under `backward-euler-damped`; `rtol` under `kvaerno5-diffrax` |

**The bed's closures** come from the specification's `reactor` block. A specification that
names no `outlet` gets the conservative `convective` closure (the reference's `psu` closure,
which drops the last cell's outflow, has to be named). A specification that names no
`velocity` gets `psu-variable`, which reproduces the reference model's velocity treatment:
the superficial velocity rises with the injector pulse and each species is convected by the
expansion gradient. `velocity: frozen` (velocity held at its feed value) is the alternative.
Both fields are hashed through the specification.

Refused by name: `backward-euler-damped-6x6` (retired; kept in the library so what was
minted under it stays reproducible), `linear-cn-damped` and `qss-gas-damped` (reserved
names, no longer implemented). For bed numbers to quote use `kvaerno5-diffrax`: the
fixed-step bed is first order in `dt`.

**Bed solvers from other packages** (0.4.0, contract 0.12.0). An installed package offers
a bed solver through the entry-point group `tcat_fit.axial_solvers`:

```toml
[project.entry-points."tcat_fit.axial_solvers"]
coox-inventory = "my_adapter.solvers:compile_inventory"
```

and a fit selects it with `--param solver=plugin:coox-inventory`. The entry point names a
compiler with the built-in signature, `compiler(mech, bed, grid, operators, *, velocity,
rate_basis) -> (integrate, outlet)`; `integrate` returns `(gas, theta, worst)` and `outlet`
carries `outlet.all`. The value is hashed and reported as
`plugin:<name>@<version>+<digest8>`: the digest is the tool identity's normalised-source
digest over the plugin's package plus any import packages it lists in a `tcat_libraries`
attribute on the compiler, so different code is a different artifact. Passing a pinned
spelling back refuses when the installed code does not match it. Writing into
`axial_fit.AXIAL_SOLVERS` directly is internal and mints under a bare name; use the entry
point. `solver_plugins.py` has the full contract.

**Every start is gated** on the integrator's certificate on every path: the winner is the
minimum over starts whose trajectory solves the model, and a fit with none is refused,
naming what to try. Starts are the seed (if any) followed by draws within one decade of
the centre in log10 space, clipped to the box; the report's `starts` block records the
rule and how many starts were tried, refused and failed.

**The site-count scale** (gradientless paths) relates a per-site rate to the measured
product fraction: `scale=fitted` (default) fits it in a box centred on the record's
physical value -- catalyst mass x site density / total flow, read from
`protocol.base_conditions` -- when the record states one; `scale=physical` holds it there;
`scale=<number>` holds that log10 value. On the bed the record's site density supplies it.

**A constant is identifiable** when it was estimated (not held), its 95% half-width is
under 0.5 decades, and the rise test did not refuse its interval (`beyond_linearization`).
Under `scale=fitted` the runs other than the anchor HOLD the anchor's fitted scale, and
that value is an estimate: their identifiable flags are read on the half-width with its
variance propagated (the anchor's interval when the anchor identified the scale, else the
variance of a uniform distribution over the box it searched). A constant that is narrow
only at the held value -- one the observable carries as a product with the scale -- is
recorded in `conditional_on` and not counted; `held_scale` carries the marginal widths
and each constant's sensitivity to the held value (-1 for `k2` on the example: the data
fixes `k2 * scale`), while `log10_k_stderr` stays the conditional one. A scale held as a stated assumption
(`physical`, a number) propagates nothing.

## A worked command, on the synthetic example

With [`tcat-data-synth-coox`](https://github.com/TransientCatalysis/tcat-data-synth-coox)
and [`tcat-campaign-synth-coox`](https://github.com/TransientCatalysis/tcat-campaign-synth-coox)
cloned beside this repository (simulated data; nothing measured):

```bash
STORE=~/tcat-stores/demo
SPEC=$(tcat-spec --spec ../tcat-campaign-synth-coox/specs/model-spec-co-ox-3step-lh.json --store $STORE)
CONC=$(tcat-ingest --manifest ../tcat-data-synth-coox/manifests/synth-coox-460k-a.json \
                   --converter csv --store $STORE)
tcat-fit --in $SPEC --in $CONC --multistart 4 --store $STORE
```

The artifact holds `ensemble.json` (Laplace draws from the full covariance, inside the
parameters' boxes, with every parameter that is held, at a bound, refused, or beyond the
linearisation fixed at its estimate and marked `sampled: false`),
`report.json` (per run: constants, intervals, certificate, start tally, scale policy,
identifiability) and `model.json`.

## Where it came from

Extracted on 2026-09-09 from the project's first campaign repository, a CO-oxidation
study that is private because it analyses unpublished data. The axial-bed path fits the
port of Penn State's MATLAB reactor model in `tcat-kinetics`, and the mechanism treatment
follows J. Kitchin's reference fit.

## Contract

`tcat-tool-standard/CONTRACT.md` is normative. Versioning: the `version` in `pyproject.toml` and
`src/tcat_fit/__init__.py` is the **contract** version -- bump it only when the invocable
surface changes; a code change re-hashes on its own through the digest. Re-run
`tcat-spoke fingerprint` in any commit touching `src/`.

MIT. Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration.
