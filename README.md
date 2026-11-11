# tcat-fit

tcat-fit: fit a specified microkinetic model to concentration traces and mint the fit with its uncertainty ensemble.

A **tool spoke**: one CLI, `tcat-fit`, implementing the declared tool `tcat-fit` in [`tcat-tool-standard`](https://github.com/TransientCatalysis/tcat-tool-standard). Its identity is `tcat-fit@<version>+<digest8>` -- the contract version plus a digest of this package's source and its declared libraries -- and `tcat-fit --version` prints it, which is what a campaign record pins.

## Install

```bash
pip install "git+https://github.com/TransientCatalysis/tcat-data-standard.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-tool-standard.git@main"   # private: token
pip install "git+https://github.com/TransientCatalysis/tcat-kinetics.git@main"
pip install -e ".[fit,dev]"
```

```bash
tcat-fit --version
tcat-conform tcat-fit --as tcat-fit   # the gate
```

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
