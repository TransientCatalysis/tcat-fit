"""A censoring treatment is applied where it is accepted, and refused where it is not.

tcat-fit#33: both joint fitters hashed, recorded and logged `censoring=one_sided`
as applied while their residual has no censoring branch, so the value moved the
artifact id and nothing else. And at a zero floor no treatment differs from
`ignore` (a prediction cannot fall below zero), so the warning must point at the
pre-clamp data instead.
"""

from __future__ import annotations

import inspect

import pytest

from tcat_fit import cli
from tcat_tool.sdk.contract import ToolError


class _Ctx:
    def __init__(self):
        self.lines = []
        self.parameters = {}

    def log(self, line):
        self.lines.append(line)


def test_one_sided_is_refused_on_a_joint_fit():
    with pytest.raises(ToolError, match="no censoring branch"):
        cli._check_censoring("one_sided", {"kind": "tst-detailed-balance"})


def test_ignore_is_accepted_on_a_joint_fit_and_anything_on_a_per_run_fit():
    cli._check_censoring("ignore", {"kind": "tst-detailed-balance"})
    cli._check_censoring("one_sided", None)


def test_the_refusal_comes_before_any_run_logs_a_treatment():
    """The check gates only if it runs before `_report_censoring` says 'applied'."""
    source = inspect.getsource(cli._fit)
    assert source.index("_check_censoring(censoring, thermo_block)") \
        < source.index("_report_censoring(ctx, document, censoring)")
    assert source.index("thermo_block = ") < source.index("_check_censoring(")


def _document(bound):
    return {"dataset_id": "conc-x",
            "channels": {"co2_frac": {"censoring": {
                "kind": "clamp", "lower_bound": bound, "fraction_censored": 0.184}}}}


def test_a_zero_floor_warning_points_at_preserve_not_one_sided():
    ctx = _Ctx()
    cli._report_censoring(ctx, _document(0), "ignore")
    (line,) = ctx.lines
    assert "floor_policy=preserve" in line
    assert "Pass censoring=one_sided" not in line


def test_a_floor_above_zero_still_advises_one_sided():
    ctx = _Ctx()
    cli._report_censoring(ctx, _document(1e-4), "ignore")
    (line,) = ctx.lines
    assert "Pass censoring=one_sided" in line
