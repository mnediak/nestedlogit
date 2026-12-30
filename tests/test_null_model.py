"""The null model and its likelihood-ratio test."""
import numpy as np
import pytest
import scipy.stats

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

COST = {"gc": TRAVEL_COEFS["gc"]}


def constants(*names):
    return {"a_" + m: {None: [m]} for m in names}


def fit_with_null(model):
    result = model.fit(ipopt_options=QUIET)
    result.use_fit_null(ipopt_options=QUIET)
    return result


def shares_loglike(df):
    """The constants-only log-likelihood when everyone can choose freely."""
    n = df[MODES].to_numpy(dtype=float).sum(axis=0)
    n = n[n > 0]
    return (n * np.log(n / n.sum())).sum()


@pytest.mark.parametrize("never", MODES)
def test_alternative_that_is_never_available(travel, never):
    df = travel[travel[never] == 0].reset_index(drop=True)
    df["offered"] = 0.0
    kept = [m for m in MODES if m != never]
    coefs = {**COST, **constants(*kept[1:])}
    result = fit_with_null(
        make_model(df, {}, coefs, availability_vars={never: "offered"})
    )
    assert result.null_results.num_params == 2
    assert np.isfinite(result.null_results.bse).all()
    assert result.llnull == pytest.approx(shares_loglike(df), abs=1e-5)
    want = scipy.stats.chi2.sf(2 * (result.llf - result.llnull), 1)
    assert result.llr_pvalue == pytest.approx(want)


def test_usual_null_model_is_unchanged(travel):
    result = fit_with_null(
        make_model(travel, {"pub": ["train", "bus"]}, TRAVEL_COEFS)
    )
    assert result.llnull == pytest.approx(shares_loglike(travel), abs=1e-5)
    want = scipy.stats.chi2.sf(2 * (result.llf - result.llnull), 3)
    assert result.llr_pvalue == pytest.approx(want)
    assert "does not apply" not in result.summary()


@pytest.mark.parametrize(
    "coefs, nested",
    [
        (constants("train", "bus", "car"), True),
        (constants("air", "train", "car"), True),
        ({"x": {None: ["train", "bus"]}, **constants("bus", "car")}, True),
        ({"x": {None: ["train", "bus"]}, **constants("car")}, False),
        (constants("train", "bus"), False),
        ({}, False),
        ({"m": {None: ["car"], "gc_car": ["car"]},
          **constants("train", "bus")}, False),
        ({"b_" + m: {"one": [m]} for m in MODES[1:]}, True),
        ({"b_" + m: {"hinc": [m]} for m in MODES[1:]}, False),
    ],
    ids=[
        "usual", "other base", "combined", "too few", "one missing",
        "none", "tied to a variable", "column of ones", "income",
    ],
)
def test_when_the_null_model_is_nested(travel, coefs, nested):
    travel["one"] = 1.0
    model = make_model(travel, {}, {**COST, **coefs})
    assert model.null_is_nested() is nested


def test_column_that_varies_only_between_chunks(travel):
    """Each chunk has a single value, but the whole column does not."""
    travel["half"] = (np.arange(210) >= 105).astype(float)
    data = nl.data.SimpleModelData(travel, max_rows=105)
    coefs = {"b_" + m: {"half": [m]} for m in MODES[1:]}
    model = nl.NestedLogitModel(data, MODES, coefficients=coefs)
    assert not model.null_is_nested()


def test_no_p_value_if_the_null_model_is_not_nested(travel):
    """Four coefficients against three constants: a p-value would look fine."""
    coefs = {"gc_" + m: {"gc_" + m: [m]} for m in MODES}
    result = fit_with_null(make_model(travel, {}, coefs))
    assert np.isnan(result.llr_pvalue)
    assert result.llnull == pytest.approx(shares_loglike(travel), abs=1e-5)
    summary = " ".join(result.summary().split())
    assert "LLR p-value: n/a" in summary
    assert "the likelihood-ratio test does not apply" in summary


def test_model_with_only_constants(travel):
    """The model equals its null model, so there is nothing to test."""
    result = fit_with_null(
        make_model(travel, {}, constants("train", "bus", "car"))
    )
    assert result.llr == pytest.approx(0, abs=1e-6)
    assert np.isnan(result.llr_pvalue)
    assert "LLR p-value: n/a" in " ".join(result.summary().split())
