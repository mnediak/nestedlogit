"""Tests of nested against ordinary logit: a lambda of 1, not 0."""
import warnings

import numpy as np
import pytest
import scipy.stats

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

GROUND = {"ground": ["train", "bus", "car"]}
FLY = {"fly": ["air", "car"]}
DEEP = {"pub": ["train", "bus"], "ground": ["pub", "car"]}


def fit(df, nests, coefs=TRAVEL_COEFS, nest_params={}, **kwargs):
    model = make_model(df, nests, coefs, nest_params=nest_params)
    return model.fit(ipopt_options=QUIET, **kwargs)


def test_z_compares_lambda_with_one(travel):
    result = fit(travel, GROUND)
    p, se = result.params, result.bse
    np.testing.assert_allclose(result.tvalues[:-1], p[:-1] / se[:-1])
    assert result.tvalues[-1] == pytest.approx((p[-1] - 1) / se[-1])
    assert result.tvalues[-1] == pytest.approx(-3.614, abs=0.001)
    want = 2 * scipy.stats.norm.sf(np.abs(result.tvalues))
    np.testing.assert_allclose(result.pvalues, want)


def test_p_value_agrees_with_the_interval(travel):
    """1 is inside the 95% interval exactly when P>|z| is above 0.05."""
    for nests in (GROUND, {"pub": ["train", "bus"]}):
        result = fit(travel, nests)
        lo, hi = result.conf_int()[-1]
        assert (lo < 1 < hi) == (result.pvalues[-1] > 0.05)


def test_likelihood_ratio_against_ordinary_logit(travel):
    result = fit(travel, GROUND)
    result.use_nest_test(QUIET)
    logit = fit(travel, {})
    assert result.no_nest_results.llf == pytest.approx(logit.llf, abs=1e-6)
    np.testing.assert_allclose(
        result.no_nest_results.bse[:-1], logit.bse, rtol=1e-5
    )
    assert result.nest_llr == pytest.approx(2 * (result.llf - logit.llf))
    assert result.nest_llr_df == 1
    want = scipy.stats.chi2.sf(result.nest_llr, 1)
    assert result.nest_llr_pvalue == pytest.approx(want)
    assert result.nest_llr_pvalue == pytest.approx(0.00591, abs=1e-5)


@pytest.mark.filterwarnings("ignore:.*is binding")
@pytest.mark.parametrize(
    "nests, nest_params, df",
    [
        ({"pub": ["train", "bus"], "priv": ["air", "car"]}, {}, 2),
        (DEEP, {}, 2),
        (DEEP, {"lam": ["pub", "ground"]}, 1),
    ],
    ids=["two nests", "nest in nest", "shared lambda"],
)
def test_one_degree_of_freedom_per_lambda(travel, nests, nest_params, df):
    upper = {name: 5 for name in nests if name == "priv"}
    result = fit(travel, nests, nest_params=nest_params, ubx=upper)
    result.use_nest_test(QUIET)
    assert result.nest_llr_df == df
    assert result.no_nest_results.llf == pytest.approx(
        fit(travel, {}).llf, abs=1e-6
    )


@pytest.mark.filterwarnings("ignore:.*has no siblings")
def test_undetermined_and_fixed_lambdas_do_not_count(travel):
    nests = {"solo": ["air"], **DEEP}
    fixed = {"ground": 1}
    with pytest.warns(UserWarning, match="do not determine.*solo"):
        result = fit(travel, nests, lbx=fixed, ubx=fixed)
    result.use_nest_test(QUIET)
    assert result.nest_llr_df == 1


def test_lambda_at_one_gives_no_evidence_for_the_nest(travel):
    with pytest.warns(UserWarning, match="'fly' is held at 1"):
        result = fit(travel, FLY)
    result.use_nest_test(QUIET)
    assert result.nest_llr == pytest.approx(0, abs=1e-6)
    assert result.nest_llr_pvalue == pytest.approx(1, abs=1e-3)


def test_bounds_of_the_fit_are_kept(travel):
    """Both models must have the same limit on gc."""
    with pytest.warns(UserWarning, match="'gc' is held at"):
        result = fit(travel, GROUND, ubx={"gc": -0.02})
        result.use_nest_test(QUIET)
        logit = fit(travel, {}, ubx={"gc": -0.02})
    assert result.no_nest_results.llf == pytest.approx(logit.llf, abs=1e-6)


@pytest.mark.parametrize(
    "nests, kwargs, message",
    [
        ({}, {}, "no nests"),
        (GROUND, {"ubx": {"ground": 0.9}}, "could not be 1"),
        (GROUND, {"lbx": {"ground": 0.5}, "ubx": {"ground": 0.5}},
         "could not be 1"),
        (GROUND, {"lbx": {"ground": 1}, "ubx": {"ground": 1}},
         "determine no nest parameter"),
    ],
)
def test_when_there_is_nothing_to_test(travel, nests, kwargs, message):
    result = fit(travel, nests, **kwargs)
    with pytest.raises(ValueError, match=message):
        result.use_nest_test(QUIET)


def test_no_p_value_without_convergence(travel):
    with pytest.warns(UserWarning, match="did not converge"):
        result = fit(travel, GROUND, start_params={"gc": -0.1})
        result.use_nest_test({**QUIET, "max_iter": 1})
    assert np.isnan(result.nest_llr_pvalue)
    assert "Nest LLR p-value: n/a" in " ".join(result.summary().split())


def test_summary_explains_the_tests(travel):
    result = fit(travel, GROUND)
    text = " ".join(result.summary().split())
    assert "test nest parameters against 1 (no nesting)" in text
    assert "Call use_nest_test" in text
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result.use_nest_test(QUIET)
    text = " ".join(result.summary().split())
    assert "LL-No Nests: -199.98 Nest LLR p-value: 0.005910" in text
    assert "Call use_nest_test" not in text
    logit = fit(travel, {}).summary()
    assert "against 1" not in logit and "use_nest_test" not in logit


def test_model_with_nests_but_no_coefficients(travel):
    result = fit(travel, {"pub": ["train", "bus"]}, coefs={})
    result.use_nest_test(QUIET)
    assert result.no_nest_results.llf == pytest.approx(-210 * np.log(4))
