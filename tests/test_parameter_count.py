"""AIC, BIC and degrees of freedom count what the data determine."""
import numpy as np
import pytest
import scipy.stats

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

PUB = {"pub": ["train", "bus"]}
FLY = {"fly": ["air", "car"]}
DEEP = {"pub": ["train", "bus"], "ground": ["pub", "car"]}
NO_GC = {k: v for k, v in TRAVEL_COEFS.items() if k != "gc"}
ALL_CONSTANTS = {**TRAVEL_COEFS, "a_car": {None: ["car"]}}

pytestmark = pytest.mark.filterwarnings(
    "ignore:The data do not determine",
    "ignore:.*is held at",
    "ignore:.*is binding",
    "ignore:.*can't determine its lambda",
)


def fit(df, nests, coefs=TRAVEL_COEFS, **kwargs):
    result = make_model(df, nests, coefs).fit(ipopt_options=QUIET, **kwargs)
    result.use_fit_null(ipopt_options=QUIET)
    return result


def assert_same_statistics(result, want):
    """Two ways to write the same model must give the same statistics."""
    assert result.num_estimated == want.num_estimated == want.num_params
    assert result.df_resid == want.df_resid
    for name in ("llf", "aic", "bic", "llr"):
        assert getattr(result, name) == pytest.approx(
            getattr(want, name), abs=1e-4
        )
    assert result.llr_pvalue == pytest.approx(
        want.llr_pvalue, rel=1e-3, abs=0
    )


def test_usual_model_is_unchanged(travel):
    result = fit(travel, PUB)
    assert result.num_estimated == result.num_params == 6
    assert result.aic == pytest.approx(12 - 2 * result.llf)
    assert result.bic == pytest.approx(6 * np.log(210) - 2 * result.llf)
    assert result.df_resid == 204
    want = scipy.stats.chi2.sf(result.llr, 3)
    assert result.llr_pvalue == pytest.approx(want, abs=0)
    assert "degrees of freedom count" not in result.summary()


def test_coefficient_fixed_at_zero(travel):
    result = fit(travel, {}, lbx={"gc": 0}, ubx={"gc": 0})
    assert_same_statistics(result, fit(travel, {}, NO_GC))


def test_lambda_fixed_at_one(travel):
    result = fit(travel, PUB, lbx={"pub": 1}, ubx={"pub": 1})
    assert_same_statistics(result, fit(travel, {}))


@pytest.mark.parametrize(
    "nests, coefs",
    [
        ({}, ALL_CONSTANTS),
        ({}, {**TRAVEL_COEFS, "gc2": TRAVEL_COEFS["gc"]}),
        ({"solo": ["air"]}, TRAVEL_COEFS),
    ],
    ids=["constant for every alternative", "repeated", "nest of one"],
)
def test_undetermined_parameters(travel, nests, coefs):
    result = fit(travel, nests, coefs)
    assert result.num_params == 6
    assert_same_statistics(result, fit(travel, {}))


def test_fixing_one_of_the_constants(travel):
    """Also when its value is not 0: only the differences matter."""
    result = fit(
        travel, {}, ALL_CONSTANTS, lbx={"a_car": 2}, ubx={"a_car": 2}
    )
    assert_same_statistics(result, fit(travel, {}))


def test_alternative_that_nobody_chose(travel):
    df = travel[travel["bus"] == 0].reset_index(drop=True)
    result = fit(df, {})
    assert result.num_params == 5 and result.num_estimated == 4
    want = scipy.stats.chi2.sf(result.llr, 2)
    assert result.llr_pvalue == pytest.approx(want, abs=0)


@pytest.mark.parametrize(
    "nests, kwargs",
    [
        (FLY, {}),
        (DEEP, {}),
        ({}, {"ubx": {"gc": -0.02}}),
    ],
    ids=["lambda at 1", "tied", "coefficient"],
)
def test_parameters_stopped_by_a_bound_count(travel, nests, kwargs):
    """The data chose to stop there, so this is not the same as fixing."""
    result = fit(travel, nests, **kwargs)
    assert result.at_bound or result.tied
    assert result.num_estimated == result.num_params


@pytest.mark.parametrize(
    "nests, value",
    [({}, {"gc": -0.02}), (PUB, {"pub": 0.5})],
)
def test_no_p_value_if_bounds_exclude_the_null_model(travel, nests, value):
    result = fit(travel, nests, lbx=value, ubx=value)
    assert not result.null_is_nested and np.isnan(result.llr_pvalue)
    assert "does not apply" in result.summary()


def test_no_p_value_if_a_needed_constant_is_fixed(travel):
    result = fit(travel, {}, lbx={"a_bus": 1}, ubx={"a_bus": 1})
    assert np.isnan(result.llr_pvalue)


def test_every_parameter_is_fixed(travel):
    values = {"gc": -0.02, "pub": 0.8}
    coefs = {"gc": {"gc_" + m: [m] for m in MODES}}
    result = fit(travel, PUB, coefs, lbx=values, ubx=values)
    assert result.num_estimated == 0 and result.df_resid == 210
    assert result.aic == result.bic == pytest.approx(-2 * result.llf)


def test_summary_says_what_is_counted(travel):
    result = fit(travel, {}, ALL_CONSTANTS)
    lines = [" ".join(s.split()) for s in result.summary().split("\n")]
    assert "Parameters: 5 of 6" in lines and result.df_resid == 205
    assert "count 5 of the 6 parameters" in lines[-1]
