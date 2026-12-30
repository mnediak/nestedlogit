"""Values that are used as they are must include every parameter."""
import numpy as np
import pandas as pd
import pytest

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS, TRAVEL_PARAMS

NESTS = {"pub": ["train", "bus"]}
PARAMS = {**TRAVEL_PARAMS, "pub": 0.6}


@pytest.fixture
def model(travel):
    return make_model(travel, NESTS, TRAVEL_COEFS)


def uses(model, travel):
    """Everything that takes parameter values, apart from fit."""
    return {
        "predict": lambda p: model.predict(p, travel),
        "simulate": lambda p: model.generate_endog(
            np.random.default_rng(1), p, travel
        ),
        "loglike": model.loglike,
        "score": model.score,
        "hessian": model.hessian,
        "information": model.information,
    }


USES = ["predict", "simulate", "loglike", "score", "hessian", "information"]


@pytest.mark.parametrize("use", USES)
@pytest.mark.parametrize("kind", [dict, pd.Series])
def test_missing_parameters_are_named(travel, model, use, kind):
    partial = {k: v for k, v in PARAMS.items() if k not in ("a_bus", "pub")}
    with pytest.raises(ValueError, match=r"parameter\(s\) \['a_bus', 'pub'\]"):
        uses(model, travel)[use](kind(partial))


@pytest.mark.parametrize("use", USES)
def test_complete_parameters_in_any_form(travel, model, use):
    run = uses(model, travel)[use]
    want = run(np.array([PARAMS[name] for name in model.param_names]))
    backwards = dict(reversed(PARAMS.items()))
    for params in (backwards, pd.Series(backwards)):
        np.testing.assert_array_equal(run(params), want)


def test_misspelt_name_is_reported_first(travel, model):
    params = {("a_buss" if k == "a_bus" else k): v for k, v in PARAMS.items()}
    with pytest.raises(ValueError, match="did you mean 'a_bus'"):
        model.predict(params, travel)


def test_fit_still_fills_in_start_values_and_bounds(travel, model):
    want = model.fit(ipopt_options=QUIET)
    got = model.fit({"gc": -0.01}, {"pub": 0.2}, {"pub": 1.0}, QUIET)
    np.testing.assert_allclose(got.params, want.params, rtol=1e-4)
    by_result = model.predict(got.params, travel)
    by_name = model.predict(model.params_dict(got.params), travel)
    pd.testing.assert_frame_equal(by_result, by_name)


@pytest.mark.parametrize("value", [0.0, -0.5, np.nan])
@pytest.mark.parametrize("use", ["predict", "simulate"])
@pytest.mark.parametrize("as_array", [False, True])
def test_nest_parameter_must_be_positive(travel, model, value, use, as_array):
    params = {**PARAMS, "pub": value}
    if as_array:
        params = np.array([params[name] for name in model.param_names])
    with pytest.raises(ValueError, match="'pub' must be above 0, but is"):
        uses(model, travel)[use](params)


def test_nest_parameter_above_one_is_allowed(travel, model):
    """fit can return it, if the user widens the bounds."""
    probs = model.predict({**PARAMS, "pub": 1.4}, travel)
    np.testing.assert_allclose(probs[MODES].sum(axis=1), 1.0)


def test_coefficients_can_be_negative_or_zero(travel):
    model = make_model(travel, {}, {"gc": TRAVEL_COEFS["gc"]})
    for value in (-1.0, 0.0):
        probs = model.predict({"gc": value}, travel)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)
