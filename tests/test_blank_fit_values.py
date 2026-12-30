"""Blank start values and bounds stop the fit with the parameter's name."""
import numpy as np
import pytest

from helpers import QUIET, make_model
from reference import TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}


@pytest.fixture
def model(travel):
    return make_model(travel, NESTS, TRAVEL_COEFS)


@pytest.mark.parametrize(
    "argument, value, message",
    [
        ("start_params", np.nan, "The start value of 'gc' is blank"),
        ("start_params", None, "The start value of 'gc' is blank"),
        ("lbx", np.nan, "The lower bound of 'gc' is blank"),
        ("ubx", None, "The upper bound of 'gc' is blank"),
    ],
)
@pytest.mark.parametrize("as_array", [False, True])
def test_blank_value_is_named(model, argument, value, message, as_array):
    values = {"gc": value}
    if as_array:
        default = {
            "start_params": model.default_start_params,
            "lbx": model.default_lbx,
            "ubx": model.default_ubx,
        }[argument]
        values = model.params_arr(values, default)
    with pytest.raises(ValueError, match=message):
        model.fit(**{argument: values}, ipopt_options=QUIET)


def test_every_problem_is_listed(model):
    with pytest.raises(ValueError) as error:
        model.fit({"gc": np.nan}, {"pub": np.nan}, {"ttme": np.nan}, QUIET)
    text = str(error.value)
    for part in ("start value of 'gc'", "bound of 'pub'", "bound of 'ttme'"):
        assert part in text


def test_test_against_no_nests_checks_too(model):
    with pytest.raises(ValueError, match="start value of 'gc'"):
        model.fit_no_nests({"gc": np.nan}, ipopt_options=QUIET)


def test_no_bound_is_still_allowed(model):
    want = model.fit(ipopt_options=QUIET)
    got = model.fit(
        lbx={"gc": -np.inf}, ubx={"gc": np.inf}, ipopt_options=QUIET
    )
    np.testing.assert_allclose(got.params, want.params)
