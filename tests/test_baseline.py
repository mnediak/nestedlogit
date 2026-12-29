"""Behaviour that is already right and must stay right."""
import numpy as np
import pytest

from helpers import QUIET, make_model, predict
from reference import (
    MODES, TRAVEL_COEFS, TRAVEL_PARAMS, reference_loglike, reference_probs,
    travel_utilities,
)


# Log-likelihoods estimated independently with Biogeme 3.3.6.
@pytest.mark.parametrize(
    "nests, expected",
    [
        ({}, -199.1284),
        ({"pub": ["train", "bus"]}, -198.7292),
        ({"ground": ["train", "bus", "car"]}, -194.9439),
    ],
)
def test_travel_loglike_matches_biogeme(travel, nests, expected):
    coefs = {**TRAVEL_COEFS, "h_air": {"hinc": ["air"]}}
    result = make_model(travel, nests, coefs).fit(ipopt_options=QUIET)
    assert result.llf == pytest.approx(expected, abs=1e-3)


def test_two_level_matches_reference(travel):
    nests = {"pub": ["train", "bus"]}
    model = make_model(travel, nests, TRAVEL_COEFS)
    params = {**TRAVEL_PARAMS, "pub": 0.6}
    want = reference_probs(travel_utilities(travel), nests, {"pub": 0.6})
    got = predict(model, travel, params)
    for m in MODES:
        np.testing.assert_allclose(got[m], want[m], atol=1e-10)
    assert model.loglike(params) == pytest.approx(
        reference_loglike(want, travel), abs=1e-7
    )


def test_score_matches_finite_differences(travel):
    model = make_model(travel, {"pub": ["train", "bus"]}, TRAVEL_COEFS)
    x = model.params_arr({**TRAVEL_PARAMS, "pub": 0.6})
    step = 1e-6
    numeric = [
        (model.loglike(x + step * e) - model.loglike(x - step * e))
        / (2 * step)
        for e in np.eye(len(x))
    ]
    np.testing.assert_allclose(model.score(x), numeric, rtol=1e-5, atol=1e-3)
