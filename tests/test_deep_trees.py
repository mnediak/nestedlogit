"""Trees with a nest inside another nest."""
import numpy as np
import pytest

from helpers import QUIET, make_model, predict
from reference import (
    MODES, TRAVEL_COEFS, TRAVEL_PARAMS, reference_loglike, reference_probs,
    travel_utilities,
)

NESTS = {"pub": ["train", "bus"], "ground": ["pub", "car"]}
OUTER_FIRST = {"ground": ["pub", "car"], "pub": ["train", "bus"]}
LAM = {"pub": 0.4, "ground": 0.7}


@pytest.mark.parametrize("nests", [NESTS, OUTER_FIRST])
@pytest.mark.parametrize("target", ["pub", "ground"])
def test_three_levels_match_reference(travel, nests, target):
    model = make_model(
        travel, nests, {**TRAVEL_COEFS, "h": {"hinc": [target]}}
    )
    members = ["train", "bus"] + (["car"] if target == "ground" else [])
    V = travel_utilities(travel)
    for m in members:
        V[m] = V[m] - 0.03 * travel["hinc"].to_numpy()
    want = reference_probs(V, nests, LAM)
    params = {**TRAVEL_PARAMS, "h": -0.03, **LAM}
    got = predict(model, travel, params)
    for m in MODES:
        np.testing.assert_allclose(got[m], want[m], atol=1e-10)
    assert model.loglike(params) == pytest.approx(
        reference_loglike(want, travel), abs=1e-7
    )


def test_four_levels_match_reference(travel):
    nests = {"a": ["train", "bus"], "b": ["a", "car"], "c": ["b", "air"]}
    lam = {"a": 0.3, "b": 0.5, "c": 0.8}
    with pytest.warns(UserWarning, match="can't determine its lambda"):
        model = make_model(travel, nests, TRAVEL_COEFS)
    want = reference_probs(travel_utilities(travel), nests, lam)
    got = predict(model, travel, {**TRAVEL_PARAMS, **lam})
    for m in MODES:
        np.testing.assert_allclose(got[m], want[m], atol=1e-10)


def test_equal_lambdas_collapse_to_two_levels(travel):
    flat = {"ground": ["train", "bus", "car"]}
    deep = make_model(travel, NESTS, TRAVEL_COEFS)
    two = make_model(travel, flat, TRAVEL_COEFS)
    assert deep.loglike(
        {**TRAVEL_PARAMS, "pub": 0.6, "ground": 0.6}
    ) == pytest.approx(two.loglike({**TRAVEL_PARAMS, "ground": 0.6}))


COEFS = {**TRAVEL_COEFS, "h_air": {"hinc": ["air"]}}


def test_fit_keeps_inner_lambda_below_outer(travel):
    """
    Unconstrained, this model gives pub 0.537 > ground 0.511. Constrained,
    the two are equal, which is the two-level ground nest (-194.9439).
    """
    model = make_model(travel, NESTS, COEFS)
    with pytest.warns(UserWarning, match="'pub' <= 'ground' is binding"):
        result = model.fit(ipopt_options=QUIET)
    p = model.params_dict(result.params)
    assert p["pub"] <= p["ground"] + 1e-6
    assert result.llf == pytest.approx(-194.9439, abs=1e-3)


def test_constraint_can_be_switched_off(travel):
    model = make_model(travel, NESTS, COEFS)
    result = model.fit(ipopt_options=QUIET, enforce_nest_order=False)
    p = model.params_dict(result.params)
    assert p["pub"] > p["ground"]
    assert result.llf == pytest.approx(-194.9236, abs=1e-3)


def test_shared_lambda_needs_no_constraint(travel):
    model = make_model(
        travel, NESTS, COEFS, nest_params={"lam": ["pub", "ground"]}
    )
    assert model.nest_order_pairs() == []
    result = model.fit(ipopt_options=QUIET)
    assert result.llf == pytest.approx(-194.9439, abs=1e-3)


@pytest.mark.parametrize(
    "nests, message",
    [
        ({"x": ["y", "train"], "y": ["x", "bus"]}, "cycle"),
        ({"x": ["x", "train"]}, "cycle"),
        ({"x": ["train", "bus"], "y": ["bus", "car"]}, "multiple nests"),
        ({"i": ["train", "bus"], "x": ["i", "car"], "y": ["i", "air"]},
         "multiple nests"),
        ({"x": ["train", "tram"]}, "not found"),
    ],
)
def test_invalid_trees_are_rejected(travel, nests, message):
    with pytest.raises(ValueError, match=message):
        make_model(travel, nests, TRAVEL_COEFS)
