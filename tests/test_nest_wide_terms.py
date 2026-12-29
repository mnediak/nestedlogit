"""A coefficient on a nest means the same term on each of its members."""
import numpy as np
import pytest

from helpers import QUIET, make_model, predict
from reference import (
    MODES, TRAVEL_COEFS, TRAVEL_PARAMS, reference_loglike, reference_probs,
    travel_utilities,
)

NESTS = {"pub": ["train", "bus"]}
H = -0.03


@pytest.mark.parametrize("target", [["pub"], ["train", "bus"]])
def test_probabilities_and_loglike(travel, target):
    model = make_model(travel, NESTS, {**TRAVEL_COEFS, "h": {"hinc": target}})
    params = {**TRAVEL_PARAMS, "h": H, "pub": 0.6}
    V = travel_utilities(travel)
    for m in ["train", "bus"]:
        V[m] = V[m] + H * travel["hinc"].to_numpy()
    want = reference_probs(V, NESTS, {"pub": 0.6})

    got = predict(model, travel, params)
    np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=1e-10)
    for m in MODES:
        np.testing.assert_allclose(got[m], want[m], atol=1e-10)
    assert model.loglike(params) == pytest.approx(
        reference_loglike(want, travel), abs=1e-7
    )


def test_nest_wide_constant(travel):
    coefs = {k: v for k, v in TRAVEL_COEFS.items() if k != "a_train"}
    coefs["a_pub"] = {None: ["pub"]}
    params = {**TRAVEL_PARAMS, "a_bus": -1.0, "a_pub": 4.0, "pub": 0.6}
    del params["a_train"]
    V = travel_utilities(
        travel, {**TRAVEL_PARAMS, "a_train": 4.0, "a_bus": 3.0}
    )
    want = reference_probs(V, NESTS, {"pub": 0.6})
    got = predict(make_model(travel, NESTS, coefs), travel, params)
    for m in MODES:
        np.testing.assert_allclose(got[m], want[m], atol=1e-10)


def test_overlapping_members_are_counted_once(travel):
    params = {**TRAVEL_PARAMS, "h": H, "pub": 0.6}
    once = make_model(travel, NESTS, {**TRAVEL_COEFS, "h": {"hinc": ["pub"]}})
    twice = make_model(
        travel, NESTS, {**TRAVEL_COEFS, "h": {"hinc": ["pub", "train"]}}
    )
    assert twice.loglike(params) == pytest.approx(once.loglike(params))


def test_fit_matches_equivalent_specification(travel):
    """Income on {train, bus} is income on {air, car} with the sign flipped."""
    nest_wide = make_model(
        travel, NESTS, {**TRAVEL_COEFS, "h": {"hinc": ["pub"]}}
    ).fit(ipopt_options=QUIET)
    equivalent = make_model(
        travel, NESTS, {**TRAVEL_COEFS, "h": {"hinc": ["air", "car"]}}
    ).fit(ipopt_options=QUIET)
    assert nest_wide.llf == pytest.approx(-190.7792, abs=1e-3)
    assert nest_wide.llf == pytest.approx(equivalent.llf, abs=1e-6)
    a = nest_wide.model.params_dict(nest_wide.params)
    b = equivalent.model.params_dict(equivalent.params)
    assert a["h"] == pytest.approx(-b["h"], abs=1e-4)
    assert a["pub"] == pytest.approx(b["pub"], abs=1e-3)
