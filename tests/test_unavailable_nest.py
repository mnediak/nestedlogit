"""Rows where every alternative in a nest is unavailable."""
import numpy as np
import pytest
import scipy.optimize

import nestedlogit as nl

from helpers import QUIET, make_model, predict
from reference import (
    MODES, TRAVEL_COEFS, TRAVEL_PARAMS, reference_loglike, reference_probs,
    travel_utilities,
)

NESTS = {"pub": ["train", "bus"]}
DEEP = {"pub": ["train", "bus"], "ground": ["pub", "car"]}
AVAIL = {m: "av_" + m for m in MODES}


@pytest.fixture
def limited(travel):
    """Train and bus are unavailable to every other air or car traveller."""
    for m in MODES:
        travel["av_" + m] = 1.0
    flyers = travel.index[(travel["air"] + travel["car"]) > 0][::2]
    travel.loc[flyers, ["av_train", "av_bus"]] = 0.0
    return travel


def availability(df):
    return {m: df["av_" + m].to_numpy() for m in MODES}


def limited_model(df, nests=NESTS):
    return make_model(df, nests, TRAVEL_COEFS, availability_vars=AVAIL)


@pytest.mark.parametrize(
    "nests, lam",
    [(NESTS, {"pub": 0.6}), (DEEP, {"pub": 0.4, "ground": 0.7})],
)
def test_probabilities_and_loglike(limited, nests, lam):
    if nests is DEEP:  # also empty the outer nest in some rows
        rows = limited.index[
            (limited["air"] > 0) & (limited["av_train"] == 0)
        ]
        limited.loc[rows, "av_car"] = 0.0
    params = {**TRAVEL_PARAMS, **lam}
    want = reference_probs(
        travel_utilities(limited), nests, lam, availability(limited)
    )
    model = limited_model(limited, nests)
    got = predict(model, limited, params)
    np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=1e-10)
    for m in MODES:
        np.testing.assert_allclose(got[m], want[m], atol=1e-10)
    assert (got["train"][limited["av_train"] == 0] == 0).all()
    assert model.loglike(params) == pytest.approx(
        reference_loglike(want, limited), abs=1e-7
    )


def test_derivatives_are_finite_and_correct(limited):
    model = limited_model(limited)
    x = model.params_arr({**TRAVEL_PARAMS, "pub": 0.6})
    step = 1e-6
    unit = np.eye(len(x))
    score = [
        (model.loglike(x + step * e) - model.loglike(x - step * e))
        / (2 * step)
        for e in unit
    ]
    hessian = [
        (model.score(x + step * e) - model.score(x - step * e)) / (2 * step)
        for e in unit
    ]
    # assert_allclose treats NaN as equal to NaN, so check this first
    assert np.isfinite(model.score(x)).all()
    assert np.isfinite(model.hessian(x)).all()
    np.testing.assert_allclose(model.score(x), score, rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(model.hessian(x), hessian, rtol=1e-4, atol=1e-1)


def test_fit_matches_independent_optimizer(limited):
    model = limited_model(limited)
    result = model.fit(ipopt_options=QUIET)

    def negative_loglike(x):
        p = dict(zip(["a_air", "a_train", "a_bus", "gc", "ttme"], x))
        probs = reference_probs(
            travel_utilities(limited, p), NESTS, {"pub": x[5]},
            availability(limited),
        )
        return -reference_loglike(probs, limited)

    best = scipy.optimize.minimize(
        negative_loglike,
        [4.0, 4.0, 3.0, -0.01, -0.08, 0.8],
        method="L-BFGS-B",
        bounds=[(None, None)] * 5 + [(0.1, 1.0)],
        options={"maxiter": 2000, "ftol": 1e-13},
    )
    assert np.isfinite(result.bse).all()
    assert result.llf == pytest.approx(-best.fun, abs=1e-3)


def test_nothing_available_is_an_error(limited):
    limited.loc[[7, 9], list(AVAIL.values())] = 0.0
    with pytest.raises(ValueError, match=r"No alternative.*row 7 .*2 row"):
        limited_model(limited)


def test_row_number_is_right_when_data_are_read_in_chunks(limited):
    limited.loc[107, list(AVAIL.values())] = 0.0
    data = nl.data.SimpleModelData(limited, max_rows=50)
    with pytest.raises(ValueError, match="row 107 "):
        nl.NestedLogitModel(
            data, MODES, coefficients=TRAVEL_COEFS, availability_vars=AVAIL
        )


def test_predict_gives_nan_when_nothing_is_available(limited):
    model = limited_model(limited)
    empty = limited.head(3).copy()
    empty.loc[1, list(AVAIL.values())] = 0.0
    got = predict(model, empty, {**TRAVEL_PARAMS, "pub": 0.6})
    assert got.iloc[1].isna().all()
    np.testing.assert_allclose(got.iloc[[0, 2]].sum(axis=1), 1.0)


def test_large_utilities_do_not_overflow(limited):
    params = {**TRAVEL_PARAMS, "a_air": 2000.0, "pub": 0.5}
    got = predict(limited_model(limited), limited, params)
    np.testing.assert_allclose(got["air"], 1.0)
