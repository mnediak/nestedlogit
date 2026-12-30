"""Prediction and simulation: columns matched by name, and usable inputs."""
import numpy as np
import pandas as pd
import pytest

from helpers import make_model
from reference import (
    MODES, TRAVEL_COEFS, TRAVEL_PARAMS, reference_probs, travel_utilities,
)

NESTS = {"pub": ["train", "bus"]}
PARAMS = {**TRAVEL_PARAMS, "pub": 0.6}


@pytest.fixture
def model(travel):
    return make_model(travel, NESTS, TRAVEL_COEFS)


@pytest.fixture
def want(travel):
    V = travel_utilities(travel, TRAVEL_PARAMS)
    probs = reference_probs(V, NESTS, {"pub": 0.6})
    return np.column_stack([probs[m] for m in MODES])


def simulate(model, exog, seed=1, **kwargs):
    return model.generate_endog(
        np.random.default_rng(seed), PARAMS, exog, **kwargs
    )


@pytest.mark.parametrize(
    "arrange",
    [
        lambda df, names: df[names],
        lambda df, names: df[names[::-1]],
        lambda df, names: df[sorted(names)],
        lambda df, names: df,
        lambda df, names: {n: df[n].to_numpy() for n in names[::-1]},
        lambda df, names: df[names].to_numpy(),
        lambda df, names: df[names].to_numpy().tolist(),
    ],
    ids=["same", "reversed", "sorted", "all", "dict", "array", "list"],
)
def test_predict_does_not_depend_on_column_order(
    travel, model, want, arrange
):
    probs = model.predict(PARAMS, arrange(travel, model.exog_names))
    np.testing.assert_allclose(probs[MODES], want, atol=1e-10)


def test_missing_column_is_named(travel, model):
    with pytest.raises(ValueError, match=r"no column named \['gc_bus'\]"):
        model.predict(PARAMS, travel.drop(columns="gc_bus"))


def test_repeated_column_is_an_error(travel, model):
    twice = pd.concat([travel, travel[["gc_bus"]]], axis=1)
    with pytest.raises(ValueError, match="more than one column named"):
        model.predict(PARAMS, twice)


def test_unused_repeated_column_is_ignored(travel, model, want):
    twice = pd.concat([travel, travel[["hinc"]]], axis=1)
    np.testing.assert_allclose(
        model.predict(PARAMS, twice)[MODES], want, atol=1e-10
    )


def test_array_of_the_wrong_width_is_an_error(travel, model):
    with pytest.raises(ValueError, match=r"5 column\(s\).*needs 8"):
        model.predict(PARAMS, travel[model.exog_names[:5]].to_numpy())


def test_column_used_twice_is_needed_once(travel):
    coefs = {**TRAVEL_COEFS, "gc_extra": {"gc_bus": ["bus"]}}
    model = make_model(travel, NESTS, coefs)
    assert len(model.exog_names) == len(set(model.exog_names)) == 8
    params = {**PARAMS, "gc_extra": 0.01}
    by_name = model.predict(params, travel)
    by_order = model.predict(params, travel[model.exog_names].to_numpy())
    pd.testing.assert_frame_equal(by_name, by_order)


def test_one_row(travel, model, want):
    probs = model.predict(PARAMS, travel.iloc[[7]])
    np.testing.assert_allclose(probs[MODES], want[[7]], atol=1e-10)
    assert simulate(model, travel.iloc[[7]]).to_numpy().sum() == 1


@pytest.mark.parametrize(
    "counts", [3, [3] * 210, np.full((210, 1), 3), pd.Series([3] * 210)]
)
def test_forms_of_total_counts(travel, model, want, counts):
    mean = model.predict(PARAMS, travel, total_counts=counts)
    np.testing.assert_allclose(mean[MODES], 3 * want, atol=1e-9)
    endog = simulate(model, travel, total_counts=counts)
    assert (endog.sum(axis=1) == 3).all()


def test_wrong_number_of_total_counts_is_an_error(travel, model):
    with pytest.raises(ValueError, match="2 values but exog has 210"):
        model.predict(PARAMS, travel, total_counts=[1, 2])


def test_simulate_one_choice_per_row_by_default(travel, model):
    endog = simulate(model, travel)
    assert sorted(endog.columns) == sorted(MODES)
    assert (endog.sum(axis=1) == 1).all()
    pd.testing.assert_frame_equal(endog, simulate(model, travel))


def test_simulate_leaves_its_inputs_alone(travel, model):
    counts = np.full(210, 5)
    before = travel.copy()
    simulate(model, travel, total_counts=counts)
    assert (counts == 5).all()
    pd.testing.assert_frame_equal(travel, before)


def test_simulated_shares_match_the_formula(travel, model, want):
    n = 100_000
    endog = simulate(model, travel[model.exog_names[::-1]], total_counts=n)
    # 5 standard errors at the worst case, a probability of one half
    np.testing.assert_allclose(
        endog[MODES] / n, want, atol=5 * np.sqrt(0.25 / n)
    )


@pytest.mark.parametrize("mode", MODES)
def test_unavailable_alternatives_are_never_simulated(travel, mode):
    travel["ok"] = (travel[mode] > 0).astype(float)
    model = make_model(
        travel, NESTS, TRAVEL_COEFS, availability_vars={mode: "ok"}
    )
    endog = simulate(model, travel, total_counts=10**9)
    assert (endog.loc[travel["ok"] == 0, mode] == 0).all()
    assert (endog.sum(axis=1) == 10**9).all()


def test_rows_that_cannot_be_simulated_are_reported(travel, model):
    travel["gc_air"] = travel["gc_air"].astype(float)
    travel.loc[4, "gc_air"] = np.nan
    with pytest.raises(ValueError, match=r"1 row\(s\), first row 4"):
        simulate(model, travel)


@pytest.mark.parametrize("bad", [-1, 1.5, np.nan])
def test_total_counts_must_be_whole_numbers(travel, model, bad):
    with pytest.raises(ValueError, match="whole numbers"):
        simulate(model, travel, total_counts=bad)
