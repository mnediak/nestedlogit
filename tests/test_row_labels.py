"""Predictions and simulated choices keep the row labels of their input."""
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
    """Probabilities with the labels of travel."""
    V = travel_utilities(travel, TRAVEL_PARAMS)
    probs = reference_probs(V, NESTS, {"pub": 0.6})
    return pd.DataFrame(probs, index=travel.index)[MODES]


def simulate(model, exog, **kwargs):
    return model.generate_endog(
        np.random.default_rng(1), PARAMS, exog, **kwargs
    )


@pytest.mark.parametrize(
    "arrange",
    [
        lambda df: df.sort_values("gc_car"),
        lambda df: df[df["hinc"] > 50],
        lambda df: df.iloc[::-1],
    ],
    ids=["sorted", "filtered", "reversed"],
)
def test_predictions_can_be_added_to_a_table(travel, model, want, arrange):
    table = arrange(travel)
    table = table.assign(p_car=model.predict(PARAMS, table)["car"])
    np.testing.assert_allclose(table["p_car"], want["car"][table.index])


@pytest.mark.parametrize("which", ["mean", "var"])
def test_labels_are_kept(travel, model, which):
    labels = [f"p{i}" for i in range(210)]
    table = travel.set_index(pd.Index(labels, name="id"))
    got = model.predict(PARAMS, table, which=which)
    pd.testing.assert_index_equal(got.index, table.index)
    np.testing.assert_array_equal(
        got, model.predict(PARAMS, travel, which=which)
    )


def test_repeated_and_multiple_labels(travel, model):
    for index in (
        pd.Index([1, 1, 2]),
        pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)]),
    ):
        table = travel.iloc[:3].set_axis(index)
        probs = model.predict(PARAMS, table)
        pd.testing.assert_index_equal(probs.index, index)


def test_dict_of_series_keeps_labels(travel, model):
    table = travel.iloc[::-1]
    exog = {name: table[name] for name in model.exog_names}
    pd.testing.assert_frame_equal(
        model.predict(PARAMS, exog), model.predict(PARAMS, table)
    )


def test_arrays_are_numbered_from_zero(travel, model):
    exog = travel.sort_values("gc_car")[model.exog_names].to_numpy()
    counts = pd.Series(1, index=range(5, 215))
    for got in (
        model.predict(PARAMS, exog, total_counts=counts),
        simulate(model, exog, total_counts=counts),
    ):
        assert got.index.tolist() == list(range(210))


def test_simulated_choices_fit_their_table(travel, model):
    """The simulated choices and the table go back into a model together."""
    table = travel.sort_values("gc_car")
    endog = simulate(model, table, total_counts=20)
    pd.testing.assert_index_equal(endog.index, table.index)
    exog = table.drop(columns=MODES)
    by_label = make_model((endog, exog), NESTS, TRAVEL_COEFS)
    by_position = make_model(
        pd.DataFrame(
            np.hstack([endog, exog]), columns=[*endog.columns, *exog.columns]
        ),
        NESTS,
        TRAVEL_COEFS,
    )
    assert by_label.loglike(PARAMS) == pytest.approx(
        by_position.loglike(PARAMS), abs=1e-8
    )


def test_total_counts_with_the_same_labels(travel, model):
    table = travel.sort_values("gc_car").assign(n=range(210))
    mean = model.predict(PARAMS, table, total_counts=table["n"])
    np.testing.assert_allclose(mean.sum(axis=1), table["n"])
    endog = simulate(model, table, total_counts=table["n"])
    assert (endog.sum(axis=1) == table["n"]).all()


@pytest.mark.parametrize("use", ["predict", "simulate"])
def test_total_counts_with_other_labels(travel, model, use):
    table = travel.sort_values("gc_car")
    counts = pd.Series(range(210))

    def run(model, exog, **kwargs):
        if use == "predict":
            return model.predict(PARAMS, exog, **kwargs)
        return simulate(model, exog, **kwargs)

    with pytest.raises(ValueError, match="different row labels"):
        run(model, table, total_counts=counts)
    with pytest.raises(ValueError, match="different row labels"):
        run(model, dict(table.items()), total_counts=counts)
    got = run(model, table, total_counts=counts.to_numpy())
    np.testing.assert_allclose(got.sum(axis=1), counts)
