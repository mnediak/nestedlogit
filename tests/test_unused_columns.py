"""Columns that the model does not use can hold anything."""
import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS, TRAVEL_PARAMS

NESTS = {"pub": ["train", "bus"]}
PARAMS = {**TRAVEL_PARAMS, "pub": 0.6}


@pytest.fixture
def noted(travel):
    """Text and dates before, between and after the useful columns."""
    travel.insert(0, "id", [f"p{i}" for i in range(len(travel))])
    travel.insert(4, "date", pd.Timestamp("2026-01-05"))
    travel["note"] = None
    travel["region"] = pd.Categorical(["north", "south"] * 105)
    return travel


@pytest.mark.parametrize("max_rows", [None, 50])
def test_same_results_with_unused_columns(travel, max_rows):
    want = make_model(travel, NESTS, TRAVEL_COEFS).fit(ipopt_options=QUIET)
    want.use_fit_null(ipopt_options=QUIET)
    travel.insert(0, "id", "a")
    travel.insert(4, "date", pd.Timestamp("2026-01-05"))
    data = nl.data.SimpleModelData(travel, max_rows=max_rows)
    model = nl.NestedLogitModel(data, MODES, NESTS, {}, TRAVEL_COEFS)
    got = model.fit(ipopt_options=QUIET)
    got.use_fit_null(ipopt_options=QUIET)
    assert model.data.max_rows == data.max_rows
    np.testing.assert_allclose(got.params, want.params, rtol=1e-6)
    np.testing.assert_allclose(got.bse, want.bse, rtol=1e-6)
    assert got.llnull == pytest.approx(want.llnull)


def test_prediction_and_simulation(noted):
    model = make_model(noted, NESTS, TRAVEL_COEFS)
    probs = model.predict(PARAMS, noted)
    assert list(probs.columns) == MODES
    endog = model.generate_endog(np.random.default_rng(1), PARAMS, noted)
    np.testing.assert_array_equal(endog.sum(axis=1), 1)


def test_user_data_are_not_changed(noted):
    before = noted.copy()
    data = nl.data.SimpleModelData(noted)
    nl.NestedLogitModel(data, MODES, NESTS, {}, TRAVEL_COEFS)
    pd.testing.assert_frame_equal(noted, before)
    assert list(data.columns) == list(before.columns)


@pytest.mark.parametrize("use", ["estimate", "predict"])
def test_text_in_a_column_that_is_used(travel, use):
    model = make_model(travel, NESTS, TRAVEL_COEFS)
    travel = travel.astype({"gc_bus": object, "ttme_car": object})
    travel.loc[3, "gc_bus"] = "n/a"
    travel.loc[5, "ttme_car"] = "ten"
    with pytest.raises(ValueError) as error:
        if use == "estimate":
            make_model(travel, NESTS, TRAVEL_COEFS)
        else:
            model.predict(PARAMS, travel)
    text = str(error.value)
    assert "Column 'gc_bus' must be numbers" in text and "'n/a'" in text
    assert "Column 'ttme_car' must be numbers" in text and "'ten'" in text
    assert "'gc_air'" not in text


def test_missing_column_message_lists_unused_ones(noted):
    coefs = {**TRAVEL_COEFS, "b": {"regoin": ["bus"]}}
    with pytest.raises(ValueError, match="did you mean 'region'"):
        make_model(noted, NESTS, coefs)
