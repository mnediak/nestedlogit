"""Results can be saved and read back, and models copied."""
import copy
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

DEEP = {"pub": ["train", "bus"], "ground": ["pub", "car"]}


def fit(df, nests=DEEP, **kwargs):
    model = make_model(df, nests, TRAVEL_COEFS, **kwargs)
    result = model.fit(ipopt_options=QUIET, enforce_nest_order=False)
    result.use_fit_null(ipopt_options=QUIET)
    return result


def assert_works_the_same(got, want, df):
    assert got.summary() == want.summary()
    np.testing.assert_array_equal(got.params, want.params)
    np.testing.assert_array_equal(got.cov_params, want.cov_params)
    assert got.model.loglike(got.params) == want.llf
    np.testing.assert_array_equal(
        got.model.hessian(got.params), want.model.hessian(want.params)
    )
    pd.testing.assert_frame_equal(
        got.model.predict(got.params, df), want.model.predict(want.params, df)
    )
    again = got.model.fit(ipopt_options=QUIET, enforce_nest_order=False)
    np.testing.assert_allclose(again.params, want.params)


@pytest.mark.parametrize("used", [False, True])
@pytest.mark.filterwarnings("ignore:'pub' is held")
def test_result_after_pickle(travel, used):
    want = fit(travel)
    if used:
        want.model.predict(want.params, travel)
    got = pickle.loads(pickle.dumps(want))
    assert_works_the_same(got, want, travel)
    # the original still works
    assert want.model.loglike(want.params) == want.llf


@pytest.mark.filterwarnings("ignore:'pub' is held")
def test_deep_copy(travel):
    want = fit(travel)
    assert_works_the_same(copy.deepcopy(want), want, travel)


def test_model_before_fitting(travel):
    model = make_model(travel, DEEP, TRAVEL_COEFS)
    got = pickle.loads(pickle.dumps(model))
    start = model.default_start_params
    assert got.loglike(start) == model.loglike(start)


def test_indexed_data(travel):
    choice = travel[MODES].to_numpy().argmax(axis=1)
    data = nl.data.IndexedModelData(
        {"c": choice, "x": np.arange(210)},
        {
            "c": pd.DataFrame(np.eye(4), columns=MODES),
            "x": travel.drop(columns=MODES),
        },
        max_rows=50,
    )
    got = pickle.loads(pickle.dumps(data))
    np.testing.assert_array_equal(got.get_data(20, 70), data.get_data(20, 70))


@pytest.mark.filterwarnings("ignore:.*can't determine its lambda")
def test_warnings_are_not_repeated(travel):
    model = make_model(travel, {"solo": ["air"]}, TRAVEL_COEFS)
    saved = pickle.dumps(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pickle.loads(saved)


def test_working_memory_is_not_saved(travel):
    data = nl.data.SimpleModelData(travel, max_rows=100_000)
    size = len(pickle.dumps(data))
    assert size < 2 * travel.to_numpy().nbytes


def test_read_in_a_new_session(travel, tmp_path):
    result = fit(travel, {"pub": ["train", "bus"]})
    path = tmp_path / "result.pkl"
    path.write_bytes(pickle.dumps(result))
    code = (
        "import pickle, sys\n"
        "r = pickle.load(open(sys.argv[1], 'rb'))\n"
        "print(repr(float(r.model.loglike(r.params))))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        cwd=Path(__file__).parent.parent,
        capture_output=True,
        text=True,
        check=True,
    )
    assert float(out.stdout) == result.llf


@pytest.mark.filterwarnings("ignore:'pub' is held")
def test_nothing_made_during_use_is_saved(travel):
    model = make_model(travel, DEEP, TRAVEL_COEFS)
    size = len(pickle.dumps(model))
    model.fit(ipopt_options=QUIET, enforce_nest_order=False)
    model.predict(model.default_start_params, travel)
    assert len(pickle.dumps(model)) < size + 500
