"""The likelihood and its derivatives are sums over the rows of the data."""
import shutil
import sys
import tracemalloc

import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}
GCC = {
    "jit": True,
    "compiler": "shell",
    "jit_options": {"compiler": "gcc", "flags": ["-O1"]},
}


def values(model, params):
    return [model.loglike(params), model.score(params), model.hessian(params)]


def by_row(model, params, center=0.0):
    """The same three, with CasADi called for one row at a time."""
    f, g, h, lower = model._loglike_casadi_funcs
    rows = model.data.get_data(0, model.nobs) - center
    k = model.num_params
    total = [np.zeros(1), np.zeros(k), np.zeros(h.numel_out(0))]
    for row in rows:
        for out, func in zip(total, (f, g, h)):
            out += func(params, row).toarray().ravel()
    hessian = np.zeros((k, k))
    i, j = lower.get_triplet()
    hessian[i, j] = hessian[j, i] = total[2]
    return [total[0][0], total[1], hessian]


def by_block(model, params, center=0.0):
    """The same sums as by_row, with CasADi called once for many rows."""
    size = model.data.max_rows
    total = [0.0, 0.0, 0.0]
    for start in range(0, model.nobs, size):
        stop = min(start + size, model.nobs)
        rows = model.data.get_data(start, stop) - center
        for i, func in enumerate(model._loglike_casadi_funcs[:3]):
            total[i] += func(params, rows.T).toarray().sum(axis=1)
    return total


def assert_same(got, want):
    for a, b in zip(got, want):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)


def some_params(model):
    return model.default_start_params - 0.01 * np.arange(model.num_params)


# around the 32 rows that are added at a time
@pytest.mark.parametrize("nrows", [1, 31, 32, 33, 64, 210])
@pytest.mark.parametrize("max_rows", [None, 1, 32, 50])
def test_every_row_counts_once(travel, nrows, max_rows):
    data = nl.data.SimpleModelData(travel.iloc[:nrows], max_rows=max_rows)
    model = nl.NestedLogitModel(data, MODES, NESTS, {}, TRAVEL_COEFS)
    whole = make_model(travel.iloc[:nrows], NESTS, TRAVEL_COEFS)
    params = some_params(model)
    assert_same(values(model, params), by_row(whole, params))


@pytest.mark.parametrize("max_rows", [None, 50, 200])
@pytest.mark.parametrize("copies", [1, 7])
def test_every_digit_is_the_same(travel, max_rows, copies):
    """
    Ipopt can stop somewhere else if only the last digit changes, so the rows
    must be added in the order that NumPy uses.
    """
    df = pd.concat([travel] * copies, ignore_index=True)
    data = nl.data.SimpleModelData(df, max_rows=max_rows)
    model = nl.NestedLogitModel(data, MODES, NESTS, {}, TRAVEL_COEFS)
    params = some_params(model)
    f, g, h = by_block(model, params)
    assert model.loglike(params) == f[0]
    np.testing.assert_array_equal(model.score(params), g)
    lower = model.hessian(params, sparse_out=True, tril=True)
    np.testing.assert_array_equal(lower.data, h)


def test_center_is_subtracted_from_every_row(travel):
    model = make_model(travel, NESTS, TRAVEL_COEFS)
    center = np.zeros(model.data.shape[1])
    center[model.data_name_to_i["gc_air"]] = 100.0
    params = some_params(model)
    got = model.hessian(params, center=center)
    assert_same([got], by_row(model, params, center)[2:])
    assert not np.allclose(got, model.hessian(params))


def test_whole_number_parameters(travel):
    model = make_model(travel, NESTS, TRAVEL_COEFS)
    whole = np.zeros(model.num_params, dtype=int)
    whole[-1] = 1
    assert_same(values(model, whole), values(model, whole.astype(float)))


def test_score_is_written_to_out(travel):
    model = make_model(travel, NESTS, TRAVEL_COEFS)
    params = some_params(model)
    for shape in [(model.num_params,), (model.num_params, 1)]:
        out = np.full(shape, 7.0)
        model.score(params, out)
        np.testing.assert_array_equal(out.ravel(), model.score(params))


class OtherData(nl.data.SimpleModelData):
    """Data that are not stored row by row, as a subclass may return them."""

    kind = "columns"

    def get_data(self, start, stop):
        rows = super().get_data(start, stop)
        if self.kind == "columns":
            return np.asfortranarray(rows)
        if self.kind == "gaps":
            return np.repeat(rows, 2, axis=1)[:, ::2]
        return rows.astype(np.float32)

    def subdata(self, colnames):
        part = super().subdata(colnames)
        other = OtherData(part.data, part.max_rows)
        other.kind = self.kind
        return other


@pytest.mark.parametrize("kind", ["columns", "gaps", "float32"])
def test_data_stored_in_another_way(travel, kind):
    data = OtherData(travel, max_rows=50)
    data.kind = kind
    model = nl.NestedLogitModel(data, MODES, NESTS, {}, TRAVEL_COEFS)
    want = make_model(travel, NESTS, TRAVEL_COEFS)
    params = some_params(model)
    assert_same(values(model, params), values(want, params))


def test_coefficient_without_alternatives(travel):
    """Its derivatives are zero, and must not move the others."""
    unused = {"none": {"hinc": []}}
    model = make_model(travel, NESTS, {**unused, **TRAVEL_COEFS})
    want = make_model(travel, NESTS, TRAVEL_COEFS)
    params = some_params(want)
    f, g, h = values(want, params)
    got = values(model, np.append(0.5, params))
    assert_same(got, [f, np.append(0.0, g), np.pad(h, ((1, 0), (1, 0)))])


def test_models_do_not_share_functions(travel):
    first = make_model(travel, NESTS, TRAVEL_COEFS)
    second = make_model(travel, {}, {"gc": TRAVEL_COEFS["gc"]})
    p, q = some_params(first), some_params(second)
    want = by_row(first, p), by_row(second, q)
    for _ in range(2):
        assert_same(values(first, p), want[0])
        assert_same(values(second, q), want[1])


def test_results_are_not_copied_many_times(travel):
    """Copying the Hessian of every row used to take most of the time."""
    coefs = {
        **{f"a_{m}": {None: [m]} for m in MODES[1:]},
        **{f"gc_{m}": {f"gc_{m}": [m]} for m in MODES},
        **{f"ttme_{m}": {f"ttme_{m}": [m]} for m in MODES[:3]},
        **{f"inc_{m}": {"hinc": [m]} for m in MODES[1:]},
    }
    large = pd.concat([travel] * 50, ignore_index=True)
    model = make_model(large, NESTS, coefs)
    params = some_params(model)
    lower = model.hessian(params, sparse_out=True, tril=True)
    tracemalloc.start()
    try:
        model.hessian(params)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # the results of all rows, once as written and once as added up
    assert peak < 3 * 8 * model.nobs * lower.nnz


@pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("gcc"), reason="needs gcc"
)
def test_compiled_code(travel, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # CasADi writes its files here
    want = make_model(travel, NESTS, TRAVEL_COEFS)
    model = make_model(travel, NESTS, TRAVEL_COEFS, casadi_function_opts=GCC)
    params = some_params(want)
    assert_same(values(model, params), values(want, params))
    a = model.fit(ipopt_options=QUIET)
    b = want.fit(ipopt_options=QUIET)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-5)
    np.testing.assert_allclose(a.bse, b.bse, rtol=1e-5)
