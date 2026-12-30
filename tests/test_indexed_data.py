import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}


def split(df):
    """
    travel_data as three tables: the four possible choices, the travellers,
    and the trips in reverse order.
    """
    trips = [c for c in df if c.startswith(("gc_", "ttme_"))]
    rows = np.arange(len(df))
    inds = pd.DataFrame(
        {
            "choice": df[MODES].to_numpy().argmax(axis=1),
            "person": rows,
            "trip": rows[::-1],
        }
    )
    tables = {
        "choice": pd.DataFrame(np.eye(4), columns=MODES),
        "person": df[["hinc"]],
        "trip": df[trips].iloc[::-1],
    }
    return inds, tables


def indexed(df, **kwargs):
    return nl.data.IndexedModelData(*split(df), **kwargs)


def small(positions, **kwargs):
    tables = {"t": pd.DataFrame({"a": [1.0, 2.0, 3.0]})}
    return nl.data.IndexedModelData({"t": positions}, tables, **kwargs)


def test_rows_are_looked_up(travel):
    data = indexed(travel)
    assert data.nobs == 210 and data.shape == (210, travel.shape[1])
    np.testing.assert_array_equal(
        data.get_data(20, 30), travel[data.columns].iloc[20:30]
    )


@pytest.mark.parametrize("max_rows", [None, 50])
def test_same_results_as_simple_data(travel, max_rows):
    want = make_model(travel, NESTS, TRAVEL_COEFS).fit(ipopt_options=QUIET)
    want.use_fit_null(ipopt_options=QUIET)
    model = nl.NestedLogitModel(
        indexed(travel, max_rows=max_rows),
        MODES,
        nests=NESTS,
        coefficients=TRAVEL_COEFS,
    )
    result = model.fit(ipopt_options=QUIET)
    result.use_fit_null(ipopt_options=QUIET)
    np.testing.assert_allclose(result.params, want.params, rtol=1e-5)
    np.testing.assert_allclose(result.bse, want.bse, rtol=1e-5)
    assert result.llf == pytest.approx(want.llf, abs=1e-8)
    assert result.bic == pytest.approx(want.bic, abs=1e-8)
    assert result.llnull == pytest.approx(want.llnull, abs=1e-8)


def test_products_described_once():
    """Two alternatives that take their prices from the same list."""
    prices = pd.DataFrame({"price": [1.0, 2.0, 4.0]})
    bitgen = np.random.default_rng(3)
    inds = pd.DataFrame(bitgen.integers(3, size=(60, 3)), columns=list("abc"))
    inds["c"] %= 2
    tables = {
        "a": prices.add_prefix("a_"),
        "b": prices.add_prefix("b_"),
        "c": pd.DataFrame({"a": [1, 0], "b": [0, 1]}),
    }
    flat = pd.DataFrame(
        {
            "a_price": prices["price"].to_numpy()[inds["a"]],
            "b_price": prices["price"].to_numpy()[inds["b"]],
            "a": 1 - inds["c"],
            "b": inds["c"],
        }
    )
    coefs = {"price": {"a_price": ["a"], "b_price": ["b"]}}
    values = [
        nl.NestedLogitModel(data, ["a", "b"], coefficients=coefs).loglike(
            {"price": -0.7}
        )
        for data in (
            nl.data.IndexedModelData(inds, tables),
            nl.data.SimpleModelData(flat),
        )
    ]
    assert values[0] == pytest.approx(values[1], abs=1e-10)


def test_subdata(travel):
    data = indexed(travel, max_rows=50)
    part = data.subdata(["gc_bus", "air", "gc_air"])
    assert sorted(part.columns) == ["air", "gc_air", "gc_bus"]
    assert list(part.data_inds.columns) == ["choice", "trip"]
    assert part.max_rows == 50
    np.testing.assert_array_equal(
        part.get_data(170, 210), travel[part.columns].iloc[170:]
    )
    assert data.subdata(data.columns[::-1]) is data


@pytest.mark.parametrize("dtype", ["int8", "uint32", "Int64"])
def test_integer_types(dtype):
    data = small(pd.Series([2, 0, 2], dtype=dtype))
    assert data.get_data(0, 3).ravel().tolist() == [3.0, 1.0, 3.0]


@pytest.mark.parametrize(
    "positions, message",
    [
        ([0, -1, 2], r"from 0 to 2, but is -1 in row 1 \(1 row"),
        ([0, 1, 3, 4], r"from 0 to 2, but is 3 in row 2 \(2 row"),
        ([0.0, 1.5], "whole numbers"),
        ([0.0, np.nan], "whole numbers"),
        (pd.array([0, None], dtype="Int64"), "whole numbers"),
        ([True, False], "whole numbers"),
    ],
)
def test_wrong_positions(positions, message):
    with pytest.raises(ValueError, match=message):
        small(positions)


def test_two_tables_with_the_same_column():
    table = pd.DataFrame({"price": [1.0, 2.0]})
    with pytest.raises(ValueError, match=r"\['price'\].*add_prefix"):
        nl.data.IndexedModelData(
            {"a": [0, 1], "b": [1, 0]}, {"a": table, "b": table}
        )


def test_table_with_text():
    table = pd.DataFrame({"price": [1.0, 2.0], "name": ["tea", "milk"]})
    with pytest.raises(ValueError, match="Table 't' has a column that is not"):
        nl.data.IndexedModelData({"t": [0, 1]}, {"t": table})


def test_table_names_can_be_numbers():
    data = nl.data.IndexedModelData(
        np.array([[1], [0]]), {0: pd.DataFrame({"a": [5.0, 6.0]})}
    )
    assert data.get_data(0, 2).ravel().tolist() == [6.0, 5.0]


def test_missing_value_is_kept(travel):
    """Blanks reach the model's own check, with the row that uses them."""
    inds, tables = split(travel)
    tables["person"] = tables["person"].astype("Float64")
    tables["person"].iloc[7, 0] = pd.NA
    with pytest.raises(ValueError, match="'hinc' is missing.*row 7"):
        nl.NestedLogitModel(
            nl.data.IndexedModelData(inds, tables),
            MODES,
            coefficients={"inc": {"hinc": ["air"]}},
        )
