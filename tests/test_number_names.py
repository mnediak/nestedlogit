"""Columns can be given by number, or by the levels of a MultiIndex."""
import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS, TRAVEL_PARAMS

NESTS = {"pub": ["train", "bus"]}
PARAMS = {**TRAVEL_PARAMS, "pub": 0.6}


def renamed(df, rename):
    """The travel model with other names for its columns."""
    coefs = {
        coef: {n if n is None else rename(n): c for n, c in spec.items()}
        for coef, spec in TRAVEL_COEFS.items()
    }
    return nl.NestedLogitModel(
        nl.data.SimpleModelData(df),
        {m: rename(m) for m in MODES},
        nests=NESTS,
        availability_vars={"bus": rename("has_bus")},
        coefficients=coefs,
    )


@pytest.fixture
def limited(travel):
    travel["has_bus"] = (travel["bus"] + (np.arange(210) % 3) > 0) * 1.0
    return travel


@pytest.fixture
def want(limited):
    kwargs = {"availability_vars": {"bus": "has_bus"}}
    return make_model(limited, NESTS, TRAVEL_COEFS, **kwargs)


@pytest.mark.parametrize("as_type", [int, np.int64, str])
def test_numbers(limited, want, as_type):
    def rename(name):
        return as_type(limited.columns.get_loc(name))

    model = renamed(limited.to_numpy(), rename)
    assert model.loglike(PARAMS) == pytest.approx(want.loglike(PARAMS))
    exog = limited.set_axis(range(limited.shape[1]), axis=1)
    probs = model.predict(PARAMS, exog)
    assert list(probs.columns) == [str(rename(m)) for m in MODES]
    np.testing.assert_allclose(probs, want.predict(PARAMS, limited))


def test_several_levels(limited, want):
    def rename(name):
        first, _, second = name.partition("_")
        return (first, second)

    columns = pd.MultiIndex.from_tuples([rename(n) for n in limited.columns])
    df = limited.set_axis(columns, axis=1)
    model = renamed(df, rename)
    assert model.exog_names == want.exog_names
    assert model.loglike(PARAMS) == pytest.approx(want.loglike(PARAMS))
    probs = model.predict(PARAMS, df)
    np.testing.assert_allclose(probs, want.predict(PARAMS, limited))


def test_alternatives_and_coefficients_can_be_numbers():
    """Only nests need text as names. The summary works too."""
    bitgen = np.random.default_rng(5)
    x = bitgen.normal(size=(300, 3))
    y = np.eye(3)[(x + bitgen.gumbel(size=x.shape)).argmax(axis=1)]
    model = nl.NestedLogitModel(
        nl.data.SimpleModelData(np.hstack([y, x])),
        [0, 1, 2],
        nests={"n": [1, 2]},
        coefficients={
            20: {3: [0], 4: [1], 5: [2]},
            **{30 + k: {None: [k]} for k in range(3)},
        },
    )
    with pytest.warns(UserWarning, match="do not determine"):
        result = model.fit(ubx={"n": 5.0}, ipopt_options=QUIET)
    assert model.param_names == [20, 30, 31, 32, "n"]
    assert result.params[0] == pytest.approx(1.0, abs=0.4)
    assert result.undetermined == [30, 31, 32]
    assert "30, 31, 32" in result.summary()


def test_same_column_as_number_and_text(travel):
    df = travel.rename(columns={"hinc": 7})
    coefs = {**TRAVEL_COEFS, "b": {7: ["air"], "7": ["bus"]}}
    with pytest.raises(ValueError, match="'b' has the same column twice"):
        make_model(df, NESTS, coefs)


def test_wrong_number_is_an_error(travel):
    coefs = {**TRAVEL_COEFS, "b": {99: ["air"]}}
    with pytest.raises(ValueError, match="coefficient 'b': '99'"):
        make_model(travel, NESTS, coefs)
