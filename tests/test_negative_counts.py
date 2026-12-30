"""The number of times an alternative was chosen can't be negative."""
import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}


def test_every_column_is_reported(travel):
    travel.loc[[4, 9], "air"] = -1.0
    travel.loc[6, "car"] = -0.5
    with pytest.raises(ValueError) as error:
        make_model(travel, NESTS, TRAVEL_COEFS)
    message = str(error.value)
    assert "'air' has a negative number of choices in 2 row(s)" in message
    assert "first in row 4" in message
    assert "'car' has a negative number of choices in 1 row(s)" in message
    assert "first in row 6" in message
    assert "'bus'" not in message and "'train'" not in message


def test_rows_are_numbered_across_blocks(travel):
    travel.loc[180, "bus"] = -2.0
    data = nl.data.SimpleModelData(travel, max_rows=50)
    with pytest.raises(ValueError, match="'bus' .* first in row 180"):
        nl.NestedLogitModel(data, MODES, coefficients=TRAVEL_COEFS)


def test_column_is_named_when_it_differs_from_the_alternative(travel):
    travel = travel.rename(columns={"air": "flights"})
    travel.loc[3, "flights"] = -1.0
    with pytest.raises(ValueError, match="'flights' has a negative"):
        nl.NestedLogitModel(
            nl.data.SimpleModelData(travel),
            {**{m: m for m in MODES}, "air": "flights"},
            coefficients=TRAVEL_COEFS,
        )


def test_indexed_data(travel):
    choices = pd.DataFrame(np.eye(4), columns=MODES)
    choices.loc[2, "bus"] = -1.0
    inds = {"c": travel[MODES].to_numpy().argmax(axis=1), "x": range(210)}
    first = list(inds["c"]).index(2)
    tables = {"c": choices, "x": travel.drop(columns=MODES)}
    with pytest.raises(ValueError, match=f"'bus' .* first in row {first}\\b"):
        nl.NestedLogitModel(
            nl.data.IndexedModelData(inds, tables),
            MODES,
            coefficients=TRAVEL_COEFS,
        )


def test_negative_count_where_unavailable(travel):
    travel["has_air"] = 1.0
    travel.loc[5, ["air", "has_air"]] = [-1.0, 0.0]
    with pytest.raises(ValueError, match="'air' has a negative"):
        make_model(
            travel, NESTS, TRAVEL_COEFS, availability_vars={"air": "has_air"}
        )


def test_negative_attributes_are_fine(travel):
    make_model(travel.assign(gc_air=-travel["gc_air"]), NESTS, TRAVEL_COEFS)


def test_zero_and_fractional_counts_still_work(travel):
    """Rows without choices, and weights, are used on purpose."""
    want = make_model(travel, NESTS, TRAVEL_COEFS).fit(ipopt_options=QUIET)
    empty = travel.assign(**{m: 0.0 for m in MODES})
    halved = travel.assign(**{m: travel[m] / 2 for m in MODES})
    both = pd.concat([halved, empty], ignore_index=True)
    got = make_model(both, NESTS, TRAVEL_COEFS).fit(ipopt_options=QUIET)
    np.testing.assert_allclose(got.params, want.params, rtol=1e-4)
    assert got.llf == pytest.approx(want.llf / 2, abs=1e-6)
