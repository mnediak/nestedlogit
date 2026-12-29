"""Choices and availability must agree before anything is estimated."""
import numpy as np
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}
AVAIL = {m: "av_" + m for m in MODES}


@pytest.fixture
def available(travel):
    for m in MODES:
        travel["av_" + m] = 1.0
    return travel


def build(df, availability_vars=AVAIL):
    return make_model(
        df, NESTS, TRAVEL_COEFS, availability_vars=availability_vars
    )


def bus_rows(df):
    return df.index[df["bus"] > 0]


def test_choice_of_unavailable_alternative_is_an_error(available):
    rows = bus_rows(available)[:10]
    available.loc[rows, "av_bus"] = 0.0
    message = rf"'bus' .*unavailable in 10 row\(s\), first in row {rows[0]}\b"
    with pytest.raises(ValueError, match=message):
        build(available)


def test_every_affected_alternative_is_reported(available):
    train = available.index[available["train"] > 0][:3]
    available.loc[bus_rows(available)[:10], "av_bus"] = 0.0
    available.loc[train, "av_train"] = 0.0
    with pytest.raises(ValueError, match=r"(?s)'train' .* 3 .*'bus' .* 10 "):
        build(available)


def test_checked_when_only_some_alternatives_can_be_unavailable(available):
    available.loc[bus_rows(available)[:1], "av_bus"] = 0.0
    with pytest.raises(ValueError, match="'bus'"):
        build(available, {"bus": "av_bus"})


def test_grouped_counts_are_checked(available):
    row = available.index[available["air"] > 0][0]
    available.loc[row, "bus"] = 4.0
    available.loc[row, "av_bus"] = 0.0
    with pytest.raises(ValueError, match=f"'bus' .*row {row}\\b"):
        build(available)


def test_row_numbers_are_right_when_data_are_read_in_chunks(available):
    row = bus_rows(available)[-1]
    assert row > 50
    available.loc[row, "av_bus"] = 0.0
    data = nl.data.SimpleModelData(available, max_rows=50)
    with pytest.raises(ValueError, match=f"row {row}\\b"):
        nl.NestedLogitModel(
            data, MODES, coefficients=TRAVEL_COEFS, availability_vars=AVAIL
        )


@pytest.mark.parametrize("value", [0.5, 2.0, -1.0, np.nan])
def test_availability_must_be_zero_or_one(available, value):
    available.loc[12, "av_bus"] = value
    with pytest.raises(ValueError, match=r"'av_bus' .*0 or 1.*row 12\b"):
        build(available)


def test_misspelt_alternative_is_an_error(available):
    with pytest.raises(ValueError, match="availability_vars.*'buss'"):
        build(available, {"buss": "av_bus"})


def test_boolean_availability_is_accepted(available):
    unchosen = available.index[available["air"] > 0][:20]
    available.loc[unchosen, "av_bus"] = 0.0
    as_float = build(available)
    as_bool = build(
        available.astype({name: bool for name in AVAIL.values()})
    )
    start = as_float.default_start_params
    assert as_bool.loglike(start) == as_float.loglike(start)


def test_zero_counts_leave_choices_out_on_purpose(available):
    """Same likelihood as deleting the rows: conditional on the rest."""
    drivers = available.index[available["car"] > 0]
    deleted = available.drop(drivers).reset_index(drop=True)
    deleted["av_car"] = 0.0
    available["av_car"] = 0.0
    with pytest.raises(ValueError, match="set these counts to 0"):
        build(available)
    available["car"] = 0.0
    start = build(deleted).default_start_params
    assert build(available).loglike(start) == pytest.approx(
        build(deleted).loglike(start)
    )


def test_consistent_data_still_fit(available):
    """Unavailable but not chosen is the normal case and must pass."""
    unchosen = available.index[available["air"] > 0][:20]
    available.loc[unchosen, "av_bus"] = 0.0
    result = build(available).fit(ipopt_options=QUIET)
    result.use_fit_null(ipopt_options=QUIET)
    assert np.isfinite(result.llf)
    assert result.nobs == 210
