"""The sample size is the number of choices, however they are stored."""
import numpy as np
import pandas as pd
import pytest

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}


def fit(df):
    return make_model(df, NESTS, TRAVEL_COEFS).fit(ipopt_options=QUIET)


def shown(result):
    """The summary with single spaces, line by line."""
    return [" ".join(line.split()) for line in result.summary().split("\n")]


def test_one_choice_per_row(travel):
    result = fit(travel)
    lines = shown(result)
    assert "Choices: 210" in lines and "Parameters: 6" in lines
    assert result.df_resid == 204
    assert not any("Rows" in line for line in lines)


def test_rows_without_choices(travel):
    empty = travel.assign(**{m: 0.0 for m in MODES})
    result = fit(pd.concat([travel, empty], ignore_index=True))
    assert (result.nobs, result.num_choices) == (420, 210)
    assert result.df_resid == result.model.df_resid == 204
    lines = shown(result)
    assert "Choices: 210" in lines and "Parameters: 6" in lines
    assert "Rows: 420" in lines


def test_grouping_choices_changes_nothing(travel):
    """Each traveller three times: as separate rows, and as counts of 3."""
    apart = fit(pd.concat([travel] * 3, ignore_index=True))
    grouped = fit(travel.assign(**{m: 3 * travel[m] for m in MODES}))
    assert apart.df_resid == grouped.df_resid == 624
    np.testing.assert_allclose(grouped.bse, apart.bse, rtol=1e-4)
    assert "Rows: 210" in shown(grouped)


def test_large_and_fractional_numbers(travel):
    large = fit(travel.assign(**{m: 1e5 * travel[m] for m in MODES}))
    assert "Choices: 21000000" in shown(large)
    half = fit(travel.assign(**{m: travel[m] / 4 for m in MODES}))
    assert "Choices: 52.5" in shown(half)
    assert half.df_resid == pytest.approx(46.5)
