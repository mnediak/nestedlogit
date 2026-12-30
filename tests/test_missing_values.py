"""Missing values: harmless if never used, otherwise a clear error."""
import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model, predict
from reference import (
    MODES, TRAVEL_COEFS, TRAVEL_PARAMS, reference_probs, travel_utilities,
)

NESTS = {"pub": ["train", "bus"]}
AVAIL = {m: "av_" + m for m in MODES}
PARAMS = {**TRAVEL_PARAMS, "pub": 0.6}
INCOME = {**TRAVEL_COEFS, "income": {"hinc": ["pub"]}}


@pytest.fixture
def limited(travel):
    """Bus is unavailable to every other traveller who did not choose it."""
    for m in MODES:
        travel["av_" + m] = 1.0
    travel.loc[travel.index[travel["bus"] == 0][::2], "av_bus"] = 0.0
    return travel


def build(df, coefficients=TRAVEL_COEFS):
    return make_model(df, NESTS, coefficients, availability_vars=AVAIL)


def blank_unavailable(df, value=np.nan):
    """Copy of df with no usable bus attributes where bus is unavailable."""
    out = df.copy()
    out.loc[out["av_bus"] == 0, ["gc_bus", "ttme_bus"]] = value
    return out


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_blanks_on_unavailable_alternatives_change_nothing(limited, value):
    full, blank = build(limited), build(blank_unavailable(limited, value))
    assert blank.loglike(PARAMS) == pytest.approx(full.loglike(PARAMS))
    # assert_allclose treats NaN as equal to NaN, so check this first
    assert np.isfinite(blank.score(PARAMS)).all()
    assert np.isfinite(blank.hessian(PARAMS)).all()
    np.testing.assert_allclose(blank.score(PARAMS), full.score(PARAMS))
    np.testing.assert_allclose(blank.hessian(PARAMS), full.hessian(PARAMS))


def test_fit_with_blanks_on_unavailable_alternatives(limited):
    full = build(limited).fit(ipopt_options=QUIET)
    blank = build(blank_unavailable(limited)).fit(ipopt_options=QUIET)
    blank.use_fit_null(ipopt_options=QUIET)
    assert np.isfinite(blank.llnull)
    assert blank.llf == pytest.approx(full.llf, abs=1e-6)
    np.testing.assert_allclose(blank.params, full.params, rtol=1e-4)
    np.testing.assert_allclose(blank.bse, full.bse, rtol=1e-4)


def test_predict_with_blanks_on_unavailable_alternatives(limited):
    avail = {m: limited["av_" + m].to_numpy() for m in MODES}
    want = reference_probs(
        travel_utilities(limited), NESTS, {"pub": 0.6}, avail
    )
    got = predict(build(limited), blank_unavailable(limited), PARAMS)
    for m in MODES:
        np.testing.assert_allclose(got[m], want[m], atol=1e-10)


def test_predict_gives_nan_when_a_needed_value_is_missing(limited):
    model = build(limited)
    want = predict(model, limited, PARAMS)
    row = limited.index[limited["av_bus"] == 1][0]
    limited.loc[row, "gc_bus"] = np.nan
    got = predict(model, limited, PARAMS)
    assert got.loc[row].isna().all()
    np.testing.assert_allclose(got.drop(row), want.drop(row))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_missing_value_on_available_alternative_is_an_error(limited, value):
    rows = limited.index[limited["bus"] > 0][:3]
    limited.loc[rows, "gc_bus"] = value
    message = rf"'gc_bus' is missing .* 3 row\(s\), first in row {rows[0]}\b"
    with pytest.raises(ValueError, match=message):
        build(limited)


def test_every_affected_column_is_reported(limited):
    limited.loc[[4, 8], "gc_air"] = np.nan
    limited.loc[6, "ttme_car"] = np.nan
    message = r"(?s)'gc_air' .* 2 row.*row 4\b.*'ttme_car' .* 1 row.*row 6\b"
    with pytest.raises(ValueError, match=message):
        build(limited)


def test_without_availability_every_value_is_needed(limited):
    blank = blank_unavailable(limited)
    with pytest.raises(ValueError, match="'gc_bus' is missing"):
        make_model(blank, NESTS, TRAVEL_COEFS)


def test_shared_attribute_is_needed_if_any_alternative_is_available(limited):
    """Income enters through the nest, so it is used by train and bus."""
    row = limited.index[limited["av_bus"] == 0][0]
    limited.loc[row, "hinc"] = np.nan
    with pytest.raises(ValueError, match=rf"'hinc' .*row {row}\b"):
        build(limited, INCOME)
    limited.loc[row, ["train", "av_train"]] = 0.0
    limited.loc[row, ["air", "car"]] = [1.0, 0.0]
    params = {**PARAMS, "income": 0.02}
    blank = build(limited, INCOME)
    full = build(limited.fillna({"hinc": 40.0}), INCOME)
    assert blank.loglike(params) == pytest.approx(full.loglike(params))
    # masking the finished utility, not the value, gives NaN here
    assert np.isfinite(blank.score(params)).all()
    assert np.isfinite(blank.hessian(params)).all()
    np.testing.assert_allclose(blank.score(params), full.score(params))
    np.testing.assert_allclose(blank.hessian(params), full.hessian(params))


def test_shared_attribute_is_needed_if_an_alternative_has_no_availability(
    limited,
):
    """Train has no availability column, so it is offered in every row."""
    limited["hinc"] = limited["hinc"].astype(float)
    kwargs = {"availability_vars": {"bus": "av_bus"}}
    make_model(limited, NESTS, INCOME, **kwargs)
    row = limited.index[limited["av_bus"] == 0][0]
    limited.loc[row, "hinc"] = np.nan
    with pytest.raises(ValueError, match=rf"'hinc' is missing .*row {row}\b"):
        make_model(limited, NESTS, INCOME, **kwargs)


def test_columns_the_model_does_not_use_may_be_incomplete(limited):
    want = build(limited).loglike(PARAMS)
    limited.loc[3, "hinc"] = np.nan
    assert build(limited).loglike(PARAMS) == want


@pytest.mark.parametrize("available", [0.0, 1.0])
def test_missing_choice_is_an_error(limited, available):
    row = limited.index[limited["av_bus"] == available][0]
    limited.loc[row, "bus"] = np.nan
    with pytest.raises(ValueError, match=rf"'bus' is missing .*row {row}\b"):
        build(limited)


def test_row_numbers_are_right_when_data_are_read_in_chunks(limited):
    limited.loc[107, "gc_air"] = np.nan
    data = nl.data.SimpleModelData(limited, max_rows=50)
    with pytest.raises(ValueError, match=r"first in row 107\b"):
        nl.NestedLogitModel(
            data, MODES, coefficients=TRAVEL_COEFS, availability_vars=AVAIL
        )


@pytest.mark.parametrize("kind, blank", [("Int64", pd.NA), (object, None)])
def test_other_markers_for_missing_values(limited, kind, blank):
    want = build(limited)
    probs = predict(want, limited, PARAMS)
    limited["gc_bus"] = limited["gc_bus"].astype(kind)
    limited.loc[limited["av_bus"] == 0, "gc_bus"] = blank
    model = build(limited)
    assert model.loglike(PARAMS) == pytest.approx(want.loglike(PARAMS))
    np.testing.assert_allclose(predict(model, limited, PARAMS), probs)
    row = limited.index[limited["av_bus"] == 1][0]
    limited.loc[row, "gc_bus"] = blank
    with pytest.raises(ValueError, match=rf"'gc_bus' .*row {row}\b"):
        build(limited)
