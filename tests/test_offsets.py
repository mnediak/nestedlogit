"""Adding a constant to a variable must not change what is reported."""
import numpy as np
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}
INCOME = {**TRAVEL_COEFS, "inc": {"x": ["air"]}}
OFFSETS = [1e4, 1e6, 1e8]


def fit(df, coefs=INCOME, nests=NESTS, **kwargs):
    model = make_model(df, nests, coefs)
    return model.fit(ipopt_options=QUIET, **kwargs)


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("sign", [1, -1])
def test_variable_of_one_alternative(travel, offset, sign):
    want = fit(travel.assign(x=travel["hinc"]))
    got = fit(travel.assign(x=travel["hinc"] + sign * offset))
    assert got.undetermined == []
    assert got.aic == pytest.approx(want.aic, abs=1e-5)
    # all but the constant of air
    np.testing.assert_allclose(got.params[1:], want.params[1:], rtol=1e-3)
    np.testing.assert_allclose(got.bse[1:], want.bse[1:], rtol=1e-3)


def test_standard_error_of_the_constant(travel):
    """It is the error of a prediction at x = 0, far from the data."""
    want = fit(travel.assign(x=travel["hinc"]))
    got = fit(travel.assign(x=travel["hinc"] + 1e6))
    names = want.model.param_names
    i, j = names.index("a_air"), names.index("inc")
    back = np.zeros(len(names))
    back[i], back[j] = 1.0, -1e6
    assert got.bse[i] == pytest.approx(
        np.sqrt(back @ want.cov_params @ back), rel=1e-3
    )


@pytest.mark.parametrize("offset", OFFSETS)
def test_variable_of_every_alternative(travel, offset):
    shifted = travel.assign(
        **{"gc_" + m: travel["gc_" + m] + offset for m in MODES}
    )
    want = fit(travel, TRAVEL_COEFS)
    got = fit(shifted, TRAVEL_COEFS)
    assert got.undetermined == []
    np.testing.assert_allclose(got.params, want.params, rtol=1e-3)
    np.testing.assert_allclose(got.bse, want.bse, rtol=1e-3)


@pytest.mark.parametrize(
    "extra, undetermined",
    [
        ({"x2": {"x2": ["air"]}}, ["inc", "x2"]),
        ({"one": {"one": ["bus"]}}, ["a_bus", "one"]),
    ],
    ids=["repeated", "one_value"],
)
@pytest.mark.parametrize("offset", [0.0, *OFFSETS])
def test_real_problems_are_still_found(travel, offset, extra, undetermined):
    x = travel["hinc"] + offset
    df = travel.assign(x=x, x2=2 * x, one=offset + 0.1)
    with pytest.warns(UserWarning, match="do not determine"):
        result = fit(df, {**INCOME, **extra})
    assert set(result.undetermined) == set(undetermined)
    want = fit(travel.assign(x=travel["hinc"]))
    assert result.num_estimated == want.num_estimated
    assert result.llf == pytest.approx(want.llf, abs=1e-5)
    k = result.model.param_names.index("gc")
    assert result.bse[k] == pytest.approx(want.bse[k], rel=1e-3)


def test_same_value_for_every_alternative(travel):
    df = travel.assign(x=travel["hinc"] + 100.0)
    with pytest.warns(UserWarning, match="do not determine"):
        result = fit(df, {**INCOME, "same": {"x": MODES}})
    assert result.undetermined == ["same"]


def test_constant_that_is_fixed_cannot_make_up_for_the_offset(travel):
    """With the constant held, only inc moves, and its error is tiny."""
    df = travel.assign(x=travel["hinc"] + 1000.0)
    free = fit(df)
    i = free.model.param_names.index("a_air")
    k = free.model.param_names.index("inc")
    held = {"a_air": free.params[i]}
    result = fit(df, lbx=held, ubx=held)
    others = [j for j in range(len(free.params)) if j != i]
    info = free.model.information(result.params)[np.ix_(others, others)]
    want = np.sqrt(np.diag(np.linalg.inv(info)))[others.index(k)]
    assert result.bse[k] == pytest.approx(want, rel=1e-5)
    assert result.bse[k] < free.bse[k] / 10


def test_coefficient_at_a_bound_is_noticed(travel):
    df = travel.assign(x=travel["hinc"] + 1e6)
    with pytest.warns(UserWarning, match="'inc' is held at 0 by a bound"):
        result = fit(df, ubx={"inc": 0.0}, lbx={"inc": -1.0})
    assert result.at_bound == {"inc": 0.0}


@pytest.mark.parametrize("filler", [np.nan, np.inf, -1e9])
def test_values_that_are_not_used_have_no_effect(travel, filler):
    travel["has_bus"] = 1.0
    rows = travel.index[travel["bus"] == 0][::2]
    travel.loc[rows, "has_bus"] = 0.0
    results = []
    for value in (30.0, filler):
        df = travel.copy()
        df.loc[rows, ["gc_bus", "ttme_bus"]] = value
        model = make_model(
            df, NESTS, TRAVEL_COEFS, availability_vars={"bus": "has_bus"}
        )
        results.append(model.fit(ipopt_options=QUIET))
    want, got = results
    assert got.undetermined == []
    np.testing.assert_allclose(got.bse, want.bse, rtol=1e-6)


def test_data_read_in_blocks(travel):
    df = travel.assign(x=travel["hinc"] + 1e6)
    want = fit(df)
    data = nl.data.SimpleModelData(df, max_rows=50)
    model = nl.NestedLogitModel(data, MODES, NESTS, {}, INCOME)
    got = model.fit(ipopt_options=QUIET)
    np.testing.assert_allclose(got.bse, want.bse, rtol=1e-3)


@pytest.mark.parametrize("value", [2.0**-30, 1e-12, 1e12])
def test_one_value_of_any_size(travel, value):
    df = travel.assign(x=travel["hinc"], one=value)
    with pytest.warns(UserWarning, match="do not determine"):
        result = fit(df, {**INCOME, "one": {"one": ["bus"]}})
    assert set(result.undetermined) == {"a_bus", "one"}


def test_alternative_that_nobody_chose_without_constants(travel):
    df = travel[travel["bus"] == 0].reset_index(drop=True).assign(one=5.0)
    coefs = {"one": {"one": ["bus"]}, "gc": TRAVEL_COEFS["gc"]}
    with pytest.warns(UserWarning, match="do not determine"):
        result = fit(df, coefs, {})
    assert result.undetermined == ["one"]


def test_variable_of_an_alternative_that_is_rarely_available(travel):
    has_bus = (travel["bus"] > 0) | (np.arange(210) % 4 == 0)
    travel["has_bus"] = has_bus * 1.0
    coefs = {**TRAVEL_COEFS, "inc": {"x": ["bus"]}}
    results = []
    for offset in (0.0, 1e6):
        df = travel.assign(x=travel["hinc"] + offset)
        df.loc[~has_bus, "x"] = 0.0
        kwargs = {"availability_vars": {"bus": "has_bus"}}
        model = make_model(df, {}, coefs, **kwargs)
        results.append(model.fit(ipopt_options=QUIET))
    want, got = results
    assert got.undetermined == []
    k = got.model.param_names.index("inc")
    assert got.bse[k] == pytest.approx(want.bse[k], rel=1e-3)


def test_constant_that_stops_at_a_bound(travel):
    """Then it is held, so it can't make up for the offset either."""
    df = travel.assign(x=travel["hinc"] + 1000.0)
    free = fit(df)
    i = free.model.param_names.index("a_air")
    bound = {"a_air": free.params[i] + 1.0}
    with pytest.warns(UserWarning, match="'a_air' is held"):
        got = fit(df, lbx=bound)
    want = fit(df, lbx=bound, ubx=bound)
    np.testing.assert_allclose(got.bse, want.bse, rtol=1e-3)
    assert np.isnan(got.cov_params[i]).all()
    assert np.isnan(got.cov_params[:, i]).all()
