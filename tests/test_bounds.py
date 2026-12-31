"""Standard errors when a parameter is fixed or stopped by a bound."""
import warnings

import numpy as np
import pytest

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}
FLY = {"fly": ["air", "car"]}  # its lambda would be 1.97 without a bound
DEEP = {"pub": ["train", "bus"], "ground": ["pub", "car"]}
INCOME = {**TRAVEL_COEFS, "h_air": {"hinc": ["air"]}}


def fit(model, warn=None, **kwargs):
    """Fits, checking that there is a warning only if one is expected."""
    if warn:
        with pytest.warns(UserWarning, match=warn):
            return model.fit(ipopt_options=QUIET, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return model.fit(ipopt_options=QUIET, **kwargs)


def table(result):
    names = result.model.param_names
    return {n: (p, s) for n, p, s in zip(names, result.params, result.bse)}


def assert_match(result, want, names):
    a, b = table(result), table(want)
    np.testing.assert_allclose(
        [a[n] for n in names], [b[n] for n in names], rtol=1e-4
    )


def without_gc(df, value):
    """The model with the gc coefficient replaced by a known number."""
    df = df.copy()
    for m in MODES:
        df["known_" + m] = value * df["gc_" + m]
    coefs = {k: v for k, v in TRAVEL_COEFS.items() if k != "gc"}
    coefs["one"] = {"known_" + m: [m] for m in MODES}
    return make_model(df, NESTS, coefs)


def test_lambda_at_its_upper_bound(travel):
    """The nest disappears, so the rest must match ordinary logit."""
    model = make_model(travel, FLY, TRAVEL_COEFS)
    result = fit(model, "'fly' is held at 1 by a bound")
    assert result.at_bound == {"fly": 1.0}
    assert result.fixed == result.undetermined == result.tied == []
    i = model.param_names.index("fly")
    assert np.isnan(result.bse[i]) and np.isnan(result.conf_int()[i]).all()
    logit = fit(make_model(travel, {}, TRAVEL_COEFS))
    assert_match(result, logit, TRAVEL_COEFS)
    summary = " ".join(result.summary().split())
    assert "fly 1.0000 n/a n/a n/a n/a n/a" in summary
    assert "No standard error: fly (at a bound, 1)." in summary


def test_wider_bound_gives_a_standard_error(travel):
    model = make_model(travel, FLY, TRAVEL_COEFS)
    result = fit(model, ubx={"fly": 5})
    p, se = table(result)["fly"]
    assert p == pytest.approx(1.9664, abs=1e-3)
    assert se == pytest.approx(0.5075, abs=1e-3)
    assert result.at_bound == {}


def test_lambda_at_its_lower_bound(travel):
    model = make_model(travel, NESTS, TRAVEL_COEFS)
    result = fit(model, "'pub' is held at 0.95 by", lbx={"pub": 0.95})
    assert result.at_bound == {"pub": 0.95}
    fixed = fit(model, lbx={"pub": 0.95}, ubx={"pub": 0.95})
    assert_match(result, fixed, TRAVEL_COEFS)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_bound_on_a_coefficient_in_any_units(travel, scale):
    """Without a bound gc is -0.0164. A fixed tolerance would fail here."""
    data = travel.copy()
    for m in MODES:
        data["gc_" + m] *= scale
    model = make_model(data, NESTS, TRAVEL_COEFS)
    result = fit(model, "'gc' is held at", ubx={"gc": -0.02 / scale})
    assert list(result.at_bound) == ["gc"]
    known = without_gc(travel, -0.02)
    want = fit(known, lbx={"one": 1}, ubx={"one": 1})
    others = [n for n in model.param_names if n != "gc"]
    assert_match(result, want, others)
    # a bound that does not bind is not reported, even if it is close
    free = fit(model, ubx={"gc": -0.0163 / scale})
    assert free.at_bound == {} and np.isfinite(free.bse).all()


def test_fixed_parameter(travel):
    """No warning: the user asked for it."""
    model = make_model(travel, NESTS, TRAVEL_COEFS)
    result = fit(model, lbx={"gc": -0.02}, ubx={"gc": -0.02})
    assert result.fixed == ["gc"] and result.at_bound == {}
    assert np.isnan(table(result)["gc"][1])
    assert "No standard error: gc (fixed)." in result.summary()
    others = [n for n in model.param_names if n != "gc"]
    assert np.isfinite([table(result)[n][1] for n in others]).all()


@pytest.mark.filterwarnings("ignore:.*can't determine its lambda")
def test_fixed_parameter_that_the_data_do_not_determine(travel):
    """A nest with one alternative is harmless if its lambda is fixed."""
    nests = {**NESTS, "solo": ["air"]}
    model = make_model(travel, nests, TRAVEL_COEFS)
    result = fit(model, lbx={"solo": 1}, ubx={"solo": 1})
    assert result.fixed == ["solo"] and result.undetermined == []
    want = fit(make_model(travel, NESTS, TRAVEL_COEFS))
    assert_match(result, want, want.model.param_names)


def test_fixing_a_constant_identifies_the_model(travel):
    """A constant for every alternative is fine if one is fixed at 0."""
    coefs = {**TRAVEL_COEFS, "a_car": {None: ["car"]}}
    model = make_model(travel, NESTS, coefs)
    result = fit(model, lbx={"a_car": 0}, ubx={"a_car": 0})
    assert result.undetermined == []
    want = fit(make_model(travel, NESTS, TRAVEL_COEFS))
    assert_match(result, want, want.model.param_names)


def test_nest_order_ties_two_lambdas(travel):
    """Equal lambdas collapse the inner nest into the outer one."""
    model = make_model(travel, DEEP, INCOME)
    result = fit(model, "'pub' <= 'ground' is binding")
    assert result.tied == [("pub", "ground")]
    ground = {"ground": ["train", "bus", "car"]}
    want = fit(make_model(travel, ground, INCOME))
    assert_match(result, want, want.model.param_names)
    a = table(result)
    assert a["pub"][1] == pytest.approx(a["ground"][1])
    assert "pub and ground are treated as one parameter" in result.summary()


def test_tied_lambdas_at_a_bound(travel):
    """Both are held at 1, so this is ordinary logit."""
    nests = {"fly": ["air", "car"], "all": ["fly", "bus"]}
    result = fit(make_model(travel, nests, INCOME), "is held at 1 by")
    assert result.at_bound == {"fly": 1.0, "all": 1.0}
    assert result.tied == []
    assert_match(result, fit(make_model(travel, {}, INCOME)), INCOME)


def test_inner_lambda_stopped_by_a_fixed_outer_lambda(travel):
    """Without the limit, pub would be 0.54."""
    model = make_model(travel, DEEP, INCOME)
    ground = {"ground": 0.4}
    result = fit(model, "'pub' is held at 0.4", lbx=ground, ubx=ground)
    assert result.fixed == ["ground"] and result.at_bound == {"pub": 0.4}
    both = {"pub": 0.4, "ground": 0.4}
    want = fit(model, lbx=both, ubx=both, enforce_nest_order=False)
    assert_match(result, want, INCOME)


def test_every_parameter_is_fixed(travel):
    """Nothing is left to estimate, but the log-likelihood is still useful."""
    model = make_model(travel, NESTS, {"gc": TRAVEL_COEFS["gc"]})
    values = {"gc": -0.02, "pub": 0.5}
    result = fit(model, lbx=values, ubx=values)
    assert result.fixed == ["gc", "pub"] and np.isnan(result.bse).all()
    assert result.llf == pytest.approx(model.loglike(values))
