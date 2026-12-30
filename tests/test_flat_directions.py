"""
Along a direction that the data do not determine, slope and curvature are only
rounding errors. They must not send the optimizer far away.
"""
import casadi as ad
import numpy as np
import pytest
import scipy

from helpers import QUIET, make_model
from nestedlogit.optimize import maximize
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}
DEEP = {"pub": ["train", "bus"], "ground": ["pub", "car"]}


class Flat:
    """The curvature of the second parameter is a rounding error."""

    num_params = 2
    param_names = ["a", "b"]
    _loglike_casadi_funcs = (None, None, None, ad.Sparsity.lower(2))

    def __init__(self, noise):
        self.noise = noise

    def _curvature_scale(self):
        return np.array([100.0, 100.0])

    def loglike(self, x):
        return -50 * (x[0] - 3) ** 2

    def score(self, x):
        return np.array([-100 * (x[0] - 3), 1e-14])

    def hessian(self, x, sparse_out, tril):
        return scipy.sparse.csc_matrix([[-100.0, 0.0], [1e-30, -self.noise]])


@pytest.mark.parametrize("noise", [1e-30, 1e-20, 1e-16])
def test_rounding_errors_do_not_make_a_large_step(noise):
    """The same on every computer, because the errors are made up."""
    inf = np.full(2, np.inf)
    params, converged, _ = maximize(
        Flat(noise), np.zeros(2), -inf, inf, ipopt_options=QUIET
    )
    assert converged
    assert params[0] == pytest.approx(3)
    assert abs(params[1]) < 1


@pytest.mark.filterwarnings("ignore:.*is binding")
@pytest.mark.parametrize("nests", [NESTS, DEEP], ids=["nest", "deep"])
@pytest.mark.parametrize("units", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("seed", range(4))
def test_variable_that_is_the_same_for_all(travel, nests, units, seed):
    """Whether an error is harmful depends on the data, so try several."""
    df = travel.sample(210, replace=True, random_state=seed)
    df = df.reset_index(drop=True)
    noise = np.random.default_rng(seed).normal(size=210)
    df["same"] = units * (100 + noise)
    want = make_model(df, nests, TRAVEL_COEFS).fit()
    model = make_model(df, nests, {**TRAVEL_COEFS, "same": {"same": MODES}})
    with pytest.warns(UserWarning, match="do not determine") as caught:
        got = model.fit(ipopt_options={"max_iter": 200})
    assert got.converged, [str(w.message) for w in caught]
    assert got.undetermined == ["same"]
    assert got.llf == pytest.approx(want.llf, abs=1e-5)
    k = model.param_names.index("same")
    assert abs(got.params[k]) * units < 1
    others = np.arange(len(got.params)) != k
    np.testing.assert_allclose(got.params[others], want.params, rtol=1e-3)


def test_curvature_scale(travel):
    """In the units of the data, and not blown up by a large offset."""
    travel["has_air"] = ((travel["air"] == 1) | (travel.index % 3 > 0)) * 1.0
    used = travel["has_air"] == 1
    travel.loc[~used, "gc_air"] = np.nan

    def sizes(offset):
        df = travel.assign(one=5.0)
        for m in MODES:
            df["gc_" + m] += offset
        coefs = {**TRAVEL_COEFS, "one": {"one": ["car"]}}
        model = make_model(
            df, NESTS, coefs, availability_vars={"air": "has_air"}
        )
        return dict(zip(model.param_names, model._curvature_scale() / 210))

    costs = [travel.loc[used, "gc_air"]]
    costs += [travel["gc_" + m] for m in MODES[1:]]
    mean = np.mean([x.mean() for x in costs])
    small, large = sizes(0.0), sizes(1e6)
    assert small["gc"] == pytest.approx(sum((x**2).mean() for x in costs))
    assert large["gc"] == pytest.approx(
        1e4 * sum(((x - mean) ** 2).mean() for x in costs), rel=1e-6
    )
    for scale in (small, large):
        assert scale["a_air"] == scale["pub"] == 0
        assert scale["one"] == pytest.approx(25)


@pytest.mark.parametrize("offset", [0.0, 1e6, 3e7])
@pytest.mark.parametrize("where", ["cost", "income"])
def test_search_is_not_slowed_down(travel, offset, where):
    """An offset in the cost cancels; the constant makes up for the other."""
    names = ["gc_" + m for m in MODES] if where == "cost" else ["hinc"]
    df = travel.assign(**{name: travel[name] + offset for name in names})
    coefs = {**TRAVEL_COEFS, "inc": {"hinc": ["air"]}}
    want = make_model(travel, NESTS, coefs).fit()
    got = make_model(df, NESTS, coefs).fit(ipopt_options={"max_iter": 60})
    assert got.converged
    assert got.llf == pytest.approx(want.llf, abs=1e-6)


@pytest.mark.filterwarnings("ignore:.*is held at")
@pytest.mark.parametrize("seed", range(10))
def test_bound_and_large_offset(travel, seed):
    """Extra curvature for the constant would stop most of these."""
    coefs = {**TRAVEL_COEFS, "inc": {"hinc": ["air"]}}
    bounds = {"lbx": {"inc": -1.0}, "ubx": {"inc": 0.0}}
    want = make_model(travel, NESTS, coefs).fit(**bounds)
    df = travel.sample(frac=1, random_state=seed).reset_index(drop=True)
    df["hinc"] += 1e7
    got = make_model(df, NESTS, coefs).fit(**bounds)
    assert got.converged
    assert got.llf == pytest.approx(want.llf, abs=1e-5)


@pytest.mark.parametrize("seed", range(5))
def test_one_constant_too_many(travel, seed):
    """The constants get no extra curvature; they must do without it."""
    df = travel.sample(210, replace=True, random_state=seed)
    df = df.reset_index(drop=True)
    want = make_model(df, NESTS, TRAVEL_COEFS).fit()
    coefs = {**TRAVEL_COEFS, "a_car": {None: ["car"]}}
    with pytest.warns(UserWarning, match="do not determine"):
        got = make_model(df, NESTS, coefs).fit(ipopt_options={"max_iter": 200})
    assert got.converged
    assert got.llf == pytest.approx(want.llf, abs=1e-5)


def test_coefficient_without_columns(travel):
    model = make_model(travel, NESTS, {**TRAVEL_COEFS, "empty": {}})
    with pytest.warns(UserWarning, match="do not determine"):
        result = model.fit()
    assert result.converged and result.undetermined == ["empty"]
