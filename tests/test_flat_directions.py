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
    num_choices = 100
    param_names = ["a", "b"]
    _loglike_casadi_funcs = (None, None, None, ad.Sparsity.lower(2))

    def __init__(self, noise):
        self.noise = noise

    def _curvature_scale(self):
        return np.array([100.0, 100.0])

    def _flat_directions(self):
        return np.zeros((2, 2))

    def loglike(self, x):
        return -50 * (x[0] - 3) ** 2

    def score(self, x):
        return np.array([-100 * (x[0] - 3), 1e-14])

    def hessian(self, x, sparse_out, tril):
        return scipy.sparse.csc_matrix([[-100.0, 0.0], [1e-30, -self.noise]])


class FlatSum:
    """Only x[0] - x[1] matters. The curvature of the sum is an error."""

    num_params = 2
    num_choices = 100
    param_names = ["a", "b"]
    _loglike_casadi_funcs = (None, None, None, ad.Sparsity.lower(2))

    def __init__(self, noise):
        self.noise = noise

    def _curvature_scale(self):
        return np.zeros(2)

    def _flat_directions(self):
        return np.full((2, 2), 0.5)

    def loglike(self, x):
        return -50 * (x[0] - x[1] - 3) ** 2

    def score(self, x):
        slope = -100 * (x[0] - x[1] - 3)
        return np.array([slope, -slope]) + 1e-13

    def hessian(self, x, sparse_out, tril):
        steep = -100.0 - self.noise
        return scipy.sparse.csc_matrix([[steep, 0.0], [100.0, steep]])


@pytest.mark.parametrize("noise", [2e-14, 1e-13, -1e-13])
def test_rounding_errors_in_a_sum(noise):
    """As with one constant too many. The errors are made up here too."""
    inf = np.full(2, np.inf)
    params, converged, _ = maximize(
        FlatSum(noise), np.zeros(2), -inf, inf, ipopt_options=QUIET
    )
    assert converged
    assert params[0] - params[1] == pytest.approx(3)
    assert abs(params.sum()) < 1e-3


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


TOO_MANY = {
    "every": {"a_car": {None: ["car"]}},
    "twice": {"again": {None: ["bus"]}},
    "nest": {"a_pub": {None: ["pub"]}},
    "all": {"a_all": {None: MODES}},
}


@pytest.mark.filterwarnings("ignore:.*is binding")
@pytest.mark.parametrize("nests", [NESTS, DEEP], ids=["nest", "deep"])
@pytest.mark.parametrize("extra", TOO_MANY.values(), ids=TOO_MANY)
def test_one_constant_too_many(travel, nests, extra):
    """Without extra curvature, constants of hundreds are common."""
    for seed in range(10):
        df = travel.sample(210, replace=True, random_state=seed)
        df = df.reset_index(drop=True)
        want = make_model(df, nests, TRAVEL_COEFS).fit()
        model = make_model(df, nests, {**TRAVEL_COEFS, **extra})
        with pytest.warns(UserWarning, match="do not determine"):
            got = model.fit(ipopt_options={"max_iter": 200})
        assert got.converged
        assert got.llf == pytest.approx(want.llf, abs=1e-5)
        assert np.abs(got.params).max() < 20
        for name, value in zip(want.model.param_names, want.params):
            if not name.startswith("a_"):
                k = model.param_names.index(name)
                assert got.params[k] == pytest.approx(value, rel=1e-3)


@pytest.mark.filterwarnings("ignore:.*")
@pytest.mark.parametrize("limits", [(-1.0, 1.0), (2.0, 2.0)])
def test_one_constant_too_many_with_bounds(travel, limits):
    """Much more extra curvature would stop these."""
    want = make_model(travel, NESTS, TRAVEL_COEFS).fit()
    coefs = {**TRAVEL_COEFS, **TOO_MANY["every"]}
    low, high = limits
    got = make_model(travel, NESTS, coefs).fit(
        lbx={"a_car": low}, ubx={"a_car": high}
    )
    assert got.converged
    assert got.llf == pytest.approx(want.llf, abs=1e-5)


@pytest.mark.parametrize(
    "extra, count",
    [
        ({}, 0),
        (TOO_MANY["every"], 1),
        (TOO_MANY["twice"], 1),
        (TOO_MANY["nest"], 1),
        ({**TOO_MANY["every"], **TOO_MANY["nest"]}, 2),
        ({"inc": {"hinc": MODES}}, 0),  # has its own extra curvature
        ({"mixed": {None: ["car"], "hinc": ["air"]}}, 0),
    ],
)
def test_flat_directions(travel, extra, count):
    model = make_model(travel, DEEP, {**TRAVEL_COEFS, **extra})
    flat = model._flat_directions()
    assert np.trace(flat) == pytest.approx(count)
    assert flat.any() == (count > 0)  # exactly 0 for an ordinary model
    np.testing.assert_allclose(flat @ flat, flat, atol=1e-12)
    params = np.linspace(0.1, 0.9, model.num_params)
    params[model.param_names.index("ttme")] = -0.01
    np.testing.assert_allclose(model.hessian(params) @ flat, 0, atol=1e-9)
    np.testing.assert_allclose(model.score(params) @ flat, 0, atol=1e-9)


def test_constant_of_an_alternative_that_is_never_offered(travel):
    travel = travel[travel["air"] == 0].reset_index(drop=True)
    travel["has_air"] = 0.0
    model = make_model(
        travel, NESTS, TRAVEL_COEFS, availability_vars={"air": "has_air"}
    )
    # a_air matters for nobody, and then a_train and a_bus are not too many
    k = model.param_names.index("a_air")
    want = np.zeros((model.num_params, model.num_params))
    want[k, k] = 1
    np.testing.assert_allclose(model._flat_directions(), want, atol=1e-12)


def test_coefficient_without_columns(travel):
    model = make_model(travel, NESTS, {**TRAVEL_COEFS, "empty": {}})
    with pytest.warns(UserWarning, match="do not determine"):
        result = model.fit()
    assert result.converged and result.undetermined == ["empty"]
