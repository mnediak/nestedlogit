"""Willingness to pay and consumer surplus against formulas and demand."""
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl
from helpers import make_model
from reference import MODES, TRAVEL_COEFS, reference_probs, travel_long

NESTS = {"ground": ["train", "bus", "car"]}
UTILITIES = {
    "air": "a_air + b_cost*gc_air + b_wait*ttme_air + b_income*hinc",
    "train": "a_train + b_cost*gc_train + b_wait*ttme_train",
    "bus": "a_bus + b_cost*gc_bus + b_wait*ttme_bus",
    "car": "b_cost*gc_car + b_wait*ttme_car",
}


@pytest.fixture(scope="module")
def data():
    return nl.long_to_wide(travel_long(), "individual", "mode", "choice")


def fitted(data, changes={}, nests={}, bounds={}, **kwargs):
    model = nl.ChoiceModel(
        {**UTILITIES, **changes}, "choice", nests=nests, **kwargs
    )
    return model.fit(data, **bounds)


@pytest.fixture(scope="module")
def logit(data):
    return fitted(data)


@pytest.fixture(scope="module")
def nested(data):
    return fitted(data, nests=NESTS)


def with_params(result, **changes):
    """A result with these values. Its standard errors are the old ones."""
    model = result.model
    params = {**model.params_dict(result.params), **changes}
    params = np.array([params[name] for name in model.param_names])
    return nl.results.ModelResults(
        model, params, result.cov_params, True, "", bounds=result.bounds
    )


def everyone(data, amount):
    return data.assign(**{f"gc_{m}": data[f"gc_{m}"] + amount for m in MODES})


# willingness to pay


def test_ratio_and_delta_method(nested):
    table = nested.willingness_to_pay("b_cost")
    assert list(table.index) == [
        n for n in nested.model.coefs if n != "b_cost"
    ]
    names = list(nested.model.param_names)
    p = nested.estimates["value"]
    for name in table.index:
        slope = np.zeros(len(names))
        slope[names.index(name)] = -1 / p["b_cost"]
        slope[names.index("b_cost")] = p[name] / p["b_cost"] ** 2
        error = np.sqrt(slope @ nested.cov_params @ slope)
        value = -p[name] / p["b_cost"]
        half = 1.959964 * error
        wanted = [value, error, value - half, value + half]
        np.testing.assert_allclose(table.loc[name], wanted, rtol=1e-4)
    # waiting is bad, so they would pay to avoid it
    assert table.loc["b_wait", "value"] == pytest.approx(-3.97, abs=0.01)


def test_confidence_level(nested):
    wide = nested.willingness_to_pay("b_cost", alpha=0.01)
    usual = nested.willingness_to_pay("b_cost")
    ratio = (wide["upper"] - wide["lower"]) / (usual["upper"] - usual["lower"])
    np.testing.assert_allclose(ratio, 2.575829 / 1.959964, rtol=1e-6)


def test_other_units(data, nested):
    """With the cost in cents, the amounts are in cents."""
    cents = data.assign(**{f"gc_{m}": 100 * data[f"gc_{m}"] for m in MODES})
    found = fitted(cents, nests=NESTS).willingness_to_pay("b_cost")
    wanted = 100 * nested.willingness_to_pay("b_cost")
    pd.testing.assert_frame_equal(found, wanted, rtol=1e-3)


def test_fixed_cost_and_undetermined_coefficient(data):
    """The cost is taken as given, and unknown values are blank."""
    same = data.assign(double=2 * data["hinc"])
    with pytest.warns(UserWarning, match="do not determine these"):
        result = fitted(
            same,
            {"air": UTILITIES["air"] + " + b_2*double"},
            bounds={"lbx": {"b_cost": -0.02}, "ubx": {"b_cost": -0.02}},
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = result.willingness_to_pay("b_cost")
    wait = result.estimates.loc["b_wait"]
    assert table.loc["b_wait", "std_err"] == pytest.approx(
        wait["std_err"] / 0.02
    )
    assert table.loc[["b_income", "b_2"]].isna().all(axis=None)


# consumer surplus


def test_the_same_change_everywhere(data, logit, nested):
    """If every alternative costs 10 more, everyone loses exactly 10."""
    for result in (logit, nested):
        found = result.consumer_surplus(everyone(data, 10), "b_cost")
        np.testing.assert_allclose(found, -10)
        assert found.index.equals(data.index)
        assert found.name == "surplus"
        found = result.consumer_surplus(
            data, "b_cost", before=everyone(data, 10)
        )
        np.testing.assert_allclose(found, 10)


def test_a_small_change_costs_what_the_users_pay(data, nested):
    after = data.assign(gc_train=data["gc_train"] + 1e-4)
    found = nested.consumer_surplus(after, "b_cost") / 1e-4
    np.testing.assert_allclose(
        found, -nested.predict(data)["train"], rtol=1e-4
    )


def test_a_large_change_is_the_area_under_demand(data, nested):
    """Adds up the demand for the train while its cost rises by 50."""
    points, weights = np.polynomial.legendre.leggauss(12)
    area = sum(
        25 * w * nested.predict(
            data.assign(gc_train=data["gc_train"] + 25 * (1 + x))
        )["train"]
        for x, w in zip(points, weights)
    )
    after = data.assign(gc_train=data["gc_train"] + 50)
    found = nested.consumer_surplus(after, "b_cost")
    np.testing.assert_allclose(found, -area, rtol=1e-7)


def test_losing_an_alternative(data):
    """In logit, losing j is worth log(1 - P_j) divided by the cost effect."""
    data = data.assign(on=1)
    result = fitted(data, availability={"bus": "on"})
    p = result.predict(data)["bus"]
    b_cost = result.estimates.loc["b_cost", "value"]
    found = result.consumer_surplus(data.assign(on=0), "b_cost")
    np.testing.assert_allclose(found, np.log(1 - p) / -b_cost)


def test_partial_availability(data):
    data = data.assign(on=1)
    result = fitted(data, availability={"bus": "on"})
    with pytest.raises(ValueError, match="'on' must be 0 or 1, but is 0.5"):
        result.consumer_surplus(data.assign(on=0.5), "b_cost")


@pytest.mark.parametrize("seed", range(12))
def test_random_trees(seed):
    """
    For an alternative outside all nests, the expected utility is its own
    utility minus the log of its probability, from the independent formula.
    """
    rng = np.random.default_rng(seed)
    n, names = 40, list("abcde")
    nests = [
        {},
        {"n": ["a", "b"], "m": ["c", "d"]},
        {"n": ["a", "b"], "m": ["n", "c"]},
    ][seed % 3]
    lam = dict(zip(nests, [0.4, 0.7]))
    tables, sums = [], []
    for _ in range(2):
        x = {c: rng.uniform(1, 3, n) * 1000 for c in names}
        on = (rng.random(n) < 0.6).astype(float)
        table = pd.DataFrame({f"x_{c}": x[c] for c in names})
        table.loc[on == 0, "x_a"] = np.nan
        table[names] = [0.0, 0.0, 0.0, 0.0, 1.0]
        tables.append(table.assign(on=on, one=1))
        V = {c: -0.002 * x[c] + 0.5 * (c == "b") for c in names}
        probs = reference_probs(V, nests, lam, {"a": on})
        sums.append(V["e"] - np.log(probs["e"]))
    model = nl.NestedLogitModel(
        tables[0],
        names,
        nests=nests,
        availability_vars={"a": "on"},
        coefficients={
            "k": {"one": ["b"]},
            "cost": {f"x_{c}": [c] for c in names},
        },
    )
    params = np.array([0.5, -0.002, *lam.values()])
    result = nl.results.ModelResults(
        model, params, np.eye(len(params)) * 1e-12, True, ""
    )
    wanted = (sums[1] - sums[0]) / 0.002
    np.testing.assert_allclose(
        result.consumer_surplus(tables[1], "cost"), wanted, atol=1e-6
    )


def test_the_engine_has_no_row_labels(travel):
    result = make_model(travel, NESTS, TRAVEL_COEFS).fit()
    table = travel.set_axis(range(5, 215))
    found = result.consumer_surplus(everyone(table, 1), "gc")
    np.testing.assert_allclose(found, -1)
    assert list(found.index) == list(range(5, 215))


def test_saved_results(data, nested):
    """Also when the result was used before saving it."""
    after = everyone(data, 5)
    nested.consumer_surplus(after, "b_cost")
    assert "_logsum_casadi" not in nested.model.__getstate__()
    loaded = pickle.loads(pickle.dumps(nested))
    np.testing.assert_allclose(loaded.consumer_surplus(after, "b_cost"), -5)


# mistakes


def both(result, data, cost):
    yield lambda: result.willingness_to_pay(cost)
    yield lambda: result.consumer_surplus(data, cost)


@pytest.mark.parametrize(
    "cost, message",
    [
        ("gc", "'gc' is a variable. Name its coefficient"),
        ("gc_air", "'gc_air' is a variable. Name its coefficient"),
        ("b_cots", "did you mean 'b_cost'"),
        ("ground", "No coefficient is called 'ground'"),
        ("a_air", "'a_air' is a constant"),
    ],
)
def test_wrong_names(data, nested, cost, message):
    for call in both(nested, data, cost):
        with pytest.raises(ValueError, match=message):
            call()


def test_the_value_of_money_must_be_one_number(data):
    logs = {m: UTILITIES[m].replace(f"gc_{m}", f"log(gc_{m})") for m in MODES}
    result = fitted(data, logs)
    for call in both(result, data, "b_cost"):
        with pytest.raises(ValueError, match="multiplies the cost itself"):
            call()
    by_income = {
        m: UTILITIES[m] + f" + b_rich*gc_{m}*hinc/100" for m in MODES
    }
    result = fitted(data, by_income)
    for call in both(result, data, "b_cost"):
        with pytest.raises(ValueError, match="'b_rich'. also multiply"):
            call()


def test_a_cost_coefficient_for_each_alternative(data):
    """The ratios have a meaning. The surplus has none."""
    result = fitted(data, {"air": UTILITIES["air"].replace("b_cost", "b_fly")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert "b_fly" in result.willingness_to_pay("b_cost").index
    with pytest.raises(ValueError, match="'b_fly'. multiply the cost of oth"):
        result.consumer_surplus(data, "b_cost")


def test_people_who_like_a_high_cost(data, nested):
    for value in (0.0, 0.01):
        for call in both(with_params(nested, b_cost=value), data, "b_cost"):
            with pytest.raises(ValueError, match="have no meaning"):
                call()


def test_warnings(data, nested):
    data = data.assign(gc_air=data["gc_air"] + 1)
    weak = with_params(nested, b_cost=-0.004)
    for call in both(weak, data, "b_cost"):
        with pytest.warns(UserWarning, match="interval of 'b_cost' includes"):
            call()
    with pytest.warns(UserWarning) as caught:
        weak.willingness_to_pay("b_cost")
        weak.consumer_surplus(data, "b_cost")
    assert {w.filename for w in caught} == {__file__}
    stopped = with_params(nested)
    stopped.converged = False
    for call in both(stopped, data, "b_cost"):
        with pytest.warns(UserWarning, match="did not converge"):
            call()


def test_undetermined_cost(data):
    data = data.assign(fee=1.0)
    changes = {m: UTILITIES[m] + " + b_fee*fee" for m in MODES}
    with pytest.warns(UserWarning, match="do not determine these"):
        result = fitted(data, changes)
    for call in both(result, data, "b_fee"):
        with pytest.raises(ValueError, match="do not determine 'b_fee'"):
            call()


def test_wrong_tables(data, nested):
    with pytest.raises(ValueError, match="200 rows"):
        nested.consumer_surplus(data.iloc[:200], "b_cost")
    with pytest.raises(ValueError, match="different row labels"):
        nested.consumer_surplus(data.iloc[::-1], "b_cost")
    with pytest.raises(ValueError, match="different row labels"):
        nested.consumer_surplus(data, "b_cost", before=data.iloc[::-1])
    with pytest.raises(ValueError, match="named columns"):
        nested.consumer_surplus(data.to_numpy(), "b_cost")
    blank = data.copy()
    blank.loc[blank.index[3], "gc_car"] = np.nan
    with pytest.raises(ValueError, match="1 row.s., first row 3:"):
        nested.consumer_surplus(blank, "b_cost")
