"""Elasticities and diversion against formulas that do not use the package."""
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
    "car": "b_cost*gc_car",
}


@pytest.fixture(scope="module")
def data():
    return nl.long_to_wide(travel_long(), "individual", "mode", "choice")


def fitted(data, changes={}, nests={}, **kwargs):
    model = nl.ChoiceModel(
        {**UTILITIES, **changes}, "choice", nests=nests, **kwargs
    )
    return model.fit(data)


@pytest.fixture(scope="module")
def logit(data):
    return fitted(data)


@pytest.fixture(scope="module")
def nested(data):
    return fitted(data, nests=NESTS)


def close(table, wanted, rtol=1e-6):
    np.testing.assert_allclose(
        np.asarray(table, dtype=float), wanted, rtol=rtol, atol=1e-8
    )


def logit_changes(probs, effects):
    """
    Entry (j, k) is the change in the demand for k if the utility of j rises
    by effects[:, j]. Textbook formula: P_k * (1[j = k] - P_j).
    """
    same = np.eye(probs.shape[1])
    return np.array(
        [
            (effects[:, [j]] * probs * (same[j] - probs[:, [j]])).sum(axis=0)
            for j in range(probs.shape[1])
        ]
    )


def reference_changes(utilities, nests, lam, effects, avail=None):
    """The same for any tree, from the independent formula."""

    def demand(j, step):
        moved = dict(utilities)
        moved[j] = moved[j] + step * effects[j]
        probs = reference_probs(moved, nests, lam, avail)
        return np.array([probs[k].sum() for k in utilities])

    def slope(j, h):
        return (demand(j, h) - demand(j, -h)) / (2 * h)

    # combining two steps removes the largest error
    return np.array(
        [(4 * slope(j, 1e-3) - slope(j, 2e-3)) / 3 for j in utilities]
    )


def as_diversion(changes):
    ratios = -changes / np.diag(changes)[:, None]
    np.fill_diagonal(ratios, np.nan)
    return ratios


def test_logit_matches_the_textbook(data, logit):
    probs = logit.predict(data)[MODES].to_numpy()
    costs = data[["gc_" + m for m in MODES]].to_numpy()
    b_cost = logit.estimates.loc["b_cost", "value"]
    found = logit.elasticities("gc")[MODES].loc[["gc_" + m for m in MODES]]
    wanted = logit_changes(probs, b_cost * costs) / probs.sum(axis=0)
    close(found, wanted, 1e-8)
    found = logit.diversion("gc").loc[MODES, MODES]
    close(found, as_diversion(logit_changes(probs, 0 * costs + b_cost)), 1e-8)


def test_logit_for_one_traveller(data, logit):
    person = data.iloc[[3]]
    probs = logit.predict(person).iloc[0]
    b_cost = logit.estimates.loc["b_cost", "value"]
    effect = b_cost * person["gc_train"].iloc[0]
    found = logit.elasticities("gc_train", person).loc["gc_train"]
    assert found["train"] == pytest.approx(effect * (1 - probs["train"]))
    # all the others gain the same percentage
    others = found.drop("train")
    close(others, np.full(3, -effect * probs["train"]))
    # and so in proportion to their probabilities
    ratios = logit.diversion("gc_train", person).loc["train"].drop("train")
    close(ratios, probs[ratios.index] / (1 - probs["train"]))


def test_nested_travel_model(data, nested):
    p = nested.estimates["value"]
    utilities = {
        m: p.get("a_" + m, 0.0) + p["b_cost"] * data["gc_" + m].to_numpy()
        + (p["b_wait"] * data["ttme_" + m].to_numpy() if m != "car" else 0)
        + (p["b_income"] * data["hinc"].to_numpy() if m == "air" else 0)
        for m in MODES
    }
    lam = {"ground": p["ground"]}
    costs = {m: p["b_cost"] * data["gc_" + m].to_numpy() for m in MODES}
    same = {m: np.full(len(data), p["b_cost"]) for m in MODES}
    probs = reference_probs(utilities, NESTS, lam)
    demand = np.array([probs[m].sum() for m in MODES])
    rows = ["gc_" + m for m in MODES]
    changes = reference_changes(utilities, NESTS, lam, costs)
    close(nested.elasticities("gc").loc[rows, MODES], changes / demand)
    changes = reference_changes(utilities, NESTS, lam, same)
    close(nested.diversion("gc").loc[MODES, MODES], as_diversion(changes))


@pytest.mark.parametrize("seed", range(20))
def test_random_trees(seed):
    """Nests in nests, availability with blanks, counts and scales."""
    rng = np.random.default_rng(seed)
    n, names = 60, list("abcde")
    nests = [
        {},
        {"n": ["a", "b"], "m": ["c", "d"]},
        {"n": ["a", "b"], "m": ["n", "c"]},
    ][seed % 3]
    scale = 10.0 ** rng.integers(-4, 5)
    df = pd.DataFrame({"x_" + c: rng.uniform(1, 3, n) * scale for c in names})
    there = {c: (rng.random(n) < 0.7).astype(float) for c in "ac"}
    avail = {}
    for c, flag in there.items():
        df["on_" + c] = flag
        avail[c] = "on_" + c
        df.loc[flag == 0, "x_" + c] = np.nan
    df[names] = 0.0
    df["b"] = 1.0
    model = nl.NestedLogitModel(
        df,
        names,
        nests=nests,
        availability_vars=avail,
        coefficients={"k": {None: ["b"]}, "b": {"x_" + c: [c] for c in names}},
    )
    b = -rng.uniform(0.3, 2) / scale
    lam = dict(zip(nests, [0.4, 0.7]))
    params = np.array([0.5, b, *lam.values()])
    result = nl.results.ModelResults(
        model, params, np.eye(len(params)), True, ""
    )
    counts = rng.integers(1, 9, n)
    x = {c: df["x_" + c].fillna(0).to_numpy() for c in names}
    utilities = {c: b * x[c] + 0.5 * (c == "b") for c in names}
    # each row counts as often as it was chosen
    big = {c: np.repeat(u, counts) for c, u in utilities.items()}
    flags = {c: np.repeat(f, counts) for c, f in there.items()}
    size = {c: np.repeat(b * x[c], counts) for c in names}
    probs = reference_probs(big, nests, lam, flags)
    demand = np.array([probs[c].sum() for c in names])
    changes = reference_changes(big, nests, lam, size, flags)
    close(result.elasticities("x", df, counts), changes / demand)
    same = {c: np.full(counts.sum(), b * scale) for c in names}
    changes = reference_changes(big, nests, lam, same, flags)
    ratios = result.diversion("x", df, counts)
    close(ratios, as_diversion(changes))
    close(ratios.sum(axis=1), 1)


def test_labels(logit, data):
    table = logit.elasticities("gc")
    assert set(table.index) == {"gc_" + m for m in MODES}
    assert table.index.name == "variable"
    assert set(table.columns) == set(MODES)
    ratios = logit.diversion("gc")
    assert (ratios.index.name, ratios.columns.name) == ("from", "to")
    assert list(ratios.index) == list(ratios.columns)
    assert np.isnan(np.diag(ratios)).all()
    # some alternatives, and the order asked for
    some = logit.diversion(["gc_bus", "gc_air"])
    assert list(some.index) == ["bus", "air"]
    pd.testing.assert_frame_equal(some, ratios.loc[["bus", "air"]])
    waits = logit.elasticities("ttme")
    assert set(waits.index) == {"ttme_air", "ttme_train", "ttme_bus"}


def test_the_data_of_the_fit_are_the_default(data, nested):
    before = data.copy()
    for measure in (nested.elasticities, nested.diversion):
        pd.testing.assert_frame_equal(measure("gc"), measure("gc", data))
    pd.testing.assert_frame_equal(data, before)


def test_a_variable_of_several_alternatives(data):
    result = fitted(data, {"bus": UTILITIES["bus"] + " + b_income*hinc"})
    found = result.elasticities("hinc")
    probs = result.predict(data)
    b = result.estimates.loc["b_income", "value"] * data["hinc"]
    both = probs["air"] + probs["bus"]
    close(found["air"], [(b * probs["air"] * (1 - both)).sum()
                         / probs["air"].sum()])
    close(found["car"], [-(b * probs["car"] * both).sum()
                         / probs["car"].sum()])
    with pytest.raises(ValueError, match="only one alternative has"):
        result.diversion("hinc")


def test_expressions(data):
    """The variable is the column, wherever the utilities use it."""
    changes = {
        m: UTILITIES[m].replace(
            f"b_cost*gc_{m}", f"b_cost*log(gc_{m}) + b_burden*gc_{m}/hinc"
        )
        for m in MODES
    }
    result = fitted(data, changes)
    probs = result.predict(data)[MODES].to_numpy()
    p = result.estimates["value"]
    costs = data[["gc_" + m for m in MODES]].to_numpy()
    income = data[["hinc"]].to_numpy()
    slope = p["b_cost"] / costs + p["b_burden"] / income
    found = result.elasticities("gc").loc[["gc_" + m for m in MODES], MODES]
    close(found, logit_changes(probs, slope * costs) / probs.sum(axis=0))
    found = result.diversion("gc").loc[MODES, MODES]
    close(found, as_diversion(logit_changes(probs, slope)))


def test_large_values_with_an_offset(data, logit):
    """Costs near a million, of which only the differences matter."""
    moved = data.copy()
    for m in MODES:
        moved["gc_" + m] += 1e6
    close(logit.diversion("gc", moved), logit.diversion("gc"), 1e-4)
    p = logit.estimates.loc["b_cost", "value"]
    probs = logit.predict(moved)[MODES].to_numpy()
    costs = moved[["gc_" + m for m in MODES]].to_numpy()
    found = logit.elasticities("gc", moved)
    close(
        found.loc[["gc_" + m for m in MODES], MODES],
        logit_changes(probs, p * costs) / probs.sum(axis=0),
        1e-4,
    )


def test_availability_and_grouped_choices(data):
    """Rows with counts give the same as the rows repeated."""
    long = travel_long()
    long = long[(long["mode"] != "bus") | (long["individual"] % 3 > 0)]
    # people whose choice was dropped
    long = long[long.groupby("individual")["choice"].transform("sum") == 1]
    wide = nl.long_to_wide(long, "individual", "mode", "choice")
    options = {"availability": {"bus": "avail_bus"}, "nests": NESTS}
    single = fitted(wide, **options)
    assert single.elasticities("gc").notna().all(axis=None)

    grouped = wide.copy()
    for m in MODES:
        grouped["n_" + m] = 3 * (wide["choice"] == m)
    model = nl.ChoiceModel(UTILITIES, {m: "n_" + m for m in MODES}, **options)
    result = model.fit(grouped)
    close(result.elasticities("gc"), single.elasticities("gc"), 1e-4)
    close(result.diversion("gc"), single.diversion("gc"), 1e-4)


def test_default_counts():
    """Without data, a row counts as often as choices were made in it."""
    df = pd.DataFrame(
        {"p_a": [1.0, 2.0, 3.0], "p_b": [2.0, 2.0, 1.0],
         "a": [9, 1, 0], "b": [3, 2, 1]}
    )
    model = nl.ChoiceModel(
        {"a": "k + b_p*p_a", "b": "b_p*p_b"}, {"a": "a", "b": "b"}
    )
    result = model.fit(df)
    repeated = df.loc[np.repeat(df.index, [12, 3, 1])]
    close(result.elasticities("p"), result.elasticities("p", repeated))
    close(result.elasticities("p", df, [12, 3, 1]), result.elasticities("p"))
    once = result.elasticities("p", df)
    close(result.elasticities("p", total_counts=[1, 1, 1]), once)
    assert not np.allclose(once, result.elasticities("p"))


def test_the_engine_and_repeated_data(travel):
    """Also for models without equations, and data stored once."""
    coefs = {**TRAVEL_COEFS, "inc": {"hinc": ["air"]}}
    simple = make_model(travel, NESTS, coefs).fit()
    assert simple.elasticities("gc").shape == (4, 4)
    blocks = nl.data.IndexedModelData(
        {"t": np.arange(len(travel))}, {"t": travel}, max_rows=50
    )
    indexed = nl.NestedLogitModel(
        blocks, MODES, nests=NESTS, coefficients=coefs
    ).fit()
    close(indexed.elasticities("gc"), simple.elasticities("gc"), 1e-4)


def test_saved_results(nested):
    again = pickle.loads(pickle.dumps(nested))
    pd.testing.assert_frame_equal(
        again.elasticities("gc"), nested.elasticities("gc")
    )


@pytest.mark.parametrize(
    "variable, message",
    [
        ("b_cost", "'b_cost' is a coefficient. Name the variable"),
        ("gc_trian", "did you mean 'gc_train'"),
        ("choice", "No utility uses 'choice'"),
        ([], "Name at least one"),
        (["gc_air", "gc_air"], "twice"),
    ],
)
def test_wrong_names(logit, variable, message):
    for measure in (logit.elasticities, logit.diversion):
        with pytest.raises(ValueError, match=message):
            measure(variable)


def test_a_name_with_two_meanings(data):
    data = data.assign(gc=1.0 + data["hinc"])
    result = fitted(data, {"air": UTILITIES["air"].replace("hinc", "gc")})
    with pytest.raises(ValueError, match="also the start of"):
        result.elasticities("gc")
    assert list(result.elasticities(["gc"]).index) == ["gc"]


def test_two_variables_of_one_alternative(logit):
    with pytest.raises(ValueError, match="one variable for each"):
        logit.diversion(["gc_air", "ttme_air"])


def test_wrong_data(logit, data):
    with pytest.raises(ValueError, match="named columns"):
        logit.elasticities("gc", data.to_numpy())
    with pytest.raises(ValueError, match="no column named 'gc_air'"):
        logit.elasticities("gc", data.drop(columns="gc_air"))
    blank = data.copy()
    blank.loc[blank.index[5], "gc_bus"] = np.nan
    for measure in (logit.elasticities, logit.diversion):
        with pytest.raises(ValueError, match="1 row.s., first row 5:"):
            measure("gc", blank)


def test_warnings(data):
    data = data.assign(rich=(data["hinc"] > 40) * 1.0)
    result = fitted(data, {"air": UTILITIES["air"].replace("hinc", "rich")})
    with pytest.warns(UserWarning, match="always 0 or 1") as caught:
        result.elasticities("rich")
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # one person who happens to have the value 1
        result.elasticities("gc_air", data.iloc[[0]].assign(gc_air=1.0))
    result.converged = False
    with pytest.warns(UserWarning, match="did not converge") as caught:
        result.diversion("gc")
    assert caught[0].filename == __file__


def test_undetermined_coefficient(data):
    data = data.assign(double=2 * data["hinc"])
    with pytest.warns(UserWarning, match="do not determine these"):
        result = fitted(data, {"air": UTILITIES["air"] + " + b_2*double"})
    assert set(result.undetermined) == {"b_income", "b_2"}
    with pytest.warns(UserWarning, match="do not determine .'b_2'.") as caught:
        result.elasticities("double")
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result.elasticities("gc")


def with_params(result, **changes):
    model = result.model
    params = {**model.params_dict(result.params), **changes}
    params = np.array([params[name] for name in model.param_names])
    return nl.results.ModelResults(
        model, params, np.eye(len(params)), True, ""
    )


def test_a_very_small_effect(data):
    """The change must stay small, or log would get a negative cost."""
    changes = {
        m: UTILITIES[m].replace(f"gc_{m}", f"log(gc_{m})") for m in MODES
    }
    result = with_params(fitted(data, changes), b_cost=-1e-6)
    probs = result.predict(data)[MODES].to_numpy()
    costs = data[["gc_" + m for m in MODES]].to_numpy()
    found = result.diversion("gc").loc[MODES, MODES]
    close(found, as_diversion(logit_changes(probs, -1 / costs)), 1e-4)


def test_no_effect_and_no_demand(logit, data):
    """0 divided by 0 is blank, not an error."""
    still = with_params(logit, b_cost=0.0)
    close(still.elasticities("gc"), 0)
    assert still.diversion("gc").isna().all(axis=None)
    result = fitted(
        data.assign(on=1), availability={"bus": "on"}, nests=NESTS
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = result.elasticities("gc", data.assign(on=0))
    assert found["bus"].isna().all()
    assert found.drop(columns="bus").notna().all(axis=None)
