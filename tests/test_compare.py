"""compare(): when there is a test, its value, and why there is none."""
import pickle

import numpy as np
import pytest

import nestedlogit as nl
from helpers import make_model
from reference import MODES, TRAVEL_COEFS, reference_probs, travel_long

GROUND = {"ground": ["train", "bus", "car"]}
DEEP = {"ground": ["public", "car"], "public": ["train", "bus"]}
UTILITIES = {
    "air": "a_air + b_cost*gc_air + b_wait*ttme_air",
    "train": "a_train + b_cost*gc_train + b_wait*ttme_train",
    "bus": "a_bus + b_cost*gc_bus + b_wait*ttme_bus",
    "car": "b_cost*gc_car + b_wait*ttme_car",
}
INCOME = {"air": UTILITIES["air"] + " + b_income*hinc"}
pytestmark = [
    pytest.mark.filterwarnings("ignore:.*is held at"),
    pytest.mark.filterwarnings("ignore:.*is binding"),
]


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
    return fitted(data, nests=GROUND)


def test_known_values(data):
    """The same test as use_nest_test, in either order."""
    small, large = fitted(data, INCOME), fitted(data, INCOME, GROUND)
    large.use_nest_test()
    found = large.compare(small, names=("nested", "logit"))
    assert found.smaller == "logit"
    assert found.df == 1
    assert found.statistic == pytest.approx(8.3689, abs=1e-3)
    assert found.p_value == pytest.approx(large.nest_llr_pvalue, rel=1e-4)
    assert found.table.loc["logit", "loglik"] == pytest.approx(-199.1284)
    assert list(found.table["parameters"]) == [7, 6]
    assert list(found.table["AIC"]) == [large.aic, small.aic]
    assert list(found.table["BIC"]) == [large.bic, small.bic]
    back = small.compare(large, names=("logit", "nested"))
    assert (back.smaller, back.statistic) == ("logit", found.statistic)
    assert list(back.table.index) == ["logit", "nested"]


def test_printed(data, logit):
    text = str(fitted(data, INCOME).compare(logit, names=("full", "short")))
    assert "\n".join(x.rstrip() for x in text.split("\n")) == """\
        loglik  parameters     AIC     BIC
model
full   -199.13           6  410.26  430.34
short  -199.98           5  409.95  426.69

'short' is a special case of the other model.
Likelihood-ratio test: statistic 1.70, df 1, p-value 0.1927
Lower AIC and BIC are better."""


@pytest.mark.parametrize(
    "change, df",
    [
        # a coefficient for each alternative
        ({"car": "b_car*gc_car + b_wait*ttme_car"}, 1),
        # a curve
        ({"car": UTILITIES["car"] + " + b_2*gc_car**2"}, 1),
        # the constant moves from car to air, and one variable is added
        (
            {
                "air": "b_cost*gc_air + b_wait*ttme_air + b_income*hinc",
                "car": "a_car + b_cost*gc_car + b_wait*ttme_car",
            },
            1,
        ),
        # income for all but air is the same as income for air
        ({m: UTILITIES[m] + " + b_i*hinc" for m in MODES if m != "air"}, 1),
        # the parts of a sum
        (
            {
                m: UTILITIES[m].replace(
                    f"b_cost*gc_{m}",
                    f"b_1*(gc_{m} - 2*ttme_{m}) + b_2*ttme_{m}",
                )
                for m in MODES
            },
            0,
        ),
    ],
)
def test_utilities_that_contain_the_small_model(data, logit, change, df):
    if df == 0:
        # b_2 and b_wait multiply the same
        with pytest.warns(UserWarning, match="do not determine"):
            large = fitted(data, change)
    else:
        large = fitted(data, change)
    found = large.compare(logit)
    if df:
        assert (found.smaller, found.df) == ("second", df)
        assert found.statistic == pytest.approx(2 * (large.llf - logit.llf))
    else:
        assert "equally many" in str(found)


def test_other_units_are_the_same_model(data, logit):
    """Also with a large offset, which only the constants see."""
    changes = {
        m: UTILITIES[m].replace(f"gc_{m}", f"(gc_{m}/100 + 5000)")
        for m in MODES
    }
    changes["air"] += " + b_income*hinc"
    found = fitted(data, changes).compare(logit)
    assert (found.smaller, found.df) == ("second", 1)


def test_different_variables(data, logit):
    logs = {m: f"a_{m} + b_c*log(gc_{m}) + b_{m}*hinc" for m in MODES[:3]}
    other = fitted(data, {**logs, "car": "b_c*log(gc_car)"})
    found = other.compare(logit)
    assert found.smaller is None
    assert np.isnan([found.statistic, found.df, found.p_value]).all()
    assert "cannot reproduce" in found.notes[0]
    assert "No likelihood-ratio test" in str(found)
    assert np.isfinite(found.table).all(axis=None)


def test_trees(data, logit, nested):
    public = fitted(data, nests={"public": ["train", "bus"]})
    deep = fitted(data, nests=DEEP)
    for small, df in ((logit, 2), (public, 1), (nested, 1)):
        found = deep.compare(small)
        assert (found.smaller, found.df) == ("second", df)
        assert "can be lower" in found.notes[0]
    assert "do not fit together" in nested.compare(public).notes[0]
    # one lambda for two nests, and one for each
    pairs = {"slow": ["train", "bus"], "fast": ["air", "car"]}
    free = {"ubx": {"slow": 5, "fast": 5}}
    two = fitted(data, nests=pairs, bounds=free)
    one = fitted(
        data, nests=pairs, nest_params={"l": ["slow", "fast"]},
        bounds={"ubx": {"l": 5}},
    )
    assert two.compare(one).smaller == "second"
    assert two.compare(one).notes == []
    # with a shared lambda, removing one nest removes both
    slow = fitted(data, INCOME, {"slow": ["train", "bus"]})
    assert "do not fit together" in fitted(
        data, {**INCOME, "car": UTILITIES["car"] + " + b_2*hinc"}, pairs,
        nest_params={"l": ["slow", "fast"]}, bounds={"ubx": {"l": 5}},
    ).compare(slow).notes[0]


def random_tree(rng, names):
    """Nests of nests, as dict nest -> members."""
    top, nests = list(names), {}
    for i in range(rng.integers(1, 4)):
        size = rng.integers(2, len(top) + 1)
        chosen = [str(x) for x in rng.choice(top, size, replace=False)]
        nests[f"n{i}"] = chosen
        top = [x for x in top if x not in chosen] + [f"n{i}"]
        if len(top) < 3:
            break
    return nests


@pytest.mark.filterwarnings("ignore:.*can't determine its lambda")
@pytest.mark.parametrize("seed", range(40))
def test_matched_trees_give_the_same_probabilities(seed):
    """
    Removes nests from a random tree and lets some share a parameter. The
    smaller tree must match, and the parameters that the match gives the
    larger tree must reproduce its probabilities.
    """
    rng = np.random.default_rng(seed)
    names = list("abcdef")
    nests = random_tree(rng, names)
    small = {n: list(m) for n, m in nests.items()}
    for nest in list(nests):
        if rng.random() < 0.4:
            members = small.pop(nest)
            for other in small.values():
                if nest in other:
                    other.remove(nest)
                    other.extend(members)
    shared = {"s": list(small)} if small and rng.random() < 0.3 else {}
    df = {f"x_{c}": rng.normal(size=8) for c in names}
    df.update({c: np.ones(8) for c in names})
    coefs = {"b": {f"x_{c}": [c] for c in names}}
    models = [
        nl.NestedLogitModel(
            df, names, nests=tree, coefficients=coefs, nest_params=params
        )
        for tree, params in ((nests, {}), (small, shared))
    ]
    match = nl.comparison._match_nests(*models)
    value = {p: rng.uniform(0.2, 0.9) for p in models[1].nest_params}
    lam = {
        n: value[p] for p, group in models[1].nest_params.items()
        for n in group
    }
    V = {c: df[f"x_{c}"] for c in names}
    wanted = reference_probs(V, small, lam)
    # a nest that makes no difference has no entry, so any value will do
    given = {n: 1.0 if match.get(n) is None else value[match[n]]
             for n in nests}
    found = reference_probs(V, nests, given)
    for c in names:
        np.testing.assert_allclose(found[c], wanted[c])


def test_nests_that_make_no_difference():
    df = {f"x_{c}": np.arange(3.0) for c in "abc"}
    df.update({c: np.ones(3) for c in "abc"})
    with pytest.warns(UserWarning, match="can't determine its lambda"):
        odd = nl.NestedLogitModel(
            df, list("abc"), nests={"one": ["a"], "n": ["b", "c"], "m": ["n"]}
        )
    plain = nl.NestedLogitModel(df, list("abc"), nests={"z": ["b", "c"]})
    assert nl.comparison._match_nests(odd, plain) == {"n": "z"}
    assert nl.comparison._match_nests(plain, odd) == {"z": "n"}


def test_bounds_that_exclude_the_small_model(data, logit):
    low = fitted(data, nests=GROUND, bounds={"ubx": {"ground": 0.9}})
    assert "bounds of 'ground'" in low.compare(logit).notes[0]
    cheap = fitted(data, INCOME, bounds={"lbx": {"b_cost": -0.001}})
    assert "bounds of 'b_cost'" in cheap.compare(logit).notes[0]
    # bounds that allow it do no harm
    high = fitted(data, nests=GROUND, bounds={"ubx": {"ground": 3}})
    found = high.compare(logit)
    assert (found.smaller, found.notes) == ("second", [])


def test_different_data(data, logit):
    with pytest.raises(ValueError, match="200 and 210 rows"):
        logit.compare(fitted(data.iloc[:200], INCOME))
    with pytest.raises(ValueError, match="choices are not the same"):
        logit.compare(fitted(data.iloc[::-1], INCOME))
    renamed = {"plane": UTILITIES["air"]}
    renamed.update({m: UTILITIES[m] for m in MODES[1:]})
    other = nl.ChoiceModel(renamed, "choice").fit(
        data.assign(choice=data["choice"].replace("air", "plane"))
    )
    with pytest.raises(ValueError, match="different alternatives"):
        logit.compare(other)


def test_different_availability(data, logit):
    # air is taken away from some people who did not choose it
    there = (data["choice"] == "air") | (np.arange(len(data)) % 3 > 0)
    table = data.assign(on=there * 1)
    other = fitted(table, INCOME, availability={"air": "on"})
    found = other.compare(logit)
    assert "which alternatives are available" in found.notes[0]
    # both with the same availability, and blanks where it is not offered
    table.loc[~there, "gc_air"] = np.nan
    pair = [
        fitted(table, change, availability={"air": "on"})
        for change in (INCOME, {})
    ]
    assert pair[0].compare(pair[1]).df == 1


def test_engine_repeated_data_and_order(travel):
    """Models written the old way, read in pieces of different sizes."""
    large = make_model(travel, GROUND, TRAVEL_COEFS).fit()
    blocks = nl.data.IndexedModelData(
        {"t": np.arange(len(travel))}, {"t": travel}, max_rows=50
    )
    small = nl.NestedLogitModel(
        blocks, MODES[::-1], coefficients=TRAVEL_COEFS
    ).fit()
    found = large.compare(small)
    assert (found.smaller, found.df) == ("second", 1)
    assert found.statistic == pytest.approx(2 * (large.llf - small.llf))


def test_a_difference_in_the_first_piece(travel):
    """The two costs differ only in rows that are read first."""
    other = {f"other_{m}": travel[f"gc_{m}"].astype(float) for m in MODES}
    other["other_air"].iloc[:20] += 30
    table = travel.assign(**other)
    changed = {k: dict(v) for k, v in TRAVEL_COEFS.items()}
    changed["gc"] = {f"other_{m}": [m] for m in MODES}
    blocks = nl.data.IndexedModelData(
        {"t": np.arange(len(table))}, {"t": table}, max_rows=50
    )
    large = nl.NestedLogitModel(
        blocks, MODES, nests=GROUND, coefficients=TRAVEL_COEFS
    ).fit()
    small = nl.NestedLogitModel(blocks, MODES, coefficients=changed).fit()
    assert "cannot reproduce" in large.compare(small).notes[0]


def test_very_small_and_large_units():
    x, y, z = np.random.default_rng(0).normal(size=(3, 50))
    pair = [x, 1e9 * y]
    translate = nl.comparison._translate
    assert translate(np.column_stack([*pair, 1e-9 * z]), 2) is None
    found = translate(np.column_stack([*pair, 1e-9 * (x + 2 * y)]), 2)
    np.testing.assert_allclose(found[:, 0], [1e-9, 2e-18], rtol=1e-6)


def test_bad_fits(data, logit, nested):
    small = fitted(data)
    small.converged = False
    assert "did not converge" in nested.compare(small).notes[0]
    worse = pickle.loads(pickle.dumps(nested))
    worse.llf = logit.llf - 1
    assert "stopped too early" in worse.compare(logit).notes[0]


def test_a_very_small_p_value(data, logit):
    small = fitted(data, {m: f"b_cost*gc_{m}" for m in MODES})
    found = logit.compare(small)
    assert (found.smaller, found.df) == ("second", 4)
    assert "p-value below 0.0001" in str(found)


def test_wrong_use(logit, nested):
    with pytest.raises(ValueError, match="result of another fit"):
        nested.compare(logit.model)
    with pytest.raises(ValueError, match="two different names"):
        nested.compare(logit, names=("a", "a"))
    with pytest.raises(ValueError, match="two different names"):
        nested.compare(logit, names=("a",))
