"""ChoiceModel gives the results of the same NestedLogitModel."""
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl
from reference import MODES, TRAVEL_COEFS, reference_probs, travel_long

NESTS = {"ground": ["train", "bus", "car"]}
UTILITIES = {
    "air": "a_air + gc*gc_air + ttme*ttme_air",
    "train": "a_train + gc*gc_train + ttme*ttme_train",
    "bus": "a_bus + gc*gc_bus + ttme*ttme_bus",
    "car": "gc*gc_car + ttme*ttme_car",
}


@pytest.fixture
def data():
    return nl.long_to_wide(travel_long(), "individual", "mode", "choice")


def written(changes={}, nests=NESTS, choice="choice", **kwargs):
    return nl.ChoiceModel(
        {**UTILITIES, **changes}, nests=nests, choice=choice, **kwargs
    )


def engine(data, coefs=TRAVEL_COEFS, nests=NESTS, **kwargs):
    kwargs.setdefault("choice", "choice")
    return nl.NestedLogitModel(
        data, MODES, nests=nests, coefficients=coefs, **kwargs
    )


def assert_same(got, want):
    """Same estimates, by name, and same fit."""
    assert set(got.model.param_names) == set(want.model.param_names)
    a, b = got.estimates, want.estimates.loc[got.estimates.index]
    np.testing.assert_allclose(a["value"], b["value"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(a["std_err"], b["std_err"], rtol=1e-6)
    assert got.llf == pytest.approx(want.llf, rel=1e-12)
    assert got.aic == pytest.approx(want.aic, rel=1e-12)


@pytest.mark.parametrize("nests", [NESTS, {}], ids=["nested", "logit"])
def test_same_as_the_engine(data, nests):
    got = written(nests=nests).fit(data)
    want = engine(data, nests=nests).fit()
    assert_same(got, want)
    pd.testing.assert_frame_equal(
        got.predict(data.drop(columns="choice")), want.predict(data)
    )
    got.use_fit_null()
    want.use_fit_null()
    assert got.llr_pvalue == pytest.approx(want.llr_pvalue)


def test_published_values(data):
    changes = {"air": UTILITIES["air"] + " + inc*hinc"}
    logit = written(changes, {}).fit(data)
    assert logit.llf == pytest.approx(-199.1284, abs=1e-4)
    result = written(changes).fit(data)
    assert result.llf == pytest.approx(-194.9439, abs=1e-4)
    assert result.estimates.loc["ground", "value"] == pytest.approx(
        0.5171, abs=1e-4
    )
    result.use_nest_test()
    assert result.nest_llr == pytest.approx(8.37, abs=0.01)


def test_a_column_for_each_alternative(travel, data):
    got = written(choice={m: m for m in MODES}).fit(travel)
    assert_same(got, written().fit(data))


def test_deep_nests_shared_lambda_and_nest_utility(data):
    nests = {"public": ["train", "bus"], "ground": ["public", "car"]}
    coefs = {**TRAVEL_COEFS, "inc": {"hinc": ["ground"]}}
    options = {"nest_params": {"lam": ["public", "ground"]}}
    got = written({"ground": "inc*hinc"}, nests, **options).fit(data)
    want = engine(data, coefs, nests, **options).fit()
    assert_same(got, want)


def test_availability(data):
    data["ok"] = ((data["choice"] == "car") | (data["hinc"] > 20)).astype(int)
    data.loc[data["ok"] == 0, "gc_car"] = np.nan
    changes = {"car": "gc*sqrt(gc_car) + ttme*ttme_car"}
    got = written(changes, availability={"car": "ok"}).fit(data)
    data["root"] = np.sqrt(data["gc_car"])
    coefs = {k: dict(v) for k, v in TRAVEL_COEFS.items()}
    del coefs["gc"]["gc_car"]
    coefs["gc"]["root"] = ["car"]
    want = engine(data, coefs, availability_vars={"car": "ok"}).fit()
    assert_same(got, want)
    assert (got.predict(data)["car"] == 0).sum() == (data["ok"] == 0).sum()


def test_expressions_match_an_independent_formula(data):
    changes = {
        "air": "a_air - gc*log(gc_air) + (ttme + tinc*(hinc - 30)/10)*ttme_air"
    }
    with pytest.warns(UserWarning, match="'gc' is added .* but subtracted"):
        result = written(changes).fit(data)
    new = data.assign(gc_air=data["gc_air"] * 1.1)
    p = result.estimates["value"]
    V = {
        m: p.get("a_" + m, 0.0) + p["gc"] * new["gc_" + m]
        + p["ttme"] * new["ttme_" + m]
        for m in MODES[1:]
    }
    V["air"] = (
        p["a_air"] - p["gc"] * np.log(new["gc_air"])
        + (p["ttme"] + p["tinc"] * (new["hinc"] - 30) / 10) * new["ttme_air"]
    )
    want = reference_probs(V, NESTS, {"ground": p["ground"]})
    got = result.predict(new)
    for m in MODES:
        np.testing.assert_allclose(got[m], want[m], rtol=1e-10)


def test_a_minus_sign_changes_only_the_sign(data):
    got = written(
        {m: UTILITIES[m].replace("+ gc*", "- gc*") for m in MODES[:3]}
        | {"car": "-gc*gc_car + ttme*ttme_car"}
    ).fit(data)
    want = written().fit(data)
    signs = np.where(got.estimates.index == "gc", -1, 1)
    np.testing.assert_allclose(
        got.params * signs,
        want.estimates.loc[got.estimates.index, "value"],
        rtol=1e-6,
    )
    np.testing.assert_allclose(got.llf, want.llf, rtol=1e-12)


def test_zero_utility_and_order_of_parameters(data):
    result = nl.ChoiceModel(
        {"air": "a", "train": "b", "bus": "c", "car": "0"}, "choice"
    ).fit(data)
    assert list(result.estimates.index) == ["a", "b", "c"]
    share = data["choice"].value_counts()
    np.testing.assert_allclose(
        result.params, np.log(share[MODES[:3]] / share["car"]), rtol=1e-5
    )


def test_one_model_for_several_tables(data):
    model = written({}, {})
    first = model.fit(data)
    assert model.fit(data[::2]).num_choices == 105
    np.testing.assert_array_equal(model.fit(data).params, first.params)


def test_the_table_and_the_arguments_are_not_changed(data):
    before = data.copy()
    utilities = {**UTILITIES, "car": "gc*log(gc_car)"}
    nests = {"ground": ["train", "bus", "car"]}
    model = nl.ChoiceModel(utilities, "choice", nests)
    model.fit(data).predict(data)
    pd.testing.assert_frame_equal(data, before)
    nests["ground"].remove("bus")
    utilities["car"] = "0"
    assert model.nests == NESTS and model.utilities["car"] != "0"


def test_fit_options_and_silence(data, capfd):
    result = written().fit(data, lbx={"gc": 0}, ubx={"gc": 0})
    assert result.fixed == ["gc"]
    assert capfd.readouterr() == ("", "")
    written().fit(data, verbose=True)
    assert "Number of Iterations" in capfd.readouterr().out


def test_summary_and_pickle(data):
    changes = {"air": "a_air + gc*log(gc_air)"}
    result = written(changes, {}).fit(data)
    assert result.summary().startswith("ChoiceModel results\n")
    again = pickle.loads(pickle.dumps(result))
    pd.testing.assert_frame_equal(again.predict(data), result.predict(data))


def test_column_names_that_are_not_text():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(60, 2)))
    df.columns = pd.MultiIndex.from_tuples([("x", "A"), ("x", "B")])
    df[("pick", "")] = rng.integers(0, 2, 60)
    result = nl.ChoiceModel({"0": "b*x_A", "1": "b*x_B"}, "pick").fit(df)
    assert result.converged and list(result.predict(df)) == ["0", "1"]


# mistakes


def test_mistakes_are_reported_together(data):
    changes = {
        "air": "a_air + gc*gc_airr",
        "train": "a_train + gc_train",
    }
    with pytest.raises(ValueError) as error:
        written(changes).fit(data)
    text = str(error.value)
    assert "Utility of 'air': " in text and "did you mean 'gc_air'?" in text
    assert "Utility of 'train': 'gc_train' needs a coefficient" in text


def test_syntax_is_checked_before_there_are_data():
    with pytest.raises(ValueError, match="Utility of 'bus': can't read"):
        written({"bus": "a_bus + b gc_bus"})


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"nests": {"ground": ["trian", "bus"]}}, "did you mean 'train'"),
        ({"nests": {"g": ["rail", "bus"]}}, "no utility. Add one"),
        ({"nests": {"g": ["bus", "car"], "h": ["car", "air"]}}, "multiple"),
        ({"nests": {"g": "bus"}}, "must be a list"),
        ({"availability": {"cra": "x"}}, "did you mean 'car'"),
        ({"choice": {"air": "air"}}, "a column for each"),
        ({"choice": None}, "choice must name"),
        ({"changes": {1: "0"}}, "must be text: '1'"),
    ],
)
def test_wrong_structure(arguments, message):
    with pytest.raises(ValueError, match=message):
        written(**arguments)
    with pytest.raises(ValueError, match="must be a dict"):
        nl.ChoiceModel(["a"], "choice")


def test_a_term_in_a_nest_and_its_member(data):
    changes = {"ground": "inc*hinc", "car": UTILITIES["car"] + " + inc*hinc"}
    with pytest.raises(ValueError, match=r"\['car'\] and of a nest"):
        written(changes).fit(data)


def test_choices_do_not_explain_choices(data, travel):
    data["choice"] = data["choice"].map({m: i for i, m in enumerate(MODES)})
    with pytest.raises(ValueError, match="'choice' has the choices"):
        written({"air": "b*log(choice)"}).fit(data)
    with pytest.raises(ValueError, match="'bus' has the choices"):
        written({"air": "b*bus"}, choice={m: m for m in MODES}).fit(travel)


def test_values_that_can_not_be_used(data):
    data.loc[3, "gc_air"] = 0.0
    with pytest.raises(ValueError, match=r"'log\(gc_air\)' is missing or inf"):
        written({"air": "gc*log(gc_air)"}).fit(data)
    data["gc_air"] = "dear"
    with pytest.raises(ValueError, match="'gc_air' must be numbers"):
        written({"air": "gc*log(gc_air)"}).fit(data)


def test_wrong_tables(data):
    result = written({"air": "gc*log(gc_air)"}, {}).fit(data)
    with pytest.raises(ValueError, match=r"'gc_air' \(did you mean"):
        result.predict(data.rename(columns={"gc_air": "gc_airr"}))
    twice = written({"air": "gc*log(gc_air) + b*gc_air"}, {}).build(data)
    with pytest.raises(ValueError) as error:
        twice.predict(twice.default_start_params, data[["hinc"]])
    # once as missing, once in the list of what is needed
    assert str(error.value).count("'gc_air'") == 2
    with pytest.raises(ValueError, match="Pass a table"):
        result.predict(data[["gc_air"]].to_numpy())
    with pytest.raises(ValueError, match="Pass the table itself"):
        written().fit(nl.data.SimpleModelData(data))


# allowed, but probably a mistake


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"air": "a_air + gc_ar"}, "'gc_ar'.*looks like the column 'gc_air'"),
        ({"air": "a_air + gc_ar*gc_air"}, "looks like the column 'gc_air'"),
        (
            {"air": "a_air + ttme*ttme_air", "bus": "tmme*gc_bus"},
            r"'tmme' \(in \['bus'\]\) and 'ttme'",
        ),
        ({"grond": "k"}, r"Nobody chose 'grond' \(did you mean 'ground'\?\)"),
    ],
    ids=["alone", "with a column", "coefficient", "nest"],
)
@pytest.mark.filterwarnings("ignore")
def test_probable_mistakes(data, changes, message):
    with pytest.warns(UserWarning, match=message):
        written(changes).fit(data)


def test_forgotten_availability(data):
    data["avail_car"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        written().fit(data)
    poor = data["hinc"] < 20
    data.loc[poor & (data["choice"] != "car"), "avail_car"] = 0
    with pytest.warns(UserWarning, match="'avail_car' says"):
        written().fit(data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        written(nests={}, availability={"car": "avail_car"}).fit(data)


def test_no_false_alarm(data):
    """Common ways to name coefficients give no warning."""
    data = data.rename(columns=lambda c: c.replace("gc", "cost"))
    for b in ("b_cost", "bcost", "beta1", "B_COST", "cost"):
        utilities = {
            m: f"asc_{m} + {b}*cost_{m} + beta2*ttme_{m}" for m in MODES
        }
        utilities["air"] = f"{b}*cost_air + beta2*ttme_air"
        model = nl.ChoiceModel(utilities, "choice")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.fit(data)
    utilities = {
        "air": "asc_1*ttme_air",
        "train": "asc_a + beta1*cost_train + beta2*ttme_train",
        "bus": "asc_b + beta2*ttme_bus",
        "car": "beta2*ttme_car",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nl.ChoiceModel(utilities, "choice").fit(data)
