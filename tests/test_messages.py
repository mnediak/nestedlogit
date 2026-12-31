"""Slips that used to give a message about something else."""
import copy
import pickle

import numpy as np
import pytest

import nestedlogit as nl
from nestedlogit.results import ADDED, AFTER_FIT
from nestedlogit.util import name_hint

from test_troubleshooting import UTILITIES, fit, model, wide


@pytest.mark.parametrize(
    "name", [*AFTER_FIT, "estimates", "predict", "elasticities", "summary"]
)
def test_results_of_the_model(name):
    with pytest.raises(AttributeError, match="Keep what fit returns"):
        getattr(model(), name)
    assert not hasattr(model(), name)


def test_every_attribute_of_the_results_is_known():
    result = fit()
    assert set(vars(result)) == set(AFTER_FIT)
    result.use_fit_null()
    assert set(vars(result)) - set(AFTER_FIT) <= set(ADDED)


def test_unknown_attributes():
    with pytest.raises(AttributeError, match="no attribute 'predcit'"):
        model().predcit
    with pytest.raises(AttributeError, match="have no 'predcit'$"):
        fit().predcit


@pytest.mark.parametrize("name", ADDED)
def test_what_to_call_first(name):
    result = fit(nests={"ground": ["train", "bus", "car"]})
    method = ADDED[name]
    with pytest.raises(AttributeError, match=rf"Call result\.{method}\(\)"):
        getattr(result, name)
    getattr(result, method)()
    assert getattr(result, name) is not None


def test_copies_still_work():
    result = fit()
    for again in (copy.deepcopy(result), pickle.loads(pickle.dumps(result))):
        np.testing.assert_array_equal(again.params, result.params)
    again = pickle.loads(pickle.dumps(copy.copy(model())))
    assert again.utilities == UTILITIES


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"nests": [["train", "bus"]]}, "nests must be a dict, such as"),
        ({"availability": ["car"]}, "availability must be a dict, such as"),
        ({"nest_params": ["n"]}, "nest_params must be a dict, such as"),
        ({"nests": {"bus": ["bus", "train"]}}, "such as 'bus_nest'"),
    ],
)
def test_wrong_kind_of_argument(arguments, message):
    with pytest.raises(ValueError, match=message):
        nl.ChoiceModel(UTILITIES, "choice", **arguments)


def test_nest_with_the_name_of_an_alternative():
    with pytest.raises(ValueError, match="is the name of a nest"):
        fit(nests={"bus": ["train", "car"]})


@pytest.mark.parametrize(
    "nests, message",
    [
        ({"fly": ["air"]}, "Nest 'fly' has only one member, 'air'"),
        ({"all": list(UTILITIES)}, "Nest 'all' contains every alternative"),
    ],
)
def test_nest_that_changes_nothing(nests, message):
    with pytest.warns(UserWarning, match=message):
        model(nests=nests)


def test_one_alternative():
    with pytest.warns(UserWarning, match="only one alternative, 'air'"):
        nl.ChoiceModel({"air": "b*gc_air"}, "choice")


@pytest.mark.parametrize(
    "use",
    [
        lambda result, row: result.predict(row),
        lambda result, row: result.elasticities("gc", row),
        lambda result, row: result.consumer_surplus(row, "b_cost"),
        lambda result, row: result.model.data and nl.data.to_dataframe(row),
    ],
    ids=["predict", "elasticities", "consumer_surplus", "to_dataframe"],
)
def test_single_values(use):
    row = wide().iloc[0].drop("choice").to_dict()
    with pytest.raises(ValueError, match="needs a list with a value for"):
        use(fit(), row)
    assert fit().predict({k: [v] for k, v in row.items()}).shape == (1, 4)


def test_yes_and_no():
    long = nl.load_travel()
    long["choice"] = long["choice"].map({0: "no", 1: "yes"})
    with pytest.raises(ValueError, match="For yes and no, use 1 and 0"):
        wide(long)
    choice = {m: f"took_{m}" for m in UTILITIES}
    took = {
        f"took_{m}": (wide()["choice"] == m).map({True: "yes", False: "no"})
        for m in UTILITIES
    }
    with pytest.raises(ValueError, match="For yes and no, use 1 and 0"):
        fit(wide(**took), choice=choice)
    with pytest.raises(ValueError) as error:
        fit(wide(gc_air=wide()["gc_air"].map("${}".format)))
    assert "yes" not in str(error.value)


@pytest.mark.parametrize(
    "name, known, hint",
    [
        ("Car", ["air", "car"], "car"),
        ("BUS", ["bus", "BUSES"], "bus"),
        ("bsu", ["bus", "car"], "bus"),
        ("trian", ["train", "car"], "train"),
        ("car", ["air", "bus"], None),
        (3, ["a", "b"], None),
    ],
)
def test_name_hints(name, known, hint):
    want = f" (did you mean {hint!r}?)" if hint else ""
    assert name_hint(name, known) == repr(name) + want


def test_variable_that_is_always_zero():
    data = wide(zero=0)
    utility = "a_air + b_cost*(gc_air + zero)"
    with pytest.warns(UserWarning, match="'zero' is 0 in every row"):
        table = fit(data, air=utility).elasticities("zero")
    assert (table == 0).all(axis=None)


def test_summary_labels():
    text = str(fit(nests={"ground": ["train", "bus", "car"]}))
    assert "lambda of ground" in text and "Parameters:" in text
    assert "Df " not in text
    text.encode("ascii")  # some consoles can't print more
    assert max(map(len, text.split("\n"))) <= 82


def test_summary_of_a_shared_lambda():
    nests = {"g": ["train", "bus", "car"]}
    shared = nl.ChoiceModel(
        UTILITIES, "choice", nests, nest_params={"lam": ["g"]}
    )
    assert "lam (lambda)" in str(shared.fit(wide()))
    assert shared.fit(wide()).estimates.index[-1] == "lam"
