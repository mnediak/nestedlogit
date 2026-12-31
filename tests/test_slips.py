"""Slips that give a wrong answer without an error."""
import pickle
import warnings

import numpy as np
import pytest

import nestedlogit as nl
from nestedlogit import formula, slips

from test_troubleshooting import UTILITIES, fit, model, wide


def said(function, *args, **kwargs):
    """The warnings of a call, on one line."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(*args, **kwargs)
    # each must point at this file, not at the package
    assert all(w.filename == __file__ for w in caught)
    return " | ".join(str(w.message) for w in caught)


def checked(utilities, data, capsys, **kwargs):
    capsys.readouterr()
    nl.ChoiceModel(utilities, "choice", **kwargs).check(data)
    return " ".join(capsys.readouterr().out.split())


# tables for "what if"


ASK = {
    "predict": lambda result, table: result.predict(table),
    "elasticities": lambda result, table: result.elasticities("gc", table),
    "diversion": lambda result, table: result.diversion("gc", table),
    "surplus": lambda result, table: result.consumer_surplus(table, "b_cost"),
}


@pytest.mark.parametrize("ask", ASK)
def test_misspelt_column(ask):
    data = wide()
    dearer = data.assign(gc_trian=data["gc_train"] + 20)
    text = said(ASK[ask], fit(), dearer)
    assert text.count("|") == 0
    assert "new column 'gc_trian'. If you meant 'gc_train'" in text


@pytest.mark.parametrize("ask", ["predict", "elasticities", "diversion"])
def test_change_that_the_model_does_not_see(ask):
    data = wide()
    dearer = data.assign(invc_train=data["invc_train"] + 20)
    text = said(ASK[ask], fit(), dearer)
    assert "only change is in ['invc_train']" in text


def test_table_changed_in_place():
    data = wide()
    result = pickle.loads(pickle.dumps(fit(data)))
    data["invc_train"] += 20
    assert "only change is in ['invc_train']" in said(result.predict, data)


def test_no_change_in_surplus():
    data, result = wide(), fit()
    same = "same in every column that the model uses"
    assert same in said(result.consumer_surplus, data, "b_cost")
    other = data.assign(invc_train=1)
    assert same in said(result.consumer_surplus, other, "b_cost", data)
    dearer = data.assign(gc_train=data["gc_train"] + 20)
    assert not said(result.consumer_surplus, dearer, "b_cost", data)
    before = data.assign(gc_trian=1)
    text = said(result.consumer_surplus, dearer, "b_cost", before)
    assert "'gc_trian'" in text


def test_tables_without_a_slip():
    data, result = wide(), fit()
    data["gc_train_2"] = 1.0
    fine = [
        wide(),
        data,
        data.assign(gc_train=1.0, invc_train=1.0),
        data.assign(note="x", segment=2),
        data[:50].assign(invc_train=1.0),
        data.reset_index(drop=True).assign(invc_train=1.0),
        {name: list(data[name]) for name in data if name != "choice"},
    ]
    for table in fine:
        assert not said(result.predict, table)
    assert not said(result.elasticities, "gc")


def test_numbered_columns():
    """cost_2 next to cost_1 is a new column on purpose."""
    data = wide(cost_1=wide()["gc_train"])
    train = UTILITIES["train"].replace("gc_train", "cost_1")
    result = nl.ChoiceModel({**UTILITIES, "train": train}, "choice").fit(data)
    assert not said(result.predict, data.assign(cost_2=1.0))
    assert "'cots_1'" in said(result.predict, data.assign(cots_1=1.0))


def test_blanks_in_used_columns():
    """They are allowed where an alternative is unavailable."""
    data = wide(gc_train=[np.nan, *wide()["gc_train"][1:]])
    assert slips.same_values(data, data.copy(), ["gc_train"])
    assert not slips.same_values(data, wide(), ["gc_train"])


def test_blanks_and_text_in_unused_columns():
    data = wide(note="x", size=np.nan)
    result = fit(data)
    assert not said(result.predict, data.assign(note="y"))
    assert "['size']" in said(result.predict, data.assign(size=1.0))


def test_the_engine_does_not_look():
    data, engine = wide(), model().build(wide())
    params = fit().params
    assert not said(engine.predict, params, data.assign(invc_train=1.0))


# utilities


def test_opposite_signs(capsys):
    wrong = {**UTILITIES, "car": "-b_cost*gc_car + b_wait*ttme_car"}
    message = (
        "'b_cost' is added in the utility of ['air', 'train', 'bus'] but "
        "subtracted in that of ['car']"
    )
    assert message in checked(wrong, wide(), capsys)
    assert message in said(nl.ChoiceModel(wrong, "choice").fit, wide())


@pytest.mark.parametrize(
    "changes",
    [
        # minus everywhere
        {m: t.replace("b_cost", "- b_cost") for m, t in UTILITIES.items()},
        # both signs in one utility
        {"air": "a_air + b_cost*gc_air - b_cost*invc_air"},
        {"air": "a_air + b_cost*(gc_air - invc_air)"},
        # both signs in one, minus in the others
        {
            "air": "a_air + b_cost*gc_air - b_cost*invc_air",
            "train": "a_train - b_cost*gc_train",
            "bus": "a_bus - b_cost*gc_bus",
            "car": "-b_cost*gc_car",
        },
        # a constant and a person's variable that add to zero
        {"car": "-a_air + b_cost*gc_car"},
        {"air": "a_air + b*hinc", "train": "a_train - b*hinc"},
    ],
    ids=[
        "all minus", "two terms", "difference", "mixed", "constant", "income"
    ],
)
def test_signs_that_are_meant(changes, capsys):
    utilities = {**UTILITIES, **changes}
    assert "opposite effects" not in checked(utilities, wide(), capsys)


@pytest.mark.parametrize(
    "text, sign",
    [
        ("-1 * x", -1),
        ("-x", -1),
        ("-(x + y)", -1),
        ("-2 * x / 3", -1),
        ("x / -2", -1),
        ("-(-x)", 1),
        ("+x", 1),
        ("x - y", 1),
        ("-1 * log(x)", -1),
    ],
)
def test_sign_of_an_expression(text, sign):
    assert formula.sign(formula.parse(text)) == sign


def test_copied_line(capsys):
    copied = {**UTILITIES, "bus": UTILITIES["bus"].replace("gc_bus", "gc_car")}
    message = "The utility of 'bus' uses 'gc_car', not 'gc_bus'"
    text = checked(copied, wide(), capsys)
    assert message in text and "'gc_bus' is not used, but" not in text
    assert message in said(nl.ChoiceModel(copied, "choice").fit, wide())
    logs = {**copied, "bus": "a_bus + b*log(gc_car)"}
    assert message in checked(logs, wide(), capsys)


def test_columns_of_others_that_are_meant(capsys):
    """The price of a rival next to the own price, and one for a nest."""
    rival = {**UTILITIES, "bus": UTILITIES["bus"] + " + b_rival*gc_train"}
    assert "If you copied" not in checked(rival, wide(), capsys)
    nested = {**UTILITIES, "public": "b_size*gc_air"}
    nests = {"public": ["train", "bus"]}
    data = wide(gc_public=1.0)
    text = checked(nested, data, capsys, nests=nests)
    assert "uses 'gc_air', not 'gc_public'" not in text


def test_names_that_end_alike(capsys):
    """gc_night_bus belongs to night_bus, not to bus."""
    data = wide(gc_night_bus=wide()["gc_car"], choice="night_bus")
    utilities = {"bus": "b*gc_bus", "night_bus": "b*gc_night_bus"}
    text = checked(utilities, data, capsys)
    assert "If you copied" not in text
    text = checked({**utilities, "bus": "b*gc_night_bus"}, data, capsys)
    assert "'bus' uses 'gc_night_bus', not 'gc_bus'" in text


def test_no_own_column_to_suggest(capsys):
    shared = {**UTILITIES, "bus": UTILITIES["bus"].replace("gc_bus", "gc_car")}
    data = wide().drop(columns="gc_bus")
    assert "If you copied" not in checked(shared, data, capsys)


def test_forgotten_variable(capsys):
    short = {**UTILITIES, "bus": "a_bus + b_wait*ttme_bus"}
    message = (
        "'gc_bus' is not used, but 'b_cost' multiplies 'gc' for "
        "['air', 'train', 'car']"
    )
    assert message in checked(short, wide(), capsys)
    # often meant, so it does not interrupt
    assert not said(nl.ChoiceModel(short, "choice").fit, wide())
    # the waiting time of the car is always 0
    short = {**UTILITIES, "car": "b_cost*gc_car"}
    assert "If it was forgotten" not in checked(short, wide(), capsys)


def test_no_doubts_about_the_model_of_the_guide(capsys):
    text = checked(
        UTILITIES, wide(), capsys, nests={"g": ["train", "bus", "car"]}
    )
    assert "No problems found" in text
