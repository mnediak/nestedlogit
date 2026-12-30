"""Misspelt or repeated names stop with a message that says what to fix."""
import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl
from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

PUB = {"pub": ["train", "bus"]}


def coefs(**changes):
    return {**TRAVEL_COEFS, **changes}


@pytest.mark.parametrize("name", ["hinc", "gc_air"])
def test_repeated_column(travel, name):
    df = pd.concat([travel, travel[[name]]], axis=1)
    with pytest.raises(ValueError, match=f"more than one column.*'{name}'"):
        make_model(df, {}, TRAVEL_COEFS)


def test_columns_that_are_the_same_as_text():
    with pytest.raises(ValueError, match="more than one column"):
        nl.data.SimpleModelData(pd.DataFrame([[1, 2]], columns=[1, "1"]))


def test_choices_and_attributes_may_share_names():
    """As documented, they then get the prefixes y and x."""
    data = nl.data.SimpleModelData((np.eye(2), np.ones((2, 2))))
    assert list(data.columns) == ["y0", "y1", "x0", "x1"]


@pytest.mark.parametrize(
    "changes, message",
    [
        (
            {"gc": {"gc_bsu": ["bus"]}},
            r"coefficient 'gc': 'gc_bsu' \(did you mean 'gc_bus'\?\)",
        ),
        (
            {"gc": {"gc_bus": ["bsu"]}},
            r"'gc' refers to 'bsu' \(did you mean 'bus'\?\)",
        ),
        ({"a_bus": {None: "bus"}}, r"'a_bus' needs a list: \['bus'\]"),
    ],
    ids=["column", "alternative", "string"],
)
def test_misspelt_name_in_a_coefficient(travel, changes, message):
    with pytest.raises(ValueError, match=message):
        make_model(travel, PUB, coefs(**changes))


def test_every_missing_column_is_listed(travel):
    df = travel.drop(columns=["gc_air", "ttme_car"])
    with pytest.raises(ValueError) as error:
        make_model(df, {}, TRAVEL_COEFS)
    text = str(error.value)
    assert "'gc_air'" in text and "'ttme_car'" in text
    assert "The columns are 'air'" in text


def test_long_list_of_columns_is_shortened(travel):
    extra = pd.DataFrame(0.0, travel.index, [f"z{i}" for i in range(30)])
    df = pd.concat([travel, extra], axis=1)
    with pytest.raises(ValueError, match="'z6' and 23 more"):
        make_model(df, {}, coefs(b={"zz": ["bus"]}))


@pytest.mark.parametrize(
    "classes, availability_vars, message",
    [
        ({"air": "air", "bus": "buss"}, {}, "choices of 'bus': 'buss'"),
        (["air", "bus"], {"air": "av_air"}, "availability of 'air'"),
        ({"air": "air", "bus": "air"}, {}, r"\['air'\] is used more than"),
        (["air", "bus", "air"], {}, "classes has a repeated name"),
    ],
    ids=["choice column", "availability", "shared column", "repeated class"],
)
def test_wrong_alternatives(travel, classes, availability_vars, message):
    data = nl.data.SimpleModelData(travel)
    with pytest.raises(ValueError, match=message):
        nl.NestedLogitModel(
            data,
            classes,
            availability_vars=availability_vars,
            coefficients={"a": {None: ["air"]}},
        )


@pytest.mark.parametrize(
    "nests, message",
    [
        ({"pub": ["train", "bsu"]}, r"'bsu' \(did you mean 'bus'\?\)"),
        ({"pub": "train"}, r"must be a list: \['train'\]"),
    ],
)
def test_wrong_nest_members(travel, nests, message):
    with pytest.raises(ValueError, match=message):
        make_model(travel, nests, TRAVEL_COEFS)


@pytest.mark.parametrize(
    "names, message",
    [
        (["pbu"], r"'pbu' \(did you mean 'pub'\?\)"),
        (["bus"], "'bus'.*not in"),
        ("pub", r"needs a list: \['pub'\]"),
        ([], "'lam' has no nests"),
    ],
)
def test_wrong_nest_params(travel, names, message):
    with pytest.raises(ValueError, match=message):
        make_model(travel, PUB, TRAVEL_COEFS, nest_params={"lam": names})


@pytest.mark.parametrize("argument", ["start_params", "lbx", "ubx"])
def test_misspelt_parameter_in_fit(travel, argument):
    """A misspelt bound was ignored, so the fit answered another question."""
    model = make_model(travel, PUB, TRAVEL_COEFS)
    with pytest.raises(ValueError, match=r"'pbu' \(did you mean 'pub'\?\)"):
        model.fit(ipopt_options=QUIET, **{argument: {"pbu": 0.5}})


def test_misspelt_parameter_in_predict(travel):
    model = make_model(travel, PUB, TRAVEL_COEFS)
    with pytest.raises(ValueError, match="did you mean 'a_air'"):
        model.predict({"a_ari": 5.0}, travel)


def test_ways_to_pass_parameters(travel):
    model = make_model(travel, PUB, TRAVEL_COEFS)
    values = np.array([5.0, 4.0, 3.0, -0.015, -0.09, 0.8])
    series = pd.Series(values, model.param_names)
    want = model.loglike(values)
    assert model.loglike(series) == want
    assert model.loglike(series[::-1]) == want
    assert model.loglike(series.to_dict()) == want
    with pytest.raises(ValueError, match="not a list"):
        model.loglike(list(values))
