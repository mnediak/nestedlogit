"""A column of choices can't also explain them."""
import pytest

import nestedlogit as nl

from helpers import make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}


@pytest.mark.parametrize("column", ["car", "bus"])
def test_as_an_attribute(travel, column):
    coefs = {**TRAVEL_COEFS, "gc": {"gc_air": ["air"], column: ["car"]}}
    message = f"'{column}' has the choices of '{column}'.*coefficient 'gc'"
    with pytest.raises(ValueError, match=message):
        make_model(travel, NESTS, coefs)


def test_as_availability(travel):
    with pytest.raises(ValueError, match="the availability of 'air'"):
        make_model(
            travel, NESTS, TRAVEL_COEFS, availability_vars={"air": "air"}
        )


def test_every_use_is_listed_with_the_column_name(travel):
    """The alternative and its column can have different names."""
    df = travel.rename(columns={"car": "drove"})
    coefs = {"x": {"drove": ["bus"]}, **TRAVEL_COEFS, "y": {"air": ["bus"]}}
    with pytest.raises(ValueError) as error:
        nl.NestedLogitModel(
            nl.data.SimpleModelData(df),
            {**{m: m for m in MODES}, "car": "drove"},
            coefficients=coefs,
        )
    text = str(error.value)
    assert "'drove' has the choices of 'car'" in text
    assert "coefficient 'x'" in text and "coefficient 'y'" in text


def test_coefficient_with_the_name_of_an_alternative(travel):
    """Only columns matter: this is a constant, as in fit_null."""
    make_model(travel, NESTS, {"car": {None: ["car"]}})


def test_column_of_an_alternative_that_is_left_out(travel):
    """Not a choice in this model, so it is an ordinary column."""
    data = nl.data.SimpleModelData(travel)
    nl.NestedLogitModel(
        data, ["air", "train"], coefficients={"b": {"car": ["air"]}}
    )
