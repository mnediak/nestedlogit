"""One name can't stand for two parameters."""
import pytest

from helpers import QUIET, make_model
from reference import TRAVEL_COEFS

PUB = {"pub": ["train", "bus"]}
TWO = {**PUB, "priv": ["air", "car"]}
OTHERS = {k: v for k, v in TRAVEL_COEFS.items() if k != "gc"}


@pytest.mark.parametrize(
    "coefs",
    [
        {**OTHERS, "pub": TRAVEL_COEFS["gc"]},
        {"pub": TRAVEL_COEFS["gc"], **OTHERS},
    ],
    ids=["last", "first"],
)
@pytest.mark.parametrize("nests", [PUB, TWO], ids=["one nest", "two nests"])
def test_coefficient_with_the_name_of_a_nest(travel, nests, coefs):
    with pytest.raises(ValueError, match="'pub' is both a coefficient and"):
        make_model(travel, nests, coefs)


def test_coefficient_with_the_name_of_a_nest_param(travel):
    with pytest.raises(ValueError, match="'gc' is both a coefficient and"):
        make_model(travel, PUB, TRAVEL_COEFS, nest_params={"gc": ["pub"]})


def test_nest_with_two_parameters(travel):
    params = {"one": ["pub"], "two": ["pub", "priv"]}
    with pytest.raises(ValueError, match="'pub' is in more than one entry"):
        make_model(travel, TWO, TRAVEL_COEFS, nest_params=params)


def test_nest_param_with_the_name_of_another_nest(travel):
    with pytest.raises(ValueError, match="'pub' in nest_params is also"):
        make_model(travel, TWO, TRAVEL_COEFS, nest_params={"pub": ["priv"]})


@pytest.mark.parametrize(
    "nests, coefs, nest_params, name, value",
    [
        (PUB, {**OTHERS, "pub": TRAVEL_COEFS["gc"]}, {"lam": ["pub"]},
         "lam", 0.8211),
        (PUB, TRAVEL_COEFS, {"pub": ["pub"]}, "pub", 0.8211),
        (PUB, {**OTHERS, "bus": TRAVEL_COEFS["gc"]}, {}, "bus", -0.0164),
        (TWO, TRAVEL_COEFS, {"pub": ["pub", "priv"]}, "pub", 1.0),
    ],
    ids=["nest renamed", "own name", "alternative", "shared"],
)
@pytest.mark.filterwarnings("ignore:.*is held at")
def test_names_that_are_clear(travel, nests, coefs, nest_params, name, value):
    model = make_model(travel, nests, coefs, nest_params=nest_params)
    params = model.params_dict(model.fit(ipopt_options=QUIET).params)
    assert len(params) == 6
    assert params[name] == pytest.approx(value, abs=1e-4)
