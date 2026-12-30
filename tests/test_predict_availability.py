"""Availability in the data for a prediction must be 0 or 1."""
import numpy as np
import pandas as pd
import pytest

from helpers import make_model
from reference import (
    MODES, TRAVEL_COEFS, TRAVEL_PARAMS, reference_probs, travel_utilities,
)

NESTS = {"pub": ["train", "bus"]}
PARAMS = {**TRAVEL_PARAMS, "pub": 0.6}
AVAIL = {"train": "has_train", "bus": "has_bus"}


@pytest.fixture
def limited(travel):
    """Every third traveller has no train, every fifth no bus."""
    rows = np.arange(len(travel))
    return travel.assign(
        has_train=(rows % 3 > 0).astype(float),
        has_bus=(rows % 5 > 0).astype(float),
    )


@pytest.fixture
def model(travel):
    """Estimated where everything was available."""
    return make_model(
        travel.assign(has_train=1.0, has_bus=1.0),
        NESTS,
        TRAVEL_COEFS,
        availability_vars=AVAIL,
    )


def simulate(model, exog):
    return model.generate_endog(np.random.default_rng(1), PARAMS, exog)


@pytest.mark.parametrize("dtype", [float, int, bool, "boolean"])
def test_zero_and_one_are_accepted(limited, model, dtype):
    V = travel_utilities(limited, TRAVEL_PARAMS)
    avail = {m: limited[name] for m, name in AVAIL.items()}
    want = reference_probs(V, NESTS, {"pub": 0.6}, avail)
    probs = model.predict(
        PARAMS, limited.astype({name: dtype for name in AVAIL.values()})
    )
    for m in MODES:
        np.testing.assert_allclose(probs[m], want[m], atol=1e-10)


@pytest.mark.parametrize("bad", [0.5, 2.0, -1.0, 1.0001, np.inf])
@pytest.mark.parametrize("as_array", [False, True])
@pytest.mark.parametrize("use", ["predict", "simulate"])
def test_other_values_are_an_error(limited, model, bad, as_array, use):
    limited.loc[[7, 9], "has_bus"] = bad
    exog = limited[model.exog_names]
    exog = exog.to_numpy() if as_array else exog
    message = r"'has_bus' must be 0 or 1, but is .* in row 7 \(2 row"
    with pytest.raises(ValueError, match=message):
        if use == "predict":
            model.predict(PARAMS, exog)
        else:
            simulate(model, exog)


def test_missing_availability_gives_missing_probabilities(limited, model):
    want = model.predict(PARAMS, limited)
    limited.loc[7, "has_bus"] = np.nan
    probs = model.predict(PARAMS, limited)
    assert probs.loc[7].isna().all()
    pd.testing.assert_frame_equal(probs.drop(index=7), want.drop(index=7))
    with pytest.raises(ValueError, match=r"1 row\(s\), first row 7"):
        simulate(model, limited)


def test_attribute_can_have_any_value(limited, model):
    probs = model.predict(PARAMS, limited.assign(gc_air=0.5))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
