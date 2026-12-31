"""show() and check(): what they print, and that it agrees with the fit."""
import warnings

import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl
from reference import MODES, travel_long

NESTS = {"ground": ["train", "bus", "car"]}
UTILITIES = {
    "air": "a_air + gc*gc_air",
    "train": "a_train + gc*gc_train",
    "bus": "a_bus + gc*gc_bus",
    "car": "gc*gc_car",
}


@pytest.fixture
def data():
    return nl.long_to_wide(travel_long(), "individual", "mode", "choice")


def written(changes={}, nests=NESTS, choice="choice", **kwargs):
    return nl.ChoiceModel(
        {**UTILITIES, **changes}, nests=nests, choice=choice, **kwargs
    )


def checked(model, data, capsys):
    """What check prints, on one line. It must not warn, raise or return."""
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.check(data) is None
    return " ".join(capsys.readouterr().out.split())


def undetermined(model, data):
    return model._undetermined(model.build(data), data)


def test_show(capsys):
    model = written(
        {"air": "a_air\n   + gc*gc_air", "ground": "inc*hinc"},
        availability={"car": "avail_car"},
    )
    model.show()
    assert capsys.readouterr().out == """\
Utilities
  air     a_air + gc*gc_air
  train   a_train + gc*gc_train
  bus     a_bus + gc*gc_bus
  car     gc*gc_car
  ground  inc*hinc  (added to each of: train, bus, car)

Nests
  ground  (lambda: ground)
    train
    bus
    car
  air

Choice
  the name in column 'choice'

Availability
  car: where column 'avail_car' is 1
  the others: always
"""
    print(model)
    printed = capsys.readouterr().out
    model.show()
    assert printed == capsys.readouterr().out


def test_show_other_forms():
    text = repr(
        written(
            nests={"public": ["train", "bus"], "ground": ["public", "car"]},
            nest_params={"lam": ["public", "ground"]},
            choice={m: "n_" + m for m in MODES},
        )
    )
    tree = (
        "Nests\n  ground  (lambda: lam)\n    public  (lambda: lam)\n"
        "      train\n      bus\n    car\n  air\n"
    )
    assert tree in text
    assert "Choice\n  air: column 'n_air'\n" in text
    assert text.endswith("Availability\n  always")
    everywhere = {m: "avail_" + m for m in MODES}
    text = repr(written(nests={}, availability=everywhere))
    assert "Nests\n  none\n" in text
    assert text.endswith("  car: where column 'avail_car' is 1")


def test_check(data, capsys):
    text = checked(written({"air": "a_air + gc*log(gc_air)"}), data, capsys)
    assert "210 rows, 210 choices" in text
    assert "chosen percent offered air 58 27.6 210 train 63 30.0 210" in text
    assert "a_air constant (air) gc log(gc_air) (air); gc_train (tr" in text
    assert "Nest parameters ground lambda of ground" in text
    assert "Columns not used: 'hinc', 'ttme_air'," in text
    assert text.endswith("No problems found.")


def test_output_is_plain_ascii(data, capsys):
    """Windows can't always print other characters."""
    model = written()
    model.show()
    model.check(data)
    assert capsys.readouterr().out.isascii()


def test_check_counts(capsys):
    df = pd.DataFrame(
        {
            "n_a": [3, 1, 0],
            "n_b": [2, 0, 4],
            "n_c": [0, 5, 5],
            "x": [1.0, 2.0, 4.0],
            "ok": [0, 1, 1],
        }
    )
    model = nl.ChoiceModel(
        {"a": "k", "b": "b*x", "c": "0"},
        {"a": "n_a", "b": "n_b", "c": "n_c"},
        availability={"c": "ok"},
    )
    text = checked(model, df, capsys)
    assert "3 rows, 20 choices" in text
    assert "a 4 20.0 20 b 6 30.0 20 c 10 50.0 15" in text
    assert "not used" not in text
    df["n_a"] = [0.5, 0.25, 0]
    assert "a 0.75 " in checked(model, df, capsys)


def test_check_does_not_change_or_estimate(data, capsys, monkeypatch):
    def fit(*args, **kwargs):
        raise AssertionError

    monkeypatch.setattr(nl.NestedLogitModel, "fit", fit)
    before = data.copy()
    checked(written(), data, capsys)
    pd.testing.assert_frame_equal(data, before)


@pytest.mark.parametrize(
    "changes, edit, message",
    [
        ({"air": "gc*gc_airr"}, {}, "Utility of 'air': 'gc * gc_airr'"),
        ({}, {"gc_air": np.nan}, "'gc_air' is missing"),
        ({}, {"choice": "plane"}, "'plane'"),
        ({}, {"gc_air": "dear"}, "'gc_air' must be numbers"),
    ],
    ids=["utility", "blank", "label", "text"],
)
def test_check_prints_mistakes(data, capsys, changes, edit, message):
    for column, value in edit.items():
        data[column] = data[column].astype(object)
        data.loc[4, column] = value
    text = checked(written(changes), data, capsys)
    assert text.startswith("Correct this, then run check again: - ")
    assert message in text
    with pytest.raises(ValueError):
        written(changes).fit(data)


def test_check_prints_the_warnings(data, capsys):
    data["avail_car"] = (data["choice"] == "car").astype(int)
    text = checked(written({"grond": "k"}, nests={}), data, capsys)
    assert "Look at these before estimating" in text
    assert "Nobody chose 'grond'" in text and "'avail_car' says" in text
    assert "No problems" not in text
    utilities = {**dict.fromkeys(MODES, "0"), "air": "b*gc"}
    text = checked(nl.ChoiceModel(utilities, "mode"), travel_long(), capsys)
    assert "long_to_wide" in text


@pytest.mark.parametrize(
    "changes, nests, want",
    [
        ({}, {}, []),
        (
            {"air": "a_air + gc*gc_air + ttme*ttme_air"},
            {"x": ["train", "bus"], "y": ["air", "car"]},
            [],
        ),
        ({"car": "a_car + gc*gc_car"}, {}, ["a_" + m for m in MODES]),
        ({m: UTILITIES[m] + " + i*hinc" for m in MODES}, NESTS, ["i"]),
        ({"air": "a_air + gc*gc_air + i*one"}, {}, ["a_air", "i"]),
        ({"air": "a_air + gc*gc_air + i*zero"}, {}, ["i"]),
        ({}, {"solo": ["car"]}, ["solo"]),
        (dict(zip(MODES, "abc0")), NESTS, ["a", "b", "c", "ground"]),
    ],
    ids=["none", "nested", "constants", "all", "one", "zero", "solo", "lam"],
)
@pytest.mark.filterwarnings("ignore")
def test_undetermined_agrees_with_the_fit(data, capsys, changes, nests, want):
    data["one"], data["zero"] = 1.0, 0.0
    model = written(changes, nests)
    assert sorted(undetermined(model, data)) == sorted(want)
    assert sorted(model.fit(data).undetermined) == sorted(want)
    text = checked(model, data, capsys)
    assert ("No data of this kind can determine" in text) is bool(want)


@pytest.mark.parametrize("scale, offset", [(1e-6, 0), (1e6, 0), (1, 1e5)])
def test_units_do_not_matter(data, scale, offset):
    for m in MODES:
        data["gc_" + m] = data["gc_" + m] * scale + offset
    assert undetermined(written(), data) == []


def test_an_alternative_named_self(data, capsys):
    data["choice"] = data["choice"].replace("car", "self")
    model = nl.ChoiceModel(
        {"air": "a", "train": "b", "bus": "c", "self": "g*gc_car"}, "choice"
    )
    assert checked(model, data, capsys).endswith("No problems found.")


# found with check: 0 * exp(large) was NaN


@pytest.mark.parametrize("nests", [{}, {"n": ["a", "b"]}, {"n": ["b", "c"]}])
def test_unavailable_with_very_low_utilities(nests):
    df = pd.DataFrame(
        {"a": [0, 1], "b": [1, 0], "c": [0, 0], "x": [1.0, 2], "ok": [0, 1]}
    )
    model = nl.NestedLogitModel(
        df,
        ["a", "b", "c"],
        nests=nests,
        coefficients={"low": {None: ["b", "c"]}, "k": {"x": ["b"]}},
        availability_vars={"a": "ok"},
    )
    params = {"low": 0.0, "k": 0.4, **({"n": 0.6} if nests else {})}
    want = model.predict(params, df[:1])
    assert want["a"][0] == 0
    params["low"] = -2000.0
    got = model.predict(params, df[:1])
    np.testing.assert_allclose(got, want, rtol=1e-10)
    # nothing known about availability: no answer
    unknown = model.predict(params, df[:1].assign(ok=np.nan))
    assert unknown.isna().all(axis=None)


@pytest.mark.parametrize("term", ["b*hinc", "b"])
def test_nothing_differs_between_the_alternatives(data, capsys, term):
    model = nl.ChoiceModel({m: term for m in MODES}, choice="choice")
    text = checked(model, data, capsys)
    assert "No data of this kind can determine ['b']" in text
    with pytest.warns(UserWarning, match="do not determine .*b"):
        assert model.fit(data).undetermined == ["b"]
