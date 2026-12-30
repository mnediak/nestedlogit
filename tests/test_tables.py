"""Ordinary tables, one choice column, and long data."""
import warnings

import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl
from reference import MODES, TRAVEL_COEFS, travel_long

NESTS = {"ground": ["train", "bus", "car"]}


def model(data, coefs=TRAVEL_COEFS, classes=MODES, **kwargs):
    return nl.NestedLogitModel(
        data, classes, nests=NESTS, coefficients=coefs, **kwargs
    )


def one_column(travel):
    """The travel data with the name of the chosen mode in a column."""
    return travel.drop(columns=MODES).assign(mode=travel[MODES].idxmax(axis=1))


def to_wide(long, **kwargs):
    return nl.long_to_wide(
        long, person="individual", alternative="mode", **kwargs
    )


@pytest.fixture
def long():
    return travel_long()


def assert_same_fit(a, b):
    a, b = a.fit(), b.fit()
    assert a.model.param_names == b.model.param_names
    np.testing.assert_allclose(a.params, b.params, rtol=1e-9)
    np.testing.assert_allclose(a.bse, b.bse, rtol=1e-9)
    assert a.llf == pytest.approx(b.llf, rel=1e-13)
    assert a.bic == pytest.approx(b.bic, rel=1e-13)


# ordinary tables


@pytest.mark.parametrize(
    "convert",
    [lambda df: df, lambda df: df.to_dict("list")],
    ids=["DataFrame", "dict"],
)
def test_no_wrapper_is_needed(travel, convert):
    assert_same_fit(
        model(convert(travel)), model(nl.data.SimpleModelData(travel))
    )


def test_two_arrays():
    y = np.eye(3)[[0, 1, 2, 0, 1, 0]]
    x = np.arange(18.0).reshape(6, 3) % 5
    result = nl.NestedLogitModel(
        (y, x),
        ["y0", "y1", "y2"],
        coefficients={"b": {f"x{j}": [f"y{j}"] for j in range(3)}},
    ).fit()
    assert result.converged


def test_the_table_is_not_changed(travel):
    data = one_column(travel)
    data.columns = [*data.columns[:-1], ("mode", "")]
    before = data.copy()
    model(data, choice="mode").fit()
    pd.testing.assert_frame_equal(data, before)


# one choice column


def test_one_choice_column(travel):
    assert_same_fit(model(one_column(travel), choice="mode"), model(travel))


@pytest.mark.parametrize("kind", ["category", "int", "float", "str"])
def test_kinds_of_choice_column(travel, kind):
    data = one_column(travel)
    names = MODES
    if kind == "category":
        data["mode"] = data["mode"].astype("category")
    else:
        codes = data["mode"].map({m: i for i, m in enumerate(MODES)})
        data["mode"] = codes.astype(kind)
        names = [0, 1, 2, 3]
    coefs = {
        "k": {None: [names[0]]},
        "gc": {"gc_" + m: [n] for m, n in zip(MODES, names)},
    }
    got = nl.NestedLogitModel(
        data, names, coefficients=coefs, choice="mode"
    ).fit()
    want = nl.NestedLogitModel(
        travel,
        MODES,
        coefficients={
            "k": {None: ["air"]},
            "gc": {"gc_" + m: [m] for m in MODES},
        },
    ).fit()
    np.testing.assert_allclose(got.params, want.params, rtol=1e-9)
    assert list(got.predict(data).columns) == [str(n) for n in names]


def test_prediction_needs_no_choices(travel):
    data = one_column(travel)
    result = model(data, choice="mode").fit()
    predicted = result.predict(data.drop(columns="mode"))
    assert list(predicted.columns) == MODES
    # the constants make the model reproduce the shares
    logit = result.model.fit_no_nests()
    shares = data["mode"].value_counts(normalize=True)[MODES]
    np.testing.assert_allclose(logit.predict(data).mean(), shares, rtol=1e-5)


def test_unused_column_with_the_name_of_an_alternative(travel):
    data = one_column(travel)
    assert_same_fit(
        model(data.assign(car="owns one"), choice="mode"), model(travel)
    )
    with pytest.raises(ValueError, match=r"\['car'\] are names of alt.*Ren"):
        model(
            data.assign(car=1.0),
            {**TRAVEL_COEFS, "own": {"car": ["car"]}},
            choice="mode",
        )


def test_wrong_choices(travel):
    data = one_column(travel)
    misspelt = data.replace({"mode": {"train": "trian"}})
    with pytest.raises(
        ValueError, match=r"'trian' \(did you mean 'train'\?\), in 63 row"
    ):
        model(misspelt, choice="mode")
    data.loc[7, "mode"] = None
    with pytest.raises(ValueError, match=r"blank in 1 row\(s\), first in row"):
        model(data, choice="mode")


def test_wrong_use_of_choice(travel):
    data = one_column(travel)
    with pytest.raises(ValueError, match=r"'mod' \(did you mean 'mode'\?\)"):
        model(data, choice="mod")
    with pytest.raises(ValueError, match="must be a list"):
        model(data, classes={m: m for m in MODES}, choice="mode")
    with pytest.raises(ValueError, match="'mode' has the choices"):
        model(data, {"b": {"mode": ["air"]}}, choice="mode")
    tables = {"t": data.drop(columns="mode")}
    indexed = nl.data.IndexedModelData({"t": np.arange(len(data))}, tables)
    with pytest.raises(ValueError, match="needs an ordinary table"):
        model(indexed, choice="mode")


# advice for the other layouts


def test_advice_when_there_is_one_choice_column(travel):
    with pytest.raises(ValueError, match='add choice="mode"') as error:
        model(one_column(travel))
    assert "did you mean" not in str(error.value)


def test_no_advice_without_such_a_column(travel):
    with pytest.raises(ValueError) as error:
        model(travel.drop(columns=MODES))
    assert "choice=" not in str(error.value)
    # one alternative has a column, so the name is misspelt
    with pytest.raises(ValueError, match=r"did you mean 'trains'\?"):
        model(travel.rename(columns={"train": "trains"}), classes=MODES)


def test_long_data_without_conversion(long):
    coefs = {"b": {"gc": ["air"]}}
    with pytest.raises(ValueError, match="long_to_wide"):
        model(long, coefs)
    with pytest.raises(ValueError, match="long_to_wide"):
        model(long, coefs, choice="choice")
    with pytest.warns(UserWarning, match="long_to_wide"):
        model(long, coefs, choice="mode")
    # a few such groups can occur by chance
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model(long[:8], coefs, choice="mode")


# long data


def test_long_to_wide(long, travel):
    wide = to_wide(long, chosen="choice")
    want = one_column(travel).rename(columns={"mode": "choice"})
    assert list(wide.columns) == ["choice", "hinc"] + [
        f"{c}_{m}" for c in ("gc", "ttme") for m in MODES
    ]
    assert wide.index.name == "individual"
    assert wide["choice"].tolist() == want["choice"].tolist()
    np.testing.assert_array_equal(
        wide[wide.columns[1:]], want[wide.columns[1:]]
    )
    assert_same_fit(model(wide, choice="choice"), model(travel))


def test_order_of_rows_does_not_matter(long):
    wide = to_wide(long, chosen="choice")
    mixed = long.sample(frac=1, random_state=1)
    again = to_wide(mixed, chosen="choice")
    pd.testing.assert_frame_equal(
        again.loc[wide.index, wide.columns], wide, check_names=False
    )


def test_the_long_table_is_not_changed(long):
    before = long.copy()
    to_wide(long, chosen="choice")
    pd.testing.assert_frame_equal(long, before)


def test_alternatives_that_were_not_offered(long):
    # some travellers without a car have no row for it
    gone = (long["mode"] == "car") & (long["choice"] == 0)
    gone &= long["individual"] % 3 == 0
    wide = to_wide(long[~gone], chosen="choice")
    flags = [f"avail_{m}" for m in MODES]
    assert wide[flags[:3]].eq(1).all().all()
    assert (wide["avail_car"] == 0).sum() == gone.sum()
    assert wide["gc_car"].isna().sum() == gone.sum()

    availability = dict(zip(MODES, flags))
    got = model(wide, choice="choice", availability_vars=availability)
    full = to_wide(long, chosen="choice")
    full["ok"] = wide["avail_car"]
    want = model(full, choice="choice", availability_vars={"car": "ok"})
    assert_same_fit(got, want)


def test_repeated_choices():
    long = pd.DataFrame(
        {
            "who": [1, 1, 1, 1, 2, 2],
            "week": [1, 1, 2, 2, 1, 1],
            "brand": list("ABABAB"),
            "price": [3, 4, 5, 4, 3, 5],
            "bought": [1, 0, 0, 1, 1, 0],
        }
    )
    wide = nl.long_to_wide(long, ["who", "week"], "brand", "bought")
    assert wide.index.tolist() == [(1, 1), (1, 2), (2, 1)]
    assert wide["bought"].tolist() == ["A", "B", "A"]
    assert wide["price_A"].tolist() == [3, 5, 3]
    assert wide["price_B"].tolist() == [4, 4, 5]
    with pytest.raises(ValueError, match="who 1 has more than one row for"):
        nl.long_to_wide(long, "who", "brand", "bought")


def test_varying(long):
    long["fee"] = 5
    assert "fee" in to_wide(long)
    wide = to_wide(long, varying=["fee"])
    assert "fee" not in wide and wide["fee_bus"].eq(5).all()
    with pytest.raises(ValueError, match=r"'fees' \(did you mean 'fee'\?\)"):
        to_wide(long, varying="fees")


def test_without_choices(long):
    wide = to_wide(long.drop(columns="choice"))
    pd.testing.assert_frame_equal(
        wide, to_wide(long, chosen="choice").drop(columns="choice")
    )


def test_number_codes(long):
    long["mode"] = long["mode"].map({m: float(i) for i, m in enumerate(MODES)})
    wide = to_wide(long, chosen="choice")
    assert "gc_3" in wide and set(wide["choice"]) == set("0123")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.rename(columns={"mode": "modes"}), "you mean 'modes'"),
        (lambda d: d.assign(mode=d["mode"].where(d.index != 3)), "blanks in"),
        (lambda d: d.assign(choice=2), "must be 0 or 1 in every row"),
        (
            lambda d: d.assign(choice=d["choice"] * (d["individual"] != 2)),
            r"1 do\(es\) not. The first is individual 2, with 0",
        ),
        (lambda d: d.assign(gc_air=1), "named 'gc_air'"),
        (lambda d: pd.concat([d, d[:1]]), "individual 1 has more than one"),
    ],
    ids=["column", "blank", "not 0/1", "no choice", "clash", "repeated"],
)
def test_wrong_long_data(long, change, message):
    with pytest.raises(ValueError, match=message):
        to_wide(change(long), chosen="choice")


def test_each_role_has_its_own_column(long):
    with pytest.raises(ValueError, match="needs its own column"):
        nl.long_to_wide(long, "mode", "mode", "choice")


def test_blanks_and_repeated_choices_are_kept_apart():
    """Nothing is copied from one row of a person to another."""
    long = pd.DataFrame(
        {
            "who": [1, 1, 1, 1, 2, 2],
            "week": [1, 1, 2, 2, 1, 1],
            "self": ["a", "b"] * 3,
            "price": [5.0, np.nan, 5.0, 5.0, 5.0, 5.0],
            "promo": [0, 0, 1, 1, 0, 0],
        }
    )
    wide = nl.long_to_wide(long, ["who", "week"], "self")
    assert list(wide.columns) == ["promo", "price_a", "price_b"]
    assert wide["price_b"].isna().tolist() == [True, False, False]
    assert wide["promo"].tolist() == [0, 1, 0]
