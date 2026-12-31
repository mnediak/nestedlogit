"""Parameters that the data do not determine must be reported."""
import warnings

import numpy as np
import pandas as pd
import pytest

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}
EVERY_CONSTANT = {**TRAVEL_COEFS, "a_car": {None: ["car"]}}


def fit(df, nests, coefs, undetermined=(), **kwargs):
    """Fits, checking that there is a warning only if one is expected."""
    model = make_model(df, nests, coefs, **kwargs)
    if undetermined:
        with pytest.warns(UserWarning, match="do not determine"):
            result = model.fit(ipopt_options=QUIET)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = model.fit(ipopt_options=QUIET)
    assert set(result.undetermined) == set(undetermined)
    return result


def assert_same_where_determined(result, want):
    """The other parameters match a model without the problem."""
    names, want_names = result.model.param_names, want.model.param_names
    assert result.llf == pytest.approx(want.llf, abs=1e-5)
    for i, name in enumerate(names):
        if name in result.undetermined:
            assert np.isnan(result.bse[i]) and np.isnan(result.pvalues[i])
        else:
            j = want_names.index(name)
            np.testing.assert_allclose(
                [result.params[i], result.bse[i]],
                [want.params[j], want.bse[j]],
                rtol=1e-3,
            )


def by_mode(prefix):
    return {prefix + m: [m] for m in MODES}


@pytest.mark.filterwarnings("ignore:.*can't determine its lambda")
@pytest.mark.parametrize(
    "extra, nests, undetermined",
    [
        (
            {"a_car": {None: ["car"]}},
            NESTS,
            ["a_air", "a_train", "a_bus", "a_car"],
        ),
        ({"inc": {"hinc": MODES}}, NESTS, ["inc"]),
        ({"copy": by_mode("copy_")}, NESTS, ["gc", "copy"]),
        ({"zero": {"zero": ["car"]}}, NESTS, ["zero"]),
        ({}, {**NESTS, "solo": ["car"]}, ["solo"]),
    ],
    ids=["every constant", "same for all", "repeated", "zeros", "solo nest"],
)
def test_undetermined_by_design(travel, extra, nests, undetermined):
    travel["zero"] = 0.0
    for m in MODES:
        # other units and a shift, so the columns are not simply equal
        travel["copy_" + m] = 1.3 * travel["gc_" + m] + 7
    result = fit(travel, nests, {**TRAVEL_COEFS, **extra}, undetermined)
    assert_same_where_determined(result, fit(travel, NESTS, TRAVEL_COEFS))


def test_alternative_that_nobody_chose(travel):
    df = travel[travel["bus"] == 0].reset_index(drop=True)
    result = fit(df, {}, TRAVEL_COEFS, ["a_bus"])
    # its share is 0 at the optimum, as if it did not exist
    df["offered"] = 0.0
    coefs = {k: v for k, v in TRAVEL_COEFS.items() if k != "a_bus"}
    want = fit(df, {}, coefs, availability_vars={"bus": "offered"})
    assert_same_where_determined(result, want)


def test_variable_that_predicts_perfectly(travel):
    """Car against the rest is certain, so only the rest is informative."""
    travel["loves_cars"] = travel["car"]
    coefs = {**TRAVEL_COEFS, "love": {"loves_cars": ["car"]}}
    lost = ["a_air", "a_train", "a_bus", "love"]
    result = fit(travel, {}, coefs, lost)
    others = travel[travel["car"] == 0].reset_index(drop=True)
    others["offered"] = 0.0
    coefs = {k: v for k, v in TRAVEL_COEFS.items() if k != "a_bus"}
    want = fit(others, {}, coefs, availability_vars={"car": "offered"})
    assert_same_where_determined(result, want)


def test_nest_whose_members_are_never_offered_together(travel):
    train = (travel["train"] == 1) | (
        (travel["bus"] == 0) & (travel.index % 2 == 0)
    )
    travel["has_train"] = train.astype(float)
    travel["has_bus"] = 1.0 - travel["has_train"]
    avail = {"train": "has_train", "bus": "has_bus"}
    result = fit(
        travel, NESTS, TRAVEL_COEFS, ["pub"], availability_vars=avail
    )
    want = fit(travel, {}, TRAVEL_COEFS, availability_vars=avail)
    assert_same_where_determined(result, want)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("every", [False, True])
def test_units_do_not_matter(travel, scale, every):
    for m in MODES:
        travel["gc_" + m] *= scale
    if every:
        lost = ["a_air", "a_train", "a_bus", "a_car"]
        fit(travel, NESTS, EVERY_CONSTANT, lost)
    else:
        assert np.isfinite(fit(travel, NESTS, TRAVEL_COEFS).bse).all()


@pytest.mark.parametrize("case", ["year", "near copy", "rare"])
def test_difficult_data_give_no_false_alarm(travel, case):
    coefs = dict(TRAVEL_COEFS)
    rng = np.random.default_rng(0)
    if case == "year":
        travel["year"] = 2020.0 + rng.integers(0, 3, len(travel))
        coefs["year"] = {"year": ["car"]}
    elif case == "near copy":
        for m in MODES:
            noise = 1 + 1e-3 * rng.normal(size=len(travel))
            travel["copy_" + m] = travel["gc_" + m] * noise
        coefs["copy"] = by_mode("copy_")
    else:
        # one bus trip among 9,000 choices
        others = travel[travel["bus"] == 0]
        one = travel[travel["bus"] == 1].head(1)
        travel = pd.concat([one] + [others] * 50, ignore_index=True)
    result = fit(travel, {}, coefs)
    assert np.isfinite(result.bse).all()


def test_blanks_and_chunks(travel):
    """The check reads the data in chunks and ignores permitted blanks."""
    travel["has_air"] = ((travel["air"] == 1) | (travel.index % 3 > 0)) * 1.0
    travel.loc[travel["has_air"] == 0, ["gc_air", "ttme_air"]] = np.nan
    data = nl.data.SimpleModelData(travel, max_rows=50)
    model = nl.NestedLogitModel(
        data,
        MODES,
        availability_vars={"air": "has_air"},
        coefficients=EVERY_CONSTANT,
    )
    with pytest.warns(UserWarning, match="do not determine"):
        result = model.fit(ipopt_options=QUIET)
    assert result.converged
    assert result.undetermined == ["a_air", "a_train", "a_bus", "a_car"]
    assert np.isfinite(result.bse[model.param_names.index("gc")])


def test_summary_marks_undetermined_parameters(travel):
    lost = ["a_air", "a_train", "a_bus", "a_car"]
    summary = fit(travel, NESTS, EVERY_CONSTANT, lost).summary()
    line = next(x for x in summary.splitlines() if x.split()[:1] == ["a_car"])
    assert line.split()[2:] == ["n/a"] * 5
    assert "do not determine these parameters: a_air, a_train" in summary
    clean = fit(travel, NESTS, TRAVEL_COEFS).summary()
    assert "n/a" not in clean and "WARNING" not in clean


def test_null_model_does_not_warn_about_its_own_constants(travel):
    """The user did not write them, and the null log-likelihood is right."""
    df = travel[travel["bus"] == 0].reset_index(drop=True)
    result = fit(df, {}, {"gc": TRAVEL_COEFS["gc"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result.use_fit_null(ipopt_options=QUIET)
    n = df[["air", "train", "car"]].sum().to_numpy()
    assert result.llnull == pytest.approx((n * np.log(n / n.sum())).sum())


@pytest.mark.parametrize(
    "spec", [{"hinc": MODES}, {None: MODES}], ids=["income", "constant"]
)
def test_only_coefficient_changes_nothing(travel, spec):
    """Nothing in the model differs between the alternatives."""
    result = fit(travel, {}, {"b": spec}, ["b"])
    assert result.converged and result.num_estimated == 0
    assert result.llf == pytest.approx(-210 * np.log(4))
    assert not result.model.hessian(result.params).any()
    assert "do not determine these parameters: b" in result.summary()
