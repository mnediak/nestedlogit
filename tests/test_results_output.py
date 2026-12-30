"""Fitting is silent by default, and results are tables with names."""
import io

import numpy as np
import pandas as pd
import pytest

from helpers import make_model
from reference import TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}
COLUMNS = ["value", "std_err", "z", "p_value", "lower", "upper"]


@pytest.fixture
def model(travel):
    return make_model(travel, NESTS, TRAVEL_COEFS)


@pytest.fixture
def result(model):
    return model.fit()


def test_nothing_is_printed(model, capfd):
    result = model.fit()
    result.use_fit_null()
    result.use_nest_test()
    model.fit_no_nests()
    assert capfd.readouterr() == ("", "")


def test_problems_are_still_reported(model, capfd):
    with pytest.warns(UserWarning, match="did not converge"):
        result = model.fit(ipopt_options={"max_iter": 1})
    assert not result.converged
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize(
    "call",
    [
        lambda model, result: model.fit(verbose=True),
        lambda model, result: model.fit_no_nests(verbose=True),
        lambda model, result: result.use_fit_null(verbose=True),
        lambda model, result: result.use_nest_test(verbose=True),
    ],
    ids=["fit", "fit_no_nests", "use_fit_null", "use_nest_test"],
)
def test_verbose_shows_the_optimizer(model, result, call, capfd):
    capfd.readouterr()
    call(model, result)
    assert "Number of Iterations" in capfd.readouterr().out


def test_ipopt_options_have_the_last_word(model, capfd):
    model.fit(ipopt_options={"print_level": 5})
    assert "Number of Iterations" in capfd.readouterr().out
    model.fit(ipopt_options={"print_level": 0, "sb": "yes"}, verbose=True)
    assert capfd.readouterr() == ("", "")


def test_verbose_changes_no_number(model, result):
    np.testing.assert_array_equal(
        model.fit(verbose=True).params, result.params
    )


def test_estimates(result):
    table = result.estimates
    assert list(table.columns) == COLUMNS
    assert list(table.index) == result.model.param_names
    want = [result.params, result.bse, result.tvalues, result.pvalues]
    np.testing.assert_array_equal(table[COLUMNS[:4]].to_numpy().T, want)
    np.testing.assert_array_equal(table[COLUMNS[4:]], result.conf_int())
    # a nest parameter is tested against 1
    row = table.loc["pub"]
    assert row["z"] == pytest.approx((row["value"] - 1) / row["std_err"])


def test_changing_the_table_does_not_change_the_result(result):
    before = result.params.copy()
    table = result.estimates
    table.loc["gc", "value"] = 99.0
    np.testing.assert_array_equal(result.params, before)


def test_estimates_without_a_standard_error(model):
    row = model.fit(lbx={"gc": -0.01}, ubx={"gc": -0.01}).estimates.loc["gc"]
    assert row["value"] == pytest.approx(-0.01)
    assert row[COLUMNS[1:]].isna().all()


def test_export(result, tmp_path):
    table = result.estimates
    again = pd.read_csv(io.StringIO(table.to_csv()), index_col="parameter")
    pd.testing.assert_frame_equal(again, table)
    path = tmp_path / "estimates.xlsx"
    table.to_excel(path)
    again = pd.read_excel(path, index_col="parameter")
    pd.testing.assert_frame_equal(again, table)
    latex = table.to_latex(escape=True)
    assert "std\\_err" in latex and "a\\_train" in latex


def test_predict(result, travel):
    changed = travel.assign(gc_train=travel["gc_train"] + 10).iloc[5:9]
    for options in ({}, {"which": "var"}, {"total_counts": 3}):
        pd.testing.assert_frame_equal(
            result.predict(changed, **options),
            result.model.predict(result.params, changed, **options),
        )


def test_printing_shows_the_summary(result):
    assert str(result) == repr(result) == result.summary()
    result.use_nest_test()
    assert "Nest LLR p-value" in repr(result)
