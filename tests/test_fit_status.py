"""Results must say whether the fit converged, and BIC must be right."""
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import nestedlogit as nl

from helpers import QUIET, make_model
from reference import MODES, TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}


def build(df):
    return make_model(df, NESTS, TRAVEL_COEFS)


def test_converged_fit_gives_no_warning(travel):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = build(travel).fit(ipopt_options=QUIET)
    assert result.converged is True
    assert "successfully" in result.convergence_msg
    assert "Converged: Yes" in " ".join(result.summary().split())
    assert "WARNING" not in result.summary()


@pytest.mark.parametrize(
    "option, message",
    [
        ({"max_iter": 1}, "Maximum number of iterations"),
        ({"max_cpu_time": 1e-6}, "Maximum CPU time"),
    ],
)
def test_early_stop_is_reported(travel, option, message):
    with pytest.warns(UserWarning, match=f"did not converge.*{message}"):
        result = build(travel).fit(ipopt_options={**QUIET, **option})
    assert result.converged is False
    assert message in result.convergence_msg
    summary = " ".join(result.summary().split())
    assert "Converged: No" in summary
    assert "WARNING: the optimizer did not converge" in summary


def test_acceptable_tolerance_counts_as_converged(travel):
    options = {"tol": 1e-30, "acceptable_tol": 1e-4, "acceptable_iter": 1}
    result = build(travel).fit(ipopt_options={**QUIET, **options})
    assert result.converged is True
    assert "acceptable" in result.convergence_msg
    assert result.llf == pytest.approx(-199.6095, abs=1e-3)


def test_warning_comes_before_a_failure_in_the_standard_errors(
    travel, monkeypatch
):
    def fail(*args):
        raise np.linalg.LinAlgError("singular matrix")

    model = build(travel)
    monkeypatch.setattr(model, "_fit_result", fail)
    with pytest.warns(UserWarning, match="did not converge"):
        with pytest.raises(np.linalg.LinAlgError):
            model.fit(ipopt_options={**QUIET, "max_iter": 1})


def test_null_model_that_did_not_converge_is_reported(travel):
    result = build(travel).fit(ipopt_options=QUIET)
    with pytest.warns(UserWarning, match="did not converge"):
        result.use_fit_null(ipopt_options={**QUIET, "max_iter": 1})
    assert result.converged and not result.null_results.converged
    assert "LL-Null Converged: No" in " ".join(result.summary().split())


def test_aic_and_bic_match_statsmodels(travel):
    """Constants and income by mode: the model MNLogit estimates."""
    coefficients = {}
    for m in MODES[1:]:
        coefficients["a_" + m] = {None: [m]}
        coefficients["inc_" + m] = {"hinc": [m]}
    result = make_model(travel, {}, coefficients).fit(ipopt_options=QUIET)
    choice = travel[MODES].to_numpy().argmax(axis=1)
    want = sm.MNLogit(choice, sm.add_constant(travel[["hinc"]])).fit(disp=0)
    assert result.llf == pytest.approx(want.llf, abs=1e-5)
    assert result.aic == pytest.approx(want.aic, abs=1e-4)
    assert result.bic == pytest.approx(want.bic, abs=1e-4)


def test_grouping_identical_choices_does_not_change_bic(travel):
    grouped = travel.copy()
    grouped[MODES] *= 3
    separate = pd.concat([travel] * 3, ignore_index=True)
    a = build(grouped).fit(ipopt_options=QUIET)
    b = build(separate).fit(ipopt_options=QUIET)
    assert (a.nobs, b.nobs) == (210, 630)
    assert a.num_choices == b.num_choices == 630
    assert a.bic == pytest.approx(b.bic, abs=1e-5)


def test_rows_without_choices_do_not_count(travel):
    empty = travel.head(40).copy()
    empty[MODES] = 0.0
    padded = pd.concat([travel, empty], ignore_index=True)
    a = build(travel).fit(ipopt_options=QUIET)
    b = build(padded).fit(ipopt_options=QUIET)
    assert (b.nobs, b.num_choices) == (250, 210)
    assert b.bic == pytest.approx(a.bic, abs=1e-5)


def test_choices_are_counted_when_data_are_read_in_chunks(travel):
    data = nl.data.SimpleModelData(travel, max_rows=50)
    model = nl.NestedLogitModel(data, MODES, coefficients=TRAVEL_COEFS)
    assert model.num_choices == 210
