"""Estimates in money: willingness to pay and consumer surplus."""
from collections.abc import Mapping
import warnings

import numpy as np
import pandas as pd
import scipy.stats

from .data import as_frame
from .substitution import attribute_users, check_predictable
from .util import name_hint


def _money_effect(result, cost):
    """
    The change in utility from one more unit of money, which is minus the
    coefficient of the cost. Raises ValueError if it is not one number.
    """
    model = result.model
    if cost not in model.coefs:
        columns = attribute_users(model)
        variable = cost in columns or any(
            f"{cost}_{name}" in columns for name in model.classes
        )
        what = f"No coefficient is called {name_hint(cost, model.coefs)}"
        if variable:
            what = f"'{cost}' is a variable. Name its coefficient"
        raise ValueError(f"{what}. The coefficients are {list(model.coefs)}")
    spec = model.coefs[cost]
    if None in spec:
        raise ValueError(f"'{cost}' is a constant, not the effect of a cost")
    written = [n for n in spec if model._columns_behind(n) != [n]]
    if written:
        raise ValueError(
            f"'{cost}' multiplies {written}. The value of money is known only "
            "if the cost coefficient multiplies the cost itself"
        )
    others = [
        coef
        for coef, terms in model.coefs.items()
        if coef != cost
        and any(
            column in spec
            for name in terms
            if name is not None
            for column in model._columns_behind(name)
        )
    ]
    if others:
        raise ValueError(
            f"{others} also multiply the cost, so the value of money is not "
            "the same for everyone"
        )
    if cost in result.undetermined:
        raise ValueError(f"The data do not determine '{cost}'")
    i = list(model.param_names).index(cost)
    value = result.params[i]
    if not value < 0:
        raise ValueError(
            f"'{cost}' is {value:.4g}, so people seem not to mind a higher "
            "cost. Amounts of money have no meaning then. Check the model and "
            "the data"
        )
    return i, -value


def _warn(result, cost, i):
    if not result.converged:
        warnings.warn(
            "The optimizer did not converge, so do not use these numbers",
            stacklevel=4,
        )
    if result.params[i] + 1.96 * result.bse[i] >= 0:
        warnings.warn(
            f"The data hardly show that cost matters: the 95% interval of "
            f"'{cost}' includes 0. Amounts of money can be far off, and "
            "their intervals too narrow",
            stacklevel=4,
        )


def willingness_to_pay(result, cost, alpha):
    model = result.model
    i, money = _money_effect(result, cost)
    _warn(result, cost, i)
    cov = np.array(result.cov_params, dtype=float)
    if cost in result.fixed or cost in result.at_bound:
        # taken as given, as in the other standard errors
        cov[i] = cov[:, i] = 0.0
    rows = {}
    for k, name in enumerate(model.coefs):
        if name == cost:
            continue
        value = result.params[k] / money
        if name in result.undetermined:
            value = np.nan
        # delta method
        variance = cov[k, k] + 2 * value * cov[k, i] + value**2 * cov[i, i]
        error = np.sqrt(max(variance, 0)) / money
        width = scipy.stats.norm.ppf(1 - alpha / 2) * error
        rows[name] = (value, error, value - width, value + width)
    table = pd.DataFrame.from_dict(
        rows, orient="index", columns=["value", "std_err", "lower", "upper"]
    )
    return table.rename_axis("parameter")


def _expected_utility(result, data):
    """The expected utility of the best alternative, one for each row."""
    values, index = result.model._exog_array(data)
    result.model._check_exog_availability(values)
    params = result.model._prediction_params(result.params)
    found = np.array(result.model._logsum_casadi(params, values.T))[0]
    check_predictable(found[:, None])
    return found, index


def consumer_surplus(result, after, cost, before):
    model = result.model
    i, money = _money_effect(result, cost)
    starts = {
        column[: -len(f"_{name}")]
        for column in model.coefs[cost]
        for name in model.classes
        if column.endswith(f"_{name}")
    }
    separate = [
        coef
        for coef, spec in model.coefs.items()
        if coef != cost
        and any(f"{x}_{n}" in spec for x in starts for n in model.classes)
    ]
    if separate:
        raise ValueError(
            f"{separate} multiply the cost of other alternatives, so a dollar "
            "is not worth the same everywhere. Use one coefficient for cost"
        )
    for table in (after, before):
        if not isinstance(table, (pd.DataFrame, Mapping, type(None))):
            raise ValueError(
                "Pass a table with named columns, such as a DataFrame, not a "
                f"{type(table).__name__}"
            )
    new, index = _expected_utility(result, after)
    if before is None:
        before = model._fitted_table()[0]
        labels = model._fitted_labels()
    else:
        before = as_frame(before)
        labels = before.index
    if len(before if labels is None else labels) != len(new):
        raise ValueError(
            f"The two tables have {len(before)} and {len(new)} rows. They "
            "must be the same people, before and after"
        )
    if labels is not None and not labels.equals(index):
        raise ValueError(
            "The two tables have different row labels. They must be the same "
            "people in the same order"
        )
    old = _expected_utility(result, before)[0]
    _warn(result, cost, i)
    return pd.Series((new - old) / money, index=index, name="surplus")
