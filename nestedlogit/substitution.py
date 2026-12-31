"""How demand responds to a variable: elasticities and diversion."""
from collections.abc import Mapping
import warnings

import numpy as np
import pandas as pd

from .data import as_frame, column_names, to_float_array
from .util import name_hint

# The largest change in a utility. The error of a central difference is near
# its square, and that of rounding near 1e-16 / STEP.
STEP = 1e-5


def attribute_users(model):
    """Dict, each entry is (column: classes whose utility uses it)."""
    users = {}
    for name, classes in model._attribute_classes().items():
        for column in model._columns_behind(name):
            users.setdefault(column, set()).update(classes)
    return users


def _find_columns(model, variable):
    """The columns that variable stands for. See ModelResults.elasticities."""
    known = list(attribute_users(model))
    if isinstance(variable, str):
        ends = [f"{variable}_{name}" for name in model.classes]
        columns = [name for name in ends if name in known]
        if variable in known and columns:
            raise ValueError(
                f"'{variable}' is a column, and also the start of {columns}. "
                "Pass a list of the columns that you mean"
            )
        columns = columns or [variable]
    else:
        columns = list(variable)
    if not columns:
        raise ValueError(f"Name at least one of the variables {known}")
    unknown = [name for name in columns if name not in known]
    coefs = [repr(name) for name in unknown if name in model.coefs]
    if coefs:
        raise ValueError(
            f"{', '.join(coefs)} is a coefficient. Name the variable that it "
            f"multiplies. The utilities use {known}"
        )
    if unknown:
        hints = ", ".join(name_hint(name, known) for name in unknown)
        raise ValueError(f"No utility uses {hints}. They use {known}")
    if len(set(columns)) < len(columns):
        raise ValueError(f"The same column is there twice: {columns}")
    return columns


def check_predictable(values, when=""):
    """values: a row for each row of the data, NaN if there is no answer."""
    bad = np.flatnonzero(np.isnan(values).any(axis=1))
    if len(bad):
        raise ValueError(
            f"Cannot predict {len(bad)} row(s), first row {bad[0]}{when}: a "
            "needed value is missing or impossible, or no alternative is "
            "available"
        )


class _Demand:
    """The demand for each alternative, and how it changes with a column."""

    def __init__(self, result, data, total_counts):
        self.model = result.model
        self.params = result.params
        if data is None:
            data, counts = self.model._fitted_table()
            total_counts = counts if total_counts is None else total_counts
        elif not isinstance(data, (pd.DataFrame, Mapping)):
            raise ValueError(
                "Pass a table with named columns, such as a DataFrame, not a "
                f"{type(data).__name__}"
            )
        self.df = as_frame(data)
        self.total_counts = total_counts
        self.now = self._total(self.df)

    def _total(self, df, when=""):
        demand = self.model.predict(
            self.params, df, total_counts=self.total_counts
        ).to_numpy()
        check_predictable(demand, when)
        return demand.sum(axis=0)

    def values(self, column):
        i = column_names(self.df).index(column)
        return to_float_array(self.df.iloc[:, [i]])[:, 0]

    def _changed(self, column, change):
        df = self.df.copy(deep=False)
        i = column_names(df).index(column)
        df.isetitem(i, self.values(column) + change)
        return df

    def _largest_effect(self, column, change):
        """About the largest change in a utility if column rises by change."""
        up, down = [
            self.model._exog_array(self._changed(column, sign * change))[0]
            for sign in (1, -1)
        ]
        size = np.zeros(up.shape[1])
        for (_, spec), value in zip(self.model.coefs_l, self.params):
            for name in spec:
                if name is not None:
                    size[self.model.exog_names.index(name)] += abs(value)
        effect = np.abs(up - down) / 2 * size
        effect = effect[np.isfinite(effect)]
        return effect.max(initial=0)

    def slope(self, column, change):
        """How fast demand changes if column rises by a multiple of change."""
        effect = self._largest_effect(column, STEP * change) / STEP
        # not too far, because expressions such as log(cost) are curved
        step = STEP / max(effect, 0.1)
        when = f" when '{column}' changes slightly"
        up, down = [
            self._total(self._changed(column, sign * step * change), when)
            for sign in (1, -1)
        ]
        return (up - down) / (2 * step)


def _warn(result, columns):
    if not result.converged:
        warnings.warn(
            "The optimizer did not converge, so do not use these numbers",
            stacklevel=4,
        )
    model = result.model
    users = [
        coef
        for coef, spec in model.coefs_l
        if coef in result.undetermined
        and any(
            column in columns
            for name in spec
            if name is not None
            for column in model._columns_behind(name)
        )
    ]
    if users:
        warnings.warn(
            f"The data do not determine {users}, so do not use the numbers "
            f"for {columns}",
            stacklevel=4,
        )


def elasticities(result, variable, data, total_counts):
    model = result.model
    columns = _find_columns(model, variable)
    demand = _Demand(result, data, total_counts)
    _warn(result, columns)
    fitted = model._fitted_table()[0]
    rows = []
    for column in columns:
        seen = to_float_array(fitted[[column]])
        if not np.nan_to_num(seen).any():
            warnings.warn(
                f"'{column}' is 0 in every row, so a rise of 1% changes "
                "nothing",
                stacklevel=3,
            )
        elif np.isin(seen[~np.isnan(seen)], (0, 1)).all():
            warnings.warn(
                f"'{column}' is always 0 or 1, so a rise of 1% has no "
                "meaning. Compare two predictions instead",
                stacklevel=3,
            )
        rows.append(demand.slope(column, demand.values(column)))
    with np.errstate(invalid="ignore"):
        table = np.array(rows) / demand.now
    return pd.DataFrame(
        table,
        index=pd.Index(columns, name="variable"),
        columns=list(model.classes),
    )


def diversion(result, variable, data, total_counts):
    model = result.model
    columns = _find_columns(model, variable)
    users = attribute_users(model)
    for column in columns:
        if len(users[column]) > 1:
            names = [c for c in model.classes if c in users[column]]
            raise ValueError(
                f"'{column}' is in the utilities of {names}. Diversion needs "
                "a variable that only one alternative has"
            )
    sources = [next(iter(users[column])) for column in columns]
    if len(set(sources)) < len(sources):
        raise ValueError(
            f"Name one variable for each alternative. {columns} belong to "
            f"{sources}"
        )
    demand = _Demand(result, data, total_counts)
    _warn(result, columns)
    rows = []
    for column, source in zip(columns, sources):
        size = np.abs(demand.values(column))
        size = size[np.isfinite(size)]
        # the same for everyone
        gained = demand.slope(column, size.mean() if size.any() else 1.0)
        own = list(model.classes).index(source)
        lost = -gained[own]
        gained[own] = np.nan
        rows.append(gained / lost if lost else np.full(len(gained), np.nan))
    return pd.DataFrame(
        np.array(rows),
        index=pd.Index(sources, name="from"),
        columns=pd.Index(list(model.classes), name="to"),
    )
