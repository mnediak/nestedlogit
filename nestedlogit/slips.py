"""
Slips that give a wrong answer without an error. Each function returns
messages for the user, or an empty list.
"""
import zlib

import numpy as np
import pandas as pd

from .data import as_frame, column_names, to_float_array
from .util import nearly_same


def _values(df, name):
    i = column_names(df).index(name)
    return to_float_array(df.iloc[:, [i]])[:, 0]


def fingerprints(df, names):
    """
    A dict with a number for each of these columns that is numeric. It
    changes if a value does, and takes less memory than a copy.
    """
    known = column_names(df)
    return {
        name: zlib.crc32(_values(df, name).tobytes())
        for name in names
        if name in known
        and pd.api.types.is_numeric_dtype(df.iloc[:, known.index(name)])
    }


def _without_digits(name):
    return "".join(c for c in name if not c.isdigit())


def misspelt_columns(data, fitted, used):
    """New columns of data with nearly the name of one that the model uses."""
    messages = []
    for name in column_names(as_frame(data)):
        if name in fitted:
            continue
        for other in used:
            # gc_1 and gc_2 are different on purpose
            same = _without_digits(name) == _without_digits(other)
            if nearly_same(name, other) and not same:
                messages.append(
                    f"The model does not use the new column '{name}'. If you "
                    f"meant '{other}', correct the name"
                )
                break
    return messages


def same_values(one, two, used):
    """Whether two tables have the same rows, as far as the model can see."""
    one, two = as_frame(one), as_frame(two)
    return one.index.equals(two.index) and all(
        np.array_equal(_values(one, n), _values(two, n), equal_nan=True)
        for n in used
    )


def ignored_changes(data, fitted, unused, used):
    """
    Changes only in columns that the model doesn't use.
    fitted: the table of the fit. unused: the fingerprints of its others.
    """
    now = fingerprints(as_frame(data), unused)
    changed = [name for name in now if now[name] != unused[name]]
    if not changed or not same_values(data, fitted, used):
        return []
    return [
        f"The only change is in {changed}, which the model does not use, so "
        f"the answer is the same as for the data of the fit. It uses {used}"
    ]


def opposite_signs(coefficients):
    """
    A coefficient that is added for some alternatives and subtracted for
    others. coefficients: dict, each entry is (coefficient: list of
    (alternative, sign, columns)).
    """
    messages = []
    for coef, found in coefficients.items():
        signs, seen = {}, {1: set(), -1: set()}
        for name, sign, columns in found:
            signs.setdefault(name, set()).add(sign)
            seen[sign].update(columns)
        plus = [name for name, s in signs.items() if s == {1}]
        minus = [name for name, s in signs.items() if s == {-1}]
        # income added for some and subtracted for others is on purpose
        if plus and minus and not seen[1] & seen[-1]:
            messages.append(
                f"'{coef}' is added in the utility of {plus} but subtracted "
                f"in that of {minus}, so it has opposite effects. If you did "
                "not mean that, correct the sign"
            )
    return messages


def _owner(column, alternatives):
    """(what it measures, alternative) for cost_bus, or None."""
    owners = [a for a in alternatives if column.endswith(f"_{a}")]
    if not owners:
        return None
    name = max(owners, key=len)  # cost_night_bus is not of the bus
    return column[: -len(name) - 1], name


def other_columns(coefficients, alternatives, columns):
    """
    A column of another alternative where that of its own is expected.
    coefficients: as in opposite_signs.
    Returns dict, each entry is (the expected column: message).
    """
    uses = {name: set() for name in alternatives}
    for found in coefficients.values():
        for name, _, behind in found:
            uses[name].update(behind)
    messages = {}
    for name, behind in uses.items():
        for column in sorted(behind):
            owner = _owner(column, alternatives)
            if not owner or owner[1] == name:
                continue
            own = f"{owner[0]}_{name}"
            if own in columns and own not in behind:
                messages[own] = (
                    f"The utility of '{name}' uses '{column}', not '{own}'. "
                    "If you copied it from another one, correct the name"
                )
    return messages


def left_out(coefficients, alternatives, df):
    """
    A column that is not used, though a coefficient multiplies the same
    variable for two or more other alternatives.
    Returns dict, each entry is (column: message).
    """
    used = {
        column
        for found in coefficients.values()
        for _, _, behind in found
        for column in behind
    }
    messages = {}
    for coef, found in coefficients.items():
        variables = {}
        for name, _, behind in found:
            for column in behind:
                owner = _owner(column, alternatives)
                if owner and owner[1] == name:
                    variables.setdefault(owner[0], set()).add(name)
        for variable, names in variables.items():
            for name in alternatives:
                column = f"{variable}_{name}"
                if len(names) < 2 or column in used or column not in df:
                    continue
                if df[column].nunique() > 1:
                    others = [a for a in alternatives if a in names]
                    messages[column] = (
                        f"'{column}' is not used, but '{coef}' multiplies "
                        f"'{variable}' for {others}. If it was forgotten, add "
                        f"it to the utility of '{name}'"
                    )
    return messages
