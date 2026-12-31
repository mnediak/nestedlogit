import abc
from collections import Counter
from collections.abc import Mapping
import numpy as np
import pandas as pd

from .util import name_hint


def column_name(name):
    """A column name as a string, joining the levels of a MultiIndex."""
    if isinstance(name, tuple):
        return "_".join(filter(None, map(str, name)))
    return str(name)


def column_names(df):
    """All the column names of df as strings."""
    return [column_name(name) for name in df.columns]


def as_frame(data):
    """pd.DataFrame(data), with a clear message for {"cost": 1}."""
    if isinstance(data, Mapping) and data:
        if all(np.ndim(value) == 0 for value in data.values()):
            name, value = next(iter(data.items()))
            raise ValueError(
                "Each column needs a list with a value for each row, even if "
                f"there is one row: {{{name!r}: [{value!r}], ...}}"
            )
    return pd.DataFrame(data)


def to_dataframe(data):
    """Sets df = pd.DataFrame(data), and then cleans up df.columns so it
    is a list of unique strings (instead of a MultiIndex, being a generator,
    or containing ints or something else). Duplicate names raise ValueError.
    """
    df = as_frame(data)
    cols = column_names(df)
    repeated = [c for c, n in Counter(cols).items() if n > 1]
    if repeated:
        raise ValueError(
            f"The data have more than one column named {repeated}. Rename or "
            "drop the extra ones"
        )
    df.columns = cols
    return df


def yx_to_dataframe(data):
    """Options for data:
    - data is tuple containing (endog, exog): In this case, we initialize
      endog and exog using to_dataframe. If the resulting column names
      overlap, we prefix the exog column names with "x" and the endog
      column names with "y". For example, if plain numpy arrays are given,
      the column names end up being ["y0", "y1", ... , "x0", "x1", ...].
    - data is anything else: We then initialize it by passing it through
      to_dataframe.
    """
    if isinstance(data, tuple):
        if len(data) != 2:
            raise ValueError("data is tuple not of length 2")
        endog = to_dataframe(data[0])
        exog = to_dataframe(data[1])
        df = pd.concat([endog, exog], axis=1)
        if set(endog.columns) & set(exog.columns):
            ycols = ["y" + str(c) for c in endog.columns]
            xcols = ["x" + str(c) for c in exog.columns]
            df.columns = ycols + xcols
        return df
    return to_dataframe(data)


def to_float_array(data):
    """
    Returns data as a float ndarray, with None and pd.NA as NaN. Raises
    ValueError naming the columns that are not numbers.
    """
    df = pd.DataFrame(data)
    try:
        return df.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError):
        messages = []
        for i, name in enumerate(df.columns):
            try:
                df.iloc[:, [i]].to_numpy(dtype=np.float64, na_value=np.nan)
            except (TypeError, ValueError) as error:
                messages.append(f"Column '{name}' must be numbers: {error}")
                if df.iloc[:, i].nunique() <= 2:
                    messages[-1] += ". For yes and no, use 1 and 0"
        if not messages:
            raise
        raise ValueError("\n".join(messages)) from None


def label_text(value):
    """An alternative's name in the data as text: 1 and 1.0 are both "1"."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    return str(value)


def as_model_data(data):
    """data as AbstractModelData, so that an ordinary table can be passed."""
    if isinstance(data, AbstractModelData):
        return data
    return SimpleModelData(data)


def _check_long_columns(df, roles):
    """roles: list of (argument, column name)."""
    messages = [
        f"No column for {role}: {name_hint(name, df.columns)}"
        for role, name in roles
        if name not in df.columns
    ]
    if messages:
        raise ValueError("\n".join(messages))
    names = [name for _, name in roles]
    if len(set(names)) < len(names):
        raise ValueError(f"Each argument needs its own column, not {names}")
    blank = df[names].isna().any()
    if blank.any():
        raise ValueError(
            f"There are blanks in {list(blank.index[blank])}. Fill them in "
            "or drop those rows"
        )


def long_to_wide(long, person, alternative, chosen=None, varying=()):
    """
    Converts a table with a row for each person and alternative into one with
    a row for each person.

    person: column that says who chose, or a list of columns if people chose
        several times, such as ["person", "week"].
    alternative: column with the name of the alternative.
    chosen: column that is 1 for the chosen alternative and 0 for the others.
        Leave it out if the choices are not known, to predict them.
    varying: columns to split by alternative even if they never differ
        within a person. The others are split only if they do.

    Returns a DataFrame with person as row labels. The column chosen has the
    name of the chosen alternative. A column that is the same in all rows of a
    person, such as income, stays as it is. Others, such as cost, become
    cost_air, cost_train and so on. If some people lack a row for some
    alternative, columns avail_air, avail_train and so on say with 1 or 0
    whether there was one.
    """
    df = to_dataframe(long)
    persons = person if isinstance(person, list) else [person]
    persons = [column_name(name) for name in persons]
    alternative = column_name(alternative)
    roles = [("person", name) for name in persons]
    roles.append(("alternative", alternative))
    if chosen is not None:
        chosen = column_name(chosen)
        roles.append(("chosen", chosen))
    _check_long_columns(df, roles)
    others = [c for c in df.columns if c not in [name for _, name in roles]]
    varying = [varying] if isinstance(varying, str) else varying
    varying = [column_name(name) for name in varying]
    unknown = [name_hint(n, others) for n in varying if n not in others]
    if unknown:
        raise ValueError(f"varying has no such column: {', '.join(unknown)}")

    names = df[alternative].map(label_text).astype(object)
    df = df.copy()
    df[alternative] = names
    df = df.set_index(persons)

    def who(label):
        label = label if len(persons) > 1 else [label]
        return ", ".join(
            f"{n} {label_text(v)}" for n, v in zip(persons, label)
        )

    repeated = df.set_index(alternative, append=True).index.duplicated()
    if repeated.any():
        first = np.flatnonzero(repeated)[0]
        raise ValueError(
            f"{who(df.index[first])} has more than one row for "
            f"'{names.iloc[first]}'. If people chose several times, pass a "
            "list of columns as person, such as ['person', 'week']"
        )
    people = df.index.unique()
    columns = {}
    if chosen is not None:
        flags = to_float_array(df[[chosen]])[:, 0]
        if not np.isin(flags, (0, 1)).all():
            raise ValueError(f"'{chosen}' must be 0 or 1 in every row")
        picked = df.loc[flags == 1, alternative]
        times = picked.index.value_counts().reindex(people, fill_value=0)
        bad = np.flatnonzero(times != 1)
        if len(bad):
            raise ValueError(
                f"Each person must have exactly one row with '{chosen}' = 1, "
                f"but {len(bad)} do(es) not. The first is "
                f"{who(people[bad[0]])}, with {times.iloc[bad[0]]}"
            )
        columns[chosen] = picked.reindex(people)

    groups = df.groupby(level=list(range(len(persons))), sort=False)
    split = [
        c
        for c in others
        if c in varying or (groups[c].nunique(dropna=False) > 1).any()
    ]
    first_rows = df[~df.index.duplicated()]
    parts = {
        name: df[df[alternative] == name] for name in dict.fromkeys(names)
    }
    new = [(c, first_rows[c]) for c in others if c not in split]
    new += [
        (f"{c}_{name}", part[c].reindex(people))
        for c in split
        for name, part in parts.items()
    ]
    if any(len(part) < len(people) for part in parts.values()):
        new += [
            (
                f"avail_{name}",
                pd.Series(people.isin(part.index).astype(int), index=people),
            )
            for name, part in parts.items()
        ]
    for name, values in new:
        if name in columns:
            raise ValueError(
                f"Two columns of the result would be named '{name}'. Rename "
                "a column of the data"
            )
        columns[name] = values
    return pd.DataFrame(columns, index=people)


class AbstractModelData(abc.ABC):
    shape = NotImplemented
    nobs = NotImplemented
    columns = NotImplemented

    # this is the max # of rows that can be requested through get_data
    max_rows = NotImplemented

    def __getstate__(self):
        """For pickle: all but scratch, which is working memory."""
        return {k: v for k, v in vars(self).items() if k != "scratch"}

    def __setstate__(self, state):
        vars(self).update(state)
        self.scratch = np.empty((self.max_rows, self.shape[1]))

    @abc.abstractmethod
    def get_data(self, start, stop):
        """Returns the rows indexed by start:stop, as ndarray. It is assumed
        that 0 <= start, stop <= self.nobs and stop - start <= max_rows.

        Ideally this function should not allocate memory, and to allow that it
        can invalidate previous return values.

        Also note that this will only be called (by the model) in a sequence
        resulting in a sweep over the data (e.g. 0:100, 100:200, 200:300, etc),
        possibly going through multiple times.
        """
        NotImplemented

    @abc.abstractmethod
    def subdata(self, colnames):
        """Basically returns data.loc[:, colnames] as AbstractModelData, except
        the order of columns in the result does not have to be the same.
        """
        NotImplemented

    def _col_to_i(self):
        return {self.columns[i]: i for i in range(len(self.columns))}

    def _sorted_colnames(self, colnames, col_to_i=None):
        col_to_i = self._col_to_i() if col_to_i is None else col_to_i
        return sorted(map(str, colnames), key=lambda c: col_to_i[c])


class SimpleModelData(AbstractModelData):
    """An ordinary table. NestedLogitModel makes one from what it is given."""

    def __init__(self, data, max_rows=None):
        """data is passed through yx_to_dataframe"""
        self.data = yx_to_dataframe(data)
        if not self.data.size:
            raise ValueError("data is empty")

        self.shape = self.data.shape
        self.columns = self.data.columns
        self.nobs = len(self.data)
        if max_rows is None:
            max_rows = len(self.data)
        self.max_rows = max_rows

        self.scratch = np.empty((max_rows, self.shape[1]))

    def get_data(self, start, stop):
        self.scratch[: stop - start, :] = to_float_array(
            self.data.iloc[start:stop]
        )
        return self.scratch[: stop - start, :]

    def subdata(self, colnames):
        colnames_l = self._sorted_colnames(colnames)
        if list(self.columns) == colnames_l:
            return self
        return SimpleModelData(self.data.loc[:, colnames_l], self.max_rows)


class IndexedModelData(AbstractModelData):
    """
    Data that repeat the same rows many times, stored once in tables. Here,
    actual_data = concatenate(
        [
            tables[table_name].iloc[data_inds[table_name], :]
            for table_name in data_inds
        ],
        axis=1,
    )
    """

    def __init__(self, data_inds, tables, max_rows=None):
        """
        - data_inds: passed through yx_to_dataframe. One row per observation
          and one column per table, containing row positions in that table,
          from 0.
        - tables: dict-like, each entry is (table_name: table), where table
          can be passed into to_dataframe. All columns must be numbers, and
          no two tables can have a column of the same name.
        """
        self.data_inds = yx_to_dataframe(data_inds)
        if not self.data_inds.size:
            raise ValueError("data_inds is empty")
        tables = {str(name): table for name, table in dict(tables).items()}
        self.tables = []
        self.table_values = []
        for table_name, col in self.data_inds.items():
            if table_name not in tables:
                raise ValueError(f"Missing '{table_name}' in tables")
            df = to_dataframe(tables[table_name])
            self._check_positions(table_name, col, len(df))
            self.tables.append(df)
            self.table_values.append(self._table_array(table_name, df))
        self.positions = self.data_inds.to_numpy(dtype=np.int64)

        table_widths = [df.shape[1] for df in self.tables]
        self.colinds = np.cumsum([0] + table_widths)

        self.nobs = len(self.data_inds)
        self.shape = (self.nobs, int(self.colinds[-1]))
        self.columns = [c for df in self.tables for c in df.columns]
        repeated = [c for c, n in Counter(self.columns).items() if n > 1]
        if repeated:
            raise ValueError(
                f"More than one table has a column named {repeated}. Rename "
                "them, for example with DataFrame.add_prefix"
            )
        if max_rows is None:
            max_rows = self.nobs
        self.max_rows = max_rows

        self.scratch = np.empty((self.max_rows, self.shape[1]))

    @staticmethod
    def _check_positions(table_name, col, nrows):
        """
        Raises ValueError unless col contains row positions of the table. A
        negative one is refused, because pandas uses -1 for "no match".
        """
        if not pd.api.types.is_integer_dtype(col) or col.isna().any():
            raise ValueError(
                f"data_inds['{table_name}'] must contain whole numbers only, "
                "the row positions in the table"
            )
        bad = np.flatnonzero((col < 0) | (col >= nrows))
        if len(bad):
            raise ValueError(
                f"data_inds['{table_name}'] must be from 0 to {nrows - 1}, "
                f"but is {col.iloc[bad[0]]} in row {bad[0]} ({len(bad)} "
                "row(s) in total)"
            )

    @staticmethod
    def _table_array(table_name, df):
        try:
            return to_float_array(df)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Table '{table_name}' has a column that is not numeric. "
                f"Leave it out ({error})"
            ) from error

    def get_data(self, start, stop):
        out = self.scratch[: stop - start, :]
        for i, values in enumerate(self.table_values):
            out[:, self.colinds[i] : self.colinds[i + 1]] = values[
                self.positions[start:stop, i]
            ]
        return out

    def subdata(self, colnames):
        colnames_l = self._sorted_colnames(colnames)
        if self.columns == colnames_l:
            return self
        wanted = set(colnames_l)
        tables = {
            name: df.loc[:, [c in wanted for c in df.columns]]
            for name, df in zip(self.data_inds.columns, self.tables)
            if wanted.intersection(df.columns)
        }
        return IndexedModelData(
            self.data_inds[list(tables)], tables, self.max_rows
        )
