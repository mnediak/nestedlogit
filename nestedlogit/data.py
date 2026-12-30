import abc
from collections import Counter
import numpy as np
import pandas as pd


def column_name(name):
    """A column name as a string, joining the levels of a MultiIndex."""
    if isinstance(name, tuple):
        return "_".join(filter(None, map(str, name)))
    return str(name)


def column_names(df):
    """All the column names of df as strings."""
    return [column_name(name) for name in df.columns]


def to_dataframe(data):
    """Sets df = pd.DataFrame(data), and then cleans up df.columns so it
    is a list of unique strings (instead of a MultiIndex, being a generator,
    or containing ints or something else). Duplicate names raise ValueError.
    """
    df = pd.DataFrame(data)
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
        if not messages:
            raise
        raise ValueError("\n".join(messages)) from None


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
