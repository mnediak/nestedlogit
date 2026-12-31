import casadi as ad
from collections.abc import Mapping
from functools import cached_property
import numpy as np
import pandas as pd
import scipy
import warnings

from .data import (
    SimpleModelData,
    as_model_data,
    column_name,
    column_names,
    label_text,
    to_float_array,
)
from .util import invert_information, name_hint, random_multinomial
from .nestspec import NestSpec
from .optimize import maximize
from .results import ModelResults


# rows that CasADi evaluates in one call; more are hardly faster
ROWS_PER_CALL = 32


class ModelBase:
    def __init__(self, data, default_params_dict, casadi_function_opts):
        self.param_names = list(default_params_dict)
        self.num_params = len(self.param_names)
        self.default_start_params = np.array(
            list(default_params_dict.values()), dtype=np.float64
        )
        self.default_lbx = np.full(self.num_params, -np.inf)
        self.default_ubx = np.full(self.num_params, np.inf)
        # the value of each parameter that z and P>|z| test against
        self.null_values = np.zeros(self.num_params)
        self.casadi_function_opts = casadi_function_opts
        self.data = data
        self.data_names = data.columns
        self.nobs = data.nobs
        self.data_name_to_i = {
            self.data_names[i]: i for i in range(len(self.data_names))
        }

    @property
    def df_resid(self):
        """num_choices less the number of parameters."""
        return self.num_choices - self.num_params

    @cached_property
    def num_choices(self):
        """Number of choices, the sample size for BIC. One per row here."""
        return self.nobs

    def __getstate__(self):
        """For pickle: all but the CasADi objects, which are made again."""
        made_again = (
            "_loglike_casadi_funcs",
            "_row_buffers",
            "_logsum_casadi",
            "_probs_casadi",
            "nestspec",
        )
        return {k: v for k, v in vars(self).items() if k not in made_again}

    def params_arr(self, params, default_params=None):
        """
        If params is ndarray, returns flattened.
        Otherwise, treats params as dict-like (or a Series), and fills missing
        with defaults. A name that is not a parameter raises ValueError.
        """
        if default_params is None:
            default_params = self.default_start_params
        if default_params.shape != (self.num_params,):
            raise ValueError(
                "Invalid shape for default_params: default_params.shape "
                f"({default_params.size}) != ({self.num_params},)"
            )
        if isinstance(params, np.ndarray):
            params = params.flatten()
            if len(params) != self.num_params:
                raise ValueError(
                    "Invalid size for params: params.size "
                    f"({params.size}) != {self.num_params}"
                )
            return params

        if not hasattr(params, "keys"):
            raise ValueError(
                "Parameters must be a dict, a Series or a NumPy array, not a "
                f"{type(params).__name__}"
            )
        unknown = [n for n in params.keys() if n not in self.param_names]
        if unknown:
            hints = [name_hint(n, self.param_names) for n in unknown]
            raise ValueError(
                f"No parameter is named {', '.join(hints)}. The parameters "
                f"are {self.param_names}"
            )
        params_arr = default_params.copy()
        for idx, name in zip(range(self.num_params), self.param_names):
            try:
                params_arr[idx] = params[name]
            except KeyError:
                pass
        return params_arr

    def _full_params_arr(self, params):
        """
        Like params_arr, but a dict must have every parameter. Defaults suit
        start values and bounds, not values that are used as they are.
        """
        if hasattr(params, "keys"):
            given = set(params.keys())
            missing = [n for n in self.param_names if n not in given]
            if missing:
                # a misspelt name is the likelier cause, so report it first
                self.params_arr(params)
                raise ValueError(
                    f"No value for the parameter(s) {missing}. Give every "
                    f"one of {self.param_names}, or pass result.params"
                )
        return self.params_arr(params)

    def params_dict(self, params):
        """Dict, each entry is (parameter name: its value in params)."""
        return {self.param_names[i]: params[i] for i in range(self.num_params)}

    def _loglike_casadi_sym(self):
        """
        Returns (params,data_row,f,g,H), all these being SX.
        Note that this should be calculated for a single row only, that is,
        data_row should only have a single row, f should be scalar.
        """
        raise NotImplementedError

    @cached_property
    def _loglike_casadi_funcs(self):
        p, d, f, g, H = self._loglike_casadi_sym()
        H = ad.tril(H)
        args = [p, d]
        return (
            ad.Function("f", args, [f], self.casadi_function_opts),
            ad.Function("g", args, [g], self.casadi_function_opts),
            ad.Function(
                "Hnz",
                args,
                [H.get_nz(False, slice(None))],
                self.casadi_function_opts,
            ),
            H.sparsity(),
        )

    @cached_property
    def _row_buffers(self):
        """Filled by _row_buffer."""
        return {}

    def _row_buffer(self, f, nrows):
        """
        Returns (buffer, run), to evaluate f for nrows rows. CasADi reads and
        writes the arrays given to buffer when run() is called, without
        copying them.
        """
        key = f.name(), nrows
        if key not in self._row_buffers:
            # [0]: the parameters are the same for every row
            func = f.map(f"{f.name()}_{nrows}", "serial", nrows, [0], [])
            self._row_buffers[key] = func.buffer()
        return self._row_buffers[key]

    def _sum_over_rows(self, f, params, rows):
        """params and rows must be float64 and in C order."""
        values = np.empty((len(rows), f.numel_out(0)))
        for start in range(0, len(rows), ROWS_PER_CALL):
            part = slice(start, start + ROWS_PER_CALL)
            buffer, run = self._row_buffer(f, len(rows[part]))
            buffer.set_arg(0, memoryview(params))
            buffer.set_arg(1, memoryview(rows[part]))
            buffer.set_res(0, memoryview(values[part]))
            run()
        # NumPy adds in pairs, which is more accurate, only along the last
        # axis of an array in C order
        return values.T.copy().sum(axis=1)

    def _eval_casadi_function_on_data(self, f, params, out=None, center=0.0):
        """
        Assumption: f output is column vector or scalar
        center: subtracted from every data row
        """
        params = np.array(self._full_params_arr(params), dtype=np.float64)
        if out is None:
            out = np.zeros(f.size_out(0)).squeeze()
        else:
            out[...] = 0.0
        outshape = out.shape
        out = np.atleast_1d(out.squeeze())
        for i in range(0, self.nobs, self.data.max_rows):
            nrows = min(self.data.max_rows, self.nobs - i)
            data_rows = np.ascontiguousarray(
                self.data.get_data(i, i + nrows) - center, dtype=np.float64
            )
            out[...] += self._sum_over_rows(f, params, data_rows)
        return out.reshape(outshape)

    def loglike(self, params):
        """The log-likelihood at params, an array or a dict."""
        f, g, Hnz, Hsp = self._loglike_casadi_funcs
        return self._eval_casadi_function_on_data(f, params).item()

    def score(self, params, out=None):
        """
        The first derivatives of the log-likelihood, in the order of
        param_names. out: array for the result.
        """
        f, g, Hnz, Hsp = self._loglike_casadi_funcs
        return self._eval_casadi_function_on_data(g, params, out)

    def information(self, params, sparse_out=False, tril=False):
        """The observed information: minus the hessian."""
        return -self.hessian(params, sparse_out, tril)

    def hessian(self, params, sparse_out=False, tril=False, center=0.0):
        """
        The second derivatives of the log-likelihood.

        sparse_out: return a SciPy sparse matrix.
        tril: only the lower triangle.
        center: subtracted from every row of the data first.
        """
        f, g, Hnz, Hsp = self._loglike_casadi_funcs
        Hdata = self._eval_casadi_function_on_data(
            Hnz, params, center=center
        )
        indptr, indices = Hsp.get_ccs()
        # without the shape, SciPy can't read a matrix that is all zero
        res = scipy.sparse.csc_matrix(
            (Hdata.flatten(), indices, indptr), shape=Hsp.shape
        )
        if not tril:
            res += res.T - scipy.sparse.diags(res.diagonal(), format="csc")
        return res if sparse_out else res.toarray()

    def _curvature_scale(self):
        """For each parameter, roughly its largest possible information."""
        return np.full(self.num_params, float(self.num_choices))

    def _flat_directions(self):
        """
        The projection onto changes of the parameters that change no
        probability, whatever the data.
        """
        return np.zeros((self.num_params, self.num_params))

    def _centered_information(self, params, free):
        """
        Returns (info, scale, shift): the information about q, where
        params = shift @ q, and for each q roughly its largest possible
        information. A subclass can choose q to improve the accuracy, but q
        may differ from params only where free is True.
        """
        scale = np.full(self.num_params, float(self.num_choices))
        return self.information(params), scale, np.eye(self.num_params)

    def _held_at_bounds(self, params, info, scale, lbx, ubx):
        """
        For each parameter, the bound it has reached, or its value if fixed;
        NaN if it is free. Distance is measured in standard errors, so units
        do not matter.
        """
        steep = np.abs(np.diag(info))
        known = steep > 1e-8 * scale
        root = np.sqrt(np.where(known, steep, 1.0))
        held = np.where(lbx == ubx, lbx, np.nan)
        for sign, bound in ((-1, lbx), (1, ubx)):
            near = sign * (bound - params) * root < 1e-4
            held = np.where(known & near, bound, held)
        return held

    def _fit_result(
        self, params, converged, convergence_msg, lbx, ubx, tied=()
    ):
        """
        Parameters held at a bound are treated as constants, and each (i, j)
        in tied as a single parameter.
        """
        moves = lbx < ubx
        info, scale, shift = self._centered_information(params, moves)
        # A bound or nest order that stops a parameter doesn't lower the count:
        # the data chose to stop there.
        num_estimated = invert_information(
            info[np.ix_(moves, moves)], scale[moves]
        )[2]
        held = self._held_at_bounds(params, info, scale, lbx, ubx)
        group = np.arange(self.num_params)
        for i, j in tied:
            group[group == group[i]] = group[j]
        for k in np.unique(group[~np.isnan(held)]):
            held[group == k] = np.nanmax(held[group == k])
        moving = np.isnan(held)
        if (moving != moves).any():
            info, scale, shift = self._centered_information(params, moving)
        free = np.unique(group[moving])
        # z[i, k] is 1 if parameter i moves with the kth free parameter
        z = (group[:, None] == free).astype(float)
        cov_params, determined, _ = invert_information(info, scale, shift, z)
        cov_params[~moving] = np.nan
        cov_params[:, ~moving] = np.nan
        undetermined = [
            self.param_names[i] for i in np.flatnonzero(moving & ~determined)
        ]

        at_bound = {
            name: float(value)
            for name, value, lb, ub in zip(self.param_names, held, lbx, ubx)
            if lb < ub and not np.isnan(value)
        }
        for name, value in at_bound.items():
            warnings.warn(
                f"'{name}' is held at {value:g} by a bound, so it has no "
                "standard error. The others are calculated as if it were "
                "fixed there. Refit with a wider bound to see what the data "
                "suggest"
            )
        tied = [
            (self.param_names[i], self.param_names[j])
            for i, j in tied
            if np.isnan(held[i])
        ]
        for inner, outer in tied:
            warnings.warn(
                f"'{inner}' <= '{outer}' is binding: the data do not support "
                "this inner nest. The standard errors treat the two as one "
                "parameter"
            )
        if undetermined:
            warnings.warn(
                f"The data do not determine these parameters: {undetermined}. "
                "Do not use their estimates; they have no standard errors. "
                "Common causes: a constant for every alternative, a variable "
                "that is the same for all alternatives, a repeated variable, "
                "a nest with one alternative, an alternative that nobody "
                "chose, or a variable that predicts choices perfectly"
            )
        return ModelResults(
            self,
            params,
            cov_params,
            converged,
            convergence_msg,
            undetermined=undetermined,
            at_bound=at_bound,
            tied=tied,
            bounds=(lbx, ubx),
            fixed=[
                name
                for name, lb, ub in zip(self.param_names, lbx, ubx)
                if lb == ub
            ],
            num_estimated=num_estimated,
        )

    def _check_fit_values(self, start_params, lbx, ubx):
        """
        Raises ValueError if a start value or a bound is blank (NaN).
        """
        messages = [
            f"The {kind} of '{name}' is blank"
            for kind, values in (
                ("start value", start_params),
                ("lower bound", lbx),
                ("upper bound", ubx),
            )
            for name, value in zip(self.param_names, values)
            if np.isnan(value)
        ]
        if messages:
            messages.append(
                "Give a number, or leave the parameter out to use its default"
            )
            raise ValueError("\n".join(messages))

    def fit(
        self,
        start_params,
        lbx,
        ubx,
        ipopt_options={},
        order_pairs=(),
        verbose=False,
    ):
        """
        lbx is lower bounds on parameters, ubx is upper bounds.
        order_pairs: (i, j) pairs, each requiring params[i] <= params[j].
        ipopt_options: see https://coin-or.github.io/Ipopt/OPTIONS.html
        verbose: show the progress of the optimizer.
        """
        start_params = self.params_arr(start_params)
        lbx = self.params_arr(lbx, self.default_lbx)
        ubx = self.params_arr(ubx, self.default_ubx)
        self._check_fit_values(start_params, lbx, ubx)
        p_opt, converged, convergence_msg = maximize(
            self,
            start_params,
            lbx,
            ubx,
            order_pairs,
            ipopt_options,
            verbose,
        )
        if not converged:
            warnings.warn(
                "The optimizer did not converge, so do not use these "
                f"estimates or standard errors. Ipopt: {convergence_msg}"
            )
        tied = [(i, j) for i, j in order_pairs if p_opt[i] > p_opt[j] - 1e-4]
        return self._fit_result(
            p_opt, converged, convergence_msg, lbx, ubx, tied
        )

    def fit_null(self):
        """
        Fit with constant exog. For CustomModelBaseResults.llnull
        """
        raise NotImplementedError

    def null_is_nested(self, lbx=None, ubx=None):
        """
        Whether the model of fit_null is a special case of this one, which
        the likelihood-ratio test needs. lbx and ubx are the bounds of the fit.
        """
        raise NotImplementedError


class NestedLogitModel(ModelBase):
    """
    Logit or nested logit for a given table, with coefficients as dicts.
    ChoiceModel is easier to write and needs no list of columns. This class
    also takes data in other forms, and has the log-likelihood and its
    derivatives.
    """

    def __init__(
        self,
        data,
        classes,
        nests={},
        availability_vars={},
        coefficients={},
        nest_params={},
        casadi_function_opts={},  # TODO: SET DECENT DEFAULT
        choice=None,
    ):
        """
        - data: a DataFrame, or anything that data.SimpleModelData takes, with
            one row for each choice or group of equal choices. For data that
            repeat the same rows many times, data.IndexedModelData.
        - classes: dict, each entry is (class_name: endog_name).
          - If this is a list or tuple, uses {n: n for n in classes}.
        - nests: dict, each entry is (nest_name: class_or_nest_names).
        - availability_vars: dict, each entry is (class_name: exog_name).
            If exog_name is missing, assume said class is always available
        - coefficients: dict, each entry is (coef_name: spec), where spec is a
            dict where each entry is (exog_name: class_or_nest_names).
          - The classes the (coef_name*exog_name) term applies to will then be
            all the classes in the given class_or_nest_names plus all the
            classes in the nests in class_or_nest_names.
          - exog_name is None means intercept.
          - Note that if some class does not have any terms specified to apply
            to it, it will have a utility of 0 by default.
        - nest_params: dict, each entry is (nest_param_name: nest_names). If a
            nest is not found among nest_params.values(), it will
            automatically get a nest_param with the same name as itself. Thus,
            using nest_params={} generates an independent param for each nest.
        - choice: name of a column with the name of the chosen class in each
            row. classes must then be a list. If this is None, each class has
            its own column, with 1 where it was chosen and 0 elsewhere, or the
            number of times it was chosen.

        Column names in the data are text. Names given here are converted in
        the same way: 0 to "0", and ("gc", "air") to "gc_air".

        Note that dicts are ordered (since we're in Python 3.7+)
        """
        # TODO: FORMULAS INSTEAD OF JUST NAMES
        data = as_model_data(data)
        if choice is not None and not isinstance(classes, (list, tuple)):
            raise ValueError(
                "With choice, classes must be a list of the names in that "
                "column"
            )
        if isinstance(classes, (list, tuple)):
            if len(set(classes)) < len(classes):
                raise ValueError(f"classes has a repeated name: {classes}")
            classes = {n: n for n in classes}
        # TODO: ERROR CHECKING
        # the data have text as column names, so 0 becomes "0"
        self.classes = {c: column_name(n) for c, n in dict(classes).items()}
        self.nests = dict(nests)
        self.nestspec = NestSpec(self.nests, list(self.classes))
        self.availability_vars = {
            c: column_name(n) for c, n in dict(availability_vars).items()
        }
        self.coefs = {
            coef: self._text_columns(coef, spec)
            for coef, spec in dict(coefficients).items()
        }
        self.nest_params = dict(nest_params)
        self._check_terms()
        self._check_param_names()
        # in the order of nests, so that param_names is the same in every run
        named = set().union(*self.nest_params.values())
        self.nest_params = {
            **{n: [n] for n in self.nests if n not in named},
            **self.nest_params,
        }

        self.classes_r = {
            self.classes[class_name]: class_name for class_name in self.classes
        }
        self.coefs_l = list(self.coefs.items())
        self.exog_names = [
            n for _, v in self.coefs_l for n in v if n is not None
        ]
        self.exog_names.extend(self.availability_vars.values())
        self.exog_names = list(dict.fromkeys(self.exog_names))
        self.endog_names = list(self.classes_r)

        default_params_dict = {
            **{coef_name: 0 for coef_name, _ in self.coefs_l},
            **{nparam_name: 1 for nparam_name in self.nest_params},
        }
        if choice is not None:
            data = self._split_choice(data, column_name(choice))
        self._check_columns(data)
        # other columns may be anything, such as text
        data = data.subdata([*self.endog_names, *self.exog_names])
        super().__init__(data, default_params_dict, casadi_function_opts)

        self._check_complete({name: set() for name in self.endog_names})
        self._check_counts()
        self._check_availability()
        self._check_complete(self._attribute_classes())
        self.default_lbx = self._concat_vals(-np.inf, 0.1)
        self.default_ubx = self._concat_vals(np.inf, 1.0)
        # with a lambda of 1, a nest has no effect
        self.null_values = self._concat_vals(0.0, 1.0)

    @staticmethod
    def _text_columns(coef, spec):
        """spec with column names as strings; None means intercept."""
        names = [None if n is None else column_name(n) for n in spec]
        if len(set(names)) < len(names):
            raise ValueError(
                f"Coefficient '{coef}' has the same column twice: {list(spec)}"
            )
        return dict(zip(names, spec.values()))

    def __setstate__(self, state):
        vars(self).update(state)
        with warnings.catch_warnings():
            # already given when the model was made
            warnings.simplefilter("ignore")
            self.nestspec = NestSpec(self.nests, list(self.classes))

    def _check_terms(self):
        """
        Raises ValueError if a coefficient or nest parameter refers to a class
        or nest that does not exist, or has a string instead of a list.
        """
        uses = [
            (f"Coefficient '{coef}'", names, [*self.classes, *self.nests])
            for coef, spec in self.coefs.items()
            for names in spec.values()
        ]
        uses += [
            (f"Nest parameter '{param}'", names, list(self.nests))
            for param, names in self.nest_params.items()
        ]
        messages = [
            f"Nest parameter '{param}' has no nests"
            for param, names in self.nest_params.items()
            if not names
        ]
        for user, names, allowed in uses:
            if isinstance(names, str):
                messages.append(f"{user} needs a list: ['{names}']")
                continue
            messages += [
                f"{user} refers to {name_hint(n, allowed)}, which is not in "
                f"{allowed}"
                for n in names
                if n not in allowed
            ]
        if messages:
            raise ValueError("\n".join(messages))

    def _check_param_names(self):
        """
        Raises ValueError if a name would stand for two parameters, or a nest
        would have two parameters.
        """
        given = [n for names in self.nest_params.values() for n in set(names)]
        automatic = [n for n in self.nests if n not in given]
        messages = [
            f"'{name}' is both a coefficient and the parameter of a nest. "
            "Rename the coefficient or the nest"
            for name in dict.fromkeys([*automatic, *self.nest_params])
            if name in self.coefs
        ]
        messages += [
            f"'{name}' in nest_params is also the name of a nest that is not "
            f"in nest_params. Rename it, or add '{name}' to one of the lists"
            for name in self.nest_params
            if name in automatic
        ]
        messages += [
            f"Nest '{name}' is in more than one entry of nest_params"
            for name in self.nests
            if given.count(name) > 1
        ]
        if messages:
            raise ValueError("\n".join(messages))

    def _split_choice(self, data, choice):
        """
        Returns data with a 0/1 column for each class in place of the column
        choice, which has the names of the chosen classes.
        """
        if not isinstance(data, SimpleModelData):
            raise ValueError(
                "choice needs an ordinary table. In IndexedModelData, use a "
                "0/1 column for each alternative"
            )
        df = data.data
        if choice not in df.columns:
            raise ValueError(
                f"No column for choice: {name_hint(choice, df.columns)}\n"
                f"The columns are {self._columns_text(df.columns)}"
            )
        if choice in self.exog_names:
            raise ValueError(
                f"'{choice}' has the choices, so it can't also be used as an "
                "attribute or for availability"
            )
        clash = [n for n in self.endog_names if n in self.exog_names]
        if clash:
            raise ValueError(
                f"{clash} are names of alternatives and also of columns that "
                "the model uses. Rename the columns"
            )
        blank = np.flatnonzero(df[choice].isna())
        if len(blank):
            raise ValueError(
                f"'{choice}' is blank in {len(blank)} row(s), first in row "
                f"{blank[0]}. Fill it in or drop these rows"
            )
        labels = np.array([label_text(v) for v in df[choice]], dtype=object)
        self._check_labels(choice, labels)
        chosen = pd.DataFrame(
            {n: (labels == n).astype(float) for n in self.endog_names},
            index=df.index,
        )
        others = [n for n in df.columns if n not in [choice, *chosen]]
        return SimpleModelData(
            pd.concat([chosen, df[others]], axis=1), data.max_rows
        )

    def _check_labels(self, choice, labels):
        """
        Raises ValueError if a choice is not a class. Warns if the rows look
        like alternatives instead of choices.
        """
        convert = (
            "If the data have a row for each person and alternative, convert "
            "them with nestedlogit.long_to_wide first"
        )
        bad = np.flatnonzero(~np.isin(labels, self.endog_names))
        if len(bad):
            unknown = list(dict.fromkeys(labels[bad]))
            hints = [name_hint(n, self.endog_names) for n in unknown[:5]]
            more = f" and {len(unknown) - 5} more" if len(unknown) > 5 else ""
            end = f"\n{convert}" if set(unknown) <= {"0", "1"} else ""
            raise ValueError(
                f"'{choice}' has values that are not alternatives: "
                f"{', '.join(hints)}{more}, in {len(bad)} row(s), first in "
                f"row {bad[0]}. The alternatives are {self.endog_names}{end}"
            )
        # a few such groups can occur by chance
        size = len(self.endog_names)
        if size > 1 and len(labels) >= 20 * size and not len(labels) % size:
            groups = np.sort(labels.reshape(-1, size), axis=1)
            if (groups == sorted(self.endog_names)).all():
                warnings.warn(
                    f"'{choice}' has every alternative once in each {size} "
                    f"rows, so it may not be the choice. {convert}"
                )

    def _choice_hint(self, data):
        """Advice if the classes are values in a column, not columns."""
        if not isinstance(data, SimpleModelData):
            return None
        for name, values in data.data.items():
            labels = {label_text(v) for v in values.dropna().unique()}
            if len(labels) > 1 and labels <= set(self.endog_names):
                return (
                    f"The column '{name}' has the names of alternatives. If "
                    "each row is one choice, add choice="
                    f'"{name}". If each person has a row for every '
                    "alternative, convert the data with "
                    "nestedlogit.long_to_wide first"
                )
        return None

    def _check_columns(self, data):
        """
        Raises ValueError if the data lack a column that the model needs, or
        if two classes take their counts from the same column.
        """
        columns = list(data.columns)
        uses = [
            (f"the choices of '{cls}'", name)
            for cls, name in self.classes.items()
        ]
        uses += [
            (f"coefficient '{coef}'", name)
            for coef, spec in self.coefs_l
            for name in spec
            if name is not None
        ]
        uses += [
            (f"the availability of '{cls}'", name)
            for cls, name in self.availability_vars.items()
        ]
        missing = [
            f"No column for {user}: {name_hint(name, columns)}"
            for user, name in uses
            if name not in columns
        ]
        if missing:
            if not set(self.endog_names) & set(columns):
                hint = self._choice_hint(data)
                if hint:
                    # instead of a line for each class
                    missing[: len(self.classes)] = [hint]
            raise ValueError(
                "\n".join(missing)
                + f"\nThe columns are {self._columns_text(columns)}"
            )
        choices = [
            f"'{name}' has the choices of '{self.classes_r[name]}', so it "
            f"can't also be used for {user}"
            for user, name in uses[len(self.classes) :]
            if name in self.classes_r
        ]
        if choices:
            raise ValueError("\n".join(choices))
        if len(self.classes_r) < len(self.classes):
            names = list(self.classes.values())
            repeated = [n for n in self.classes_r if names.count(n) > 1]
            raise ValueError(
                f"Alternatives need separate choice columns, but {repeated} "
                "is used more than once"
            )

    @staticmethod
    def _columns_text(columns, limit=20):
        names = [repr(n) for n in columns]
        more = len(names) - limit
        end = f" and {more} more" if more > 0 else ""
        return ", ".join(names[:limit]) + end

    def _term_classes(self, class_or_nest_names):
        """All the classes that a coefficient's term applies to."""
        found = set()
        stack = [self.nestspec.name_to_node[n] for n in class_or_nest_names]
        while stack:
            node = stack.pop()
            if node.children:
                stack.extend(node.children)
            else:
                found.add(node.name)
        return found

    def _attribute_classes(self):
        """Dict, each entry is (exog_name: classes whose utility uses it)."""
        classes = {}
        for _, spec in self.coefs_l:
            for name, class_or_nest_names in spec.items():
                if name is not None:
                    classes.setdefault(name, set()).update(
                        self._term_classes(class_or_nest_names)
                    )
        return classes

    def _columns_behind(self, exog_name):
        """The columns of the user's table that exog_name is made from."""
        return [exog_name]

    def _fitted_table(self):
        """The table for predict, and the number of choices in each row."""
        size = self.data.max_rows
        # get_data can use the same memory again
        rows = [
            self.data.get_data(i, min(i + size, self.nobs)).copy()
            for i in range(0, self.nobs, size)
        ]
        df = pd.DataFrame(np.concatenate(rows), columns=self.data_names)
        counts = df[self.endog_names].sum(axis=1).to_numpy()
        return df[self.exog_names], counts

    def _fitted_labels(self):
        """The row labels of _fitted_table, or None if they are not known."""
        return None

    def _table_slips(self, data):
        """Messages about a table for predict that is probably a mistake."""
        return []

    def _surplus_slips(self, after, before):
        """The same for consumer_surplus."""
        return []

    def _rows_used(self, rows, classes):
        """Whether any of these classes is available. Empty means always."""
        if not classes or not classes <= set(self.availability_vars):
            return np.ones(len(rows), dtype=bool)
        flags = [self.availability_vars[c] for c in classes]
        cols = [self.data_name_to_i[flag] for flag in flags]
        return (rows[:, cols] != 0).any(axis=1)

    def _check_complete(self, columns):
        """
        columns: dict, each entry is (data_name: classes).
        Raises ValueError if a value is missing or infinite, except in rows
        where all of these classes are unavailable. Empty classes means the
        value is needed in every row. Rows are numbered from 0.
        """
        found = {name: [] for name in columns}
        for i in range(0, self.nobs, self.data.max_rows):
            stop = min(i + self.data.max_rows, self.nobs)
            rows = self.data.get_data(i, stop)
            for name, classes in columns.items():
                bad = ~np.isfinite(rows[:, self.data_name_to_i[name]])
                bad &= self._rows_used(rows, classes)
                found[name].extend(i + np.flatnonzero(bad))
        messages = [
            f"'{name}' is missing or infinite in {len(bad)} row(s), "
            f"first in row {bad[0]}"
            for name, bad in found.items()
            if bad
        ]
        if messages:
            messages.append(
                "Correct the data or drop these rows. Mark an alternative "
                "unavailable only if it was not offered"
            )
            raise ValueError("\n".join(messages))

    def _check_counts(self):
        """
        Raises ValueError if a class was chosen a negative number of times.
        Rows are numbered from 0.
        """
        cols = [self.data_name_to_i[name] for name in self.endog_names]
        found = []
        for i in range(0, self.nobs, self.data.max_rows):
            stop = min(i + self.data.max_rows, self.nobs)
            rows = self.data.get_data(i, stop)
            found.append(np.argwhere(rows[:, cols] < 0) + np.array([i, 0]))
        found = np.concatenate(found)
        messages = []
        for j, name in enumerate(self.endog_names):
            bad = found[found[:, 1] == j, 0]
            if len(bad):
                messages.append(
                    f"'{name}' has a negative number of choices in "
                    f"{len(bad)} row(s), first in row {bad[0]}"
                )
        if messages:
            messages.append(
                "Correct the data. Returns and cancellations are not choices, "
                "so subtract them from the sale they belong to or leave them "
                "out"
            )
            raise ValueError("\n".join(messages))

    def _check_availability(self):
        """
        Raises ValueError unless availability is 0 or 1, every row has an
        available alternative, and no unavailable alternative was chosen.
        Rows are numbered from 0.
        """
        unknown = [c for c in self.availability_vars if c not in self.classes]
        if unknown:
            raise ValueError(
                f"availability_vars has unknown alternatives: {unknown}"
            )
        if not self.availability_vars:
            return
        names = list(self.availability_vars)
        avail_names = list(self.availability_vars.values())
        avail_cols = [self.data_name_to_i[n] for n in avail_names]
        count_cols = [self.data_name_to_i[self.classes[c]] for c in names]

        not_binary, chosen, empty = [], [], []
        for i in range(0, self.nobs, self.data.max_rows):
            stop = min(i + self.data.max_rows, self.nobs)
            rows = self.data.get_data(i, stop)
            avail = rows[:, avail_cols]
            counts = rows[:, count_cols]
            offset = np.array([i, 0])
            not_binary.append(
                np.argwhere((avail != 0) & (avail != 1)) + offset
            )
            chosen.append(np.argwhere((avail == 0) & (counts != 0)) + offset)
            if len(names) == len(self.classes):
                empty.extend(i + np.flatnonzero((avail == 0).all(axis=1)))

        not_binary = np.concatenate(not_binary)
        if len(not_binary):
            row, j = not_binary[0]
            raise ValueError(
                f"'{avail_names[j]}' must be 0 or 1 in every row; "
                f"see row {row}"
            )
        if empty:
            raise ValueError(
                f"No alternative is available in row {empty[0]} "
                f"({len(empty)} row(s) in total)"
            )
        chosen = np.concatenate(chosen)
        messages = []
        for j, name in enumerate(names):
            bad = chosen[chosen[:, 1] == j, 0]
            if len(bad):
                messages.append(
                    f"'{name}' was chosen but marked unavailable in "
                    f"{len(bad)} row(s), first in row {bad[0]}"
                )
        if messages:
            messages.append(
                "Correct the data, or set these counts to 0 to leave the "
                "choices out of the estimation on purpose"
            )
            raise ValueError("\n".join(messages))

    @cached_property
    def num_choices(self):
        """
        Sum of all the choice counts. Unlike nobs, this does not depend on
        whether identical choices share a row.
        """
        cols = [self.data_name_to_i[name] for name in self.endog_names]
        total = 0.0
        for i in range(0, self.nobs, self.data.max_rows):
            stop = min(i + self.data.max_rows, self.nobs)
            total += self.data.get_data(i, stop)[:, cols].sum()
        return total

    def _column_moments(self, names):
        """
        Mean of each column, and mean square around it, over the rows where
        it is used. Elsewhere it may hold anything.
        """
        classes = self._attribute_classes()
        cols = [self.data_name_to_i[name] for name in names]
        moments = []
        mean = np.zeros(len(names))
        for power in (1, 2):
            total = np.zeros(len(names))
            nrows = np.zeros(len(names))
            for i in range(0, self.nobs, self.data.max_rows):
                stop = min(i + self.data.max_rows, self.nobs)
                rows = self.data.get_data(i, stop)
                used = np.column_stack(
                    [self._rows_used(rows, classes[name]) for name in names]
                )
                values = np.where(used, rows[:, cols], mean) - mean
                total += (values**power).sum(axis=0)
                nrows += used.sum(axis=0)
            moments.append(total / np.maximum(nrows, 1))
            mean = moments[0]
        return moments

    def _curvature_scale(self):
        """
        The mean square of the columns of each coefficient, but no more than
        10^4 times their variance, which a large offset doesn't change. 0 for
        constants and nests: few need it, and it can stop the search
        when a constant makes up for a large offset. _flat_directions is for
        the constants that do need it.
        """
        names = list(self._attribute_classes())
        moments = {None: (0.0, 0.0)}
        if names:
            moments.update(zip(names, zip(*self._column_moments(names))))
        sizes = []
        for _, spec in self.coefs_l:
            columns = [moments[name] for name in spec] or [(0.0, 0.0)]
            means, variances = np.array(columns).T
            size = np.sum(variances + means**2)
            spread = np.sum(variances + (means - means.mean()) ** 2)
            # with a single value there is no variance but rounding errors
            if spread > 1e-20 * size:
                size = min(size, 1e4 * spread)
            sizes.append(size)
        sizes += [0.0] * len(self.nest_params)
        return self.num_choices * np.array(sizes)

    def _flat_directions(self):
        """Among the constants: adding the same to every class, for example."""
        offered = self._offered_classes()
        constants = [
            i
            for i, (_, spec) in enumerate(self.coefs_l)
            if list(spec) == [None]
        ]
        result = np.zeros((self.num_params, self.num_params))
        if constants:
            members = [
                self._term_classes(self.coefs_l[i][1][None]) for i in constants
            ]
            uses = np.array(
                [[float(c in m) for m in members] for c in offered]
            )
            # only differences between classes matter
            uses -= uses.mean(axis=0)
            flat = np.eye(len(constants)) - np.linalg.pinv(uses) @ uses
            flat[np.abs(flat) < 1e-9] = 0.0
            result[np.ix_(constants, constants)] = flat
        return result

    def _centered_information(self, params, free):
        """
        Each variable is measured from its mean, if the constants among the
        free parameters can make up for that. Otherwise a variable that is
        large compared with its variation looks like a constant.
        """
        shift = np.eye(self.num_params)
        center = np.zeros(self.data.shape[1])
        square = {None: 1.0}
        names = list(self._attribute_classes())
        if names:
            means, squares = self._column_moments(names)
            square.update(zip(names, squares + means**2))
            offered = self._offered_classes()

            def pattern(class_or_nest_names):
                classes = self._term_classes(class_or_nest_names)
                return np.array([float(c in classes) for c in offered])

            constants = [
                i
                for i, (_, spec) in enumerate(self.coefs_l)
                if free[i] and list(spec) == [None]
            ]
            # adding the same constant to every class changes nothing
            columns = np.column_stack(
                [pattern(self.coefs_l[i][1][None]) for i in constants]
                + [np.ones(len(offered))]
            )
            reserved = set(self.availability_vars.values())
            for name, mean, variance in zip(names, means, squares):
                users = [
                    (k, pattern(spec[name]))
                    for k, (_, spec) in enumerate(self.coefs_l)
                    if name in spec
                ]
                wanted = np.column_stack([p for _, p in users])
                weights = np.linalg.lstsq(columns, wanted, rcond=None)[0]
                # rounding errors would look like a link with every constant
                weights[np.abs(weights) < 1e-9] = 0.0
                if name in reserved or not np.allclose(
                    columns @ weights, wanted
                ):
                    continue
                center[self.data_name_to_i[name]] = mean
                # rounding makes a column with one value look variable
                square[name] = max(variance, 1e-20 * mean**2)
                for (k, _), weight in zip(users, weights.T):
                    shift[constants, k] -= mean * weight[:-1]
        scale = [
            sum(square[name] for name in spec) for _, spec in self.coefs_l
        ]
        scale += [1.0] * len(self.nest_params)
        # shift changes constants only, so its inverse is 2 - shift
        q = (2 * np.eye(self.num_params) - shift) @ params
        info = -self.hessian(q, center=center)
        return info, self.num_choices * np.array(scale), shift

    def _concat_vals(self, a, b):
        av = np.full(len(self.coefs_l), a)
        bv = np.full(len(self.nest_params), b)
        return np.concatenate([av, bv])

    def load_nestspec(self, params, data_row):
        """
        Writes the utilities and nestmods into self.nestspec.
        """
        self.nest_to_param_i = {
            nest: i
            for i, nest_names in zip(
                range(len(self.coefs_l), self.num_params),
                self.nest_params.values(),
            )
            for nest in nest_names
        }
        self.nestspec.set_nest_mods(
            [params[self.nest_to_param_i[nest]] for nest in self.nests]
        )

        utilities = [0.0 for _ in range(self.nestspec.num_classes)]
        for i in range(len(self.coefs_l)):
            for data_name, names_raw in self.coefs_l[i][1].items():
                for class_name in self._term_classes(names_raw):
                    value = 1.0
                    if data_name is not None:
                        value = data_row[self.data_name_to_i[data_name]]
                        if class_name in self.availability_vars:
                            # Drop the value, not the finished utility: NaN
                            # in a term shared by several classes would
                            # survive in the derivatives.
                            av_name = self.availability_vars[class_name]
                            av_var = data_row[self.data_name_to_i[av_name]]
                            value = ad.if_else(av_var > 0, value, 0.0)
                    j = self.nestspec.name_to_node[class_name].i
                    utilities[j] += params[i] * value

        self.nestspec.clear_data()
        for j in range(self.nestspec.num_classes):
            class_name = self.nestspec.nodes[j].name
            av_var = True
            if class_name in self.availability_vars:
                av_data_name = self.availability_vars[class_name]
                av_var = data_row[self.data_name_to_i[av_data_name]]
            endog_name = self.classes[class_name]
            count = data_row[self.data_name_to_i[endog_name]]
            self.nestspec.set_data_on_classi(j, utilities[j], count, av_var)
        self.nestspec.eval_nest_data()

    def _loglike_casadi_sym(self):
        params = ad.SX.sym("p", self.num_params)
        data_row = ad.SX.sym("d", self.data.shape[1])
        self.load_nestspec(params, data_row)

        f = self.nestspec.loglike()
        H, g = ad.hessian(f, params)
        return params, data_row, f, g, H

    @cached_property
    def _logsum_casadi(self):
        """Expected utility of the best alternative, up to a constant."""
        params = ad.SX.sym("p", self.num_params)
        exog_row = ad.SX.sym("x", len(self.exog_names))
        tmp = {name: i for i, name in enumerate(self.exog_names)}
        data_row = [
            exog_row[tmp[n]] if n in tmp else 0.0 for n in self.data_names
        ]
        self.load_nestspec(params, data_row)
        return ad.Function(
            "s",
            [params, exog_row],
            [self.nestspec.root.utility],
            self.casadi_function_opts,
        )

    @cached_property
    def _probs_casadi(self):
        params = ad.SX.sym("p", self.num_params)
        exog_row = ad.SX.sym("x", len(self.exog_names))
        tmp = {self.exog_names[i]: i for i in range(len(self.exog_names))}
        data_row = [
            exog_row[tmp[n]] if n in tmp else 0.0 for n in self.data_names
        ]
        self.load_nestspec(params, data_row)

        dout = []
        # so the order is same as in data
        for endog_name in self.data_names:
            if endog_name in self.classes_r:
                class_name = self.classes_r[endog_name]
                node = self.nestspec.name_to_node[class_name]
                dout.append((endog_name, node.i))
        probs_sym = ad.SX.zeros(len(dout))
        for i in range(len(dout)):
            probs_sym[i] = self.nestspec.get_prob(dout[i][1])

        return (
            ad.Function(
                "q", [params, exog_row], [probs_sym], self.casadi_function_opts
            ),
            [endog_name for endog_name, _ in dout],
        )

    def _exog_array(self, exog):
        """
        Returns (values, index): a float ndarray with columns in exog_names
        order, and the row labels of exog, or None if it has no labels.
        A DataFrame or dict is matched by name; extra columns are ignored.
        Anything else has no names, so must already be in that order.
        """
        if not isinstance(exog, (pd.DataFrame, Mapping)):
            exog = to_float_array(exog)
            if exog.shape[1] != len(self.exog_names):
                raise ValueError(
                    f"exog has {exog.shape[1]} column(s) but the model needs "
                    f"{len(self.exog_names)}, in this order: "
                    f"{self.exog_names}"
                )
            return exog, None
        df = pd.DataFrame(exog)
        names = column_names(df)
        missing = [n for n in self.exog_names if n not in names]
        if missing:
            raise ValueError(
                f"exog has no column named {missing}. Rename the columns, or "
                "pass a NumPy array with the columns in exog_names order"
            )
        repeated = [n for n in self.exog_names if names.count(n) > 1]
        if repeated:
            raise ValueError(f"exog has more than one column named {repeated}")
        cols = [names.index(n) for n in self.exog_names]
        return to_float_array(df.iloc[:, cols]), df.index

    def _prediction_params(self, params):
        """params as an ndarray. Raises ValueError if a lambda is not > 0."""
        params = self._full_params_arr(params)
        first = len(self.coefs_l)
        for name, value in zip(self.param_names[first:], params[first:]):
            if not value > 0:
                raise ValueError(
                    f"The nest parameter '{name}' must be above 0, but is "
                    f"{value:g}"
                )
        return params

    def _check_exog_availability(self, exog):
        """
        exog: ndarray from _exog_array.
        Raises ValueError unless availability is 0, 1 or missing. Where it is
        missing, the probabilities of the row are NaN.
        """
        for name in dict.fromkeys(self.availability_vars.values()):
            values = exog[:, self.exog_names.index(name)]
            allowed = (values == 0) | (values == 1) | np.isnan(values)
            bad = np.flatnonzero(~allowed)
            if len(bad):
                raise ValueError(
                    f"'{name}' must be 0 or 1, but is {values[bad[0]]:g} in "
                    f"row {bad[0]} ({len(bad)} row(s) in total)"
                )

    @staticmethod
    def _total_counts_array(total_counts, nrows, index=None):
        """
        One count per row; None means 1, and a single number is repeated.
        index: row labels of exog. A Series must have the same ones.
        """
        if total_counts is None:
            total_counts = 1
        labels = getattr(total_counts, "index", None)
        if isinstance(labels, pd.Index) and len(labels) == nrows:
            if index is not None and not labels.equals(index):
                raise ValueError(
                    "total_counts and exog have different row labels. If "
                    "their rows are in the same order, pass "
                    "total_counts.to_numpy()"
                )
        total_counts = np.asarray(total_counts)
        if total_counts.size == 1:
            return np.full(nrows, total_counts.item())
        if total_counts.size != nrows:
            raise ValueError(
                f"total_counts has {total_counts.size} values but exog has "
                f"{nrows} row(s)"
            )
        return total_counts.reshape(nrows)

    def predict(self, params, exog, which="mean", total_counts=None):
        """
        params: result.params, or a dict with a value for every parameter.
        exog: DataFrame or dict containing the columns in exog_names, in any
            order, or an ndarray with exactly those columns in that order.
            Availability must be 0 or 1. Rows are numbered from 0 in errors.
        total_counts: number of choices in each row (default 1).

        Returns a DataFrame with the row labels of exog (from 0 for an
        ndarray) and a column for each class, named as in endog_names.
        """
        exog, index = self._exog_array(exog)
        self._check_exog_availability(exog)
        total_counts = self._total_counts_array(
            total_counts, exog.shape[0], index
        )
        params = self._prediction_params(params)
        total_counts = total_counts[:, None]
        probs_func, columns = self._probs_casadi
        probs = np.array(probs_func(params, exog.T)).T
        if which == "mean":
            return pd.DataFrame(
                total_counts * probs, index=index, columns=columns
            )
        elif which == "var":
            return pd.DataFrame(
                total_counts * probs * (1 - probs),
                index=index,
                columns=columns,
            )
        raise ValueError("which must be 'mean' or 'var'")

    def generate_endog(self, bitgen, params, exog, total_counts=None):
        """
        bitgen is an np.Generator. See predict for the other arguments, and
        for the row and column names of the result.
        """
        mean = self.predict(params, exog)
        probs = mean.to_numpy()
        nrows = len(probs)
        bad = np.flatnonzero(~(probs.sum(axis=1) > 0.5))
        if len(bad):
            raise ValueError(
                f"Cannot simulate {len(bad)} row(s), first row {bad[0]}: a "
                "needed value is missing or no alternative is available"
            )
        has_labels = isinstance(exog, (pd.DataFrame, Mapping))
        total_counts = self._total_counts_array(
            total_counts, nrows, mean.index if has_labels else None
        )
        if not ((total_counts >= 0) & (total_counts % 1 == 0)).all():
            raise ValueError("total_counts must be whole numbers, 0 or more")
        res = random_multinomial(bitgen, total_counts, probs, nrows)
        return pd.DataFrame(res, index=mean.index, columns=mean.columns)

    def nest_order_pairs(self):
        """
        (inner, outer) parameter indices for each nest inside another nest.
        Consistency with utility maximization needs inner <= outer.
        """
        param_i = {
            nest: len(self.coefs_l) + k
            for k, nest_names in enumerate(self.nest_params.values())
            for nest in nest_names
        }
        pairs = [
            (param_i[child], param_i[nest])
            for nest, children in self.nests.items()
            for child in children
            if child in self.nests
        ]
        return [(i, j) for i, j in dict.fromkeys(pairs) if i != j]

    def fit(
        self,
        start_params={},
        lbx={},
        ubx={},
        ipopt_options={},
        enforce_nest_order=True,
        verbose=False,
    ):
        """
        start_params, lbx, ubx: dicts of start values, lower and upper bounds.
            Parameters that are left out get the defaults.
        ipopt_options: see https://coin-or.github.io/Ipopt/OPTIONS.html
        enforce_nest_order: require the lambda of a nest to be no larger than
            the lambda of the nest that contains it.
        verbose: show the progress of the optimizer. Otherwise nothing is
            printed; problems are still reported as warnings.
        """
        pairs = self.nest_order_pairs() if enforce_nest_order else []
        return super().fit(
            start_params, lbx, ubx, ipopt_options, pairs, verbose
        )

    def fit_no_nests(
        self,
        start_params={},
        lbx={},
        ubx={},
        ipopt_options={},
        verbose=False,
    ):
        """Fit with every nest parameter fixed at 1: ordinary logit."""
        start, lbx, ubx = [
            self.params_arr(values, default).copy()
            for values, default in (
                (start_params, self.default_start_params),
                (lbx, self.default_lbx),
                (ubx, self.default_ubx),
            )
        ]
        for values in (start, lbx, ubx):
            values[len(self.coefs_l) :] = 1.0
        return super().fit(start, lbx, ubx, ipopt_options, verbose=verbose)

    def _column_ranges(self, names):
        """Dict, each entry is (data_name: (min, max)). NaN if any is NaN."""
        cols = [self.data_name_to_i[name] for name in names]
        lo = np.full(len(cols), np.inf)
        hi = np.full(len(cols), -np.inf)
        for i in range(0, self.nobs, self.data.max_rows):
            stop = min(i + self.data.max_rows, self.nobs)
            rows = self.data.get_data(i, stop)[:, cols]
            lo = np.minimum(lo, rows.min(axis=0))
            hi = np.maximum(hi, rows.max(axis=0))
        return dict(zip(names, zip(lo, hi)))

    def _offered_classes(self):
        """The classes that are available in at least one row."""
        ranges = self._column_ranges(list(self.availability_vars.values()))
        return [
            c
            for c in self.classes
            if c not in self.availability_vars
            or ranges[self.availability_vars[c]][1] > 0
        ]

    def null_is_nested(self, lbx=None, ubx=None):
        """
        True if the coefficients can give each offered class its own constant.
        A coefficient counts if all its data columns have a single value and
        it is not fixed. The bounds must allow 0 for the other coefficients
        and 1 for the nest parameters.
        """
        lbx = self.default_lbx if lbx is None else lbx
        ubx = self.default_ubx if ubx is None else ubx
        allowed = (lbx <= self.null_values) & (self.null_values <= ubx)
        if not allowed[len(self.coefs_l) :].all():
            return False
        offered = self._offered_classes()
        names = list(self._attribute_classes())
        fixed = {None: 1.0}
        for name, (lo, hi) in self._column_ranges(names).items():
            if lo == hi:
                fixed[name] = lo
        # adding the same constant to every class changes nothing
        rows = [np.ones(len(offered))]
        for i, (_, spec) in enumerate(self.coefs_l):
            if not all(name in fixed for name in spec):
                if not allowed[i]:
                    return False
            elif lbx[i] < ubx[i]:
                row = np.zeros(len(offered))
                for name, class_or_nest_names in spec.items():
                    classes = self._term_classes(class_or_nest_names)
                    row += [fixed[name] * (c in classes) for c in offered]
                rows.append(row)
        return bool(np.linalg.matrix_rank(np.array(rows)) == len(offered))

    def fit_null(self, *args, **kwargs):
        """
        Fit with only a constant for each class but one. A class that is never
        available has no effect, so it gets no constant.
        """
        cols = list(self.availability_vars.values()) + self.endog_names
        model = NestedLogitModel(
            self.data.subdata(cols),
            classes=self.classes,
            availability_vars=self.availability_vars,
            coefficients={
                cls: {None: [cls]} for cls in self._offered_classes()[1:]
            },
        )
        with warnings.catch_warnings():
            # the constant of a class that nobody chose; llf is still right
            warnings.filterwarnings("ignore", "The data do not determine")
            return model.fit(*args, **kwargs)
