import numpy as np
import pandas as pd
import scipy.stats
import warnings

from . import comparison, money, substitution


# attributes that a result has besides those of the class
AFTER_FIT = (
    *["model", "params", "cov_params", "converged", "convergence_msg"],
    *["undetermined", "at_bound", "tied", "fixed", "bounds"],
    *["llf", "nobs", "num_choices", "num_params", "num_estimated"],
    *["df_resid", "aic", "bic", "bse", "tvalues", "pvalues"],
    *["null_results", "no_nest_results"],
)
# those that a method adds
ADDED = {
    **dict.fromkeys(
        ["llnull", "llr", "llr_pvalue", "null_is_nested", "prsquared"],
        "use_fit_null",
    ),
    **dict.fromkeys(
        ["nest_llr", "nest_llr_df", "nest_llr_pvalue"], "use_nest_test"
    ),
}


class ModelResults:
    """
    The estimates, and what follows from them. Print the results for a
    summary. Arrays are in the order of model.param_names.

    model: the NestedLogitModel that was estimated.
    params: the estimates. The table estimates has them with their names.
    bse: standard errors.
    tvalues, pvalues: tests against 1 for nest parameters, 0 for the others.
    cov_params: covariance matrix of the estimates.
    converged: False if the optimizer failed. Then use nothing else.
    convergence_msg: what the optimizer said.
    llf: log-likelihood.
    aic, bic: information criteria. Lower is better.
    nobs: number of rows.
    num_choices: number of choices.
    num_params: number of parameters.
    num_estimated: how many of them the data determine, as used in aic, bic
        and df_resid.
    df_resid: num_choices less num_estimated.
    undetermined: names of the parameters that the data do not determine.
    at_bound: dict, each entry is (parameter: the bound that holds it).
    fixed: names of the parameters whose bounds are equal.
    tied: pairs of nest parameters (inner, outer) that are held equal.
    """

    def __init__(
        self,
        model,
        params,
        cov_params,
        converged,
        convergence_msg,
        undetermined=(),
        at_bound={},
        tied=(),
        fixed=(),
        bounds=None,
        num_estimated=None,
    ):
        """
        undetermined: names of the parameters that the data do not determine.
        at_bound: dict, each entry is (param_name: the bound that holds it).
        fixed: names of the parameters whose two bounds are equal.
            All of these have NaN standard errors.
        tied: (inner, outer) pairs of nest parameters that nest order makes
            equal. Their standard errors treat each pair as one parameter.
        bounds: (lbx, ubx) arrays used in the fit.
        nobs is the number of rows. num_choices is the number of choices, used
        in bic and df_resid.

        num_estimated: number of parameters that the data determine, used in
            aic, bic and the degrees of freedom. Fixed ones don't count, and
            four constants of which only the differences matter count as
            three. None means num_params.

        tvalues and pvalues test each parameter against model.null_values: 1
        for nest parameters, 0 for the others.
        """
        self.model = model
        self.params = params
        self.cov_params = cov_params
        self.converged = converged
        self.convergence_msg = convergence_msg
        self.undetermined = list(undetermined)
        self.at_bound = dict(at_bound)
        self.tied = list(tied)
        self.fixed = list(fixed)
        self.bounds = bounds

        self.llf = model.loglike(params)
        self.nobs = model.nobs
        self.num_choices = model.num_choices
        self.num_params = model.num_params
        if num_estimated is None:
            num_estimated = self.num_params
        self.num_estimated = num_estimated
        self.df_resid = self.num_choices - num_estimated
        self.aic = 2 * (num_estimated - self.llf)
        self.bic = num_estimated * np.log(self.num_choices) - 2 * self.llf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.bse = np.sqrt(np.diag(self.cov_params))
            self.tvalues = (self.params - model.null_values) / self.bse
            self.pvalues = scipy.stats.norm.sf(np.abs(self.tvalues)) * 2

        self.null_results = None
        self.no_nest_results = None

    def __getattr__(self, name):
        """Only for names that don't exist (yet)."""
        text = f"The results have no '{name}'"
        if name in ADDED:
            text += f" yet. Call result.{ADDED[name]}() first"
        raise AttributeError(text)

    def use_fit_null(self, *args, **kwargs):
        """
        Compares with a model that has only constants. Sets null_results,
        llnull (its log-likelihood), prsquared (McFadden's), llr and
        llr_pvalue (the likelihood-ratio test). llr_pvalue is NaN if the null
        model is not a special case of the model.
        """
        self.null_results = self.model.fit_null(*args, **kwargs)
        self.llnull = self.null_results.llf
        self.llr = 2 * (self.llf - self.llnull)
        df = self.num_estimated - self.null_results.num_estimated
        self.null_is_nested = self.model.null_is_nested(*(self.bounds or ()))
        self.llr_pvalue = np.nan
        if self.null_is_nested and df > 0:
            self.llr_pvalue = scipy.stats.chi2.sf(self.llr, df)
        self.prsquared = 1 - self.llf / self.llnull

    def use_nest_test(self, ipopt_options={}, verbose=False):
        """
        Likelihood-ratio test of ordinary logit (every nest parameter is 1)
        against this model. Sets no_nest_results, nest_llr, nest_llr_df and
        nest_llr_pvalue. The p-value is conservative if the nest parameters
        could not exceed 1 in the fit.
        """
        names = list(getattr(self.model, "nest_params", ()))
        if not names:
            raise ValueError("The model has no nests to test")
        lower, upper = [self.model.params_dict(b) for b in self.bounds]
        for name in names:
            if not lower[name] <= 1 <= upper[name]:
                raise ValueError(
                    f"'{name}' could not be 1 in this fit, so ordinary logit "
                    "is not a special case of it. Refit with bounds that "
                    "include 1"
                )
        estimated = [n for n in names if n not in self.fixed]
        df = len([n for n in estimated if n not in self.undetermined])
        if df == 0:
            raise ValueError("The data determine no nest parameter to test")
        restricted = self.model.fit_no_nests(
            self.params, *self.bounds, ipopt_options, verbose
        )
        self.no_nest_results = restricted
        self.nest_llr = max(2 * (self.llf - restricted.llf), 0.0)
        self.nest_llr_df = df
        self.nest_llr_pvalue = np.nan
        if self.converged and restricted.converged:
            self.nest_llr_pvalue = scipy.stats.chi2.sf(self.nest_llr, df)

    def conf_int(self, alpha=0.05):
        """
        Array with the lower and upper confidence limits of each parameter.
        alpha: 0.05 gives 95% intervals.
        """
        q = scipy.stats.norm.ppf(1 - alpha / 2)
        lower = self.params - q * self.bse
        upper = self.params + q * self.bse
        return np.hstack((lower[:, None], upper[:, None]))

    @property
    def estimates(self):
        """
        DataFrame with a row for each parameter, unrounded: value, std_err, z,
        p_value and the 95% confidence limits, lower and upper. NaN where
        there is no standard error; summary() says why.
        """
        limits = self.conf_int()
        return pd.DataFrame(
            {
                "value": self.params,
                "std_err": self.bse,
                "z": self.tvalues,
                "p_value": self.pvalues,
                "lower": limits[:, 0],
                "upper": limits[:, 1],
            },
            index=pd.Index(self.model.param_names, name="parameter"),
        )

    def predict(self, exog, which="mean", total_counts=None):
        """
        The probability of each alternative. DataFrame with the row labels of
        exog and a column for each alternative. Its mean is the average.

        exog: a table with every column that the model uses, such as the data
            of the fit or a changed copy.
        which: "mean", or "var" for the variance of the number of choices.
        total_counts: number of choices in each row, to get numbers of choices
            instead of probabilities.
        """
        table = self.model.predict(self.params, exog, which, total_counts)
        self._warn(self.model._table_slips(exog))
        return table

    @staticmethod
    def _warn(messages):
        for message in messages:
            warnings.warn(message, stacklevel=3)

    def elasticities(self, variable, data=None, total_counts=None):
        """
        The change in the demand for each alternative, in percent, when a
        variable rises by 1% for everyone. DataFrame with a row for each
        column that changes, and a column for each alternative.

        variable: a column that the utilities use, or the common start of
            several: "cost" for "cost_bus" and "cost_car". They change one at
            a time. Or a list of columns.
        data: a table as in predict. None means the data of the fit.
        total_counts: as in predict. For the data of the fit, None means the
            number of choices in each row.

        Demand is the sum of the predicted choices, so the result describes a
        market only if the table represents it. Use a table with one row for
        the elasticities of one person.
        """
        table = substitution.elasticities(self, variable, data, total_counts)
        if data is not None:
            self._warn(self.model._table_slips(data))
        return table

    def diversion(self, variable, data=None, total_counts=None):
        """
        Where the customers go that an alternative loses, when its variable
        changes slightly, by the same amount for everyone. DataFrame with a
        row for each alternative that loses them and a column for each one
        that gains them, as fractions of the loss. Each row adds to 1.

        variable: as in elasticities, such as "cost" for "cost_bus" and
            "cost_car". Each column must belong to one alternative.
        data, total_counts: as in elasticities.
        """
        table = substitution.diversion(self, variable, data, total_counts)
        if data is not None:
            self._warn(self.model._table_slips(data))
        return table

    def willingness_to_pay(self, cost, alpha=0.05):
        """
        What people would pay for one more unit of what each coefficient
        multiplies, in the unit of the cost. Negative: what they would pay to
        avoid it. For a constant, what the alternative itself is worth to
        them. DataFrame with a row for each other coefficient: value,
        std_err (delta method) and the confidence limits, lower and upper.

        cost: name of the coefficient of the cost, such as "b_cost".
        """
        return money.willingness_to_pay(self, cost, alpha)

    def consumer_surplus(self, after, cost, before=None):
        """
        What a change is worth to each person, in the unit of the cost, on
        average over what the model leaves out. Negative if they lose. Series
        with a value for each row; its mean is the average person.

        after: the table after the change, as in predict.
        cost: name of the coefficient of the cost, such as "b_cost".
        before: the same people before it. None means the data of the fit.
        """
        surplus = money.consumer_surplus(self, after, cost, before)
        self._warn(self.model._surplus_slips(after, before))
        return surplus

    def compare(self, other, names=("first", "second")):
        """
        Compares this result with another fit to the same choices. Print the
        answer, or use its table, statistic, df and p_value. There is a
        likelihood-ratio test only if one model is a special case of the
        other; if not, notes says why.

        names: what to call this model and the other one.
        """
        return comparison.compare(self, other, names)

    def __repr__(self):
        return self.summary()

    def _count_text(self):
        if self.num_estimated == self.num_params:
            return str(self.num_params)
        return f"{self.num_estimated} of {self.num_params}"

    def _label(self, name):
        """How the summary names a parameter: a lambda has a nest's name."""
        nests = getattr(self.model, "nest_params", {}).get(name)
        if nests is None:
            return name
        # not the letter, which some Windows consoles can't print
        return f"lambda of {name}" if name in nests else f"{name} (lambda)"

    def summary(self, alpha=0.05):
        """
        The text that print shows. alpha: 0.05 gives 95% intervals.
        """
        model_name = getattr(
            self.model, "title", self.model.__class__.__name__
        )
        toret = [model_name + " results"]
        toret.append("-" * len(toret[0]))

        info_list = [
            ("Choices:", f"{self.num_choices:.12g}"),
            ("Parameters:", self._count_text()),
            ("Converged:", "Yes" if self.converged else "No"),
            ("Log-Likelihood:", "%8.5g" % self.llf),
        ]
        if self.nobs != self.num_choices:
            info_list.insert(1, ("Rows:", self.nobs))
        if self.null_results is not None:
            null_res_info = [
                ("Pseudo R-squared:", "%#6.4g" % self.prsquared),
                ("LL-Null:", "%#8.5g" % self.llnull),
                (
                    "LLR p-value:",
                    "n/a"
                    if np.isnan(self.llr_pvalue)
                    else "%#6.4g" % self.llr_pvalue,
                ),
            ]
            if not self.null_results.converged:
                null_res_info.append(("LL-Null Converged:", "No"))
            info_list.extend(null_res_info)
        if self.no_nest_results is not None:
            pvalue = "%#6.4g" % self.nest_llr_pvalue
            info_list += [
                ("LL-No Nests:", "%#8.5g" % self.no_nest_results.llf),
                ("Nest LLR p-value:", pvalue.replace("nan", "n/a").strip()),
            ]
        info_df = pd.DataFrame(info_list)
        toret.append(info_df.to_string(header=False, index=False))
        toret.append(toret[1])

        param_info_cols = [
            "",
            "value",
            "std err",
            "z",
            "P>|z|",
            f"[{alpha / 2}",
            f"{1 - alpha / 2}]",
        ]
        pnames = [self._label(name) for name in self.model.param_names]
        cint = self.conf_int(alpha=alpha)
        param_info = [
            (
                name,
                "%#10.4f" % val,
                *(
                    "n/a" if np.isnan(x) else "%#9.3f" % x
                    for x in (stderr, tval, pval, lo, hi)
                ),
            )
            for name, val, stderr, tval, pval, (lo, hi) in zip(
                pnames, self.params, self.bse, self.tvalues, self.pvalues, cint
            )
        ]
        param_info_df = pd.DataFrame(param_info, columns=param_info_cols)
        toret.append(param_info_df.to_string(index=False))
        toret.append(toret[1])

        if not self.converged:
            toret.append(
                "WARNING: the optimizer did not converge, so do not use "
                f"these results.\nIpopt: {self.convergence_msg}"
            )
        if self.undetermined:
            names = ", ".join(map(str, self.undetermined))
            toret.append(
                "WARNING: the data do not determine these parameters: "
                f"{names}.\nDo not use their values. "
                "The log-likelihood and the other estimates are still valid."
            )
        if self.model.null_values.any():
            toret.append(
                "z and P>|z| test each lambda against 1 (no nesting), and the "
                "others against 0."
            )
            if self.no_nest_results is None:
                toret.append(
                    "To test the nests, fit the model without them and call "
                    "result.compare(other)."
                )
        for inner, outer in self.tied:
            toret.append(f"{inner} and {outer} are treated as one parameter.")
        held = [f"{k} (at a bound, {v:g})" for k, v in self.at_bound.items()]
        held += [f"{name} (fixed)" for name in self.fixed]
        if held:
            toret.append(
                f"No standard error: {', '.join(held)}.\n"
                "The other standard errors take these values as given."
            )
        if self.num_estimated < self.num_params:
            toret.append(
                f"AIC, BIC and the degrees of freedom count "
                f"{self.num_estimated} of the {self.num_params} parameters."
            )
        if self.null_results is None:
            toret.append(
                "For the pseudo R-squared, call result.use_fit_null() and "
                "print again."
            )
        elif not self.null_is_nested:
            toret.append(
                "The null model has a constant for each alternative. It is "
                "not a special case of\nthis model with these bounds, so the "
                "likelihood-ratio test does not apply."
            )

        return "\n".join(toret)
