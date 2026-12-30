import numpy as np
import pandas as pd
import scipy.stats
import warnings


class ModelResults:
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
    ):
        """
        undetermined: names of the parameters that the data do not determine.
        at_bound: dict, each entry is (param_name: the bound that holds it).
        fixed: names of the parameters whose two bounds are equal.
            All of these have NaN standard errors.
        tied: (inner, outer) pairs of nest parameters that nest order makes
            equal. Their standard errors treat each pair as one parameter.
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

        self.llf = model.loglike(params)
        self.nobs = model.nobs
        self.num_choices = model.num_choices
        self.df_resid = model.df_resid
        self.num_params = model.num_params
        self.aic = 2 * (self.num_params - self.llf)
        self.bic = self.num_params * np.log(self.num_choices) - 2 * self.llf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.bse = np.sqrt(np.diag(self.cov_params))
            self.tvalues = self.params / self.bse
            self.pvalues = scipy.stats.norm.sf(np.abs(self.tvalues)) * 2

        self.null_results = None

    def use_fit_null(self, *args, **kwargs):
        """
        Calculates the stuff based on the results of model.fit_null.
        llr_pvalue is NaN if the null model is not a special case of the model.
        """
        self.null_results = self.model.fit_null(*args, **kwargs)
        self.llnull = self.null_results.llf
        self.llr = 2 * (self.llf - self.llnull)
        df = self.model.num_params - self.null_results.model.num_params
        self.null_is_nested = self.model.null_is_nested()
        self.llr_pvalue = np.nan
        if self.null_is_nested and df > 0:
            self.llr_pvalue = scipy.stats.chi2.sf(self.llr, df)
        self.prsquared = 1 - self.llf / self.llnull

    def conf_int(self, alpha=0.05):
        q = scipy.stats.norm.ppf(1 - alpha / 2)
        lower = self.params - q * self.bse
        upper = self.params + q * self.bse
        return np.hstack((lower[:, None], upper[:, None]))

    def summary(self, alpha=0.05):
        model_name = self.model.__class__.__name__
        toret = [model_name + " Model Results"]
        toret.append("-" * len(toret[0]))

        info_list = [
            ("Model:", model_name),
            ("No. Observations:", self.nobs),
            ("Df Residuals:", self.df_resid),
            ("Df Model:", self.num_params),
            ("Converged:", "Yes" if self.converged else "No"),
            ("Log-Likelihood:", "%8.5g" % self.llf),
        ]
        if self.null_results is not None:
            null_res_info = [
                ("Pseudo R-squ.:", "%#6.4g" % self.prsquared),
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
        pnames = self.model.param_names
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
            toret.append(
                "WARNING: the data do not determine these parameters: "
                f"{', '.join(self.undetermined)}.\nDo not use their values. "
                "The log-likelihood and the other estimates are still valid."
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
        if self.null_results is None:
            toret.append(
                "Call use_fit_null to get prsquared, llnull, and llr_pvalue."
            )
        elif not self.null_is_nested:
            toret.append(
                "The null model has a constant for each alternative, and this "
                "model does not,\nso the likelihood-ratio test does not apply."
            )

        return "\n".join(toret)
