# Reference

Every function and method, with its arguments. For explanations and examples, read the
[guide](README.md).

This page is made from the descriptions in the code, which `help` also shows:
`help(nl.ChoiceModel)`. In a notebook, `nl.ChoiceModel?` does the same. To change it,
change the code and run `python docs/make_reference.py`.

## Data

### `nl.load_travel()`

```text
How 210 people travelled between Sydney, Canberra and Melbourne, not on
business, in 1987. DataFrame with a row for each person and mode.

individual: number of the person, 1 to 210.
mode: air, train, bus or car.
choice: 1 for the mode that the person took, 0 for the others.
ttme: waiting time at the terminal in minutes, 0 for the car.
invc: cost of the trip in dollars.
invt: time on the way in minutes.
gc: generalized cost in dollars: invc, plus invt times its value.
hinc: household income in thousands of dollars.
psize: number of people travelling together.

Air, train and bus travellers were sampled more often than car
travellers, so shares in the table are not those of the market.

Source: W. H. Greene and D. A. Hensher (1997), Table F18.2 of Greene,
Econometric Analysis, 7th edition. The data are in the public domain.
```

### `nl.long_to_wide(long, person, alternative, chosen=None, varying=())`

```text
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
```

## ChoiceModel

```text
Logit or nested logit with utilities written as equations:

    model = ChoiceModel(
        utilities={
            "train": "a_train + b_cost*cost_train",
            "bus": "a_bus + b_cost*cost_bus",
            "car": "b_cost*cost_car",
        },
        nests={"public": ["train", "bus"]},
        choice="mode",
    )
    model.show()  # the model
    model.check(data)  # the data, and how the model uses them
    result = model.fit(data)

A name that is a column of the data is data. Any other name is a
coefficient to estimate, and the same name is the same coefficient
everywhere. Every term needs exactly one coefficient. One that stands
alone is a constant.
```

### `nl.ChoiceModel(utilities, choice, nests={}, availability={}, nest_params={})`

```text
utilities: dict, each entry is (alternative: equation). Equations can
    use + - * / ** and log, exp, sqrt and abs of columns. "0" is a
    utility of zero. A nest can have one too, which is added to the
    utility of each of its members.
choice: name of the column with the name of the chosen alternative,
    or a dict {alternative: column} for columns with 1 or 0, or the
    number of times each alternative was chosen.
nests: dict, each entry is (nest: alternatives or nests in it). Its
    parameter, lambda, has the name of the nest.
availability: dict, each entry is (alternative: column with 1 or 0).
    Alternatives that are left out are always available.
nest_params: dict {name: nests}, for nests that share one lambda.
```

### `model.show()`

```text
Prints the utilities, the nests and the availability.
```

### `model.check(data)`

```text
Prints how the model would use these data, and what to correct before
estimating. Nothing is estimated. Mistakes are printed, not raised.
```

### `model.fit(data, **options)`

```text
Estimates the model. data: a table with one row for each choice.
options: start_params, lbx, ubx, ipopt_options, enforce_nest_order
    and verbose, as in NestedLogitModel.fit.

Returns the results: print them, or use result.estimates and
result.predict(data).
```

### `model.build(data)`

```text
The NestedLogitModel for these data, without estimating it.
```

### `model.terms(data)`

```text
Dict, each entry is (alternative or nest: its terms). A term is
(coefficient, what it is multiplied by, or None for a constant).
```

## Results

What `fit` returns.

```text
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
```

### `result.estimates`

```text
DataFrame with a row for each parameter, unrounded: value, std_err, z,
p_value and the 95% confidence limits, lower and upper. NaN where
there is no standard error; summary() says why.
```

### `result.summary(alpha=0.05)`

```text
The text that print shows. alpha: 0.05 gives 95% intervals.
```

### `result.conf_int(alpha=0.05)`

```text
Array with the lower and upper confidence limits of each parameter.
alpha: 0.05 gives 95% intervals.
```

### `result.predict(exog, which='mean', total_counts=None)`

```text
The probability of each alternative. DataFrame with the row labels of
exog and a column for each alternative. Its mean is the average.

exog: a table with every column that the model uses, such as the data
    of the fit or a changed copy.
which: "mean", or "var" for the variance of the number of choices.
total_counts: number of choices in each row, to get numbers of choices
    instead of probabilities.
```

### `result.elasticities(variable, data=None, total_counts=None)`

```text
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
```

### `result.diversion(variable, data=None, total_counts=None)`

```text
Where the customers go that an alternative loses, when its variable
changes slightly, by the same amount for everyone. DataFrame with a
row for each alternative that loses them and a column for each one
that gains them, as fractions of the loss. Each row adds to 1.

variable: as in elasticities, such as "cost" for "cost_bus" and
    "cost_car". Each column must belong to one alternative.
data, total_counts: as in elasticities.
```

### `result.willingness_to_pay(cost, alpha=0.05)`

```text
What people would pay for one more unit of what each coefficient
multiplies, in the unit of the cost. Negative: what they would pay to
avoid it. For a constant, what the alternative itself is worth to
them. DataFrame with a row for each other coefficient: value,
std_err (delta method) and the confidence limits, lower and upper.

cost: name of the coefficient of the cost, such as "b_cost".
```

### `result.consumer_surplus(after, cost, before=None)`

```text
What a change is worth to each person, in the unit of the cost, on
average over what the model leaves out. Negative if they lose. Series
with a value for each row; its mean is the average person.

after: the table after the change, as in predict.
cost: name of the coefficient of the cost, such as "b_cost".
before: the same people before it. None means the data of the fit.
```

### `result.compare(other, names=('first', 'second'))`

```text
Compares this result with another fit to the same choices. Print the
answer, or use its table, statistic, df and p_value. There is a
likelihood-ratio test only if one model is a special case of the
other; if not, notes says why.

names: what to call this model and the other one.
```

### `result.use_nest_test(ipopt_options={}, verbose=False)`

```text
Likelihood-ratio test of ordinary logit (every nest parameter is 1)
against this model. Sets no_nest_results, nest_llr, nest_llr_df and
nest_llr_pvalue. The p-value is conservative if the nest parameters
could not exceed 1 in the fit.
```

### `result.use_fit_null(*args, **kwargs)`

```text
Compares with a model that has only constants. Sets null_results,
llnull (its log-likelihood), prsquared (McFadden's), llr and
llr_pvalue (the likelihood-ratio test). llr_pvalue is NaN if the null
model is not a special case of the model.
```

## Comparison

What `result.compare` returns.

```text
Two models of the same choices. Print it, or use its parts.

table: DataFrame with loglik, parameters, AIC and BIC of both models.
smaller: name of the special case, or None if there is no test.
statistic, df, p_value: the likelihood-ratio test, NaN without one.
notes: why there is no test, or how to read it.
```

## NestedLogitModel

The engine behind `ChoiceModel`, for large or unusual problems. Coefficients are
dicts instead of equations.

```text
Logit or nested logit for a given table, with coefficients as dicts.
ChoiceModel is easier to write and needs no list of columns. This class
also takes data in other forms, and has the log-likelihood and its
derivatives.
```

### `nl.NestedLogitModel(data, classes, nests={}, availability_vars={}, coefficients={}, nest_params={}, casadi_function_opts={}, choice=None)`

```text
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
```

### `model.fit(start_params={}, lbx={}, ubx={}, ipopt_options={}, enforce_nest_order=True, verbose=False)`

```text
start_params, lbx, ubx: dicts of start values, lower and upper bounds.
    Parameters that are left out get the defaults.
ipopt_options: see https://coin-or.github.io/Ipopt/OPTIONS.html
enforce_nest_order: require the lambda of a nest to be no larger than
    the lambda of the nest that contains it.
verbose: show the progress of the optimizer. Otherwise nothing is
    printed; problems are still reported as warnings.
```

### `model.fit_no_nests(start_params={}, lbx={}, ubx={}, ipopt_options={}, verbose=False)`

```text
Fit with every nest parameter fixed at 1: ordinary logit.
```

### `model.fit_null(*args, **kwargs)`

```text
Fit with only a constant for each class but one. A class that is never
available has no effect, so it gets no constant.
```

### `model.predict(params, exog, which='mean', total_counts=None)`

```text
params: result.params, or a dict with a value for every parameter.
exog: DataFrame or dict containing the columns in exog_names, in any
    order, or an ndarray with exactly those columns in that order.
    Availability must be 0 or 1. Rows are numbered from 0 in errors.
total_counts: number of choices in each row (default 1).

Returns a DataFrame with the row labels of exog (from 0 for an
ndarray) and a column for each class, named as in endog_names.
```

### `model.generate_endog(bitgen, params, exog, total_counts=None)`

```text
bitgen is an np.Generator. See predict for the other arguments, and
for the row and column names of the result.
```

### `model.loglike(params)`

```text
The log-likelihood at params, an array or a dict.
```

### `model.score(params, out=None)`

```text
The first derivatives of the log-likelihood, in the order of
param_names. out: array for the result.
```

### `model.hessian(params, sparse_out=False, tril=False, center=0.0)`

```text
The second derivatives of the log-likelihood.

sparse_out: return a SciPy sparse matrix.
tril: only the lower triangle.
center: subtracted from every row of the data first.
```

### `model.information(params, sparse_out=False, tril=False)`

```text
The observed information: minus the hessian.
```

### `model.params_arr(params, default_params=None)`

```text
If params is ndarray, returns flattened.
Otherwise, treats params as dict-like (or a Series), and fills missing
with defaults. A name that is not a parameter raises ValueError.
```

### `model.params_dict(params)`

```text
Dict, each entry is (parameter name: its value in params).
```

### `model.num_choices`

```text
Sum of all the choice counts. Unlike nobs, this does not depend on
whether identical choices share a row.
```

### `model.df_resid`

```text
num_choices less the number of parameters.
```

### `model.null_is_nested(lbx=None, ubx=None)`

```text
True if the coefficients can give each offered class its own constant.
A coefficient counts if all its data columns have a single value and
it is not fixed. The bounds must allow 0 for the other coefficients
and 1 for the nest parameters.
```

### `model.nest_order_pairs()`

```text
(inner, outer) parameter indices for each nest inside another nest.
Consistency with utility maximization needs inner <= outer.
```

Previous: [Troubleshooting](troubleshooting.md) | [Contents](README.md)
