# Changes

## 0.1.1

Results are the same as in 0.1.0. This version finds more slips and explains them better.

- Warnings for a new column whose name is nearly that of one the model uses, for a change
  that the model doesn't see, and for a surplus of two tables that are the same to it.
- `check` and `fit` point out a coefficient with opposite signs and a column of another
  alternative. `check` also points out a variable that seems forgotten.
- `model.predict` and `result.prsquared` say what to call first. Lists instead of dicts,
  single numbers instead of columns, and yes and no instead of 1 and 0 have their own
  messages.
- The printed results have shorter labels, and `lambda of ground` for a nest. In
  `result.estimates` the row is still called `ground`.
- A model in which nothing differs between the alternatives gives a warning, not an error.

## 0.1.0

The first version with a number. It is compared here with the original,
[lnediak/nestedlogit](https://github.com/lnediak/nestedlogit).

### New

- `ChoiceModel`: utilities written as equations, with `show` and `check` before
  estimating.
- `long_to_wide` converts tables with a row for each alternative. Ordinary pandas tables
  work, and one column can name the choice.
- Results: `estimates` (a table), `elasticities`, `diversion`, `willingness_to_pay`,
  `consumer_surplus`, `compare` and `use_nest_test`.
- `load_travel`: the data of the guide.
- A guide with a reference, three tutorial notebooks, two optional ones on
  estimation, and notebooks that reproduce published models.
- Installation without a compiler or a separate Ipopt, on Windows, macOS and Linux.

### Different from the original

Programs written for the original can give other numbers or stop with a message, because:

- Coefficients for a whole nest now count, and nests inside nests work. An inner λ can't
  exceed the outer one unless you pass `enforce_nest_order=False`.
- Unavailable alternatives and nests are handled. Data in which someone chose an
  unavailable alternative are refused, and so are missing values that matter, negative
  counts, and unknown or repeated names.
- Parameters are always in the order in which they are written.
- Nest parameters are tested against 1, not 0.
- BIC and the degrees of freedom count choices, not rows, and only the parameters that the
  data determine.
- A parameter that the data don't determine, or that stops at a bound, has no standard
  error, and a warning says why. So does a fit that doesn't converge.
- `fit` prints nothing. Pass `verbose=True` to see the optimizer.
