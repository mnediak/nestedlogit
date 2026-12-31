# Troubleshooting

Search this page (Ctrl+F, or Cmd+F on a Mac) for a few words of the message. Names such as
`gc_air` will be different in yours.

**Do this first:** run `model.check(data)`. It estimates nothing, and it finds most
problems.

An **error** stops the program: there is no result. A **warning** doesn't: there is a
result, but read the warning before you use it.

## Installing

- **`No module named 'nestedlogit'`**: install the package as in
  [A first model](first-model.md), and restart the kernel. If it still happens, the
  notebook uses another Python than the one you installed to. Install with `%pip install`
  in a cell of that same notebook.
- **A function or message of this guide is missing**: you may have an old copy. Run this in
  a cell, restart the kernel, and compare `nl.__version__` with the
  [list of changes](../CHANGELOG.md):

  ```text
  %pip install --force-reinstall --no-deps https://github.com/mnediak/nestedlogit/archive/refs/heads/master.zip
  ```

- **`No module named 'openpyxl'`** or **`'jinja2'`**: needed for Excel and LaTeX files
  only. Run `%pip install openpyxl jinja2`.

## Preparing the data

- **"has the names of alternatives"**: if each row is one choice, add `choice="..."` with
  the name of that column. If each person has several rows, convert them with
  `long_to_wide`.
- **"must have exactly one row with 'choice' = 1"**: the choice of that person is missing or
  marked twice. The message names the first such person.
- **"has more than one row for"**: people chose several times. Give `person` a list, such as
  `person=["individual", "week"]`.
- **"There are blanks in"**: fill in who chose and what, or drop those rows.
- **"has values that are not alternatives"**: a name is spelt in two ways, such as `Train`
  and `train`, or an alternative has no utility in the model.
- **"must be numbers"**: a column that the model uses has text in it, such as `$12` or
  `n/a`. For yes and no, use 1 and 0.
- **"is missing or infinite in"**: a cell is empty, or a calculation is impossible, such as
  `log(0)`. Correct the data or drop those rows.
- **"was chosen but marked unavailable"**: one of the two is wrong. Correct it.

## Writing the model

- **"has two coefficients in one product"**: probably a misspelt column, which therefore
  counts as a coefficient. The message suggests a name.
- **"needs a coefficient"**: put a name that is not a column in front, such as `b_cost*`.
- **"every product needs a *"**: write `b_cost*gc_air`, not `b_cost gc_air`. Names can't
  have spaces.
- **"is estimated as a coefficient, but looks like the column"**: a warning. Did you mean the
  column? If not, choose a name that is less similar.
- **"are separate coefficients. If they should be the same"**: a warning. Two names differ by
  one letter, so the model has two effects instead of one.
- **"has the choices, so it can't be used to explain them"**: a utility contains the column
  that says what was chosen. Take it out.
- **"but subtracted in that of"**: a warning. One coefficient has a plus in some utilities
  and a minus in others, so the same cost would attract people to one alternative and drive
  them from another. Correct the sign.
- **"If you copied it from another one"**: a warning. The utility of the bus has the cost of
  the train, for example, and not its own.
- **"If it was forgotten"**: only in `check`. The other alternatives have this variable. Add
  it, unless you left it out on purpose.
- **"must be a dict"**: nests need names, as in `nests={"ground": ["train", "bus"]}`, not
  only a list.
- **"is the name of a nest"** and **"Give the nest a name that is not an alternative"**: a nest
  and an alternative can't have the same name.
- **"has only one member"** and **"contains every alternative"**: such a nest changes nothing.
  Take it out, or correct its members.
- **"No data of this kind can determine"**: often every alternative has a constant, or
  income is in every utility. Take one out.

## Estimating

- **"The data do not determine these parameters"**: many values fit equally well, so there is
  no estimate. The reasons are the same as for the message before, or nobody chose an
  alternative, or a variable predicts the choices perfectly. Don't use these numbers. The
  others are fine.
- **"Nobody chose"**: a warning. Leave the alternative out, or find data in which someone
  chooses it.
- **"is held at 1 by a bound"**: for a nest, the data don't support it. See [Nests](nests.md).
- **"is binding: the data do not support this inner nest"**: use the simpler tree. See
  [Nests](nests.md).
- **"did not converge"**: the search stopped before it found the best values. Don't use the
  results. Very large numbers can cause this, so express income in thousands, for example.
  `model.fit(data, verbose=True)` shows what happened.
- **"No standard error"**: under the table of results. It lists the parameters that show
  `n/a`, and why.

## Using the results

- **"belongs to the results, not to the model"**: write `result = model.fit(data)`, and then
  `result.predict(data)`, not `model.predict(data)`.
- **"yet. Call result."**: some numbers need a second estimation. The message says which
  method to call first.
- **"The model does not use the new column"**: a warning. The changed column has a misspelt
  name, so the prediction is that of the old data.
- **"which the model does not use, so the answer is the same"**: a warning. You changed a
  variable that is not in the utilities. Here `gc` is the cost in the model, not `invc`.
- **"so the surplus is 0"**: a warning. The two tables differ in nothing that the model uses.
- **"needs a list with a value for each row"**: write `{"gc_air": [70]}`, not `{"gc_air": 70}`.
- **"The table has no column named"**: the table given to `predict` needs every column that
  the model uses, with the same names.
- **"is a coefficient. Name the variable that it multiplies"**: `elasticities` and `diversion`
  want the variable, such as `gc`, not `b_cost`.
- **"is a variable. Name its coefficient"**: `willingness_to_pay` and `consumer_surplus` want
  the coefficient, such as `b_cost`, not `gc`.
- **"is always 0 or 1"**: a warning. 1% more of a yes-or-no variable has no meaning. Predict
  with 0 and with 1, and compare.
- **"is 0 in every row"**: a warning. 1% more of 0 is still 0. Here the car has no waiting time.
- **"a variable that only one alternative has"**: the variable is in several utilities, as
  income can be, so no single alternative loses its customers. Use `elasticities`.
- **"The value of money is known only if"**: with `b_cost*log(gc_air)`, a dollar is worth more
  to some than to others. Amounts of money need `b_cost*gc_air`.
- **"seem not to mind a higher cost"**: the coefficient of the cost is not negative. Often
  something that comes with a high price, such as quality, is missing from the model.
- **"The data hardly show that cost matters"**: a warning. The interval of the cost includes
  0, so amounts of money can be far off.
- **"The models use different data"**: fit both models to the same table. If one of them needs
  a column with blanks, leave out the same rows for both.

## Something else

Open an [issue](https://github.com/mnediak/nestedlogit/issues) with the whole message, the
model, and the output of `model.check(data)`. The issue is public, so leave out anything
confidential.

Previous: [Money and comparison](money-and-comparison.md) | [Contents](README.md) | Next: [Reference](reference.md)
