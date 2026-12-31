# Reading the results

This page explains what you get back after estimating a model. The example is the
choice between air, train, bus and car by 210 travellers. The model has:

- a constant for air, train and bus, compared with car (`a_air`, `a_train`, `a_bus`)
- the cost of each trip (`b_cost`), which includes the value of travel time, and the
  waiting time (`b_wait`)
- household income, for air only (`b_income`)
- a nest called `ground`, which groups train, bus and car.

## Estimate and look

```python
import nestedlogit as nl

long = nl.load_travel()
data = nl.long_to_wide(long, person="individual", alternative="mode", chosen="choice")

utilities = {
    "air": "a_air + b_cost*gc_air + b_wait*ttme_air + b_income*hinc",
    "train": "a_train + b_cost*gc_train + b_wait*ttme_train",
    "bus": "a_bus + b_cost*gc_bus + b_wait*ttme_bus",
    "car": "b_cost*gc_car + b_wait*ttme_car",
}

model = nl.ChoiceModel(
    utilities, choice="choice", nests={"ground": ["train", "bus", "car"]}
)
result = model.fit(data)
print(result)
```

```text
ChoiceModel results
-------------------
       Choices:      210
    Parameters:        7
     Converged:      Yes
Log-Likelihood:  -194.94
-------------------
                      value   std err         z     P>|z|    [0.025    0.975]
           a_air     2.6718     1.042     2.563     0.010     0.629     4.715
          b_cost    -0.0151     0.003    -4.529     0.000    -0.022    -0.009
          b_wait    -0.0598     0.014    -4.206     0.000    -0.088    -0.032
        b_income     0.0147     0.009     1.574     0.115    -0.004     0.033
         a_train     2.6217     0.548     4.782     0.000     1.547     3.696
           a_bus     2.1431     0.486     4.407     0.000     1.190     3.096
lambda of ground     0.5171     0.126    -3.823     0.000     0.270     0.765
-------------------
z and P>|z| test each lambda against 1 (no nesting), and the others against 0.
To test the nests, fit the model without them and call result.compare(other).
For the pseudo R-squared, call result.use_fit_null() and print again.
```

In a notebook, `result` on the last line of a cell shows the same thing.

**Check first** that `Converged` says `Yes` and that there is no `WARNING` at the
bottom. If there is one, it says what is wrong and which numbers you can't use.

## What the columns mean

| Column | Meaning |
|---|---|
| `value` | The estimate. A positive number makes an alternative more attractive, a negative one less. |
| `std err` | How uncertain the estimate is. |
| `z` | The distance from "no effect", in standard errors. |
| `P>\|z\|` | How surprising an estimate this far from "no effect" would be if there were really none. Below 0.05 is the usual, and arbitrary, line. `0.000` means less than 0.0005. |
| `[0.025`, `0.975]` | The 95% confidence interval: a range of plausible values. |

In this example:

- **Cost and waiting time** have negative estimates and intervals that stay below 0.
  Travellers avoid both.
- **Income** has an interval from just below 0 to 0.033. The data don't settle
  whether richer travellers prefer to fly. This is not proof that income has no effect.
- **The size** of an estimate depends on its units. The −0.0598 for waiting time is
  per minute and the −0.0151 for cost is per dollar, so they can't be compared directly.

## The nest is different

The row `lambda of ground` is not an effect on utility. It is λ (lambda), a number that says how similar
the alternatives in the nest are to each other:

- λ = 1: the nest makes no difference, and the model is ordinary logit.
- λ closer to 0: the alternatives in the nest are close substitutes.

So for a nest, "no effect" means 1, and `z` and `P>|z|` test against 1, not 0. Here λ is
0.52 and its interval stays below 1: a traveller who gives up the train is more likely
to turn to the bus or car than ordinary logit would say. [Nests](nests.md) explains more.

## Use the numbers

`result.estimates` is a pandas table with the same numbers, not rounded. There λ has only
the name of the nest, `ground`:

```python
print(result.estimates.round(4))
```

```text
            value  std_err       z  p_value   lower   upper
parameter
a_air      2.6718   1.0423  2.5633   0.0104  0.6289  4.7147
b_cost    -0.0151   0.0033 -4.5289   0.0000 -0.0216 -0.0085
b_wait    -0.0598   0.0142 -4.2061   0.0000 -0.0876 -0.0319
b_income   0.0147   0.0093  1.5742   0.1154 -0.0036  0.0329
a_train    2.6217   0.5482  4.7822   0.0000  1.5472  3.6961
a_bus      2.1431   0.4863  4.4068   0.0000  1.1899  3.0962
ground     0.5171   0.1263 -3.8233   0.0001  0.2695  0.7646
```

Look up a number by name:

```python
cost = result.estimates.loc["b_cost", "value"]
print(round(cost, 4))
```

```text
-0.0151
```

Save the table for a report. Excel files need the package `openpyxl`, and LaTeX needs
`jinja2`. If one is missing, install it with `pip install openpyxl jinja2`.

```python
result.estimates.to_csv("estimates.csv")
result.estimates.to_excel("estimates.xlsx")
latex = result.estimates.round(3).to_latex(escape=True)
```

## Predict

`result.predict` gives the probability of each choice, for the same travellers or for
new ones. The table needs the columns that the model uses.

```python
today = result.predict(data)
print(today.mean().round(3))
```

```text
air      0.276
train    0.300
bus      0.145
car      0.278
dtype: float64
```

To answer a "what if" question, change a copy of the data and predict again. Here the
train costs 10 dollars more:

```python
dearer = data.assign(gc_train=data["gc_train"] + 10)
change = result.predict(dearer).mean() - today.mean()
print(change.round(3))
```

```text
air      0.007
train   -0.032
bus      0.008
car      0.018
dtype: float64
```

The train loses travellers, and the other three gain them. These are averages over the
210 people in the table. They describe a market only if the table represents it. This one
does not: it has too many air, train and bus travellers, on purpose.

If a message stops you, look for it in [Troubleshooting](troubleshooting.md).

Previous: [Writing a model](writing-models.md) | [Contents](README.md) | Next: [Nests](nests.md)
