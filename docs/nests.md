# Nests

A train company raises its price. Do its lost customers fly, or do they take the bus or
the car? Ordinary logit has a fixed answer: each rival gains by the same percentage,
however similar it is to the train. That is a strong assumption, and often a wrong one.

A **nest** is a group of alternatives that are similar in ways the model doesn't measure.
Here train, bus and car all stay on the ground. Some people dislike flying, and no column
says so. When such a person gives up the train, another way over land is the natural
replacement.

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
print(result.estimates.loc["ground"].round(3).to_string())
```

```text
value      0.517
std_err    0.126
z         -3.823
p_value    0.000
lower      0.270
upper      0.765
```

The model also has income in the utility of flying, which [A first model](first-model.md)
left out. Without it, the estimate would be 0.545.

## What λ says

The estimate for `ground` is the nest's own parameter, usually written λ (lambda). It
measures how much the members have in common:

| λ | Meaning |
|---|---|
| 1 | Nothing in common. The nest makes no difference, and the model is ordinary logit. |
| between 0 and 1 | The members are closer substitutes for each other than for the rest. |
| close to 0 | Nearly the same thing. A customer who leaves one almost always takes another member. |

Here it is 0.52, and the interval from 0.270 to 0.765 excludes 1. To see what that means
for the train company, hold λ at several values. Each time, count where 100 lost train
travellers go:

```python
import pandas as pd

rows = {}
for value in [1, 0.75, 0.5, 0.25]:
    held = {"ground": value}
    fit = model.fit(data, lbx=held, ubx=held)
    rows[value] = (100 * fit.diversion("gc_train")).loc["train", ["air", "bus", "car"]]
    rows[value]["log-likelihood"] = fit.llf
print(pd.DataFrame(rows).T.astype(float).round(1).to_string())
```

```text
to     air   bus   car  log-likelihood
1.00  26.9  23.6  49.6          -199.1
0.75  23.9  24.4  51.8          -196.2
0.50  20.3  25.5  54.3          -195.0
0.25  13.9  27.6  58.5          -198.0
```

The lower λ is, the fewer of them fly. The log-likelihood says how well each value agrees
with the data, and higher (closer to 0) is better. It is best near λ = 0.5, which is why
`fit` arrives there.

If you know correlation: 1 − λ² is the correlation between two members of the nest in what
the model leaves out. For λ = 0.52 it is about 0.73.

## Which nests to try

Start from the business, not from the software: **which alternatives would a customer
compare with each other?** Brands in the same price range, flights of the same day, or
types of heating that need the same pipes are typical. Then see what the data say:

- **λ clearly below 1**: they support the nest.
- **λ near 1, or an interval that includes 1**: they don't show that the nest matters.
- **λ stops at 1**: they don't support it. `fit` allows no λ above 1, because then a better
  train could bring customers to the bus as well, which makes no sense.

Here is a nest that makes little sense, all but the car:

```python
odd = nl.ChoiceModel(
    utilities, choice="choice", nests={"terminal": ["air", "train", "bus"]}
)
odd_result = odd.fit(data)
```

```text
UserWarning: 'terminal' is held at 1 by a bound, so it has no standard error.
The others are calculated as if it were fixed there. Refit with a wider bound
to see what the data suggest
```

A warning like this is an answer: use another nest, or none. To test a nest against
ordinary logit, or to choose between two trees, use `compare`, as in
[Amounts of money, and choosing a model](money-and-comparison.md).

## Nests inside nests

A nest can contain another one. Perhaps train and bus, which are public, are even closer to
each other than to the car:

```python
deeper = nl.ChoiceModel(
    utilities,
    choice="choice",
    nests={"public": ["train", "bus"], "ground": ["public", "car"]},
)
deeper_result = deeper.fit(data)
print(deeper_result.estimates["value"].tail(2).round(3).to_string())
```

```text
UserWarning: 'public' <= 'ground' is binding: the data do not support this
inner nest. The standard errors treat the two as one parameter
parameter
public    0.517
ground    0.517
```

The members of an inner nest must have at least as much in common as those of the nest
around it. So λ can only get smaller, or stay the same, on the way in. `fit` makes sure of
this. Here the inner λ stops at the value of the outer one, so the data don't support the
inner nest. The simpler tree is enough.

## Comparing with books and other software

λ is not always defined in the same way. Check this before you compare numbers. Suppose
that an outer nest has 0.8 and an inner one 0.4:

| Definition | Outer | Inner |
|---|---|---|
| This package: compared with the whole tree | 0.8 | 0.4 |
| Compared with the nest around it: divide by the outer value | 0.8 | 0.5 |
| Scale, often written μ: 1 divided by λ | 1.25 | 2.5 |

Without nests inside nests, the first two are the same. In this package, all utilities are
in the same unit, whatever nest they are in, so coefficients in different nests can be
compared.

## Details

- A nest needs at least two members. With one, its λ can't be determined.
- Several nests can share one λ: `nest_params={"lam": ["ground", "public"]}`. This helps if
  there are few data.
- `fit` looks for λ between 0.1 and 1. If it stops at 0.1, a warning says so, as it does
  at 1.
- λ has no unit. It is not an effect on utility, so its `z` and `P>|z|` test against 1, not
  0.

Previous: [Reading the results](reading-results.md) | [Contents](README.md) | Next: [Using the results](using-results.md)
