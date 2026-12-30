# Writing a model

In a lecture, a choice model is a set of equations, one utility for each alternative. In
`ChoiceModel` you write the same equations as text. The example is the choice between
air, train, bus and car by 210 travellers, from
[Preparing the data](preparing-data.md):

```python
import nestedlogit as nl

data = nl.long_to_wide(
    long, person="individual", alternative="mode", chosen="choice"
)
```

## A first model

| In the lecture | In the code |
|---|---|
| V(air) = a_air + b_cost · cost of air | `"air": "a_air + b_cost*gc_air"` |
| V(car) = b_cost · cost of car | `"car": "b_cost*gc_car"` |

```python
model = nl.ChoiceModel(
    utilities={
        "air": "a_air + b_cost*gc_air + b_wait*ttme_air",
        "train": "a_train + b_cost*gc_train + b_wait*ttme_train",
        "bus": "a_bus + b_cost*gc_bus + b_wait*ttme_bus",
        "car": "b_cost*gc_car + b_wait*ttme_car",
    },
    choice="choice",
)
result = model.fit(data)
print(result.estimates["value"].round(3).to_string())
```

```text
parameter
a_air      5.776
b_cost    -0.016
b_wait    -0.097
a_train    3.923
a_bus      3.211
```

`choice` is the column with the name of what each person chose. `fit` estimates the
model and prints nothing itself. [Reading the results](reading-results.md) explains the
rest of the output.

## What is estimated and what is data

**A name that is a column of the table is data. Every other name is a coefficient.**

- `b_cost` is in all four utilities, so it is one coefficient: a dollar matters equally
  whichever way you travel. For a separate effect, use separate names, such as
  `b_cost_air` and `b_cost_car`.
- `a_air` stands alone, so it is a constant. One alternative must go without. Here it is
  the car, and the other constants are compared with it.
- Every term needs exactly one coefficient. `"a_air + gc_air"` is an error, because the
  cost has none.
- `"0"` is a utility of zero, for example for buying nothing.

## Look before you estimate

`model.show()` prints the model without any data: the equations, the nests and what was
available. `model.check(data)` shows what the model makes of a table, and estimates
nothing:

```python
model.check(data)
```

```text
210 rows, 210 choices

       chosen  percent  offered
air        58     27.6      210
train      63     30.0      210
bus        30     14.3      210
car        59     28.1      210

Coefficients
  a_air    constant (air)
  b_cost   gc_air (air); gc_train (train); gc_bus (bus); gc_car (car)
  b_wait   ttme_air (air); ttme_train (train); ttme_bus (bus); ttme_car (car)
  a_train  constant (train)
  a_bus    constant (bus)

Columns not used: 'hinc'

No problems found.
```

Three things to look at:

- **Alternatives.** Is everything there, and are the shares what you expect? `offered` is
  the number of choices in which the alternative was available.
- **Coefficients.** Is each one attached to the columns that you meant? `b_cost` should
  have the cost of all four.
- **The last lines.** They list mistakes, probable slips in typing, and coefficients that
  no data of this kind could determine. Here is what happens if every alternative has a
  constant:

```python
too_many = nl.ChoiceModel(
    {**model.utilities, "car": "a_car + b_cost*gc_car + b_wait*ttme_car"},
    choice="choice",
)
too_many.check(data)
```

```text
210 rows, 210 choices

       chosen  percent  offered
air        58     27.6      210
train      63     30.0      210
bus        30     14.3      210
car        59     28.1      210

Coefficients
  a_air    constant (air)
  b_cost   gc_air (air); gc_train (train); gc_bus (bus); gc_car (car)
  b_wait   ttme_air (air); ttme_train (train); ttme_bus (bus); ttme_car (car)
  a_train  constant (train)
  a_bus    constant (bus)
  a_car    constant (car)

Columns not used: 'hinc'

Look at these before estimating:
  - No data of this kind can determine ['a_air', 'a_train', 'a_bus', 'a_car'].
    Common causes: a constant for every alternative, a variable that is the
    same for all alternatives, a repeated variable, or a nest with one
    alternative
```

Only the differences between the four constants matter, so one of them has to go. A
clean check does not promise a good estimate: a variable can still predict the choices
perfectly, or matter too little to measure.

## Income and other facts about the person

Income is the same whatever a person chooses, so it can only matter through differences
between alternatives. Put it in some of the utilities, not all:

```text
"air": "a_air + b_cost*gc_air + b_wait*ttme_air + b_income*hinc"
```

Or let the effect of cost depend on income:

```text
"air": "a_air + (b_cost + b_cost_income*hinc)*gc_air + b_wait*ttme_air"
```

## Calculations

Write `+ - * /`, `**` for a power, and `log`, `exp`, `sqrt` or `abs` of columns. For
example, `b_cost*log(gc_air)` or `b_cost*gc_air/hinc`. There is no need to add columns to
the table, and `result.predict` repeats the calculation for new data. Every product needs
its `*`.

Coefficients cannot be inside `log`, in a power or under a division sign, because
utilities must be linear in what is estimated.

## Nests

Give each nest a name and a list of members:

```python
nested = nl.ChoiceModel(
    utilities=model.utilities,
    nests={"ground": ["train", "bus", "car"]},
    choice="choice",
)
nested_result = nested.fit(data)
print(nested_result.estimates["value"].round(3).to_string())
```

```text
parameter
a_air      3.463
b_cost    -0.015
b_wait    -0.063
a_train    2.770
a_bus      2.269
ground     0.545
```

The nest's own parameter, usually written λ, has the name of the nest. A nest can contain
other nests. It can also have a utility, which is added to that of each of its members.
To give several nests the same λ, use `nest_params={"lam": ["ground", "public"]}`.

## When something was not offered

Name the column that is 1 where the alternative was available and 0 where it was not:
`availability={"car": "avail_car"}`. Alternatives that you leave out were always available.

## If something goes wrong

Run `model.check(data)` first. It explains most problems before you estimate.

- **"has two coefficients in one product"**: probably a misspelt column. The message
  suggests one.
- **"needs a coefficient"**: put a name that is not a column in front, such as `b*`.
- **"is estimated as a coefficient, but looks like the column"**: a warning. The name is
  close to a column's, so look at it again.
- **"are separate coefficients. If they should be the same"**: a warning. Two names differ
  by one letter.
- **"The data do not determine these parameters"**: often every alternative has a
  constant, or income is in every utility. Take one out.
