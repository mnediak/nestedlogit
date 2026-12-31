# Using the results

An estimate such as −0.0151 is hard to act on. This page turns estimates into answers
to two questions:

- **Elasticities**: if the train costs 1% more, by how many percent does its demand fall?
- **Diversion**: where do the travellers go that the train loses?

The example is the choice between air, train, bus and car by 210 travellers. `data` is
their table, with one row each.

## Two models to compare

```python
import nestedlogit as nl

data = nl.long_to_wide(long, person="individual", alternative="mode", chosen="choice")

utilities = {
    "air": "a_air + b_cost*gc_air + b_wait*ttme_air + b_income*hinc",
    "train": "a_train + b_cost*gc_train + b_wait*ttme_train",
    "bus": "a_bus + b_cost*gc_bus + b_wait*ttme_bus",
    "car": "b_cost*gc_car + b_wait*ttme_car",
}
ground = {"ground": ["train", "bus", "car"]}

logit = nl.ChoiceModel(utilities, choice="choice").fit(data)
nested = nl.ChoiceModel(utilities, choice="choice", nests=ground).fit(data)
```

## Elasticities

Name the variable. `"gc"` stands for `gc_air`, `gc_train`, `gc_bus` and `gc_car`:

```python
print(nested.elasticities("gc").round(2))
```

```text
           air  train   bus   car
variable
gc_air   -0.86   0.23  0.29  0.46
gc_train  0.30  -1.32  0.69  0.76
gc_bus    0.16   0.29 -1.65  0.39
gc_car    0.44   0.51  0.67 -1.33
```

Each row raises one column by 1% for everyone, and leaves the others as they are. Read
the row `gc_train` like this. If the train costs 1% more:

- the demand for the train falls by 1.32%. This is its **own** elasticity.
- the demand for the bus rises by 0.69% and for air by 0.30%. These are **cross** elasticities.

A number below −1 means that demand falls by a larger percentage than the cost rises.

Three details:

- For a single column, write its name: `nested.elasticities("gc_train")`.
- Use the name of the **variable** (`gc`), not of the coefficient (`b_cost`).
- An elasticity is about a small change. For a large one, such as 10 dollars, change a
  copy of the table and use `predict`, as in [Reading the results](reading-results.md).

## Where lost customers go

```python
print((100 * nested.diversion("gc")).round(1))
```

```text
to      air  train   bus   car
from
air     NaN   30.8  16.6  52.6
train  20.6    NaN  25.4  54.1
bus    17.1   39.2   NaN  43.7
car    29.9   46.0  24.1   NaN
```

Here the change is the same number of dollars for everyone. Of every 100 travellers that a
slightly dearer train loses, about 21 fly, 25 take the bus and 54 drive. Each row adds to 100, because everyone in this model still travels.

Ordinary logit says something else:

```python
print((100 * logit.diversion("gc")).round(1))
```

```text
to      air  train   bus   car
from
air     NaN   30.1  15.2  54.7
train  26.9    NaN  23.6  49.6
bus    21.6   37.6   NaN  40.8
car    39.4   40.0  20.6   NaN
```

It sends more of the lost train travellers to air, because it doesn't know that the
train is more like the bus and car than like a flight. This matters for a pricing decision:
the two models disagree about how much each rival gains.

## Why logit does this

Look at one traveller. A table with one row gives the elasticities of that person:

```python
person = data.iloc[[0]]
print(logit.elasticities("gc_train", person).round(3))
```

```text
            air  train    bus    car
variable
gc_train  0.407 -0.694  0.407  0.407
```

In logit, the chance of every other choice rises by the **same percentage**, however
similar it is to the train. In the nested model, the train's nest gains more:

```python
print(nested.elasticities("gc_train", person).round(3))
```

```text
            air  train  bus  car
variable
gc_train  0.388 -1.268  0.8  0.8
```

Logit's rule holds for each person, not for the whole table. People differ, so the logit
percentages for all 210 travellers are not equal:

```python
print(logit.elasticities("gc_train").round(3))
```

```text
            air  train    bus    car
variable
gc_train  0.273 -0.866  0.413  0.446
```

## Before you use the numbers

- **They describe the people in the table.** This table has too many air, train and bus
  travellers, on purpose, so these are not the elasticities of the market. For another
  group, pass its table: `nested.elasticities("gc", other_data)`.
- **They depend on the model.** As shown above, a different tree gives different answers.
- **They have no margin of error here.** They come from estimates, so they are uncertain
  too.
- **They mean "all else equal".** Rivals don't react, and nobody stops travelling unless
  the model has an alternative for that.

## If something goes wrong

- **"is a coefficient"**: use the name of the column that it multiplies.
- **"is always 0 or 1"**: 1% more of a yes-or-no variable has no meaning. Predict with 0
  and with 1, and compare.
- **"only one alternative has"**: the variable belongs to several alternatives, as income
  can. Then no single one loses its customers. Use `elasticities`.
