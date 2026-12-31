# Preparing the data

The package needs a table with **one row for each choice**. This page shows how to
get there from the layouts that you are likely to meet. The example is the choice
between air, train, bus and car by 210 travellers. The table comes with the package, in
the long layout. To keep the page short, we use only some of its columns.

## Which layout do you have?

| Layout | One row is | What to do |
|---|---|---|
| Long | one person and one alternative | Convert it, as shown next |
| Wide, one choice column | one choice; a column has the name of what was chosen | Use it as it is, with `choice="that column"` |
| Wide, a column for each alternative | one choice; the columns contain 1 or 0 | Use it as it is, with `choice={"air": "column for air", ...}` |

## From long to wide

Here `long` is a table with four rows for each traveller:

```python
import nestedlogit as nl

long = nl.load_travel()
long = long[["individual", "mode", "choice", "gc", "ttme", "hinc"]]
print(long.head(4).to_string(index=False))
```

```text
 individual  mode  choice  gc  ttme  hinc
          1   air       0  70    69    35
          1 train       0  71    34    35
          1   bus       0  70    35    35
          1   car       1  30     0    35
```

`gc` is the cost of the trip, `ttme` the waiting time and `hinc` the household income.
Traveller 1 took the car. Tell `long_to_wide` which column says who chose, which one
names the alternative, and which one marks the choice:

```python
data = nl.long_to_wide(
    long, person="individual", alternative="mode", chosen="choice"
)
print(data.iloc[0].to_string())
```

```text
choice        car
hinc           35
gc_air         70
gc_train       71
gc_bus         70
gc_car         30
ttme_air       69
ttme_train     34
ttme_bus       35
ttme_car        0
```

There is now one row per traveller:

- `choice` has the name of the chosen alternative.
- Income is the same for all four alternatives, so it stays one column.
- Cost and waiting time differ, so each becomes four columns.

If people chose several times, name both columns: `person=["individual", "week"]`.

## From a file

Your own table is probably in a CSV or Excel file. pandas reads both:

```text
import pandas as pd

long = pd.read_csv("travel.csv")
long = pd.read_excel("travel.xlsx")
```

## Estimate

The table is now ready for a model. `choice` names the column with the choices.
[Writing a model](writing-models.md) explains the rest:

```python
model = nl.ChoiceModel(
    utilities={
        "air": "a_air + b_cost*gc_air",
        "train": "a_train + b_cost*gc_train",
        "bus": "a_bus + b_cost*gc_bus",
        "car": "b_cost*gc_car",
    },
    choice="choice",
)
result = model.fit(data)
print(result.estimates["value"].round(3).to_string())
```

```text
parameter
a_air      0.083
b_cost    -0.020
a_train    0.714
a_bus     -0.283
```

## When something was not offered

Suppose nobody with an income under 15 had a car. Their rows for the car are then
missing from the long table:

```python
no_car = (long["mode"] == "car") & (long["hinc"] < 15)
no_car = no_car & (long["choice"] == 0)
offered = nl.long_to_wide(
    long[~no_car], person="individual", alternative="mode", chosen="choice"
)
print(offered.filter(like="avail").mean().round(2).to_string())
```

```text
avail_air      1.00
avail_train    1.00
avail_bus      1.00
avail_car      0.82
```

`long_to_wide` adds a column for each alternative that is 1 where there was a row and 0
where there was none. The model must be told to use them. Otherwise it assumes that
everything was on offer:

```python
availability = {
    "air": "avail_air",
    "train": "avail_train",
    "bus": "avail_bus",
    "car": "avail_car",
}
```

Pass this to the model as `availability=availability`. Mark an alternative as
unavailable only if the person could not have chosen it, not because its cost is unknown.

If a message stops you, look for it in [Troubleshooting](troubleshooting.md).

Previous: [A first model](first-model.md) | [Contents](README.md) | Next: [Writing a model](writing-models.md)
