# Preparing the data

The package needs a table with **one row for each choice**. This page shows how to
get there from the layouts that you are likely to meet. The example is the choice
between air, train, bus and car by 210 travellers.

## Which layout do you have?

| Layout | One row is | What to do |
|---|---|---|
| Long | one person and one alternative | Convert it, as shown next |
| Wide, one choice column | one choice; a column has the name of what was chosen | Use it as it is, with `choice="that column"` |
| Wide, a column for each alternative | one choice; the columns contain 1 or 0 | Use it as it is, without `choice` |

## From long to wide

Here `long` is a table with four rows for each traveller:

```python
print(long.head(4).to_string(index=False))
```

```text
 individual  choice   gc  ttme  hinc  mode
        1.0     0.0 70.0  69.0  35.0   air
        1.0     0.0 71.0  34.0  35.0 train
        1.0     0.0 70.0  35.0  35.0   bus
        1.0     1.0 30.0   0.0  35.0   car
```

`gc` is the cost of the trip, `ttme` the waiting time and `hinc` the household income.
Traveller 1 took the car. Tell `long_to_wide` which column says who chose, which one
names the alternative, and which one marks the choice:

```python
import nestedlogit as nl

data = nl.long_to_wide(
    long, person="individual", alternative="mode", chosen="choice"
)
print(data.iloc[0].to_string())
```

```text
choice         car
hinc          35.0
gc_air        70.0
gc_train      71.0
gc_bus        70.0
gc_car        30.0
ttme_air      69.0
ttme_train    34.0
ttme_bus      35.0
ttme_car       0.0
```

There is now one row per traveller:

- `choice` has the name of the chosen alternative.
- Income is the same for all four alternatives, so it stays one column.
- Cost and waiting time differ, so each becomes four columns.

If people chose several times, name both columns: `person=["individual", "week"]`.

## Estimate

An ordinary pandas table is enough. `choice` names the column with the choices:

```python
model = nl.NestedLogitModel(
    data,
    ["air", "train", "bus", "car"],
    coefficients={
        "a_air": {None: ["air"]},
        "a_train": {None: ["train"]},
        "a_bus": {None: ["bus"]},
        "gc": {
            "gc_air": ["air"],
            "gc_train": ["train"],
            "gc_bus": ["bus"],
            "gc_car": ["car"],
        },
    },
    choice="choice",
)
result = model.fit()
print(result.estimates["value"].round(3).to_string())
```

```text
parameter
a_air      0.083
a_train    0.714
a_bus     -0.283
gc        -0.020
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

Pass this as `availability_vars=availability`. Mark an alternative as unavailable only
if the person could not have chosen it, not because its cost is unknown.

## If something goes wrong

- **"The column 'mode' has the names of alternatives"**: add `choice="mode"`, or convert
  long data first. The message says which applies.
- **"has values that are not alternatives"**: a name is spelt in two ways, or the list of
  alternatives is incomplete.
- **"has more than one row for"**: people chose several times. Give `person` a list.
- **"must have exactly one row with 'choice' = 1"**: the choice of that person is missing or
  marked twice.
- **Blank cells**: fill them in or drop those rows. Blanks are allowed only where the
  alternative was not available.
