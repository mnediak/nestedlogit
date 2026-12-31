# A first model

210 people travelled between Australian cities by air, train, bus or car. The train
company asks: **what happens if we charge 10 dollars more?** This page answers that.

## Install

You need Python 3.9 or newer. In a Jupyter notebook, run this in a cell, and then restart
the kernel:

```text
%pip install https://github.com/mnediak/nestedlogit/archive/refs/heads/master.zip
```

Outside a notebook, type the same line without the `%` in Anaconda Prompt (Windows) or
Terminal (Mac). You don't need git or a compiler. If you installed it some time ago,
[Troubleshooting](troubleshooting.md) shows how to update it.

## Get the data

```python
import nestedlogit as nl

long = nl.load_travel()
data = nl.long_to_wide(long, person="individual", alternative="mode", chosen="choice")
print(data["choice"].value_counts().to_string())
```

```text
choice
train    63
car      59
air      58
bus      30
```

`data` is a table with one row for each traveller. `choice` is what the person took,
`gc_train` the cost of going by train in dollars, and `ttme_train` the wait at the
station in minutes. The other modes have such columns too.

## Say what matters

Each alternative gets a score, called its **utility**. The higher the score, the more
likely the choice. Here it depends on the cost, the wait, and everything else about the
mode, such as comfort:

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

Columns of the table, such as `gc_air`, are data. The other names are numbers that `fit`
finds: the ones that agree best with what people chose.

- `b_cost` and `b_wait` are negative. People avoid cost and waiting, as you would expect.
- `a_air` is what flying has going for it, compared with the car, apart from cost and
  waiting.

## Answer the question

Make a copy of the table in which the train costs 10 dollars more, and compare the
predictions:

```python
dearer = data.assign(gc_train=data["gc_train"] + 10)
today = 100 * result.predict(data).mean()
after = 100 * result.predict(dearer).mean()
print(today.round(1).to_string())
print()
print(after.round(1).to_string())
```

```text
air      27.6
train    30.0
bus      14.3
car      28.1

air      28.2
train    27.9
bus      14.8
car      29.1
```

The train's share of these travellers falls from 30.0% to 27.9%. It loses about 7 in every
100 of its passengers. The others pay more, so whether the company gains depends on its
ticket price and its costs.

This is a first model. The later pages add the traveller's income to the utility of
flying. That hardly changes the effect of cost. [Nests](nests.md) shows that it probably
sends too many of the lost passengers to the airlines.

## What next

- To use your own data, read [Preparing the data](preparing-data.md).
- To write your own model, read [Writing a model](writing-models.md).

[Contents](README.md) | Next: [Preparing the data](preparing-data.md)
