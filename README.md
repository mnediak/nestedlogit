# nestedlogit

Estimate how people choose between alternatives, such as air, train, bus and car, with
logit and nested logit. Models are written as in a lecture. The results answer business
questions: how demand responds to a price, where lost customers go, and what a change is
worth to people.

```python
import nestedlogit as nl

long = nl.load_travel()  # 210 travellers, included
data = nl.long_to_wide(long, person="individual", alternative="mode", chosen="choice")
model = nl.ChoiceModel(
    utilities={
        "air": "a_air + b_cost*gc_air + b_wait*ttme_air",
        "train": "a_train + b_cost*gc_train + b_wait*ttme_train",
        "bus": "a_bus + b_cost*gc_bus + b_wait*ttme_bus",
        "car": "b_cost*gc_car + b_wait*ttme_car",
    },
    nests={"ground": ["train", "bus", "car"]},
    choice="choice",
)
result = model.fit(data)
print(result)
print(result.elasticities("gc"))
```

## Install

In a Jupyter notebook:

```text
%pip install https://github.com/mnediak/nestedlogit/archive/refs/heads/master.zip
```

Elsewhere, leave out the `%`. You need Python 3.9 or newer, but no git, compiler or
separate Ipopt: the optimizer is the Ipopt that comes with CasADi.

### Update

Run this, restart the kernel, and check that `nl.__version__` is the newest number in the
[list of changes](CHANGELOG.md):

```text
%pip install --force-reinstall --no-deps https://github.com/mnediak/nestedlogit/archive/refs/heads/master.zip
```

## Learn

The [guide](docs/README.md) starts with [a first model](docs/first-model.md) and needs no
calculus. It also has a [reference](docs/reference.md) of all functions, and a page for
[when something goes wrong](docs/troubleshooting.md). [Changes](CHANGELOG.md) lists what
is new.

## Tutorials

Three notebooks for a course, in this order. They need no programming experience. Each
answers a business question in small steps, with an explanation for every piece of code.
You predict the answer before you see it, and change the code yourself. The exercises at
the end have blanks to fill in, hints, and a cell that checks your work:

1. [Who gains when train fares go up?](notebooks/1-substitution.ipynb) Logit, and
   where lost customers go.
2. [Is the bus a closer rival than the plane?](notebooks/2-nested-logit.ipynb) Nests, and
   how to test them.
3. [From demand to decisions](notebooks/3-decisions.ipynb): set a fare, and decide if a
   bus line should stay.

Two more are optional, for courses in analytics and for graduate students. They use
derivatives and NumPy:

4. [Logit from scratch](notebooks/4-from-scratch.ipynb): find the estimates and their
   standard errors without the package.
5. [When can you trust an estimate?](notebooks/5-estimation.ipynb) What "converged"
   promises, and what it doesn't.

Each has a link that opens it in Google Colab. Or download the file and open it in
Jupyter. The first code cell installs the package. The notebooks have no stored results,
because students should predict first.

## Published models

Three more notebooks in [`notebooks`](notebooks) estimate published models with public
data and compare the results:

- [Heating and cooling](notebooks/heating-cooling.ipynb): nested logit, 250 houses
- [Yogurt](notebooks/yogurt.ipynb): ordinary logit, 2,412 purchases
- [Heating](notebooks/heating.ipynb): ordinary logit and the value of savings, 900 houses

Download this repository, run `pip install ".[notebooks]" jupyterlab` in its folder, and
then `jupyter lab notebooks`. The data are not part of this package. Each notebook
downloads its own from a fixed version of an R package, so the first run needs an
internet connection.

## Work on the package

Download this repository and run these in its folder:

- Tests: `pip install ".[test]"` and then `python -m pytest`. Those of the published models
  also need `pip install ".[notebooks]"` and an internet connection. Without them, they are
  skipped. GitHub runs all tests on Windows, macOS and Linux after every push. The results
  are on the Actions page of the repository.
- Examples: `pip install ".[examples]"` and then `python examples/mnlogit.py`. They use the
  optional `"jit"` setting, which needs a compiler, if gcc is installed, except on Windows.
- After a change to a description in the code: `python docs/make_reference.py`.
- With every change that users should get: raise `__version__` in `nestedlogit/__init__.py`
  and add it to `CHANGELOG.md`. If the number stays the same, `pip install` keeps the old
  copy without saying so.

## Origin and licence

This is a fork of [lnediak/nestedlogit](https://github.com/lnediak/nestedlogit) by Leonid
Nediak. The licence is the [Eclipse Public License 2.0](LICENSE). The travel data are in
the public domain. `help(nl.load_travel)` names their source.
