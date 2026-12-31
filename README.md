### How to install
Run `pip install .` from base directory.

This needs no compiler and no separate Ipopt: the optimizer is the Ipopt that
comes with CasADi. A compiler is needed only for the optional `"jit"` setting.
The examples use it if gcc is installed, except on Windows.

### How to run the tests
Run `pip install ".[test]"` and then `python -m pytest`.

The tests of the notebooks also need `pip install ".[notebooks]"` and an internet
connection. Without them, they are skipped.

GitHub runs all tests on Windows, macOS and Linux after every push. The results are on
the Actions page of the repository.

### How to use it
[Preparing the data](docs/preparing-data.md) shows which tables work, and how to
convert the others.

[Writing a model](docs/writing-models.md) shows how the equations of a lecture
become code.

[Reading the results](docs/reading-results.md) explains the output, and how to
export it and predict with it.

[Using the results](docs/using-results.md) shows how demand responds to a price, and
where lost customers go.

[Amounts of money, and choosing a model](docs/money-and-comparison.md) shows what people
would pay, what a change costs them, and which of two models to prefer.

### How to use the notebooks
The notebooks in [`notebooks`](notebooks) estimate published models with public data
and compare the results:

- [Heating and cooling](notebooks/heating-cooling.ipynb): nested logit, 250 houses
- [Yogurt](notebooks/yogurt.ipynb): ordinary logit, 2,412 purchases
- [Heating](notebooks/heating.ipynb): ordinary logit and the value of savings, 900 houses

Run `pip install ".[notebooks]" jupyterlab` and then `jupyter lab notebooks`. The data
are not part of this package. Each notebook downloads its own from a fixed version of
an R package, so the first run needs an internet connection.

### How to run the examples
Run `pip install ".[examples]"` and then `python examples/mnlogit.py`.
