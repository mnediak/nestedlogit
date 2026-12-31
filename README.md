### How to install
Run `pip install .` from base directory.

This needs no compiler and no separate Ipopt: the optimizer is the Ipopt that
comes with CasADi. A compiler is needed only for the optional `"jit"` setting.
The examples use it if gcc is installed, except on Windows.

### How to run the tests
Run `pip install ".[test]"` and then `python -m pytest`.

GitHub runs them on Windows, macOS and Linux after every push. The results are on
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

### How to run the examples
Run `pip install ".[examples]"` and then `python examples/mnlogit.py`.
