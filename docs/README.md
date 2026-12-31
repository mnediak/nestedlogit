# Guide

How to estimate a model of people's choices, and use it for a decision. You need to know
what a table and a percentage are. You don't need calculus, and the code is short enough
to copy and change.

Read the pages in order, or go to the question that you have:

1. [A first model](first-model.md): install the package and get an answer in a few lines.
2. [Preparing the data](preparing-data.md): which tables work, and how to convert the
   others.
3. [Writing a model](writing-models.md): from the equations of a lecture to code, and how
   to check them.
4. [Reading the results](reading-results.md): what each number means, how to export it,
   and how to predict.
5. [Nests](nests.md): which alternatives are close substitutes, and what λ says.
6. [Using the results](using-results.md): how demand responds to a price, and where lost
   customers go.
7. [Amounts of money, and choosing a model](money-and-comparison.md): what people would
   pay, what a change costs them, and which of two models to prefer.
8. [Troubleshooting](troubleshooting.md): what the messages mean, and what to do.
9. [Reference](reference.md): every function and its arguments.

For a course, there are also three notebooks with exercises:
[Who gains when the train gets dearer?](../notebooks/1-substitution.ipynb),
[Is the bus a closer rival than the plane?](../notebooks/2-nested-logit.ipynb) and
[From demand to decisions](../notebooks/3-decisions.ipynb).
Two optional ones are for courses in analytics:
[Logit from scratch](../notebooks/4-from-scratch.ipynb) and
[When can you trust an estimate?](../notebooks/5-estimation.ipynb).

Every page runs by itself. Copy its blocks of code into a notebook from top to bottom.

All pages use the same data, which come with the package: how 210 people travelled
between Sydney, Canberra and Melbourne in 1987. Too many of them took the plane, the
train or the bus, on purpose, so that there are enough of each to study. The shares are
therefore not those of the market.
