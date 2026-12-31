# Amounts of money, and choosing a model

Estimates are in units of utility, which nobody can spend. This page answers three
questions in dollars or in plain words:

- **Willingness to pay**: how much is a shorter wait worth to the travellers?
- **Consumer surplus**: how much worse off are they if the train costs 10 dollars more?
- **Comparison**: is the nested model really better than ordinary logit?

The two models are those of [Using the results](using-results.md):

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

## Willingness to pay

Name the **coefficient** of the cost. It says how much one dollar matters, so dividing
by it turns the other coefficients into dollars:

```python
print(nested.willingness_to_pay("b_cost").round(2))
```

```text
            value  std_err  lower   upper
parameter
a_air      177.37    70.82  38.56  316.18
b_wait      -3.97     1.14  -6.20   -1.73
b_income     0.97     0.67  -0.33    2.28
a_train    174.04    41.49  92.73  255.35
a_bus      142.27    38.00  67.79  216.75
```

Read the row `b_wait` like this. One more minute in the terminal is worth −3.97 dollars:
the travellers would pay about 4 dollars to wait one minute less. The interval from
`lower` to `upper` is wide, from about 2 to 6 dollars.

The value of a constant, such as `a_air`, is what the alternative itself is worth
compared with the one without a constant (here, the car), if all else is equal and income
is 0.

These amounts are high because `gc` is a **generalized cost**: the ticket or fuel, plus
the value of the time on the way. It's not the price on the ticket. In your own data, use
the price if you want answers about the price.

The value depends on the model too:

```python
print(logit.willingness_to_pay("b_cost").loc[["b_wait"]].round(2))
```

```text
           value  std_err  lower  upper
parameter
b_wait      -6.2     1.89  -9.91  -2.49
```

## Consumer surplus

Suppose the train costs 10 dollars more. Make a table with the change, and ask what it is
worth to each traveller:

```python
after = data.assign(gc_train=data["gc_train"] + 10)
surplus = nested.consumer_surplus(after, "b_cost")
print(surplus.head(3).round(2))
print("Average:", round(surplus.mean(), 2))
```

```text
individual
1.0   -3.31
2.0   -1.76
3.0   -0.99
Name: surplus, dtype: float64
Average: -2.84
```

On average, a traveller loses 2.84 dollars. This is less than 10, because most travellers
don't take the train, and some who do can switch.

If **everything** costs 10 dollars more, nobody can avoid it, and everyone loses 10:

```python
dearer = {f"gc_{mode}": data[f"gc_{mode}"] + 10 for mode in utilities}
print(round(nested.consumer_surplus(data.assign(**dearer), "b_cost").mean(), 2))
```

```text
-10.0
```

Consumer surplus is about a **change**. The model can't say what travelling is worth in
total. To compare two plans, pass both tables:
`consumer_surplus(plan_b, "b_cost", before=plan_a)`.

## Is the nested model better?

```python
print(nested.compare(logit, names=("nested", "logit")))
```

```text
         loglik  parameters     AIC     BIC
model
nested  -194.94           7  403.89  427.32
logit   -199.13           6  410.26  430.34

'logit' is a special case of the other model.
Likelihood-ratio test: statistic 8.37, df 1, p-value 0.0038
The true p-value can be lower, because the fit did not let nest parameters exceed 1.
Lower AIC and BIC are better.
```

Logit is a **special case** of the nested model: set the nest parameter to 1 and they
are the same. So the nested model always fits at least as well, and its log-likelihood is
higher (closer to 0). The question is whether the improvement could be luck. The p-value
answers that: if logit were true, an improvement this large would be rare, about 4 in
1,000. So prefer the nested model.

The line about the true p-value is a detail: the test is a little too careful here, which
only strengthens the conclusion.

The same works for leaving out a variable. Does income matter?

```python
no_income = {**utilities, "air": "a_air + b_cost*gc_air + b_wait*ttme_air"}
short = nl.ChoiceModel(no_income, choice="choice").fit(data)
print(logit.compare(short, names=("with income", "without")))
```

```text
              loglik  parameters     AIC     BIC
model
with income  -199.13           6  410.26  430.34
without      -199.98           5  409.95  426.69

'without' is a special case of the other model.
Likelihood-ratio test: statistic 1.70, df 1, p-value 0.1927
Lower AIC and BIC are better.
```

A p-value of 0.19 is no evidence that it does. That doesn't prove that income has no
effect. AIC and BIC are also lower without income, though AIC only just.

## When there is no test

Two trees can be different without one being a special case of the other:

```python
public = nl.ChoiceModel(
    utilities, choice="choice", nests={"public": ["train", "bus"]}
).fit(data)
print(nested.compare(public, names=("ground", "public")))
```

```text
         loglik  parameters     AIC     BIC
model
ground  -194.94           7  403.89  427.32
public  -198.73           7  411.46  434.89

No likelihood-ratio test:
Neither model is a special case of the other: their nests do not fit together.
Lower AIC and BIC are better.
```

Then use AIC or BIC, where lower is better. They reward a good fit and charge for each
parameter. Also ask which tree makes sense: a slightly better number is no reason to
believe an odd one.

## Before you use the numbers

- **They describe the people in the table.** This table has too many air, train and bus
  travellers, on purpose, so the average loss is not that of the market.
- **They need a good estimate of the cost effect.** If its interval includes 0, the
  amounts can be far off, and a warning says so.
- **Consumer surplus has no margin of error here.** It comes from estimates, so it is
  uncertain too.
- **A p-value compares two models.** Both can be wrong.

## If something goes wrong

- **"is a variable"**: use the name of the coefficient, such as `b_cost`, not the column.
- **"multiplies the cost itself"**: with `b_cost*log(gc_air)`, a dollar is worth more to
  some than to others. Amounts of money then need `b_cost*gc_air`.
- **"seem not to mind a higher cost"**: the coefficient of the cost is not negative.
  Often something that comes with a high price, such as quality, is missing from the model.
- **"use different data"**: fit both models to the same table. If one of them needs a
  column with blanks, leave out the same rows for both.
