"""Every message on the troubleshooting page is one that the package gives."""
import contextlib
import io
import pathlib
import re
import warnings

import pytest

import nestedlogit as nl

PAGE = pathlib.Path(__file__).parents[1] / "docs" / "troubleshooting.md"
UTILITIES = {
    "air": "a_air + b_cost*gc_air + b_wait*ttme_air",
    "train": "a_train + b_cost*gc_train + b_wait*ttme_train",
    "bus": "a_bus + b_cost*gc_bus + b_wait*ttme_bus",
    "car": "b_cost*gc_car + b_wait*ttme_car",
}


def wide(long=None, **changes):
    long = nl.load_travel() if long is None else long
    data = nl.long_to_wide(long, "individual", "mode", "choice")
    return data.assign(**changes)


def model(nests={}, availability={}, choice="choice", **changes):
    utilities = {**UTILITIES, **changes}
    return nl.ChoiceModel(utilities, choice, nests, availability)


def fit(data=None, options={}, **kwargs):
    return model(**kwargs).fit(wide() if data is None else data, **options)


def change(column, row, value):
    """The long table with one cell changed."""
    long = nl.load_travel()
    long[column] = long[column].astype(object)
    long.loc[row, column] = value
    return long


def first(column, value):
    """The data with one cell of the first row changed."""
    data = wide()
    data[column] = data[column].astype(object)
    data.iloc[0, data.columns.get_loc(column)] = value
    return data


def engine_without_choice():
    classes = list(UTILITIES)
    coefs = {"b": {"gc_air": ["air"]}}
    nl.NestedLogitModel(wide(), classes, coefficients=coefs)


def nobody_chose_the_bus():
    data = wide()
    fit(data[data["choice"] != "bus"])


def people_who_like_cost():
    data = wide()
    opposite = {f"gc_{m}": -data[f"gc_{m}"] for m in UTILITIES}
    fit(data.assign(**opposite)).willingness_to_pay("b_cost")


LOG = {m: UTILITIES[m].replace(f"gc_{m}", f"log(gc_{m})") for m in UTILITIES}
CONSTANT = {"car": "a_car + b_cost*gc_car + b_wait*ttme_car"}
CASES = {
    "has the names of alternatives": engine_without_choice,
    "must have exactly one row with 'choice' = 1": lambda: wide(
        change("choice", 0, 1)
    ),
    "has more than one row for": lambda: wide(change("mode", 0, "train")),
    "There are blanks in": lambda: wide(change("mode", 0, None)),
    "has values that are not alternatives": lambda: fit(
        first("choice", "Car")
    ),
    "must be numbers": lambda: fit(first("gc_air", "$12")),
    "is missing or infinite in": lambda: fit(first("gc_air", None)),
    "was chosen but marked unavailable": lambda: fit(
        wide(avail_car=0), availability={"car": "avail_car"}
    ),
    "has two coefficients in one product": lambda: fit(air="b_cost*gc_iar"),
    "needs a coefficient": lambda: fit(air="a_air + gc_air"),
    "every product needs a *": lambda: fit(air="a_air + b_cost gc_air"),
    "is estimated as a coefficient, but looks like the column": lambda: fit(
        air="gcair + b_cost*gc_air"
    ),
    "are separate coefficients. If they should be the same": lambda: fit(
        air="a_air + b_cots*gc_air"
    ),
    "has the choices, so it can't be used to explain them": lambda: fit(
        air="a_air + b*choice"
    ),
    "but subtracted in that of": lambda: fit(car="-b_cost*gc_car"),
    "If you copied it from another one": lambda: fit(
        bus="a_bus + b_cost*gc_train"
    ),
    "If it was forgotten": lambda: model(bus="a_bus").check(wide()),
    "must be a dict": lambda: model(nests=[["train", "bus"]]),
    "is the name of a nest": lambda: fit(nests={"bus": ["train", "car"]}),
    "Give the nest a name that is not an alternative": lambda: model(
        nests={"bus": ["bus", "train"]}
    ),
    "has only one member": lambda: model(nests={"fly": ["air"]}),
    "contains every alternative": lambda: model(nests={"n": [*UTILITIES]}),
    "No data of this kind can determine": lambda: model(**CONSTANT).check(
        wide()
    ),
    "The data do not determine these parameters": lambda: fit(**CONSTANT),
    "Nobody chose": nobody_chose_the_bus,
    "is held at 1 by a bound": lambda: fit(nests={"n": ["air", "car"]}),
    "is binding: the data do not support this inner nest": lambda: fit(
        nests={"public": ["train", "bus"], "ground": ["public", "car"]}
    ),
    "did not converge": lambda: fit(
        options={"ipopt_options": {"max_iter": 1}}
    ),
    "No standard error": lambda: print(
        fit(options={"lbx": {"b_cost": -1}, "ubx": {"b_cost": -1}})
    ),
    "belongs to the results, not to the model": lambda: model().predict,
    "yet. Call result.": lambda: fit().prsquared,
    "The model does not use the new column": lambda: fit().predict(
        wide(gc_trian=50)
    ),
    "which the model does not use, so the answer is the same": lambda: (
        fit().predict(wide(invc_train=50))
    ),
    "so the surplus is 0": lambda: fit().consumer_surplus(wide(), "b_cost"),
    "needs a list with a value for each row": lambda: fit().predict(
        {"gc_air": 70}
    ),
    "The table has no column named": lambda: fit().predict(
        wide().drop(columns="gc_air")
    ),
    "is a coefficient. Name the variable that it multiplies": lambda: (
        fit().elasticities("b_cost")
    ),
    "is a variable. Name its coefficient": lambda: (
        fit().willingness_to_pay("gc")
    ),
    "is always 0 or 1": lambda: fit(
        wide(rich=wide()["hinc"].gt(40) * 1), air="a_air + b*rich"
    ).elasticities("rich"),
    "is 0 in every row": lambda: fit().elasticities("ttme_car"),
    "a variable that only one alternative has": lambda: fit(
        air="a_air + b*hinc", train="a_train + c*hinc"
    ).diversion("hinc"),
    "The value of money is known only if": lambda: (
        fit(**LOG).willingness_to_pay("b_cost")
    ),
    "seem not to mind a higher cost": people_who_like_cost,
    "The data hardly show that cost matters": lambda: (
        fit(wide()[::7]).willingness_to_pay("b_cost")
    ),
    "The models use different data": lambda: fit().compare(fit(wide()[:200])),
}


def test_every_message_has_a_case():
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    assert re.findall(r'\*\*"(.+?)"\*\*', text) == list(CASES)


@pytest.mark.parametrize("message", CASES)
def test_message(message):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), warnings.catch_warnings(
        record=True
    ) as caught:
        warnings.simplefilter("always")
        try:
            CASES[message]()
        except (AttributeError, ValueError) as error:
            print(error)
    given = [printed.getvalue(), *(str(w.message) for w in caught)]
    assert message in " ".join(" ".join(given).split())
