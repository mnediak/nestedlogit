"""Utilities as text: how they are split, and what is refused."""
import numpy as np
import pandas as pd
import pytest

from nestedlogit import formula
from nestedlogit.util import nearly_same

COLUMNS = ["cost", "time", "income", "gc_air"]


def terms(text):
    return formula.terms(formula.parse(text), COLUMNS)


@pytest.mark.parametrize(
    "text, want",
    [
        ("0", []),
        ("a", [("a", None)]),
        ("a + b*cost", [("a", None), ("b", "cost")]),
        ("cost*b - c*time", [("b", "cost"), ("c", "-time")]),
        ("a\n  + b*cost", [("a", None), ("b", "cost")]),
        ("+a - b", [("a", None), ("b", "-1")]),
        ("a - (b*cost - c)", [("a", None), ("b", "-cost"), ("c", "--1")]),
        ("b*cost/100", [("b", "cost / 100")]),
        ("b/cost", [("b", "1 / cost")]),
        ("2*b*cost*time", [("b", "2 * cost * time")]),
        ("b*(income - 30)", [("b", "income - 30")]),
        ("b*log(cost/income)", [("b", "log(cost / income)")]),
        ("b*cost**2", [("b", "cost ** 2")]),
        # a coefficient that depends on income
        ("(b + c*income)*cost", [("b", "cost"), ("c", "income * cost")]),
        ("b*cost + b*time", [("b", "cost"), ("b", "time")]),
    ],
)
def test_terms(text, want):
    assert terms(text) == want


@pytest.mark.parametrize(
    "text, message",
    [
        ("b*gc_ar", r"'b', 'gc_ar' \(did you mean 'gc_air'\?\)"),
        ("b*c*cost", "two coefficients in one product: 'b', 'c'"),
        ("a + cost", r"'cost' needs a coefficient, such as b\*cost"),
        ("a + (cost - time)", r"such as b\*\(cost - time\)"),
        ("a + 5", r"'5' needs a coefficient"),
        ("b*log(csot)", r"inside log: 'csot' \(did you mean 'cost'\?\)"),
        ("cost/b", "under a division sign: 'b'"),
        ("cost**b", "in a power: 'b'"),
        ("b*cost + b*cost", "'b.cost' is there twice"),
        ("a + a", "'a' is there twice"),
        ("b*cost^2", r"with \*\*, not \^"),
        ("b cost", r"every product needs a \*"),
        ("2b*cost", r"every product needs a \*"),
        ("b(cost)", r"every product needs a \*"),
        ("V = a", "only what comes after the ="),
        ("b*sin(cost)", r"The functions are \['log'"),
        ("b*log(cost, 2)", "log takes one value"),
        ("", 'Write "0"'),
        (0, "as text"),
    ],
)
def test_refused(text, message):
    with pytest.raises(ValueError, match=message):
        terms(text)


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('true')",
        "b*cost.values",
        "b*cost[0]",
        "(lambda: b)()",
        "[b for b in cost]",
        "b if cost else a",
        "b*(cost > 3)",
        "b*'x'",
        "b*True",
        "b*1j",
        "(b := 1)",
        "f'{b}'",
        "b*log(*cost)",
    ],
)
def test_text_is_not_run_as_code(text):
    with pytest.raises(ValueError):
        terms(text)


def test_evaluate():
    df = pd.DataFrame({"cost": [1, 4, 0], "time": [2.0, np.nan, 5.0]})
    for text, want in {
        "cost": [1, 4, 0],
        "-1": [-1, -1, -1],
        "log(cost)": [0, np.log(4), -np.inf],
        "sqrt(cost)*2 + abs(-cost)": [3, 8, 0],
        "exp(cost - 4)": np.exp([-3.0, 0, -4]),
        "(cost + 1)/time": [1, np.nan, 0.2],
        "2**cost - +cost": [1, 12, 1],
        "2 - cost - 1": [0, -3, 1],
    }.items():
        got = formula.evaluate(text, df)
        assert got.dtype == float
        np.testing.assert_allclose(got, want, err_msg=text)


def test_a_huge_power_does_not_hang():
    df = pd.DataFrame({"cost": [1.0]})
    assert formula.evaluate("9**9**9**9*cost", df)[0] == np.inf


def test_the_parts_have_the_value_of_the_whole():
    df = pd.DataFrame({"cost": [1.5, 4.0], "time": [2.0, 3.0]})
    text = "a - (b - 2*c*cost)*time/3 + (a2 - b2/cost)*(cost - time**2)"
    values = {"a": 2.0, "b": 0.3, "c": -1.2, "a2": 0.7, "b2": 5.0}
    parts = formula.terms(formula.parse(text), df.columns)
    total = sum(
        values[coef] * (1 if part is None else formula.evaluate(part, df))
        for coef, part in parts
    )
    np.testing.assert_allclose(
        total, formula.evaluate(text, df.assign(**values))
    )


@pytest.mark.parametrize(
    "a, b, want",
    [
        ("gc_air", "gc_ar", True),
        ("gc_air", "gc_iar", True),
        ("gc_air", "gc_ait", True),
        ("gc_air", "gc_airr", True),
        ("gc_air", "GC_air", True),
        ("gc_air", "gc_bus", False),
        ("gc_air", "a_air", False),
        ("cost", "b_cost", False),
        ("cost", "bcost", False),
        ("hinc", "tinc", False),
        ("b1", "x1", False),
    ],
)
def test_nearly_same(a, b, want):
    assert nearly_same(a, b) is nearly_same(b, a) is want
