"""Writes docs/reference.md from the descriptions in the code.

Run from the repository root: python docs/make_reference.py
"""
import inspect
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nestedlogit as nl  # noqa: E402
from nestedlogit.comparison import Comparison  # noqa: E402
from nestedlogit.results import ModelResults  # noqa: E402

START = """# Reference

Every function and method, with its arguments. For explanations and examples, read the
[guide](README.md).

This page is made from the descriptions in the code, which `help` also shows:
`help(nl.ChoiceModel)`. In a notebook, `nl.ChoiceModel?` does the same. To change it,
change the code and run `python docs/make_reference.py`.
"""
END = """
Previous: [Troubleshooting](troubleshooting.md) | [Contents](README.md)
"""
SECTIONS = [
    ("Data", None, nl, "nl", ["load_travel", "long_to_wide"]),
    (
        "ChoiceModel",
        nl.ChoiceModel,
        nl.ChoiceModel,
        "model",
        ["show", "check", "fit", "build", "terms"],
    ),
    (
        "Results",
        ModelResults,
        ModelResults,
        "result",
        [
            "estimates",
            "summary",
            "conf_int",
            "predict",
            "elasticities",
            "diversion",
            "willingness_to_pay",
            "consumer_surplus",
            "compare",
            "use_nest_test",
            "use_fit_null",
        ],
    ),
    ("Comparison", Comparison, Comparison, "comparison", []),
    (
        "NestedLogitModel",
        nl.NestedLogitModel,
        nl.NestedLogitModel,
        "model",
        [
            "fit",
            "fit_no_nests",
            "fit_null",
            "predict",
            "generate_endog",
            "loglike",
            "score",
            "hessian",
            "information",
            "params_arr",
            "params_dict",
            "num_choices",
            "df_resid",
            "null_is_nested",
            "nest_order_pairs",
        ],
    ),
]
NOTES = {
    "Results": "What `fit` returns.",
    "Comparison": "What `result.compare` returns.",
    "NestedLogitModel": (
        "The engine behind `ChoiceModel`, for large or unusual problems. "
        "Coefficients are\ndicts instead of equations."
    ),
}


def member(owner, name):
    """A function, method or property, not its value."""
    return inspect.getattr_static(owner, name)


def entries():
    """(owner, name, value) for everything on the page."""
    found = [
        (nl, "ChoiceModel", nl.ChoiceModel),
        (nl, "NestedLogitModel", nl.NestedLogitModel),
    ]
    for _, _, owner, _, names in SECTIONS:
        found += [(owner, name, member(owner, name)) for name in names]
    return found


def signature(function):
    """The arguments without self."""
    arguments = inspect.signature(function).parameters.values()
    kept = [str(a) for a in arguments if a.name != "self"]
    return f"({', '.join(kept)})"


def described(value):
    return f"\n```text\n{inspect.getdoc(value)}\n```\n"


def reference():
    page = START
    for title, made, owner, prefix, names in SECTIONS:
        page += f"\n## {title}\n"
        if title in NOTES:
            page += f"\n{NOTES[title]}\n"
        if made is not None:
            page += described(made)
        if made in (nl.ChoiceModel, nl.NestedLogitModel):
            page += f"\n### `nl.{title}{signature(made)}`\n"
            page += described(made.__init__)
        for name in names:
            value = member(owner, name)
            called = signature(value) if inspect.isfunction(value) else ""
            page += f"\n### `{prefix}.{name}{called}`\n{described(value)}"
    return page + END


if __name__ == "__main__":
    path = ROOT / "docs" / "reference.md"
    path.write_text(reference(), encoding="utf-8", newline="\n")
