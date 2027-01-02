"""Runs the code of a notebook and keeps what it prints and defines."""
import contextlib
import functools
import io
import json
import os
import pathlib
import warnings

import pytest

NOTEBOOKS = pathlib.Path(__file__).parents[1] / "notebooks"
# in reading order; they use only the data in the package
TUTORIALS = [
    "1-substitution",
    "2-nested-logit",
    "3-decisions",
    "4-from-scratch",
    "5-estimation",
]
# these three are for beginners: numbered steps, and exercises with blanks
GUIDED = TUTORIALS[:3]
# this one causes warnings on purpose; in the others, a warning is a fault
WITH_WARNINGS = ["5-estimation"]


def skipped(code):
    """Exercises with blanks wait for the student, and %pip needs Jupyter."""
    return "____" in code or "\n%pip " in code or "to check exercise" in code


def cells(name):
    """[(code, stored output), ...] for the notebook with this name."""
    text = (NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8")
    return [
        (
            "".join(cell["source"]),
            "".join("".join(o.get("text", "")) for o in cell["outputs"]),
        )
        for cell in json.loads(text)["cells"]
        if cell["cell_type"] == "code"
    ]


@functools.lru_cache(maxsize=None)
def _run(name):
    names, printed = {}, []
    with warnings.catch_warnings():
        if name in WITH_WARNINGS:
            warnings.simplefilter("ignore")
        for code, _ in cells(name):
            out = io.StringIO()
            if skipped(code):
                printed.append("")
                continue
            with contextlib.redirect_stdout(out):
                exec(code, names)
            printed.append(out.getvalue())
    return names, printed


def run_notebook(name):
    """
    What the notebook defines, and what each cell prints. It runs once for
    all tests, so they must not change anything in it. Without an internet
    connection the test is skipped, except on GitHub or for a tutorial.
    """
    if name in TUTORIALS:
        return _run(name)
    pytest.importorskip("rdata")
    pytest.importorskip("pooch")
    from requests.exceptions import ConnectionError, Timeout

    try:
        return _run(name)
    except (ConnectionError, Timeout) as error:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"The data could not be downloaded: {error}")
