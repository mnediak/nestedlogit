"""The code in docs/ runs, and prints what the page says."""
import contextlib
import io
import pathlib
import re

import pytest

from helpers import make_model
from reference import TRAVEL_COEFS, travel_long

DOCS = pathlib.Path(__file__).parents[1] / "docs"
PAGES = sorted(DOCS.glob("*.md"))
BLOCK = re.compile(r"```python\n(.*?)```\n(?:\n```text\n(.*?)```\n)?", re.S)


def travel_model(df):
    """The model that the pages call model."""
    coefs = {**TRAVEL_COEFS, "inc": {"hinc": ["air"]}}
    return make_model(df, {"ground": ["train", "bus", "car"]}, coefs)


def lines(text):
    return [line.rstrip() for line in text.rstrip().split("\n")]


def test_pages_are_found():
    names = {page.name for page in PAGES}
    assert names >= {
        "money-and-comparison.md",
        "preparing-data.md",
        "reading-results.md",
        "using-results.md",
        "writing-models.md",
    }


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_page(page, travel, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = {
        "model": travel_model(travel),
        "data": travel,
        "long": travel_long(),
    }
    blocks = BLOCK.findall(page.read_text(encoding="utf-8"))
    assert blocks
    for code, shown in blocks:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(code, names)
        assert lines(printed.getvalue()) == lines(shown), code
