"""The pages in docs/ run by themselves, and show what the code prints."""
import contextlib
import io
import pathlib
import re
import textwrap
import warnings

import pytest

ROOT = pathlib.Path(__file__).parents[1]
DOCS = ROOT / "docs"
# in reading order
PAGES = [
    "first-model.md",
    "preparing-data.md",
    "writing-models.md",
    "reading-results.md",
    "nests.md",
    "using-results.md",
    "money-and-comparison.md",
    "troubleshooting.md",
    "reference.md",
]
BLOCK = re.compile(r"```python\n(.*?)```\n(?:\n```text\n(.*?)```\n)?", re.S)
LINK = re.compile(r"\]\(([^)\s]+)\)")


def read(path):
    return path.read_text(encoding="utf-8")


def lines(text):
    return [line.rstrip() for line in text.rstrip().split("\n")]


def show_warning(message, category, *args, **kwargs):
    print(textwrap.fill(f"{category.__name__}: {message}", 78))


def run(code, names):
    """What the code prints, with its warnings."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = show_warning
        exec(code, names)
    return printed.getvalue()


def test_every_page_is_in_the_index():
    assert {p.name for p in DOCS.glob("*.md")} == {"README.md", *PAGES}
    links = LINK.findall(read(DOCS / "README.md"))
    assert [link for link in links if link.endswith(".md")] == PAGES


@pytest.mark.parametrize("name", [n for n in PAGES if n != "reference.md"])
def test_page(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = {}
    blocks = BLOCK.findall(read(DOCS / name))
    assert blocks or name == "troubleshooting.md"
    for code, shown in blocks:
        assert lines(run(code, names)) == lines(shown), code


@pytest.mark.parametrize("i", range(len(PAGES)))
def test_next_and_previous(i):
    last = read(DOCS / PAGES[i]).rstrip().split("\n")[-1]
    around = PAGES[max(i - 1, 0) : i] + ["README.md"] + PAGES[i + 1 : i + 2]
    assert LINK.findall(last) == around


@pytest.mark.parametrize(
    "path",
    [ROOT / "README.md", ROOT / "CHANGELOG.md", *sorted(DOCS.glob("*.md"))],
    ids=lambda path: path.relative_to(ROOT).as_posix(),
)
def test_links(path):
    for link in LINK.findall(read(path)):
        if not link.startswith("https://"):
            assert (path.parent / link).exists(), link


def test_readme_code():
    (code, _), = BLOCK.findall(read(ROOT / "README.md"))
    assert "ground" in run(code, {})
