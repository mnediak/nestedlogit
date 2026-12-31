"""
The notebooks with published results run, show current results, and fetch
fixed public data.
"""
import re

import pytest

import notebook_runner
from notebook_runner import NOTEBOOKS, TUTORIALS, cells, run_notebook

# test_tutorials.py has the tests of the others
NAMES = sorted(
    path.stem
    for path in NOTEBOOKS.glob("*.ipynb")
    if path.stem not in TUTORIALS
)
# the R packages and versions from which the notebooks may take their data
SOURCE = re.compile(
    r"https://raw\.githubusercontent\.com/cran/\w+/[\d.-]+/data/\w+\.rda"
)


def lines(text):
    return [line.rstrip() for line in text.rstrip().split("\n")]


def test_notebooks_are_found():
    assert set(NAMES) >= {"heating", "heating-cooling", "yogurt"}


@pytest.mark.parametrize("name", NAMES)
def test_stored_output_is_current(name):
    _, printed = run_notebook(name)
    for (code, stored), now in zip(cells(name), printed):
        assert lines(now) == lines(stored), code


@pytest.mark.parametrize("name", NAMES)
def test_data_have_a_fixed_version_and_checksum(name):
    code = "\n".join(code for code, _ in cells(name))
    urls = re.findall(r'"(https?://[^"]+)"', code)
    assert len(urls) == 1
    assert SOURCE.fullmatch(urls[0])
    assert len(re.findall(r'known_hash="sha256:[0-9a-f]{64}"', code)) == 1


def test_no_data_in_the_repository():
    kinds = {path.suffix for path in NOTEBOOKS.iterdir() if path.is_file()}
    assert kinds == {".ipynb"}


@pytest.mark.parametrize("on_github", [False, True])
def test_without_internet(monkeypatch, on_github):
    pytest.importorskip("rdata")
    pytest.importorskip("pooch")
    from requests.exceptions import ConnectionError

    def no_internet(name):
        raise ConnectionError

    monkeypatch.setattr(notebook_runner, "_run", no_internet)
    if on_github:
        monkeypatch.setenv("CI", "true")
        expected = ConnectionError
    else:
        monkeypatch.delenv("CI", raising=False)
        expected = pytest.skip.Exception
    with pytest.raises(expected):
        run_notebook("yogurt")
