"""What setup.py says about the package."""
import pathlib
import re
import runpy
import sys
import types

import nestedlogit as nl

ROOT = pathlib.Path(__file__).parents[1]


def setup_arguments(monkeypatch):
    """Runs setup.py without setuptools, which new Pythons lack."""
    found = {}
    fake = types.ModuleType("setuptools")
    fake.setup = lambda **kwargs: found.update(kwargs)
    monkeypatch.setitem(sys.modules, "setuptools", fake)
    runpy.run_path(str(ROOT / "setup.py"))
    return found


def test_one_version(monkeypatch):
    changes = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    newest = re.search(r"^## (\S+)", changes, re.M)[1]
    assert setup_arguments(monkeypatch)["version"] == nl.__version__ == newest


def test_all_files_are_installed(monkeypatch):
    listed = setup_arguments(monkeypatch)["package_data"]["nestedlogit"]
    there = {
        path.name
        for path in (ROOT / "nestedlogit").iterdir()
        if path.is_file() and path.suffix != ".py"
    }
    assert there == set(listed)
