import runpy
import shutil
import sys
from pathlib import Path

import pytest

import nestedlogit

EXAMPLES = Path(__file__).parents[1] / "examples"


class Stop(Exception):
    pass


@pytest.mark.parametrize("name", ["mnlogit.py", "synthetic.py"])
@pytest.mark.parametrize(
    "platform, gcc, compiled",
    [
        ("linux", "gcc", True),
        ("darwin", "gcc", True),
        ("linux", None, False),
        ("win32", "gcc", False),  # CasADi would give gcc the wrong options
        ("win32", None, False),
    ],
)
def test_compiled_only_where_it_works(
    monkeypatch, name, platform, gcc, compiled
):
    def model(*args, casadi_function_opts, **kwargs):
        raise Stop(casadi_function_opts)

    if name == "mnlogit.py":
        pytest.importorskip("sklearn.linear_model")
        pytest.importorskip("statsmodels.api")
    monkeypatch.setattr(nestedlogit, "NestedLogitModel", model)
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: gcc)
    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(Stop) as stop:
        runpy.run_path(str(EXAMPLES / name))
    assert stop.value.args[0].get("jit", False) == compiled
