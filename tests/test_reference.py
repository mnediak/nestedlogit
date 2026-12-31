"""docs/reference.md is up to date, and leaves nothing out."""
import inspect
import pathlib
import runpy

import pytest

import nestedlogit as nl
from nestedlogit.comparison import Comparison
from nestedlogit.results import ModelResults

DOCS = pathlib.Path(__file__).parents[1] / "docs"
# public by name only
INTERNAL = {"load_nestspec"}


@pytest.fixture(scope="module")
def made():
    return runpy.run_path(str(DOCS / "make_reference.py"))


def test_up_to_date(made):
    page = (DOCS / "reference.md").read_text(encoding="utf-8")
    assert page == made["reference"](), "run python docs/make_reference.py"


@pytest.mark.parametrize(
    "owner",
    [nl, nl.ChoiceModel, ModelResults, Comparison, nl.NestedLogitModel],
)
def test_nothing_is_left_out(owner, made):
    listed = {
        name for where, name, _ in made["entries"]() if where is owner
    }
    kinds = inspect.getmro(owner)[:-1] if inspect.isclass(owner) else [owner]
    public = {
        name
        for kind in kinds
        for name, value in vars(kind).items()
        if not name.startswith("_") and not inspect.ismodule(value)
    }
    assert public - INTERNAL == listed


def test_everything_is_described(made):
    for _, name, value in made["entries"]():
        assert inspect.getdoc(value), name


def test_results_attributes_exist():
    """The attributes that the description of the results promises."""
    long = nl.load_travel()
    data = nl.long_to_wide(long, "individual", "mode", "choice")
    utilities = {
        "air": "a_air + b*gc_air + c*ttme_air",
        "train": "a_train + b*gc_train + c*ttme_train",
        "bus": "a_bus + b*gc_bus + c*ttme_bus",
        "car": "b*gc_car + c*ttme_car",
    }
    nests = {"ground": ["train", "bus", "car"]}
    result = nl.ChoiceModel(utilities, "choice", nests).fit(data)
    result.use_fit_null()
    result.use_nest_test()
    named = [
        name.strip()
        for line in inspect.getdoc(ModelResults).split("\n")
        if ": " in line and not line.startswith(" ")
        for name in line.split(": ")[0].split(",")
    ]
    assert len(named) > 15
    for name in named:
        assert hasattr(result, name), name
