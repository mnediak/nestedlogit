"""The travel data that come with the package."""
import nestedlogit as nl


def test_same_as_the_source():
    import statsmodels.api as sm

    source = sm.datasets.modechoice.load_pandas().data
    travel = nl.load_travel()
    assert list(travel) == list(source)
    names = {1: "air", 2: "train", 3: "bus", 4: "car"}
    assert travel["mode"].tolist() == source["mode"].map(names).tolist()
    numbers = [name for name in source if name != "mode"]
    assert (travel[numbers] == source[numbers]).all().all()
    assert all(travel[name].dtype.kind == "i" for name in numbers)


def test_a_new_table_every_time():
    changed = nl.load_travel()
    changed["gc"] = 0
    assert nl.load_travel()["gc"].min() > 0
