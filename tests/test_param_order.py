"""The order of parameters must follow the specification in every run."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from helpers import QUIET, make_model
from reference import TRAVEL_COEFS

ROOT = Path(__file__).resolve().parents[1]
NESTS = {"land": ["train", "bus"], "fast": ["air", "car"]}

SCRIPT = """
from helpers import make_model
from reference import TRAVEL_COEFS, travel_data

nests = {"n%d" % i: [m] for i, m in enumerate(["air", "train", "bus", "car"])}
print(*make_model(travel_data(), nests, TRAVEL_COEFS).param_names)
"""


@pytest.mark.parametrize("seed", ["0", "1", "2", "3"])
def test_order_is_the_same_in_every_run(seed):
    """Python orders sets of strings differently for each hash seed."""
    path = os.pathsep.join([str(ROOT), str(ROOT / "tests")])
    env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": path}
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        env=env, capture_output=True, text=True, check=True,
    ).stdout.split()
    assert out == [*TRAVEL_COEFS, "n0", "n1", "n2", "n3"]


@pytest.mark.parametrize("names", [["land", "fast"], ["fast", "land"]])
def test_nests_keep_the_order_they_are_given_in(travel, names):
    nests = {n: NESTS[n] for n in names}
    model = make_model(travel, nests, TRAVEL_COEFS)
    assert model.param_names == [*TRAVEL_COEFS, *names]


def test_named_nest_params_come_last(travel):
    model = make_model(
        travel, NESTS, TRAVEL_COEFS, nest_params={"shared": ["land"]}
    )
    assert model.param_names == [*TRAVEL_COEFS, "fast", "shared"]


def test_estimates_belong_to_the_same_names_in_either_order(travel):
    wide = {"land": 3.0, "fast": 3.0}
    fits = [
        make_model(travel, {n: NESTS[n] for n in names}, TRAVEL_COEFS).fit(
            ipopt_options=QUIET, ubx=wide
        )
        for names in (["land", "fast"], ["fast", "land"])
    ]
    a, b = [dict(zip(f.model.param_names, f.params)) for f in fits]
    assert a.keys() == b.keys()
    np.testing.assert_allclose([a[k] for k in a], [b[k] for k in a], rtol=1e-4)
