import subprocess
import sys

import casadi as ad
import numpy as np
import pytest
import scipy

from helpers import QUIET, make_model
from nestedlogit.optimize import maximize
from reference import TRAVEL_COEFS

NESTS = {"pub": ["train", "bus"]}
INF = np.full(3, np.inf)


class Quadratic:
    """Largest at best. The curvature Q is not diagonal."""

    num_params = 3
    num_choices = 1
    param_names = ["a", "b", "c"]
    Q = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    best = np.array([3.0, 1.0, -2.0])
    _loglike_casadi_funcs = (None, None, None, ad.Sparsity.lower(3))

    def __init__(self):
        self.points = []

    def _curvature_scale(self):
        return np.ones(3)

    def _flat_directions(self):
        return np.zeros((3, 3))

    def loglike(self, x):
        self.points.append(tuple(x))
        return -0.5 * (x - self.best) @ self.Q @ (x - self.best)

    def score(self, x):
        return -self.Q @ (x - self.best)

    def hessian(self, x, sparse_out, tril):
        assert sparse_out and tril
        return scipy.sparse.csc_matrix(np.tril(-self.Q))


def solve(model, lbx=-INF, ubx=INF, pairs=()):
    params, converged, _ = maximize(
        model, np.zeros(3), lbx, ubx, pairs, QUIET
    )
    assert converged
    return params


def test_package_works_without_cyipopt():
    code = (
        "import sys\n"
        "sys.modules['cyipopt'] = None\n"
        "sys.path.insert(0, 'tests')\n"
        "from helpers import *; from reference import *\n"
        "model = make_model(travel_data(), {}, TRAVEL_COEFS)\n"
        "print(round(model.fit(ipopt_options=QUIET).llf, 4))"
    )
    root = __file__.rsplit("tests", 1)[0]
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert out.stdout.strip() == "-199.9766", out.stderr


def test_exact_second_derivatives_are_used():
    """Newton's method solves a quadratic in one step."""
    model = Quadratic()
    np.testing.assert_allclose(solve(model), model.best, atol=1e-8)
    assert len(model.points) == 2


def test_each_point_is_evaluated_once(travel):
    model = make_model(travel, NESTS, TRAVEL_COEFS)
    points = []
    loglike = model.loglike

    def count(params):
        points.append(tuple(params))
        return loglike(params)

    model.loglike = count
    model.fit(ipopt_options=QUIET)
    # the results evaluate the last point again
    assert len(points) <= len(set(points)) + 1


def test_bounds():
    ubx = np.array([2.0, np.inf, np.inf])
    params = solve(Quadratic(), ubx=ubx)
    # with a = 2, the others solve their own two equations
    Q, best = Quadratic.Q, Quadratic.best
    rest = best[1:] + np.linalg.solve(Q[1:, 1:], Q[1:, 0] * (best[0] - 2.0))
    np.testing.assert_allclose(params, [2.0, *rest], atol=1e-6)


def test_order_pairs():
    """a <= b binds, so a and b are equal; c <= a does not bind."""
    params = solve(Quadratic(), pairs=[(0, 1), (2, 0)])
    Q, best = Quadratic.Q, Quadratic.best
    z = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    want = z @ np.linalg.solve(z.T @ Q @ z, z.T @ Q @ best)
    np.testing.assert_allclose(params, want, atol=1e-6)


@pytest.mark.parametrize("method", ["loglike", "score", "hessian"])
@pytest.mark.parametrize("error", [ZeroDivisionError, KeyboardInterrupt])
def test_errors_and_interruptions_reach_the_user(
    travel, method, error, capfd
):
    model = make_model(travel, NESTS, TRAVEL_COEFS)

    calls = []

    def fail(*args, **kwargs):
        calls.append(method)
        raise error("stop here")

    setattr(model, method, fail)
    with pytest.raises(error, match="stop here"):
        model.fit(ipopt_options=QUIET)
    assert capfd.readouterr() == ("", "")
    assert len(calls) == 1


def test_crossed_bounds(travel):
    model = make_model(travel, NESTS, TRAVEL_COEFS)
    with pytest.raises(ValueError, match=r"lbx is larger.*\['gc'\]"):
        model.fit(lbx={"gc": 1.0}, ubx={"gc": 0.0}, ipopt_options=QUIET)


def test_wrong_option_is_named(travel):
    model = make_model(travel, NESTS, TRAVEL_COEFS)
    with pytest.raises(RuntimeError, match="max_itr"):
        model.fit(ipopt_options={**QUIET, "max_itr": 10})


@pytest.mark.filterwarnings("ignore")
def test_other_outcomes_have_a_message(travel):
    model = make_model(travel, {}, TRAVEL_COEFS)
    with pytest.warns(UserWarning, match="Invalid Number Detected"):
        result = model.fit(
            start_params={"gc": np.inf}, ipopt_options=QUIET
        )
    assert result.converged is False
