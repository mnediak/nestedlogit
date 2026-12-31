import casadi as ad
import numpy as np

CONVERGED = {
    "Solve_Succeeded": "Algorithm terminated successfully at a locally "
    "optimal point",
    "Solved_To_Acceptable_Level": "Algorithm stopped at a point that was "
    "converged to an acceptable level, not to the desired tolerance",
}
STOPPED = {
    "Maximum_Iterations_Exceeded": "Maximum number of iterations exceeded",
    "Maximum_CpuTime_Exceeded": "Maximum CPU time exceeded",
}


class _Callback(ad.Callback):
    """
    Lets Ipopt call a Python function. func takes one ndarray per input and
    returns a list with a value for each output.

    Ipopt would report an exception only as a failed evaluation, so it is
    kept in errors, to be raised when Ipopt returns. Zeros make it stop soon.
    """

    def __init__(self, name, func, inputs, outputs, errors):
        ad.Callback.__init__(self)
        self.func = func
        self.inputs = inputs
        self.outputs = outputs
        self.errors = errors
        self.construct(name, {})

    def get_n_in(self):
        return len(self.inputs)

    def get_n_out(self):
        return len(self.outputs)

    def get_sparsity_in(self, i):
        return self.inputs[i]

    def get_sparsity_out(self, i):
        return self.outputs[i]

    def eval(self, args):
        if not self.errors:
            try:
                return self.func(*[a.toarray().flatten() for a in args])
            except BaseException as error:
                self.errors.append(error)
        return [ad.DM(sp, np.zeros(sp.nnz())) for sp in self.outputs]


# Curvature added for the optimizer, relative to model._curvature_scale(). It
# must exceed the rounding errors, but be too small to slow down the search.
EXTRA_CURVATURE = 1e-15
# The same for model._flat_directions(), relative to the number of choices. It
# can be larger, because it leaves all other directions alone.
FLAT_CURVATURE = 1e-8

# print nothing, not even the banner
SILENT = {"print_level": 0, "sb": "yes"}


def maximize(
    model, start, lbx, ubx, order_pairs=(), ipopt_options={}, verbose=False
):
    """
    Maximizes model.loglike with the Ipopt that is part of CasADi, subject to
    params[i] <= params[j] for each (i, j) in order_pairs. Prints nothing
    unless verbose is True or ipopt_options asks for output.

    Returns (params, converged, message).
    """
    crossed = [n for n, a, b in zip(model.param_names, lbx, ubx) if a > b]
    if crossed:
        raise ValueError(f"lbx is larger than ubx for {crossed}")
    params = ad.MX.sym("x", model.num_params)
    none = ad.Sparsity(0, 0)
    vector = params.sparsity()
    scalar = ad.Sparsity.dense(1, 1)
    order = ad.Sparsity.dense(len(order_pairs), 1)
    lower = model._loglike_casadi_funcs[3]
    # Where the data do not determine the parameters, slope and curvature are
    # only rounding errors, and their ratio could be a huge step. The extra
    # curvature prevents that. It does not move the optimum.
    # int, because there are none if no parameter changes anything
    rows, cols = [np.array(i, dtype=int) for i in lower.get_triplet()]
    extra = EXTRA_CURVATURE * model._curvature_scale()[cols]
    extra[rows != cols] = 0.0
    flat = model._flat_directions()[rows, cols]
    extra += FLAT_CURVATURE * model.num_choices * flat
    errors = []
    values = {}

    def objective(x):
        # kept, because CasADi wants it again with the gradient
        if x.tobytes() not in values:
            values[x.tobytes()] = -model.loglike(x)
        return [values[x.tobytes()]]

    def gradient(x, _):
        return objective(x) + [-model.score(x)]

    def hessian(x, _, obj_factor, lam):
        # The order constraints are linear, so they add nothing. Ipopt needs
        # the upper triangle; the model gives the lower one.
        H = model.hessian(x, sparse_out=True, tril=True)
        return [ad.DM(lower, obj_factor * (extra - H.data)).T]

    loglike = _Callback("loglike", objective, [vector], [scalar], errors)
    grad_f = _Callback(
        "grad_f", gradient, [vector, none], [scalar, vector], errors
    )
    hess_lag = _Callback(
        "hess_lag", hessian, [vector, none, scalar, order], [lower.T], errors
    )
    problem = {
        "x": params,
        "f": loglike(params),
        "g": ad.vertcat(*[params[i] - params[j] for i, j in order_pairs]),
    }
    solver = ad.nlpsol(
        "solver",
        "ipopt",
        problem,
        {
            "ipopt": {**({} if verbose else SILENT), **ipopt_options},
            "print_time": False,
            "no_nlp_grad": True,
            "grad_f": grad_f,
            "hess_lag": hess_lag,
        },
    )
    solution = solver(x0=start, lbx=lbx, ubx=ubx, lbg=-np.inf, ubg=0.0)
    if errors:
        raise errors[0]
    status = solver.stats()["return_status"]
    message = {**CONVERGED, **STOPPED}.get(status, status.replace("_", " "))
    return solution["x"].toarray().flatten(), status in CONVERGED, message
