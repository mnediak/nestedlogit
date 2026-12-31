"""Comparing two models of the same choices."""
import numpy as np
import pandas as pd
import scipy.stats


class Comparison:
    """
    Two models of the same choices. Print it, or use its parts.

    table: DataFrame with loglik, parameters, AIC and BIC of both models.
    smaller: name of the special case, or None if there is no test.
    statistic, df, p_value: the likelihood-ratio test, NaN without one.
    notes: why there is no test, or how to read it.
    """

    def __init__(self, table, smaller, statistic, df, p_value, notes):
        self.table = table
        self.smaller = smaller
        self.statistic = statistic
        self.df = df
        self.p_value = p_value
        self.notes = list(notes)

    def __repr__(self):
        shown = self.table.copy()
        for name in ("loglik", "AIC", "BIC"):
            shown[name] = shown[name].map("{:.2f}".format)
        lines = [shown.to_string(), ""]
        if self.smaller is None:
            lines.append("No likelihood-ratio test:")
        else:
            p = f"{self.p_value:.4f}"
            lines += [
                f"'{self.smaller}' is a special case of the other model.",
                "Likelihood-ratio test: "
                f"statistic {self.statistic:.2f}, df {self.df}, p-value "
                + ("below 0.0001" if self.p_value < 0.0001 else p),
            ]
        lines += self.notes
        lines.append("Lower AIC and BIC are better.")
        return "\n".join(lines)


def _availability(model, rows, names):
    """Whether each alternative is available."""
    there = np.ones((len(rows), len(names)), dtype=bool)
    for k, name in enumerate(names):
        if name in model.availability_vars:
            flag = model.availability_vars[name]
            there[:, k] = rows[:, model.data_name_to_i[flag]] > 0
    return there


def _what_coefficients_multiply(model, rows, names, there):
    """Array: rows, alternatives, coefficients. 0 where not available."""
    out = np.zeros((*there.shape, len(model.coefs_l)))
    for i, (_, spec) in enumerate(model.coefs_l):
        for column, members in spec.items():
            classes = model._term_classes(members)
            for k, name in enumerate(names):
                if name in classes:
                    value = 1.0
                    if column is not None:
                        value = rows[:, model.data_name_to_i[column]]
                    out[:, k, i] += np.where(there[:, k], value, 0.0)
    # adding the same to every available alternative changes nothing
    shown = there[:, :, None]
    mean = (out * shown).sum(axis=1, keepdims=True)
    mean /= np.maximum(shown.sum(axis=1, keepdims=True), 1)
    return ((out - mean) * shown).reshape(-1, len(model.coefs_l))


def _read(large, small):
    """
    Checks that the data are the same. Returns (same availability, R), where
    R'R = X'X and X has what the coefficients of both models multiply.
    """
    names = list(large.classes)
    if set(names) != set(small.classes):
        raise ValueError(
            f"The models have different alternatives: {names} and "
            f"{list(small.classes)}"
        )
    if large.nobs != small.nobs:
        raise ValueError(
            f"The models use different data: {large.nobs} and {small.nobs} "
            "rows. Fit both to the same table"
        )
    same_offer = True
    r = np.zeros((0, len(large.coefs_l) + len(small.coefs_l)))
    # the pieces of the two can differ in size
    size = min(large.data.max_rows, small.data.max_rows)
    for i in range(0, large.nobs, size):
        stop = min(i + size, large.nobs)
        counts, there, parts = [], [], []
        for model in (large, small):
            rows = model.data.get_data(i, stop)
            columns = [
                model.data_name_to_i[model.classes[name]] for name in names
            ]
            counts.append(rows[:, columns])
            there.append(_availability(model, rows, names))
            parts.append(
                _what_coefficients_multiply(model, rows, names, there[-1])
            )
        if not np.array_equal(*counts):
            raise ValueError(
                "The models use different data: the choices are not the same. "
                "Fit both to the same table, with the rows in the same order"
            )
        same_offer = same_offer and np.array_equal(*there)
        r = np.linalg.qr(np.vstack([r, np.hstack(parts)]), mode="r")
    return same_offer, r


def _translate(r, num_large):
    """
    Matrix that turns the coefficients of the small model into those of the
    large one with the same utilities, or None if there is no such matrix.
    """
    size = np.linalg.norm(r, axis=0)
    size[size == 0] = 1.0
    r = r / size
    large, small = r[:, :num_large], r[:, num_large:]
    found = np.linalg.lstsq(large, small, rcond=1e-10)[0]
    if (np.linalg.norm(large @ found - small, axis=0) > 1e-7).any():
        return None
    return found * size[num_large:] / size[:num_large, None]


def _tree(model):
    """
    Dict, each entry is (alternatives in a nest: (its parameter, those of the
    nest around it or None)). Without the nests that make no difference: those
    with one alternative, and those around a single nest.
    """
    parameter = {n: p for p, nests in model.nest_params.items() for n in nests}
    tree = {}

    def visit(nest, around):
        members = frozenset(model._term_classes([nest]))
        inside = [n for n in model.nests[nest] if n in model.nests]
        if len(members) > 1 and not any(
            frozenset(model._term_classes([n])) == members for n in inside
        ):
            tree[members] = (parameter[nest], around)
            around = members
        for name in inside:
            visit(name, around)

    inner = {n for members in model.nests.values() for n in members}
    for nest in model.nests:
        if nest not in inner:
            visit(nest, None)
    return tree


def _match_nests(large, small):
    """
    Whether nest parameters of the large model can give the tree of the small
    one. Returns None, or a dict: (parameter of the large model: that of the
    small one with the same value, or None if it must be 1).
    """
    tree, wanted = _tree(large), _tree(small)
    if not set(wanted) <= set(tree):
        return None
    # groups of equal numbers. (1, name) is a parameter of the small model
    group = {None: None}
    group.update({(0, p): (0, p) for p, _ in tree.values()})
    group.update({(1, p): (1, p) for p, _ in wanted.values()})

    def join(a, b):
        old, new = group[a], group[b]
        for key, value in group.items():
            if value == old:
                group[key] = new

    for members, (name, around) in tree.items():
        if members in wanted:
            join((0, name), (1, wanted[members][0]))
        else:
            # without the nest, its parameter equals the one around it
            join((0, name), None if around is None else (0, tree[around][0]))
    # the small model must still be free to choose each of its parameters
    own = {group[(1, p)] for p, _ in wanted.values()}
    if group[None] in own or len(own) < len({p for p, _ in wanted.values()}):
        return None
    names = {group[(1, p)]: p for p, _ in wanted.values()}
    return {p: names.get(group[(0, p)]) for p, _ in tree.values()}


def _why_not_nested(large, small, same_offer, r):
    """
    Why the small model is not a special case, or None. Then also whether the
    test is conservative, because a nest parameter could not exceed 1.
    """
    if not same_offer:
        return "The models differ in which alternatives are available.", False
    translate = _translate(r, len(large.model.coefs_l))
    if translate is None:
        return (
            "Neither model is a special case of the other: each has terms "
            "that the other cannot reproduce."
        ), False
    nests = _match_nests(large.model, small.model)
    if nests is None:
        return (
            "Neither model is a special case of the other: their nests do "
            "not fit together."
        ), False
    if large.bounds is None:
        return None, False
    lower, upper = [large.model.params_dict(b) for b in large.bounds]
    value = small.model.params_dict(small.params)
    coefs = translate @ small.params[: len(small.model.coefs_l)]
    wanted = dict(zip(large.model.coefs, coefs))
    wanted.update(
        {p: 1.0 if q is None else value[q] for p, q in nests.items()}
    )
    for name, x in wanted.items():
        slack = 1e-6 * max(1, abs(x))
        if not lower[name] - slack <= x <= upper[name] + slack:
            return (
                f"The bounds of '{name}' in the larger model exclude the "
                "smaller one."
            ), False
    kept = _tree(small.model)
    removed = [p for m, (p, _) in _tree(large.model).items() if m not in kept]
    return None, any(upper[p] <= 1 for p in removed)


def compare(result, other, names):
    if not hasattr(other, "llf") or not hasattr(other, "model"):
        raise ValueError(
            "Compare with the result of another fit, not a "
            f"{type(other).__name__}"
        )
    names = tuple(map(str, names))
    if len(names) != 2 or names[0] == names[1]:
        raise ValueError(f"names must be two different names, not {names}")
    pair = [(names[0], result), (names[1], other)]
    # the larger model first
    pair.sort(key=lambda item: -item[1].num_estimated)
    (_, large), (small_name, small) = pair
    same_offer, r = _read(large.model, small.model)
    table = pd.DataFrame(
        {
            "loglik": [x.llf for x in (result, other)],
            "parameters": [x.num_estimated for x in (result, other)],
            "AIC": [x.aic for x in (result, other)],
            "BIC": [x.bic for x in (result, other)],
        },
        index=pd.Index(names, name="model"),
    )
    reason, conservative = None, False
    df = large.num_estimated - small.num_estimated
    if not (result.converged and other.converged):
        reason = "A fit did not converge, so do not use the numbers above."
    else:
        reason, conservative = _why_not_nested(large, small, same_offer, r)
        if reason is None and df == 0:
            reason = "The models have equally many parameters."
        elif reason is None and large.llf < small.llf - 1e-4:
            reason = (
                "The larger model fits worse, which should not happen. Its "
                "fit has stopped too early: try other start_params."
            )
    if reason is not None:
        return Comparison(table, None, np.nan, np.nan, np.nan, [reason])
    statistic = max(2 * (large.llf - small.llf), 0.0)
    notes = []
    if conservative:
        notes.append(
            "The true p-value can be lower, because the fit did not let nest "
            "parameters exceed 1."
        )
    p_value = float(scipy.stats.chi2.sf(statistic, df))
    return Comparison(table, small_name, statistic, df, p_value, notes)
