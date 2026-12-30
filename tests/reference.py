"""Independent nested logit formula and small datasets for the tests.

This file must not import nestedlogit: it is the yardstick.
"""
import numpy as np
import pandas as pd

MODES = ["air", "train", "bus", "car"]


def reference_probs(V, nests, lam, avail=None):
    """
    V: dict, alternative -> array of utilities, one entry per row.
    nests: dict, nest -> list of alternatives or nests.
    lam: dict, nest -> lambda measured relative to the root.
    avail: dict, alternative -> array of 0/1 (missing means available).
    Returns dict, alternative -> array of probabilities.
    """
    avail = avail or {}
    inner = {c for members in nests.values() for c in members}
    top = [n for n in [*V, *nests] if n not in inner]
    nrows = len(next(iter(V.values())))

    def weight(name, lam_parent):
        """exp(utility / lam_parent); zero if nothing is available."""
        if name in nests:
            total = sum(weight(c, lam[name]) for c in nests[name])
            return total ** (lam[name] / lam_parent)
        ok = np.asarray(avail.get(name, np.ones(nrows)), dtype=float)
        return ok * np.exp(np.asarray(V[name], dtype=float) / lam_parent)

    probs = {}

    def descend(members, lam_here, prob):
        w = {c: weight(c, lam_here) for c in members}
        total = sum(w.values())
        for c in members:
            share = np.divide(
                w[c], total, out=np.zeros(nrows), where=total > 0
            )
            if c in nests:
                descend(nests[c], lam[c], prob * share)
            else:
                probs[c] = prob * share

    descend(top, 1.0, np.ones(nrows))
    return probs


def reference_loglike(probs, Y):
    return sum(np.log(probs[a][Y[a] > 0]).sum() for a in probs)


def travel_data():
    """Greene's travel-mode data: 210 travellers, one row each."""
    import statsmodels.api as sm

    long = sm.datasets.modechoice.load_pandas().data
    wide = {}
    for code, name in enumerate(MODES, start=1):
        s = long[long["mode"] == code].sort_values("individual")
        s = s.reset_index(drop=True).astype(float)
        wide[name] = s["choice"]
        wide["gc_" + name] = s["gc"]
        wide["ttme_" + name] = s["ttme"]
        wide["hinc"] = s["hinc"]
    return pd.DataFrame(wide)


TRAVEL_COEFS = {
    "a_air": {None: ["air"]},
    "a_train": {None: ["train"]},
    "a_bus": {None: ["bus"]},
    "gc": {"gc_" + m: [m] for m in MODES},
    "ttme": {"ttme_" + m: [m] for m in MODES},
}
TRAVEL_PARAMS = {
    "a_air": 5.0, "a_train": 4.0, "a_bus": 3.0, "gc": -0.015, "ttme": -0.09,
}


def travel_utilities(df, p=TRAVEL_PARAMS):
    return {
        m: p.get("a_" + m, 0.0)
        + p["gc"] * df["gc_" + m].to_numpy()
        + p["ttme"] * df["ttme_" + m].to_numpy()
        for m in MODES
    }


def travel_long():
    """The same data with a row for each traveller and mode."""
    import statsmodels.api as sm

    long = sm.datasets.modechoice.load_pandas().data
    names = dict(enumerate(MODES, start=1))
    return long[["individual", "choice", "gc", "ttme", "hinc"]].assign(
        mode=long["mode"].map(names)
    )
