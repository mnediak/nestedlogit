import casadi as ad
import difflib
import numpy as np


def ad_available_logsumexp(u, z, none_available):
    """
    log(sum(z * exp(u))) over the available children (z > 0).
    Returns 0 where none_available is 1. Never takes the log of zero there,
    because NaN derivatives would survive multiplication by zero.
    """
    v = ad.if_else(z > 0, u, -np.inf)
    mx = ad.if_else(none_available > 0, 0.0, ad.mmax(v))
    return mx + ad.log(ad.sum1(z * ad.exp(v - mx)) + none_available)


def name_hint(name, known):
    """repr of an unknown name, with the most similar known name if any."""
    known = [str(other) for other in known]
    lower = str(name).lower()
    close = [other for other in known if other.lower() == lower]
    # letters in the wrong order, such as bsu for bus
    close = close or [o for o in known if sorted(o) == sorted(str(name))]
    # more than the default of 0.6, at which car is similar to air
    close = close or difflib.get_close_matches(str(name), known, 1, 0.7)
    return repr(name) + (f" (did you mean {close[0]!r}?)" if close else "")


def random_multinomial(bitgen, n, p, size):
    """
    Extends np.random.multinomial to be vectorized for different probabilities.
    Based on numpy random_multinomial.
    Arguably cursed.
    Only yields performance increase if there are many samples to be taken but
    not many values per sample.

    n and p are not modified. The rows of p need not sum exactly to 1.
    """
    # cursed, but I don't know a better way to parse size into a tuple
    size = np.broadcast_to(np.empty(1), size).shape

    out = np.full(size + (p.shape[-1],), 0)
    # Sums of p over j and everything after it. Unlike subtracting from 1,
    # this never gives p / remaining_p > 1, and gives exactly 1 when all the
    # later probabilities are 0.
    remaining_p = np.cumsum(p[..., ::-1], axis=-1)[..., ::-1]
    dn = np.array(np.broadcast_to(n, size), dtype=np.int64)
    for j in range(p.shape[-1] - 1):
        share = np.divide(
            p[..., j],
            remaining_p[..., j],
            out=np.zeros(p.shape[:-1]),
            where=remaining_p[..., j] > 0,
        )
        out[..., j] = bitgen.binomial(dn, share, size)
        dn -= out[..., j]
    out[..., -1] = dn
    return out


def invert_information(info, scale, shift=None, groups=None):
    """
    Returns (inverse, determined, rank). determined says for each parameter
    whether the data determine it. Rows and columns of others are NaN. rank
    is the number of parameters, or combinations of them, that are determined.

    scale: roughly the largest possible diagonal of info. Comparing with it
    makes the answer independent of the units of the data.
    shift: info is for q, where params = shift @ q. The answers are for params.
    groups: matrix with a 1 where a parameter (row) is part of a group
        (column) that moves as one. A row of zeros means a constant.
    """
    if shift is None:
        shift = np.eye(len(info))
    if groups is None:
        groups = np.eye(len(info))
    info = groups.T @ info @ groups
    scale = groups.T @ scale
    diag = np.abs(np.diag(info))
    steep = diag > 1e-8 * scale
    root = np.sqrt(diag[steep])
    vals, vecs = np.linalg.eigh(
        info[np.ix_(steep, steep)] / np.outer(root, root)
    )
    flat = np.abs(vals) < 1e-9
    directions = np.zeros((len(info), len(vals)))
    directions[steep] = vecs / root[:, None]
    basis = shift @ groups
    known = basis @ directions[:, ~flat]
    inverse = (known / vals[~flat]) @ known.T

    # parameters that can move along a direction the data say nothing about
    size = np.sqrt(np.maximum(diag, 1e-8 * scale))
    size[size == 0] = 1.0
    unknown = np.hstack([directions[:, flat], np.diag(1 / size)[:, ~steep]])
    moves = np.abs(basis @ unknown) * (groups @ size)[:, None] > 1e-5
    determined = ~moves.any(axis=1)
    inverse[~determined] = np.nan
    inverse[:, ~determined] = np.nan
    return inverse, determined, int((~flat).sum())


def nearly_same(a, b):
    """
    Whether one slip in typing turns a into b: a letter that is missing,
    extra or wrong, two that are swapped, or capitals. The first letter must
    be the same, because it is often meant: hinc and tinc, cost and bcost.
    Names of 3 letters or fewer are too short to tell.
    """
    a, b = sorted((a.lower(), b.lower()), key=len)
    if a == b:
        return True
    if len(b) < 4 or len(b) - len(a) > 1 or a[:1] != b[:1]:
        return False
    i = next((i for i, c in enumerate(a) if c != b[i]), len(a))
    if len(a) < len(b):
        return a[i:] == b[i + 1 :]
    swapped = a[i : i + 2] == b[i : i + 2][::-1] and a[i + 2 :] == b[i + 2 :]
    return a[i + 1 :] == b[i + 1 :] or swapped
