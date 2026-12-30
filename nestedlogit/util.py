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
    close = difflib.get_close_matches(str(name), map(str, known), n=1)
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


def invert_information(info, scale):
    """
    Returns (inverse, determined, rank). determined says for each parameter
    whether the data determine it. Rows and columns of others are NaN. rank
    is the number of parameters, or combinations of them, that are determined.

    scale: roughly the largest possible diagonal of info. Comparing with it
    makes the answer independent of the units of the data.
    """
    diag = np.abs(np.diag(info))
    steep = diag > 1e-8 * scale
    root = np.sqrt(diag[steep])
    vals, vecs = np.linalg.eigh(
        info[np.ix_(steep, steep)] / np.outer(root, root)
    )
    flat = np.abs(vals) < 1e-9
    # parameters that can move along a flat direction
    moves = (np.abs(vecs[:, flat]) > 1e-5).any(axis=1)
    inverse = (vecs[:, ~flat] / vals[~flat]) @ vecs[:, ~flat].T
    inverse /= np.outer(root, root)

    determined = steep.copy()
    determined[steep] = ~moves
    full = np.full(info.shape, np.nan)
    full[np.ix_(determined, determined)] = inverse[np.ix_(~moves, ~moves)]
    return full, determined, int((~flat).sum())
