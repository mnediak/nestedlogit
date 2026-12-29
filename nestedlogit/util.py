import casadi as ad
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


def random_multinomial(bitgen, n, p, size):
    """
    Extends np.random.multinomial to be vectorized for different probabilities.
    Based on numpy random_multinomial.
    Arguably cursed.
    Only yields performance increase if there are many samples to be taken but
    not many values per sample.
    """
    # cursed, but I don't know a better way to parse size into a tuple
    size = np.broadcast_to(np.empty(1), size).shape

    out = np.full(size + (p.shape[-1],), 0)
    remaining_p = np.ones(p.shape[:-1])
    dn = n
    for j in range(p.shape[-1] - 1):
        out[..., j] = bitgen.binomial(dn, p[..., j] / remaining_p, size)
        dn -= out[..., j]
        remaining_p -= p[..., j]
    out[..., -1] = dn
    return out
