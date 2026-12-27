import numpy as np
from scipy.stats import binom

def hb_pvalue(rhat, n, alpha):
    """Hoeffding-Bentkus p-value for H0: risk > alpha, losses in [0, 1]."""
    a = min(rhat, alpha)
    kl = (a * np.log(a / alpha) if a > 0 else 0) + (1 - a) * np.log((1 - a) / (1 - alpha))
    return min(np.exp(-n * kl), np.e * binom.cdf(np.ceil(n * rhat), n, alpha), 1.)

def fixed_sequence(losses, alpha, delta):
    """losses (setting, unit), most conservative first. Index of last certified, or -1."""
    j = -1
    for l in losses:
        if hb_pvalue(l.mean(), len(l), alpha) > delta: break
        j += 1
    return j
