import numpy as np
from scipy.signal import lfilter
from .engine import Fleet, WEEK

def fleet(seed, n=20, weeks=104, rho=.993, sig=.35, scale_sd=.2, season=.2, drift=None,
          drift_week=78, n_faults=30, H=14, stuck=0):
    r = np.random.default_rng(seed); T = weeks * WEEK
    z = lfilter([np.sqrt(1 - rho**2)], [1, -rho], r.standard_normal((n, T + 2000)), axis=1)[:, 2000:]
    t = np.arange(T)
    x = sig * z + r.normal(0, scale_sd, (n, 1)) + season * np.cos(2 * np.pi * t / (365.25 * 144) + r.uniform(0, 6.28))
    if drift: x[:, drift_week * WEEK:] += np.log(drift)
    tr = np.zeros((n, T), np.int32); faults = []; L = H * 144
    for _ in range(n_faults * 20):
        if len(faults) == n_faults: break
        i, o = r.integers(n), r.integers(L + 4 * WEEK, T - WEEK)
        if tr[i, o - L - WEEK:o + WEEK].any(): continue
        x[i, o - L:o] += np.linspace(0, r.uniform(.5, 2.0), L)
        faults.append((i, o - L, o)); tr[i, o - L:o] = len(faults); tr[i, o:o + 432] = -1
    s = np.exp(x)
    for i in range(stuck): s[i, drift_week * WEEK:] = 50.
    return Fleet(s, tr, faults)
