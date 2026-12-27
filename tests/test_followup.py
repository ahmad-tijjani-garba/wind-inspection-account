import numpy as np
from experiments.followup import hold, longest, boot
N = np.nan

def test_hold_limits_and_release():
    S = np.array([[N, 1, N, N, 2, N, N, N, 3, N]])
    np.testing.assert_array_equal(hold(S), [[N, 1, 1, 1, 2, 2, 2, 2, 3, 3]])
    np.testing.assert_array_equal(hold(S, 2)[0, :9], [N, 1, 1, 1, 2, N, N, N, 3])
    c = np.zeros((1, 10), bool); c[0, 6] = True
    np.testing.assert_array_equal(hold(S, clear=c), [[N, 1, 1, 1, 2, 2, N, N, 3, 3]])

def test_longest(): assert longest(np.array([0, 1, 1, 0, 1, 1, 1])) == 3 and longest(np.zeros(4)) == 0

def test_boot_respects_clusters():
    x = np.r_[np.ones(50), np.zeros(50)]; f = np.array(["a"] * 100)
    m, lo, hi = boot(x, np.r_[np.zeros(50), np.ones(50)], f); assert m == .5 and lo == 0 and hi == 1        # two clusters: no information
    m, lo, hi = boot(x, np.arange(100), f); assert .38 < lo < .43 and .57 < hi < .62                        # independent: +- 0.1
