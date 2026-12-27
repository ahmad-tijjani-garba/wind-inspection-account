import numpy as np, pytest
from experiments.quota import quota, capacity, BETA
G = np.random.default_rng(3)

@pytest.mark.parametrize("every", [1, 7, 30])
def test_bound_in_every_window(every):
    n, T = 9, 500; sv = G.random((n, T)) > .1; v = np.where(sv, G.normal(size=(n, T)), np.nan); k = quota(v, sv, every, 0); r = BETA / 30.4375
    x = np.r_[0, (k.sum(0) - r * sv.sum(0)).cumsum()]; assert (x - np.minimum.accumulate(x)).max() <= capacity(BETA, n) + every * r * n + 1e-9 and k.sum() > .9 * r * sv.sum()

def test_release_days_and_strongest():
    n, T = 10, 200; sv = np.ones((n, T), bool); v = np.tile(np.arange(n, dtype=float)[:, None], (1, T)); k = quota(v, sv, 30, 0); assert set(np.flatnonzero(k.sum(0)) % 30) == {0}
    first = np.flatnonzero(k[:, 0]); assert list(first) == list(range(n - len(first), n)) and len(first) == 2

def test_blocked_release_waits_for_access():
    n, T = 10, 60; sv = np.ones((n, T), bool); acc = np.ones((n, T), bool); acc[:, 0:3] = False; k = quota(np.ones((n, T)), sv, 7, 0, access=acc, crew=1); assert k[:, :3].sum() == 0 and k[:, 3].sum() == 1 and k.sum(0).max() == 1

def test_rotation_is_even_and_ignores_evidence():
    n, T = 12, 1500; k = quota(None, np.ones((n, T), bool), 1, 0, rotate=np.random.default_rng(0)); c = k.sum(1); assert c.max() - c.min() <= 1
    d = np.diff(np.flatnonzero(k[0])); assert abs(np.median(d) - 60.875) < 2

def test_reference_and_rest():
    n, T = 6, 400; sv = np.ones((n, T), bool); v = np.zeros((n, T)); v[0] = 5.; k = quota(v, sv, 1, 0); assert np.diff(np.flatnonzero(k[0])).min() >= 7 and k[1:].sum() > 0
    s = quota(v[:, None], sv, 1, 0); assert (s == k).all()
