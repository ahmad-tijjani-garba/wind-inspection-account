import numpy as np
from alarmbudget.account import run
def data(seed=0, n=8, T=700):
    g = np.random.default_rng(seed); v = g.normal(size=(n, T)); v[3] += 6; v[g.random(v.shape) < .1] = np.nan; return v, g.random((n, T)) < .95
RULES = [("wait", 56), ("ref", 90.), ("ref", np.inf)]
def test_bound_every_window():
    for s in range(3):
        v, sv = data(s)
        for l in RULES: r = run(v, sv, 1., 1., learn=l); c = np.r_[0, (r["tickets"].sum(0) - r["income"]).cumsum()]; assert (c - np.minimum.accumulate(c)).max() <= r["C"] + 1e-9
def test_unusual_turbine_no_longer_dominates():
    v, sv = data(); a = run(v, sv, 1.)["tickets"].sum(1); assert a[3] == a.max() and a[3] > .3 * a.sum()
    for l in RULES: b = run(v, sv, 1., learn=l)["tickets"].sum(1); assert b[3] < .6 * a[3]
def test_input_unchanged_and_default_identical():
    v, sv = data(); w = v.copy(); run(v, sv, 1., learn=("ref", 90.)); assert np.array_equal(v, w, equal_nan=True)
    assert np.array_equal(run(v, sv, 1.)["tickets"], run(v, sv, 1., learn=("ref", 1e-3))["tickets"])      # a reference that fades at once changes nothing
def test_new_rise_after_visit_is_seen():
    n, T = 6, 500; g = np.random.default_rng(1); v = g.normal(0, .3, (n, T)); v[2] += 3; v[2, 400:] += 4
    k = run(v, np.ones((n, T), bool), 1., learn=("ref", np.inf))["tickets"]; assert k[2, 400:410].any()
def test_waits_double():
    n, T = 5, 400; v = np.zeros((n, T)); v[0] = 9 + np.arange(T) * .01; k = np.flatnonzero(run(v, np.ones((n, T), bool), 6., learn=("wait", 28))["tickets"][0]); assert np.diff(k)[:3].tolist() == [7, 14, 28] or (np.diff(k)[2:] >= 28).all()
