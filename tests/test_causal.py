import numpy as np
from experiments.causal import known, lag, quota
from alarmbudget.account import run, _join
G = np.random.default_rng(5)

def test_known_uses_only_the_past():
    d = np.zeros((1, 30 * 144), bool); d[0, 5 * 144 + 72:8 * 144 + 72] = True; d[0, 10 * 144 + 72:14 * 144 + 72] = True; assert list(np.flatnonzero(~known(d, 144)[0])) == [7, 8, 12, 13, 14]      # two stops two days apart stay two stops
    x = np.repeat(np.random.default_rng(0).random((3, 30 * 12)) < .6, 12, 1)
    for t in (7, 15, 22): y = x.copy(); y[:, t * 144:] = ~y[:, t * 144:]; assert (known(x, 144)[:, :t + 1] == known(y, 144)[:, :t + 1]).all()                                                       # nothing after midnight matters

def test_lag(): v = G.normal(size=(2, 3, 9)); w = lag(v); assert np.isnan(w[..., 0]).all() and (w[..., 1:] == v[..., :-1]).all()

def test_aborted_visits_cost_a_slot_but_no_credit():
    n, T = 8, 300; sv = np.ones((n, T), bool); v = G.normal(size=(n, T)); w = G.random((n, T)) > .5
    for l, x in ((("ref", 90.), v), (("max", 90., 0.), v[:, None])): r = run(x, sv, 1., start=30, learn=l, works=w, crew=2); k = r["tickets"]; assert not k[~w].any() and k.sum() > 0 and abs(r["C"] / 2 + r["income"].sum() - k.sum() - r["balance"][-1]) < r["C"] * 3
    k = quota(v, sv, 1, 0, works=w, crew=1); assert not k[~w].any() and k.sum(0).max() == 1
    assert np.array_equal(run(v, sv, 1., learn=("ref", 90.))["tickets"], run(v, sv, 1., learn=("ref", 90.), works=np.ones_like(w))["tickets"])

def test_named_only_keeps_the_other_sensor():
    n, T = 5, 60; sv = np.ones((n, T), bool); v = np.zeros((n, 3, T)); v[0, 0], v[0, 1] = 10., 9.; a, b = (run(v, sv, 4., start=5, learn=(h, 90., 0.)) for h in ("max", "max-named"))
    w = lambda r: [int(x) for x in r["why"][0][r["tickets"][0] > 0][:2]]; assert w(b) == [0, 1] and w(a) == [0, 0]

def test_join(): y = np.array([[3., 1, 2, 0], [5, -np.inf, -np.inf, -np.inf]]); assert (_join(y, "max") == [3, 5]).all() and np.allclose(_join(y, "top3"), [2, 5]) and np.allclose(_join(y, "mean"), [1.5, 5])
