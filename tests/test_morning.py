import numpy as np
from alarmbudget.account import run
from experiments.quota import quota
G = np.random.default_rng(3)
def test_plan_of_a_morning_does_not_depend_on_its_wind():
    """Attempts of day d must be the same whatever happens to the trips of day d, for every charge."""
    n, T, t = 9, 160, 120; sv = np.ones((n, T), bool); v = G.normal(size=(n, T)); w = G.random((n, T)) > .5; u = w.copy(); u[:, t] = ~u[:, t]
    for l, x in ((("ref", 90.), v), (("max", 90., 0.), v[:, None])):
        for c in (0., .5, 1.):
            for s in range(T - 130):
                a, b = (run(x[..., s:], sv[:, s:], 3., start=5, learn=l, works=q[:, s:] if s == 0 else np.roll(q, -s, 1)[:, :T - s], crew=2, abort=c) for q in (w, u)); d = t - s
                assert np.array_equal(a["tickets"][:, d] + a["aborted"][:, d], b["tickets"][:, d] + b["aborted"][:, d])
def test_quota_plans_in_the_morning():
    n, T = 6, 40; sv = np.ones((n, T), bool); v = np.tile(np.arange(n, 0, -1.)[:, None], (1, T)); w = np.ones((n, T), bool); w[0] = False
    k = quota(v, sv, 1, 0, works=w, learn=False, b=.5); assert k[1:].sum() < quota(v, sv, 1, 0, learn=False, b=.5).sum()                                   # the first turbine always fails and holds one credit all day
def test_reserved_credit_returns_the_next_day():
    n, T = 2, 4; sv = np.ones((n, T), bool); v = np.array([[9.] * T, [5.] * T]); w = np.ones((n, T), bool); w[0, 0] = False
    r = run(v, sv, .5, works=w, cap=2.); assert r["aborted"][0, 0] == 1 and r["tickets"][:, 0].sum() == 0 and abs(r["balance"][0] - (1 + r["income"][0])) < 1e-12 and r["tickets"][0, 1] == 1
