import numpy as np
from alarmbudget.account import run
from experiments.stress import visits, season, change, sham, PRICE, LD14
G = np.random.default_rng(1)

def test_attempts_stay_within_the_bound_when_aborted_visits_are_charged():
    n, T = 8, 600; sv = G.random((n, T)) < .95; w = G.random((n, T)) < .6
    for ev in (G.normal(size=(n, T)), G.normal(size=(n, 3, T))):
        l = ("ref", 90.) if ev.ndim == 2 else ("max", 90., 0.); r = run(ev, sv, 2., learn=l, works=w, abort=1.); a = r["tickets"].sum(0) + r["aborted"].sum(0); x = np.cumsum(np.r_[0, a - r["income"]])
        assert r["aborted"].sum() > 20 and not (r["tickets"] & r["aborted"]).any() and max(x[j:].max() - x[j] for j in range(T)) <= r["C"] + 1e-9 and r["balance"].min() >= -1e-9

def test_defaults_are_unchanged_and_prices_agree_at_half_balance():
    n, T = 6, 400; sv = np.ones((n, T), bool); ev = G.normal(size=(n, 2, T)); l = ("max", 90., 0.); a = run(ev, sv, learn=l); b = run(ev, sv, learn=l, price=lambda u, r: r * u / max(1 - u, 1e-9)); assert (a["tickets"] == b["tickets"]).all()
    for k in ("linear", "quadratic", "logistic", "constant"): assert abs(PRICE[k](.5, .0164) - .0164) < 1e-9
    assert run(ev, sv, learn=l, floor=99.)["tickets"].sum() == 0

def test_visits_counts_a_window():
    k = np.zeros((3, 20), np.uint8); k[1, [4, 9, 10]] = 1; assert visits(k, np.array([[1, 4, 10], [1, 5, 9], [0, 0, 20]])).tolist() == [2, 0, 0]

def test_season_and_sham():
    g = np.random.default_rng(0); s = [season(2000, g) for _ in range(300)]; assert all(min(abs(x - y * 365.25) for y in range(1, 6)) <= 31 and 30 <= x <= 1970 for x in s) and season(300, g) == 0
    x = sham(np.array([[2, 0, 14], [5, 3, 17]]), 8, 100, 400, 50, 0); assert x.shape == (2, 50, 2, 3) and (x[1, :, :, 0] == [2, 5]).all() and x[..., 1].min() >= 100 and x[..., 2].max() <= 400

def test_changes():
    b = G.normal(size=LD14).astype("float32"); r = np.full(LD14, .5); assert np.allclose(change("with load", 6, b, r), change("one", 3, b, r)) and np.allclose(change("falling", 6, b, r), -change("one", 6, b, r)) and np.allclose(b + change("stuck", 0, b, r), b[0], atol=1e-5) and change("on and off", 6, b, r)[288:576].max() == 0
