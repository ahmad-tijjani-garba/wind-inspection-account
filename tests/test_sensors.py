import numpy as np
from alarmbudget.account import run
L = [("max", 90., 0.), ("top2", 90., 0.), ("cusum", 90., 1.)]
def data(s=0, n=6, m=5, T=500):
    g = np.random.default_rng(s); v = g.normal(size=(n, m, T)); v[2, 3, 300:] += np.linspace(0, 12, 200).clip(0, 8); v[g.random(v.shape) < .05] = np.nan; return v, g.random((n, T)) < .95
def test_bound():
    for s in range(3):
        v, sv = data(s)
        for l in L: r = run(v, sv, 1., 1., learn=l); c = np.r_[0, (r["tickets"].sum(0) - r["income"]).cumsum()]; assert (c - np.minimum.accumulate(c)).max() <= r["C"] + 1e-9
def test_finds_and_names_the_sensor():
    v, sv = data()
    for l in L: r = run(v, sv, 1., learn=l); d = np.flatnonzero(r["tickets"][2, 330:433]) + 330; assert len(d) and np.bincount(r["why"][2, d], minlength=5).argmax() == 3   # while it is still rising; a constant level becomes the reference
def test_one_channel_equals_the_plain_account():
    v, sv = data(); x = v[:, 0]; a, b = run(x, sv, 1., start=200, learn=("ref", 90.)), run(x[:, None], sv, 1., start=200, learn=("max", 90., 0.)); assert a["tickets"][:, 390:].shape == b["tickets"][:, 390:].shape and abs(int(a["tickets"].sum()) - int(b["tickets"].sum())) <= 3
def test_no_future_used():
    v, sv = data(); w = v.copy(); w[:, :, 400:] += 5
    for l in L: assert np.array_equal(run(v, sv, 1., learn=l)["tickets"][:, :400], run(w, sv, 1., learn=l)["tickets"][:, :400])
def test_daily_gap():
    from experiments.sensors import daily_gap
    X = np.tile(np.array([10., 11, 12, 20])[:, None], (1, 288)).astype("float32"); ok = np.ones(X.shape, bool); assert np.allclose(daily_gap(X, ok)[:, 0], [-1.5, -.5, .5, 8.5]); ok[:2] = False; assert np.isnan(daily_gap(X, ok)).all()
