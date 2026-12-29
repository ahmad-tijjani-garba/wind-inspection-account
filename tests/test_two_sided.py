import numpy as np
from experiments.stress import both
from experiments.two_sided import right
from alarmbudget.account import run

def test_two_sided_finds_a_fall_and_names_its_sensor():
    g = np.random.default_rng(0); v = g.normal(size=(5, 3, 200)); v[2, 1, 150:164] -= 12; sv = np.ones((5, 200), bool); fl = [(2, 150 * 144, 164 * 144)]
    x, l = both(v, ("max", 90, 0.)); assert x.shape == (5, 6, 200) and (np.nanmax(x, 1) == np.abs(v).max(1)).all()
    r = run(x, sv, .5, 1., start=100, learn=l); assert r["tickets"][2, 150:164].any(); r["why"] = np.where(r["why"] < 0, -1, r["why"] % 3); assert right(r, fl, [1]) == [1.] and right(r, fl, [0]) == [0.]
    k, y = r["tickets"].sum(0), np.asarray(r["income"], float).ravel(); y = np.r_[np.zeros(len(k) - len(y)), y]; assert k.sum() > 0 and (k.cumsum() <= y.cumsum() + r["C"] + 1e-9).all()

def test_not_visited_has_no_name(): r = dict(tickets=np.zeros((1, 10), int), why=np.zeros((1, 10), int)); assert np.isnan(right(r, [(0, 0, 144 * 10)], [0])[0])
