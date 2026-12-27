import numpy as np
from experiments.seeds_sensor import producing, worst, busiest
from alarmbudget.account import run
def test_proof_of_operation_uses_only_the_past():
    W = np.zeros((1, 144 * 6)); W[0, 144 * 2 + 5] = 9.; W[0, 0] = np.nan
    assert producing(W, 24).tolist() == [[False, False, False, True, False, False]] and producing(W, 48).tolist() == [[False, False, False, True, True, False]]
def test_worst_window(): g = np.random.default_rng(0); x = g.normal(size=60); assert np.isclose(worst(x), max(0, max(x[a:b].sum() for a in range(60) for b in range(a + 1, 61)))); assert busiest(np.ones(200), np.full(200, .5)) == 2
def test_visits_stay_within_true_income_reserve_and_error():
    g = np.random.default_rng(1); n, T = 8, 900; true = g.random((n, T)) < .8; book = true | (g.random((n, T)) < .3); r = run(g.normal(size=(n, 3, T)), book, 1., learn=("max", 90., 0.)); y = true.sum(0) / 30.4375; e = r["income"] - y
    assert worst(r["tickets"].sum(0) - y) <= r["C"] + worst(e) + 1e-9
