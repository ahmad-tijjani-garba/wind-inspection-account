import numpy as np
from experiments import messages as ms
def farm(n=10, C=20, T=500, p=.05, seed=0): g = np.random.default_rng(seed); return g.random((n, C, T)) < p, np.ones((n, T), bool)
def test_new_message_raises_its_turbine_and_is_named():
    X, sv = farm(); X[3, 7, 480:490] = True
    for r in ms.RULES_M.values():
        ev, top = ms.evidence_m(X, sv, *r)
        if r[1] == "days": assert ev[:, 489].argmax() == 3 and top[3, 489] == 7
def test_farm_wide_burst_is_discounted():
    X, sv = farm(); A = X.copy(); A[:, 7, 480:490] = True; B = X.copy(); B[3, 7, 480:490] = True
    assert ms.evidence_m(A, sv, 7, "days", "both")[0][3, 489] < ms.evidence_m(B, sv, 7, "days", "both")[0][3, 489] - 2
def test_no_look_ahead():
    X, sv = farm(); Y = X.copy(); Y[:, :, 400:] = ~Y[:, :, 400:]
    for r in ms.RULES_M.values(): a, b = ms.evidence_m(X, sv, *r)[0], ms.evidence_m(Y, sv, *r)[0]; assert np.array_equal(a[:, 1:401], b[:, 1:401]) and not np.array_equal(a[:, 401], b[:, 401])
def test_lift_zero_without_signal_and_for_a_constantly_odd_turbine():
    g = np.random.default_rng(1); sv = np.ones((8, 600), bool); ev = g.normal(size=(8, 600)); ev[2] += 50; F = [(2, 0, d * 144) for d in range(100, 600, 60)]; o, nl = ms.lift(ms.pct(ev, sv), sv, sv, F); assert abs(o.lift).max() < 1e-9 and ms.pval(o, nl) > .5
def test_lift_finds_planted_signal():
    g = np.random.default_rng(2); sv = np.ones((8, 900), bool); ev = g.normal(size=(8, 900)); F = [(i, 0, (100 + 90 * i) * 144) for i in range(8)]; cl = sv.copy()
    for i, _, z in F: ev[i, z // 144 - 14:z // 144] += 2; cl[i, z // 144 - 14:z // 144] = False
    o, nl = ms.lift(ms.pct(ev, sv), sv, cl, F); assert o.lift.mean() > .25 and ms.pval(o, nl) < .01
def test_trail_excludes_today(): v = np.zeros((1, 20)); v[0, 10] = 1; t = ms.trail(v); assert t[0, 10] == 0 and t[0, 11] == 1 and t[0, 24 - 5] == 1
def test_normal_scores_are_centred_and_missing_is_neutral():
    g = np.random.default_rng(3); sv = np.ones((9, 50), bool); sv[0, 5] = False; z = ms.normal_score(g.normal(size=(9, 50)), sv); assert abs(z.mean(0)).max() < .05 and z[0, 5] == 0
