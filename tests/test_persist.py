import numpy as np
from experiments.persist import fill, move, draws, check, pv

def world(seed=0, n=8, T=700, start=200):
    g = np.random.default_rng(seed); z = g.normal(size=(n, T)); v = np.stack([np.convolve(x, np.ones(20) / 20, "same") for x in z]); v[2, 300:320] = np.nan; v[5, :40] = np.nan; return v, np.ones((n, T), bool), start, g

def test_move_keeps_gaps_and_values():
    v, sv, s, _ = world(); F = fill(v); p = np.roll(np.arange(8), 3); m = move(v, F, s, p, 111)
    assert (np.isfinite(m) == np.isfinite(v)).all()
    assert m[0, s] == F[p[0], s + 111] and m[0, 699] == F[p[0], s + 110] and m[0, 10] == F[p[0], 10]

def test_move_keeps_sensors_together():
    v = np.random.default_rng(1).normal(size=(5, 3, 300)); m = move(v, fill(v), 100, np.arange(5)[::-1], 50)
    assert np.allclose(m[0, :, 100], v[4, :, 150])

def test_draws_are_shared_and_away_from_the_ends():
    a, b = draws(6, 400, 50, 7), draws(6, 400, 50, 7)
    assert all((p == q).all() and k == l for (p, k), (q, l) in zip(a, b)) and all(30 <= k < 370 for _, k in a)

def test_finds_signal_and_not_noise():
    ps, qs = [], []
    for seed in range(12):
        v, sv, s, g = world(seed); F = [(int(i), int(d - 14) * 144, int(d) * 144) for i, d in zip(g.integers(0, 8, 12), g.integers(s + 20, 700, 12))]
        ps.append(pv(*[(o, x["moved"]) for o, x, _ in [check(v, sv, s, F, ("ref", 90), 40, ("moved",))]][0])); w = v.copy()
        for i, a, z in F: w[i, a // 144:z // 144] += np.linspace(0, 3, 14)
        qs.append(pv(*[(o, x["moved"]) for o, x, _ in [check(w, sv, s, F, ("ref", 90), 40, ("moved",))]][0]))
    assert np.mean(np.array(ps) < .05) <= .25 and np.mean(np.array(qs) < .05) >= .9
