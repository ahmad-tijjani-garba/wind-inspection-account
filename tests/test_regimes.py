"""A second, plain implementation of the account written from the steps in the paper (exact fractions, no arrays), the delayed-cost rule, and the helpers of experiments.regimes."""
from fractions import Fraction as Q
import numpy as np
from alarmbudget.account import run

def plain(e, service, works, crew, charge, beta, H=90, memory=180, rest=7):
    """e[i][c][d] with None = missing. Table 1 step by step; the income is an exact fraction."""
    n, m, T = len(e), len(e[0]), len(e[0][0]); C = max(Q(2), Q(beta) * n); A = C / 2; ref = [[(0., 0)] * m for _ in range(n)]; last = [None] * n; hist, visits, balance, tried = [], [], [], []
    for d in range(T):
        y = Q(beta) * sum(service[i][d] for i in range(n)) / Q("30.4375"); A = min(C, A + y); dep = {}
        for i in range(n):
            z = [(e[i][c][d] - ref[i][c][0] * 2. ** (-(d - ref[i][c][1]) / H), -c) for c in range(m) if e[i][c][d] is not None]
            if z: dep[i] = max(z)
        past = sorted(x for dd, x in hist if dd >= d - memory); order = sorted((i for i in dep if service[i][d] and (last[i] is None or d - last[i] >= rest)), key=lambda i: (-dep[i][0], i)); plan = []
        for i in order:
            if A < 1 or len(plan) >= crew: break
            if A <= C - max(y, Q(beta) / Q("30.4375")) and past:
                phi = A / C; share = min(Q(1), Q(beta) / Q("30.4375") * phi / (1 - phi))
                if dep[i][0] < past[min(len(past) - 1, int((1 - share) * len(past)))]: break
            plan.append(i); A -= 1
        for i in plan:
            tried.append((d, i))
            if works[i][d]:
                visits.append((d, i, -dep[i][1])); last[i] = d
                for c in range(m):
                    if e[i][c][d] is not None: ref[i][c] = (max(0., e[i][c][d]), d)
            else: A += 1 - Q(charge)
        hist += [(d, dep[i][0]) for i in dep]; balance.append(A)
    return visits, tried, balance, C

def test_second_implementation_agrees():
    for seed in range(12):
        g = np.random.default_rng(seed); n, m, T = int(g.integers(3, 7)), int(g.integers(1, 5)), 320; a = np.cumsum(g.normal(size=(n, m, T)), 2) * .3 + g.normal(size=(n, m, T)); a[g.random((n, m, T)) < .1] = np.nan; sv = g.random((n, T)) < .9; w = g.random((n, T)) < .8; charge = (0, 1)[seed % 2]; crew = 1 + seed % 3; beta = (.5, 1., 3.)[seed % 3]
        r = run(a, sv, beta, 1., learn=("max", 90., 0.), works=w, crew=crew, abort=charge); v, t, b, C = plain([[[None if np.isnan(x) else float(x) for x in c] for c in i] for i in a], sv.tolist(), w.tolist(), crew, charge, beta)
        assert float(C) == r["C"] and {(d, i) for d, i, _ in v} == {(d, i) for i, d in zip(*np.nonzero(r["tickets"]))} and all(r["why"][i, d] == c for d, i, c in v) and len(t) == r["tickets"].sum() + r["aborted"].sum()
        assert np.allclose([float(x) for x in b], r["balance"], atol=1e-9) and len(v) > 5

def test_delayed_costs_stay_within_income_reserve_and_overruns():
    """Plans reserved, true costs up to delta higher and settled later, refunds only on the day of authorisation: the cost by day of authorisation is bounded, gross plans are not."""
    g = np.random.default_rng(3); worst_gross = -9.
    for _ in range(300):
        C, A, q, delta, T = 3., 1.5, int(g.integers(1, 4)), float(g.random()), 80; y = g.random(T) * .5; cost, gross = np.zeros(T), np.zeros(T); open_ = []
        for d in range(T):
            for o in [o for o in open_ if o[0] <= d]: A -= o[1]; open_.remove(o)
            A = min(C, A + y[d])
            for _ in range(5):
                p = .2 + float(g.random())
                if A < p or len(open_) >= q: break
                A -= p; gross[d] += p
                if g.random() < .5: k = float(g.random()) * (p + delta); A += p - k if k <= p else 0; cost[d] += k; open_ += [(d + 1, k - p)] if k > p else []       # cost known the same day
                else: o = float(g.random()) * delta; cost[d] += p + o; open_.append((d + 1 + int(g.integers(0, 9)), o))
            assert A <= C + 1e-9
        for a in range(T):
            I = np.cumsum(y[a:]); assert (np.cumsum(cost[a:]) <= I + C + q * delta + 1e-9).all(); worst_gross = max(worst_gross, (np.cumsum(gross[a:]) - I - C).max())
    assert worst_gross > 0

def test_shift_and_days():
    import pandas as pd
    from experiments.regimes import shift, DAY, GROUP, merged_day
    h = pd.DataFrame(dict(turbine=[0, 0, 1, 1, 2, 2], hit=[1, 0, 1, 0, 1, 0])); a = pd.Series([True, False] * 3); assert shift(h, a, ~a)[:3] == (100., 100., 100.) and DAY("2016-01-02") == 1 and len(GROUP) == 14
    S = np.tile(np.arange(4.)[:, None], (1, 288)); ok = np.ones_like(S, bool); assert np.allclose(merged_day(S, ok, True)[:, 0], np.arange(4) - 1.5) and np.allclose(merged_day(S, ok, False)[:, 0], np.arange(4))
