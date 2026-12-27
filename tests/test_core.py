import numpy as np, pytest
from alarmbudget import Fleet, simulate, WEEK
from alarmbudget.engine import static_counts
from alarmbudget.policies import *
from alarmbudget.synth import fleet
from alarmbudget.ltt import hb_pvalue

def const(v, n=2, w=30): return Fleet(np.full((n, w * WEEK), float(v)), np.zeros((n, w * WEEK), np.int32))

def test_k_of_m_and_reraise():
    s = np.zeros((1, 3 * WEEK)); s[0, 100:104] = 1; s[0, 500:1700] = 1
    r = simulate(Fleet(s, np.zeros_like(s, np.int32)), Static(.5), 4, 6)
    assert r["events"].sum() == 2          # two alarm starts
    assert r["tickets"].tolist() == [1, 1, 0]   # second start suppressed, then re-raised

def test_static_counts_match_engine():
    f = fleet(1, n=4, weeks=20, n_faults=4)
    for g, c in zip([1.5, 2.2], static_counts(f, [1.5, 2.2], 12, 18)):
        np.testing.assert_allclose(c.mean(0), simulate(f, Static(g), 12, 18)["tickets"])

def test_proposed_locks_into_permanent_alarm():
    p = Proposed(1.0, .5, .5); r = simulate(const(5.), p, 12, 18)
    assert r["events"].mean() < .5 / 4      # its own guarantee is met ...
    assert r["alarm_time"] > .99 and p.tau < 1.0   # ... in permanent alarm, tau still falling

@pytest.mark.parametrize("kind", ["const", "random", "adversary", "drift"])
@pytest.mark.parametrize("label_rate", [0., 1.])
@pytest.mark.parametrize("P", [Ledger, Tracker])
def test_bound_every_window_without_late_refunds(kind, label_rate, P):
    b, cap = .5 * B_PER_MONTH, .5
    rng = np.random.default_rng(3)
    if kind == "const": f = const(1e9, 5, 60)
    elif kind == "random": f = Fleet(rng.pareto(.3, (5, 60 * WEEK)), np.zeros((5, 60 * WEEK), np.int32))
    elif kind == "adversary":
        s = np.zeros((5, 60 * WEEK)); s[:, ::1] = np.repeat(rng.choice([0, 1e30], (5, 60 * 7)), 144, 1); f = Fleet(s, np.zeros(s.shape, np.int32))
    else: f = fleet(5, n=5, weeks=60, drift=5., drift_week=30, n_faults=5)
    x = simulate(f, P(Static(1.), .5, cap=cap), 12, 18, label_rate=label_rate)["tickets"]
    c = np.r_[0, np.cumsum(x - b)]
    assert max((c[j] - c[:j + 1].min()) for j in range(len(c))) <= cap + 1 + 1e-9

def test_policies_are_causal():
    f = fleet(2, n=4, weeks=40, n_faults=5); g = Fleet(f.scores.copy(), f.truth, f.faults)
    g.scores[:, 30 * WEEK:] *= 9
    grid = np.geomspace(.5, 20, 40)
    r = [simulate(q, Ledger(Rolling(static_counts(q, grid, 12, 18), grid, .5), .5), 12, 18)["tau"] for q in (f, g)]
    np.testing.assert_array_equal(r[0][:31], r[1][:31])

def test_hb(): assert hb_pvalue(0, 20, .125) == pytest.approx(.875**20, rel=1e-6)

def test_repaired_escapes_permanent_alarm():
    """Bounded scores, no cap: threshold climbs past the scores instead of falling away."""
    p = Tracker(Static(1.), .5, 1., np.inf, np.inf); r = simulate(const(5., w=60), p, 12, 18)
    assert r["tickets"].mean() < 1.5 * .5 * B_PER_MONTH and r["alarm_time"] < .2

def test_window_bound_needs_the_refund_term():
    """Refunds for tickets raised before a window can push its false tickets over bV + cap + M; adding them restores the bound."""
    b, cap, worst, worst_fixed, worst_start = .5 * B_PER_MONTH, .9, -9., -9., -9.
    for seed in range(4000):
        r = np.random.default_rng(seed); L = Ledger(Static(1.), .5, cap=cap); F, late, due = [], [], {}; p, q = r.random(2)
        for w in range(40):
            tk = int(np.isfinite(L.threshold(w)) and r.random() < p); true = tk and r.random() < q
            if true: due.setdefault(w + r.integers(1, 3), []).append(w)
            back = due.get(w, []); F.append(tk - true); late.append(back); L.update(w, tickets=tk, refunds=len(back))
        for a in range(40):
            for e in range(a, min(40, a + 12)):
                x = sum(F[a:e + 1]) - b * (e - a + 1) - cap - 1; pre = sum(s < a for v in late[a:e + 1] for s in v)
                worst, worst_fixed = max(worst, x), max(worst_fixed, x - pre)
                if a == 0: worst_start = max(worst_start, x)
    assert worst > 0 and worst_fixed <= 1e-9 and worst_start <= 1e-9
