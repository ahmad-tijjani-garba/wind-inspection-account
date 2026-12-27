import numpy as np, pytest
from alarmbudget.detectors import make
from alarmbudget.account import run

def test_watching_the_loss_does_not_change_the_training():
    pytest.importorskip("torch"); X = np.random.default_rng(0).normal(size=(3000, 8)).astype("float32")
    for d in ("convae", "maskedae"):
        a = make(d + "_e2").fit(X, 3); b = make(d + "_e2"); b.watch = X[:500]; b.fit(X, 3)
        assert np.array_equal(a.score(X[:200]), b.score(X[:200])) and len(b.log) == 2 and b.epochs == 2 and make(d).epochs == 8

def test_refund_of_an_aborted_trip_can_lose_credit():
    """One eligible turbine is planned every day and always aborted without charge: credit is lost although a turbine is eligible."""
    n, T = 3, 200; ev = np.full((n, T), np.nan); ev[0] = 1.; r = run(ev, np.ones((n, T), bool), works=np.zeros((n, T), bool), start=0)
    lost = r["income"].sum() - (r["balance"][-1] - r["C"] / 2); assert r["aborted"].sum() > 100 and r["tickets"].sum() == 0 and lost > 1

def test_accounting_identity_with_charge():
    g = np.random.default_rng(1); n, T = 6, 600; ev, w = g.normal(size=(n, T)), g.random((n, T)) > .3
    for a in (0., .5, 1.):
        r = run(ev, np.ones((n, T), bool), works=w, abort=a, crew=1); I, N, B, C = r["income"].sum(), r["tickets"].sum(), r["aborted"].sum(), r["C"]; lost = I - N - a * B - (r["balance"][-1] - C / 2); assert lost > -1e-9 and max(0, I - C - lost) - 1e-9 <= N + a * B <= I + C + 1e-9
