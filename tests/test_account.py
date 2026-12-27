import numpy as np, pytest
from alarmbudget.account import run

@pytest.mark.parametrize("kind", ["noise", "stuck", "flood", "silent", "gaps", "trend"])
@pytest.mark.parametrize("n,beta", [(21, .5), (4, .5), (6, 2.)])
def test_two_sided_bound_in_every_window(kind, n, beta):
    r = np.random.default_rng(1); T = 700; ev = r.normal(size=(n, T)); sv = np.ones((n, T), bool)
    if kind == "stuck": ev[0] = 1e9
    if kind == "flood": ev[:, 300:] += 1e6
    if kind == "silent": ev[:] = 0.
    if kind == "trend": ev += np.arange(T) * -.1
    if kind == "gaps": sv = r.random((n, T)) < .6; ev[~sv] = np.nan
    x = run(ev, sv, beta); g = x["tickets"].sum(0) - x["income"]; c = np.r_[0, g.cumsum()]
    up = max(c[j] - c[:j + 1].min() for j in range(T + 1)); dn = max(c[:j + 1].max() - c[j] for j in range(T + 1))
    assert up <= x["C"] + 1e-9                                                            # holds for every sequence
    if not x["blocked"].any(): assert dn <= x["C"] + 1e-9                                 # needs an eligible turbine when the account is full
    elif kind != "gaps": raise AssertionError("account stayed full although turbines were eligible")

def test_causal_and_prefers_strong_evidence():
    r = np.random.default_rng(2); ev = r.normal(size=(10, 500)); sv = np.ones(ev.shape, bool); a = run(ev, sv)["tickets"]; e2 = ev.copy(); e2[:, 300:] += r.normal(size=(10, 200)) * 9
    assert (run(e2, sv)["tickets"][:, :300] == a[:, :300]).all()
    assert ev[a > 0].mean() > 1.5
