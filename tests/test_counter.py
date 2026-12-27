import numpy as np
from alarmbudget.engine import Fleet, simulate, WEEK
from alarmbudget.policies import Static

def reference(anomaly, normal, thr, cmax):
    c, out = 0, []
    for a, n in zip(anomaly, normal):
        c = max(0, min(cmax, c + (0 if not n else 1 if a else -1))); out.append(c >= thr)
    return np.array(out)

def test_counter_matches_reference_on_random_data():
    r = np.random.default_rng(0); S = np.repeat(r.normal(size=(3, 2 * WEEK // 8)), 8, axis=1); S[r.random(S.shape) < .3] = np.nan; N = np.isfinite(S)
    for thr, cm in ((6, 12), (72, 78), (72, 1000)):
        x = simulate(Fleet(S, np.zeros(S.shape, np.int32)), Static(.1), 0, 0, counter=(thr, cm, N.astype(np.uint8)))["on"]
        for i in range(3): assert (x[i].astype(bool) == reference(S[i] > .1, N[i], thr, cm)).all()

def test_alarm_survives_a_stop_but_not_an_hour_of_normal_running():
    S = np.full((1, WEEK), np.nan); S[0, :20] = 5; S[0, 900:903] = 5; S[0, 903:] = 0; N = np.isfinite(S).astype(np.uint8)
    r = simulate(Fleet(S, np.zeros(S.shape, np.int32)), Static(1.), 0, 0, counter=(6, 12, N)); on = r["on"][0]
    assert on[5:909].all() and not on[909:].any() and not on[:5].any() and r["tk"].sum() == 1
