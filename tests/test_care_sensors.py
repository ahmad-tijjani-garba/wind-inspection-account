import numpy as np, pandas as pd
from types import SimpleNamespace as NS
from experiments import care_sensors as cs

def fleet(warm=0., years=0):
    g = np.random.default_rng(0); T = 400 * 144; t0 = pd.Timestamp("2022-01-01"); farm = 10 * np.sin(np.arange(T) / 144 / 58) + np.repeat(g.normal(0, 2, 400), 144); C = {}
    for i in range(5):
        X = (40 + farm[:, None] + g.normal(0, 1, (T, 3))).astype("float32"); p0 = t0 + pd.Timedelta(days=370)
        if i == 0: X[375 * 144:, 1] += warm
        off = pd.DateOffset(years=years if i == 0 else 0); t = pd.date_range(t0, periods=T, freq="10min") + off
        C[i] = dict(ev=NS(event_label="anomaly" if i == 0 else "normal", event_description="x"), asset=i, t=t, X=X, self=X, p0=p0 + off, win=(p0 + off, t[-1]))
    return C, {i: [(j, years * ((i == 0) - (j == 0))) for j in range(5) if j != i] for i in range(5)}

def test_peers_cancel_shared_weather_and_name_the_sensor():
    for y in (0, 1):
        C, N = fleet(3., y); d, E = cs.score_cases(C, N, "peers"); assert d.score[0] > .85 and d.top[0] == 1 and d.score[1:].between(.1, .9).all()
        assert E[0].loc[15:].min() > 10

def test_no_warning_is_not_flagged():
    C, N = fleet(0.); assert cs.score_cases(C, N, "peers")[0].score.between(.1, .9).all()

def test_too_few_peers_gives_no_score():
    C, N = fleet(3.); N[0] = N[0][:1]; assert np.isnan(cs.score_cases(C, N, "peers")[0].score[0])

def test_auc_and_permutation():
    s = np.r_[np.arange(10.), np.arange(10.) + 100]; y = np.arange(20) >= 10; assert cs.auc(s, y) == 1 and cs.auc(np.ones(20), y) == .5
    r = cs.summary(pd.DataFrame(dict(score=s, fault=y, asset=np.arange(20))), n=500); assert r["p"] < .01

def test_visits_wait_a_week(): assert cs.visits(pd.Series(1., range(15)), .5) == [0, 7, 14]
