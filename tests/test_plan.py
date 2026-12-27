import numpy as np, pandas as pd
from alarmbudget.account import run
from alarmbudget.plan import plan

def table(bad=None):
    g = np.random.default_rng(0); t = pd.date_range("2023-01-01", "2023-08-31 23:50", freq="10min"); F = []
    for k in range(8):
        s = np.exp(g.normal(0, .1, len(t)) + .1 * k)
        if k == bad: s[t >= "2023-07-10"] *= 2
        F.append(pd.DataFrame(dict(time=t, turbine=f"T{k}", score=s)))
    return pd.concat(F)

def test_plan_sends_crew_to_the_turbine_that_departs():
    p, r = plan(table(bad=3), ("2023-01-01", "2023-05-31")); q = p[pd.to_datetime(p.day) >= "2023-07-10"]
    assert (q.turbine == "T3").any() and pd.to_datetime(q[q.turbine == "T3"].day).min() <= pd.Timestamp("2023-07-17") and pd.to_datetime(p.day).min() >= pd.Timestamp("2023-06-01")
    x = r["tickets"].sum(0) - r["income"]; c = np.r_[0, x.cumsum()]; assert (c - np.minimum.accumulate(c)).max() <= r["C"] + 1e-9

def test_plan_respects_weekdays_and_crew():
    p, _ = plan(table(), ("2023-01-01", "2023-05-31"), budget=4, crew=1, weekdays=True); d = pd.to_datetime(p.day); assert len(p) > 10 and (d.dt.dayofweek < 5).all() and d.value_counts().max() == 1

def test_limits_keep_the_bound_and_default_is_unchanged():
    g = np.random.default_rng(1); e = g.normal(size=(6, 900)); sv = np.ones((6, 900), bool); a = run(e, sv); b = run(e, sv, access=sv, crew=99); assert (a["tickets"] == b["tickets"]).all()
    acc = g.random((6, 900)) < .4; r = run(e, sv, access=acc, crew=1); assert not (r["tickets"].astype(bool) & ~acc).any() and r["tickets"].sum(0).max() <= 1
    c = np.r_[0, (r["tickets"].sum(0) - r["income"]).cumsum()]; assert (c - np.minimum.accumulate(c)).max() <= r["C"] + 1e-9

def test_learning_spreads_visits():
    """A lasting, moderate departure (about 2-3 sd of day-to-day variation). A departure of 10 sd or more still draws weekly visits: the reference fades by 5 % a week."""
    d = table(); g = np.random.default_rng(1); day = pd.to_datetime(d.time).dt.floor("D"); w = {k: np.exp(g.normal(0, .12)) for k in set(zip(d.turbine, day))}
    d["score"] = d.score.to_numpy() * np.array([w[k] for k in zip(d.turbine, day)]) * np.where((d.turbine == "T0").to_numpy() & (day > "2023-06-01").to_numpy(), 1.4, 1.)
    b = ("2023-01-01", "2023-05-31"); a, _ = plan(d, b, budget=1, learn=None); c, _ = plan(d, b, budget=1); assert (c.turbine == "T0").sum() < .8 * (a.turbine == "T0").sum()

def test_command_line_writes_the_list_for_scores_and_for_sensors(tmp_path):
    import subprocess, sys
    d = table(bad=3).iloc[::3]; g = np.random.default_rng(2)
    for name, x in (("scores", d), ("sensors", d.drop(columns="score").assign(bearing_temp=60 + g.normal(size=len(d)), oil_temp=50 + g.normal(size=len(d))))):
        f, o = tmp_path / f"{name}.csv", tmp_path / f"{name}_plan.csv"; x.to_csv(f, index=False)
        subprocess.run([sys.executable, "-m", "alarmbudget.plan", str(f), "--baseline", "2023-01-01", "2023-05-31", "--out", str(o)], check=True); p = pd.read_csv(o)
        assert len(p) > 0 and {"day", "turbine", "balance_left"} <= set(p.columns) and ("look_at" in p) == (name == "sensors")
