import numpy as np, pandas as pd
from alarmbudget.plan import plan_sensors, evidence_sensors
B = ("2023-01-01", "2023-05-31")
def table():
    g = np.random.default_rng(0); t = pd.date_range("2023-01-01", "2023-08-31 23:50", freq="10min"); day = (t - t[0]).days.to_numpy(); amb = 10 * np.sin(day / 60); F = []
    for k in range(6): F.append(pd.DataFrame({"time": t, "turbine": f"T{k}", **{f"s{j}": 40 + 3 * j + k + amb + g.normal(0, .3, day.max() + 1)[day] + g.normal(0, .5, len(t)) for j in range(4)}}))
    d = pd.concat(F, ignore_index=True); m = (d.turbine == "T2") & (d.time >= "2023-07-10"); d.loc[m, "s1"] += np.minimum((d.time[m] - pd.Timestamp("2023-07-10")).dt.days / 14, 1) * 5; return d
def test_names_turbine_and_sensor():
    p, r = plan_sensors(table(), B); q = p[(pd.to_datetime(p.day) >= "2023-07-10") & (p.turbine == "T2")]; assert len(q) and q.look_at.iloc[0] == "s1" and pd.to_datetime(q.day.iloc[0]) <= pd.Timestamp("2023-07-24")
    c = np.r_[0, (r["tickets"].sum(0) - r["income"]).cumsum()]; assert (c - np.minimum.accumulate(c)).max() <= r["C"] + 1e-9
def test_same_evidence_as_the_experiments():
    from experiments.sensors import daily_gap, smooth3
    d = table(); X = np.stack([[d[d.turbine == f"T{k}"][f"s{j}"].to_numpy("float32") for j in range(4)] for k in range(6)]); G = np.stack([daily_gap(X[:, j], np.isfinite(X[:, j])) for j in range(4)], 1); b = slice(0, 151)
    z = smooth3((G - np.nanmedian(G[:, :, b], 2, keepdims=True)) / (np.nanstd(G[:, :, b], 2, keepdims=True) + .05), 7); assert np.allclose(evidence_sensors(d, B)[0], z, atol=2e-3)
