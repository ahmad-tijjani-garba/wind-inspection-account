"""Simulated example input for the planning tool: eight turbines, 2023; turbine T3 starts to depart on 10 July."""
import os, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); g = np.random.default_rng(0); t = pd.date_range("2023-01-01", "2023-08-31 23:50", freq="10min"); A, B = [], []
day = (t - t[0]).days.to_numpy(); season = 10 * np.sin(2 * np.pi * (day - 100) / 365); late = np.clip(day - 190, 0, 14) / 14
for k in range(8):
    x = dict(time=t, turbine=f"T{k}"); up = late * (k == 3)
    A.append(pd.DataFrame(dict(**x, score=(np.exp(g.normal(0, .1, len(t)) + .1 * k) * (1 + up)).round(4))))
    B.append(pd.DataFrame(dict(**x, gearbox_oil=(55 + season + g.normal(0, 1, len(t))).round(2), front_bearing=(60 + season + k * .5 + g.normal(0, 1, len(t)) + 6 * up).round(2))))
pd.concat(A).to_csv(f"{H}/scores.csv", index=False); pd.concat(B).to_csv(f"{H}/temperatures.csv", index=False); print("written: examples/scores.csv, examples/temperatures.csv")
