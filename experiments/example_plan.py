"""Real visit list for the paper: Penmanshiel, isolation forest, tool defaults plus weekdays and two visits a day.  python -m experiments.example_plan ROOT"""
import sys, numpy as np, pandas as pd
from alarmbudget.plan import plan
root = sys.argv[1]; S = np.load(f"{root}/data/proc/score_penmanshiel_iforest.npy"); idx = pd.date_range("2016-01-01", periods=S.shape[1], freq="10min"); k = idx >= "2020-01-01"; N = [w for w in range(1, 16) if w != 3]
d = pd.concat([pd.DataFrame(dict(time=idx[k], turbine=f"WT{N[i]:02d}", score=S[i, k])).dropna() for i in range(len(S))], ignore_index=True)
p, r = plan(d, ("2020-01-01", "2020-12-31"), .5, 1., 2, True); p.to_csv("results/example_plan_penmanshiel.csv", index=False)
print(len(p), "visits", r["income"].sum().round(1), "earned, capacity", r["C"]); print(p.head(12).to_string()); m = pd.to_datetime(p.day).dt.to_period("M").value_counts().sort_index(); print(m.describe(), m.to_dict()); print("ALLDONE")
