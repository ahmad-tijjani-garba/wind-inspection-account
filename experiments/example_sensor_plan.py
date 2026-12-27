"""Real visit list from raw temperatures, no detector: Penmanshiel, weekdays, two visits a day.  python -m experiments.example_sensor_plan ROOT"""
import sys, pickle
from experiments.confirm import *
from alarmbudget.plan import plan_sensors
root = sys.argv[1]; idx, D, _, tgt, *_ = farm(root, "penmanshiel"); S = np.load(f"{root}/data/proc/score_penmanshiel_pca.npy"); N = [w for w in range(1, 16) if w != 3]; F = []
for i, x in enumerate(D): k = np.isfinite(S[i, :len(idx)]) & np.asarray(idx >= "2020-01-01"); y = x.loc[k, tgt].copy(); y.insert(0, "turbine", f"WT{N[i]:02d}"); y.insert(0, "time", idx[k]); F.append(y.reset_index(drop=True))
p, r = plan_sensors(pd.concat(F, ignore_index=True), ("2020-01-01", "2020-12-31"), .5, 1., 2, True); p.to_csv("results/example_sensor_plan_penmanshiel.csv", index=False)
print(len(p), "visits", r["income"].sum().round(1), "earned"); print(p.head(12).to_string()); print(p.turbine.value_counts().head(3), p.look_at.value_counts()); print({f: len(pickle.load(open(f"{root}/data/proc/sensorgap_{f}.pkl", "rb"))["ch"]) for f in ("penmanshiel", "towie", "kelmarsh", "edp")}); print("ALLDONE")
