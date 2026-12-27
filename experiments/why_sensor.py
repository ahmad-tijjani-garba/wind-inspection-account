"""Exploratory: how much does a warming sensor raise the score, by channel?  python -m experiments.why_sensor ROOT   (existing files)"""
from experiments.robust import *
root = sys.argv[1]; R = []
for det in ("pca", "iforest", "lgbm", "convae", "maskedae"):
    S, tr, sv, W0, e0, e1 = frame(root, "penmanshiel", det); O = np.load(f"{root}/data/proc/sensor_penmanshiel_{det}.npz"); h = pd.read_csv(f"results/robhit_sensor_penmanshiel_{det}.csv")
    for rep in range(2):
        fl = O[f"fl{rep}"]; ch = O[f"ch{rep}"]
        for d in DT:
            W = O[f"w{rep}_{d:g}"]; g = h[(h.rep == rep) & (h.dT == d)]
            for q, (i, a, z) in enumerate(fl):
                b = slice(12 * 144, 14 * 144); f = np.nanquantile(W[q][b], .9) / np.nanquantile(S[i, a:z][b], .9) if np.isfinite(W[q][b]).any() else np.nan
                R.append(dict(det=det, ch=str(ch[q]), dT=d, factor=f, **{p: int(g[(g.policy == p) & (g.warning == q)].hit.iloc[0]) for p in ("account", "ticket", "rolling", "weekly")}))
r = pd.DataFrame(R); r.to_csv("results/why_sensor.csv", index=False)
print(r.groupby(["det", "dT"]).factor.quantile([.25, .5, .75]).unstack().round(2).to_string()); print(r[r.dT == 10].groupby("ch").agg(n=("factor", "size"), factor=("factor", "median"), account=("account", "mean"), ticket=("ticket", "mean"), rolling=("rolling", "mean"), weekly=("weekly", "mean")).round(2).sort_values("factor").to_string())
print(r.groupby(pd.cut(r.factor, [0, 1.05, 1.1, 1.25, 1.5, 2, 99])).agg(n=("factor", "size"), account=("account", "mean"), ticket=("ticket", "mean"), rolling=("rolling", "mean"), weekly=("weekly", "mean")).round(2).to_string()); print("ALLDONE")
