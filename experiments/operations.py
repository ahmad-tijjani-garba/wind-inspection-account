"""L7: the frozen account under working conditions.  python -m experiments.operations ROOT kelmarsh|penmanshiel DET | sum"""
from experiments.robust import *
CASES = {"none": "", "late data": "a", "weekdays": "b", "wind limit": "c", "two visits a day": "d", "all": "abcd"}

def limits(root, farm, n, T):
    """(weekday mask by day, turbine-days with mean 08-16 h wind <= 12 m/s)."""
    from experiments.confirm import farm as load
    idx, D, *_ = load(root, farm); days = idx[:T * 144:144]; W = np.stack([d["Wind speed (m/s)"].to_numpy()[:T * 144].reshape(T, 144)[:, 48:96] for d in D])
    return np.asarray(days.dayofweek < 5), np.nan_to_num(np.nanmean(W, 2), nan=99.) <= 12

def main(root, farm, det):
    S, tr, sv, W0, e0, e1 = frame(root, farm, det); n, T = sv.shape; wd, calm = limits(root, farm, n, T); rows = []
    for rep in range(2):
        fl = place(tr, e0, e1, np.random.default_rng(rep)); X = S.copy()
        for i, a, z in fl: X[i, a:z] *= shape("ramp", 1.5, None)
        v = np.where(sv, evidence(X, W0), np.nan)
        for nm, c in CASES.items():
            u = np.c_[np.full((n, 1), np.nan), v[:, :-1]] if "a" in c else v; acc = np.ones((n, T), bool)
            if "b" in c: acc &= wd
            if "c" in c: acc &= calm
            r = run(u, sv, BETA, 1., start=W0 * 7, access=acc, crew=2 if "d" in c else None); m = met(r["tickets"], sv, e0, e1, fl); assert m["excess"] <= r["C"] + 1e-6 and not (r["tickets"].astype(bool) & ~acc).any()
            rows.append(dict(farm=farm, det=det, rep=rep, case=nm, C=r["C"], open_days=acc[:, e0 * 7:e1 * 7].mean(), busiest_day=int(r["tickets"].sum(0).max()), visits_per_catch=m["inspections"] / max(1, m["recall"] * len(fl)), **m))
    pd.DataFrame(rows).to_csv(f"results/ops_{farm}_{det}.csv", index=False); print("ALLDONE", farm, det)

if __name__ == "__main__":
    if sys.argv[1] == "sum": d = pd.concat(map(pd.read_csv, glob.glob("results/ops_*.csv"))); print(d.groupby(["farm", "case"])[["recall", "load", "low3m", "worst3m", "excess", "open_days", "busiest_day", "visits_per_catch"]].mean().round(3).to_string())
    else: main(*sys.argv[1:4])
