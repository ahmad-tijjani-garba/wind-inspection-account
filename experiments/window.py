"""Two audits on existing data and scores: which channels the exclusion rule drops when only the fitting and calibration years are used,
and how many inspections the randomised runs make within the test period.  python -m experiments.window channels ROOT | counts ROOT chrono|causal FARM KIND | sum"""
import contextlib, io
from experiments.scope import *

def channels(root):
    from experiments.confirm import farm as load
    from experiments.prep_kelmarsh import DRV, TMP
    rows = []
    for name, y0 in (("kelmarsh", 2017), ("penmanshiel", 2019)):
        idx, D, drv, tgt, *_ = load(root, name); C = [c for c in DRV + TMP if c in D[0]]; used = set(drv + tgt); yr = idx.year; on = [(x["Power (kW)"] > 20).to_numpy() for x in D]
        for c in C:
            m = {int(y): float(np.mean(np.concatenate([x[c].isna().to_numpy()[r & (yr == y)] for x, r in zip(D, on)]))) for y in range(y0, int(yr.max()) + 1)}
            rows.append(dict(farm=name, channel=c, used=c in used, early_drop=max(m[y0], m[y0 + 1]) >= .2, fit=m[y0], cal=m[y0 + 1], worst=max(m.values()), worst_year=max(m, key=m.get)))
        q = pd.DataFrame(rows); q = q[q.farm == name]; print(name, "dropped, all years:", sorted(q[~q.used].channel), "| dropped, fitting and calibration years only:", sorted(q[q.early_drop].channel))
        print(q[(~q.used) | q.early_drop].round(3).to_string())
    pd.DataFrame(rows).to_csv("results/window_channels.csv", index=False); print("ALLDONE channels")

def inside(root, how, farm, kind):
    """The draws of scope.counts, checked again against the stored outage counts, with the inspections split by period."""
    P = prepare(root, farm, "sensor" if how == "chrono" else kind); e0, e1 = P[4] * 7, P[5] * 7
    if how == "chrono": v, sv, start, F, l = outages(root, farm, "causal")
    else: _, _, sv, W0, _, _, r, fr = P; v, start, F, l = mask(lag(r), sv), W0 * 7, days(fr), REF
    n, T = sv.shape; W = fill(v); N = NC_[how]; g = np.random.default_rng([0, 11]); D = [(g.permutation(n), int(g.integers(EDGE, T - start - EDGE))) for _ in range(N)] if how == "chrono" else draws(n, T - start, N, 7)
    def go(x): k = run(x, sv, BETA, 1., start=start, learn=l)["tickets"]; return int(k[:, start:].sum()), int((seen_(k, F) > 0).sum()), int(k[:, e0:e1].sum())
    o = go(v); R = np.array([go(move(v, W, start, p, s)) for p, s in D]); old = pickle.load(open(f"results/scope_{how}_{farm}_{kind}.pkl", "rb"))
    assert tuple(old["real"]) == o[:2] and (np.asarray(old["null"]) == R[:, :2]).all(); print(how, farm, kind, "days", e0, e1, "start", start, "real", o, "test period", R[:, 2].min(), R[:, 2].mean().round(1), R[:, 2].max())
    pickle.dump(dict(real=o, null=R), open(f"results/window_{how}_{farm}_{kind}.pkl", "wb")); print("ALLDONE inside")

def total():
    rows = []; pool = {}
    for how, K in (("chrono", ("sensor",)), ("causal", KINDS)):
        for farm in ("penmanshiel", "towie", "kelmarsh", "edp"):
            for k in K:
                p = pickle.load(open(f"results/window_{how}_{farm}_{k}.pkl", "rb")); o, x = p["real"][2], p["null"][:, 2]; a = pool.setdefault((how, "sensor" if how == "chrono" else "detectors"), [0, 0]); a[0] += o; a[1] = a[1] + x
                rows.append(dict(check=how, farm=farm, kind=k, visits=o, lo=x.min(), mean=x.mean(), hi=x.max(), lo_pct=100 * (x.min() / o - 1), mean_pct=100 * (x.mean() / o - 1), hi_pct=100 * (x.max() / o - 1)))
    for (h, k), (o, x) in pool.items(): rows.append(dict(check=h, farm="all", kind=k, visits=o, lo=x.min(), mean=x.mean(), hi=x.max(), lo_pct=100 * (x.min() / o - 1), mean_pct=100 * (x.mean() / o - 1), hi_pct=100 * (x.max() / o - 1), corr=np.nan))
    d = pd.DataFrame(rows).drop(columns="corr"); d.to_csv("results/window_counts.csv", index=False); print(d.round(2).to_string()); print("ALLDONE sum")

if __name__ == "__main__": dict(channels=channels, counts=inside, sum=total)[sys.argv[1]](*sys.argv[2:])
