"""Fairness check: the visit rule on a weekly threshold.  python -m experiments.learn_fair ROOT FARM DET | sum"""
from experiments.learn import *
def weekly_ref(raw, target, eta, d0w, H=90.):
    n, T = raw.shape; out = np.zeros((n, T), np.uint8); last = np.full(n, -99); th = np.nanquantile(raw[:, :d0w * 7], .99); w = 0.; ref = np.zeros(n)
    for d in range(d0w * 7, T):
        ref *= .5 ** (1 / H); hit = (raw[:, d] - ref > th) & (d - last >= 7); out[hit, d] = 1; last[hit] = d; ref[hit] = np.maximum(0, raw[hit, d]); w += hit.sum() / n
        if d % 7 == 6: th += eta * (w - target); w = 0.
    return out
def main(root, farm, det):
    S, tr, sv, W0, e0, e1 = frame(root, farm, det); H, M = [], []; cnt = lambda k: int(k[:, e0 * 7:e1 * 7].sum()); O = np.load(f"{root}/data/proc/sensor_{farm}_{det}.npz") if farm == "penmanshiel" else None
    for rep in range(2):
        fl = place(tr, e0, e1, np.random.default_rng(rep))
        for test, xs in (("score", FS[1:]), ("sensor", DT if O is not None else ())):
            for f in xs:
                X = S.copy()
                for q, (i, a, z) in enumerate(fl): X[i, a:z] = X[i, a:z] * shape("ramp", f, None) if test == "score" else np.maximum(O[f"w{rep}_{f:g}"][q], 1e-6)
                v = np.where(sv, evidence(X, W0), np.nan); k = run(v, sv, BETA, 1., start=W0 * 7, learn=("ref", 90.))["tickets"]; A = {"account+rule": k, "weekly+rule": match(lambda B: weekly_ref(v, B * B_PER_MONTH, 1., W0), cnt(k), cnt)}
                for p, a in A.items(): m = met(a, sv, e0, e1, fl); M.append(dict(farm=farm, det=det, test=test, rep=rep, f=f, policy=p, late=late(a, fl), **m)); H.extend(dict(farm=farm, det=det, test=test, rep=rep, f=f, policy=p, warning=q, turbine=fl[q][0], hit=h) for q, h in enumerate(hits(a, fl)))
    pd.DataFrame(M).to_csv(f"results/fair_{farm}_{det}.csv", index=False); pd.DataFrame(H).to_csv(f"results/fairhit_{farm}_{det}.csv", index=False); print("ALLDONE")
def report():
    rd = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(f"results/{p}")))); m = rd("fair_*.csv"); print(m.groupby(["test", "farm", "policy"])[["recall", "late", "load", "worst3m", "excess"]].agg(dict(recall="mean", late="mean", load="mean", worst3m="max", excess="max")).round(3).to_string())
    n = rd("fairhit_*.csv"); o = pd.concat([rd("robhit_boot_*.csv").assign(test="score"), rd("robhit_sensor_*.csv").rename(columns=dict(dT="f")).assign(test="sensor")]); h = pd.concat([n, o])[["farm", "det", "test", "rep", "f", "policy", "warning", "turbine", "hit"]]; R = []
    for (t, farm), z in h.groupby(["test", "farm"]):
        T = z.groupby(["turbine", "policy"]).hit.agg(["sum", "size"]).unstack(); s, c = T["sum"], T["size"]; assert (c.nunique(axis=1) == 1).all(); I = np.random.default_rng(0).integers(0, len(T), (4000, len(T)))
        for b_ in ("account", "ticket", "rolling", "weekly", "weekly+rule"): g = lambda i: 100 * (s["account+rule"].to_numpy()[i].sum(-1) - s[b_].to_numpy()[i].sum(-1)) / c["account"].to_numpy()[i].sum(-1); q = np.quantile(g(I), [.025, .975]); R.append(dict(test=t, farm=farm, minus=b_, diff=g(np.arange(len(T))), lo=q[0], hi=q[1]))
    r = pd.DataFrame(R); r.to_csv("results/fair_summary.csv", index=False); print(r.round(1).to_string())
if __name__ == "__main__": report() if sys.argv[1] == "sum" else main(*sys.argv[1:4])
