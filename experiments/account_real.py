"""python -m experiments.account_real real ROOT FARM DET[_sK]  |  ablate ROOT FARM DET  |  sum"""
from experiments.inject import *

def weekly(v, target, eta, d0w):
    """Weekly fleet threshold on daily evidence; one inspection per turbine per 7 days."""
    n, T = v.shape; out = np.zeros((n, T), np.uint8); last = np.full(n, -99); th = np.nanquantile(v[:, :d0w * 7], .99); w = 0.
    for d in range(d0w * 7, T):
        hit = (v[:, d] > th) & (d - last >= 7); out[hit, d] = 1; last[hit] = d; w += hit.sum() / n
        if d % 7 == 6: th += eta * (w - target); w = 0.
    return out

def match(mk, N, count, lo=.05, hi=3., steps=9):
    best = None
    for _ in range(steps):
        B = (lo * hi) ** .5; k = mk(B); d = count(k) - N
        if best is None or abs(d) < abs(best[0]): best = (d, k)
        lo, hi = (lo, B) if d > 0 else (B, hi)
    return best[1]

def ablate(root, farm, det):
    S, tr, _ = setup(root, farm, det); cut = np.searchsorted(E.IDX, pd.Timestamp("2021-01-01")) // WEEK; W0 = E.W18; e0, e1 = cut if farm == "towie" else W0, E.T // WEEK; S = S[:, :e1 * WEEK].astype("float32"); tr = np.where(tr[:, :e1 * WEEK] == 0, 0, -1)
    sv = (tr == 0).reshape(len(S), -1, 144).mean(2) > .5; count = lambda k: int(k[:, e0 * 7:e1 * 7].sum()); rows = []
    for rep in range(2):
        fl = place(tr, e0, e1, np.random.default_rng(rep)); ramp = np.linspace(0, 1, LD * 144)
        for f in FS:
            X = S.copy()
            for i, a, z in fl: X[i, a:z] *= np.exp(np.log(f) * ramp).astype("float32")
            Y = normalise(daily(X, .9), "own2017", slice(E.W17 * 7, W0 * 7)); V = {r: np.where(sv, smooth(Y - np.nanmedian(Y, 0) if r else Y, 3), np.nan) for r in (True, False)}; go = lambda v: run(v, sv, BETA, 1., start=W0 * 7)["tickets"]
            A = {"account": go(V[True]), "account, no fleet median": go(V[False])}; N = count(A["account"])
            for eta in (.3, 1.): A[f"weekly threshold, same evidence, eta={eta}"] = match(lambda B: weekly(V[True], B * B_PER_MONTH, eta, W0), N, count)
            for n, k in A.items():
                x, inc = k[:, e0 * 7:e1 * 7].sum(0), BETA / 30.4375 * sv[:, e0 * 7:e1 * 7].sum(0); cs = np.r_[0, (x - inc).cumsum()]; q = np.convolve(x, np.ones(91), "valid") / np.convolve(inc, np.ones(91), "valid")
                rows.append(dict(farm=farm, det=det, rep=rep, f=f, policy=n, inspections=count(k), load=x.sum() / inc.sum(), worst3m=q.max(), low3m=q.min(), excess=(cs - np.minimum.accumulate(cs)).max(), recall=np.mean([k[i, a // 144:z // 144].any() for i, a, z in fl])))
    pd.DataFrame(rows).to_csv(f"results/abl_{farm}_{det}.csv", index=False); print("ALLDONE", farm, det)

def real(root, farm, det):
    S, tr, fl = setup(root, farm, det); W0 = E.W18; D = S.shape[1] // 144; ft = [q for q in fl if q[1] >= W0 * WEEK]; sv = (tr >= 0).reshape(len(S), -1, 144).mean(2) > .5; d0 = W0 * 7; rate = BETA / 30.4375
    Y = normalise(daily(S, .9), "own2017", slice(E.W17 * 7, d0)); v = np.where(sv, smooth(Y - np.nanmedian(Y, 0), 3), np.nan); r = run(v, sv, BETA, 1., start=d0); A = {"account": r["tickets"]}; count = lambda k: int(k[:, d0:].sum()); N = count(r["tickets"])
    hits = lambda k: np.array([k[i, a // 144:z // 144].any() for i, a, z in ft]); g = np.random.default_rng(0); null = np.array([hits(run(np.where(np.isfinite(v), g.normal(size=v.shape), np.nan), sv, BETA, 1., start=d0)["tickets"]).mean() for _ in range(200)])
    F = Fleet(S, tr, fl); gr = np.geomspace(np.nanquantile(S[:, E.W17 * WEEK:W0 * WEEK], .3), np.nanquantile(S, .9999) * 20, 90); c = static_counts(F, gr, 24, 36); bad = np.flatnonzero(c[:, :, E.W17:W0].mean((1, 2)) > b); t1 = gr[min(bad[-1] + 1, 89)] if len(bad) else gr[0]
    class R(Rolling):
        def threshold(s, w): return Rolling.threshold(s, w - E.W17)
    sim = lambda p: (simulate(F, p, 24, 36, start=W0)["tk"] * (tr >= 0)).reshape(len(S), -1, 144).sum(2)
    A["ticket"] = match(lambda B: sim(Tracker(Static(t1), B, 1., np.inf, np.inf)), N, count, steps=7); A["rolling"] = match(lambda B: sim(R(c[:, :, E.W17:], gr, B)), N, count, steps=7); base, _, k = det.partition("_s"); rows = []
    for n, k_ in A.items():
        x, inc = k_[:, d0:].sum(0), rate * sv[:, d0:].sum(0); h = hits(k_); cs = np.r_[0, (x - inc).cumsum()]; w = np.ones(91); q = np.convolve(x, w, "valid") / np.convolve(inc, w, "valid")
        rows.append(dict(farm=farm, det=base, seed=int(k or 0), policy=n, inspections=int(x.sum()), load=x.sum() / inc.sum(), worst3m=q.max(), low3m=q.min(), excess=(cs - np.minimum.accumulate(cs)).max(), short=(np.maximum.accumulate(cs) - cs).max(), C=r["C"], blocked=int(r["blocked"][d0:].sum()), detected=int(h.sum()), n=len(h), random=null.mean(), p=(1 + (null >= h.mean() - 1e-9).sum()) / 201))
    pd.DataFrame(rows).to_csv(f"results/real_{farm}_{base}_{k or 0}.csv", index=False)
    if base == "maskedae" and not k: pd.DataFrame({"day": np.arange(d0, D), "income": rate * sv[:, d0:].sum(0), **{n: x[:, d0:].sum(0) for n, x in A.items()}, "balance": r["balance"][d0:]}).to_csv(f"results/realtrace_{farm}.csv", index=False)
    print("ALLDONE", farm, det)

def report():
    r = pd.concat(pd.read_csv(f) for f in glob.glob("results/real_*.csv")); print(len(r.groupby(["farm", "det", "seed"])), "runs"); r["recall"] = r.detected / r.n; r["over"] = r.excess / r.C; print(r.groupby(["farm", "policy"])[["load", "worst3m", "low3m", "excess", "short", "recall", "random", "p"]].agg(["min", "mean", "max"]).round(2).T.unstack(-1).to_string()); print("account within C:", (r[r.policy == "account"].over <= 1 + 1e-9).all(), "blocked days", r[r.policy == "account"].groupby("farm").blocked.max().to_dict())
    a = pd.concat(pd.read_csv(f) for f in glob.glob("results/abl_*.csv")); print(a.pivot_table(index=["farm", "f"], columns="policy", values="recall").round(3).to_string()); print(a.groupby(["farm", "policy"]).inspections.mean().unstack().round(0).to_string())

if __name__ == "__main__": report() if sys.argv[1] == "sum" else dict(real=real, ablate=ablate)[sys.argv[1]](*sys.argv[2:5])
