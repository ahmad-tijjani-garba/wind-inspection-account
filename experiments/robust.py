"""Limitation tests L1-L6 (PROTOCOL_CONFIRM.md) with the frozen account.
python -m experiments.robust shapes|drift|size|settings|sensor|boot ROOT FARM DET    python -m experiments.robust sum"""
from experiments.account_real import *
LD14 = LD * 144; DT = (3., 6., 10.); NC = 3                                                    # NC leading extra drivers: pw1h, pw6h, amb6h

def frame(root, farm, det):
    """Scores, clean mask, service, day/week limits: identical to experiments.inject."""
    S, tr, _ = setup(root, farm, det); cut = np.searchsorted(E.IDX, pd.Timestamp("2021-01-01")) // WEEK; W0 = E.W18; e0, e1 = cut if farm == "towie" else W0, E.T // WEEK
    S = S[:, :e1 * WEEK].astype("float32"); tr = np.where(tr[:, :e1 * WEEK] == 0, 0, -1).astype(np.int32); return S, tr, (tr == 0).reshape(len(S), -1, 144).mean(2) > .5, W0, e0, e1

def evidence(X, W0, rel=True): Y = normalise(daily(X, .9), "own2017", slice(E.W17 * 7, W0 * 7)); return smooth(Y - np.nanmedian(Y, 0) if rel else Y, 3)

def shape(kind, f, g):
    """Multiplicative 14-day profile on the 10-min grid."""
    x = np.linspace(0, 1, LD14)
    if kind == "ramp": u = x
    elif kind == "step": u = np.ones(LD14)
    elif kind == "late": u = np.clip((np.arange(LD14) - 9 * 144) / (5 * 144 - 1), 0, 1)
    elif kind == "intermittent": u = np.repeat(g.random(LD) < .5, 144).astype(float)
    return np.exp(np.log(f) * u).astype("float32")

def policies(S, X, tr, fl, sv, W0, e0, e1, only=None, targets=None):
    """Inspections of all policies on scores X (S = clean scores, used for the grid). Threshold policies are matched to the account unless `targets` gives their settings."""
    n = len(S); sc = np.where(sv, 1., np.nan); v = evidence(X, W0) * sc; r = run(v, sv, BETA, 1., start=W0 * 7); A, B_ = {"account": r["tickets"]}, {}; cnt = lambda k: int(k[:, e0 * 7:e1 * 7].sum()); N = cnt(r["tickets"])
    t = tr.copy()
    for q, (i, a, z) in enumerate(fl): t[i, a:z][t[i, a:z] == 0] = q + 1
    F = Fleet(X.astype(float), t, fl); gr = np.geomspace(np.nanquantile(S[:, E.W17 * WEEK:W0 * WEEK], .3), np.nanquantile(S, .9999) * 20, 90); c = static_counts(F, gr, 24, 36); bad = np.flatnonzero(c[:, :, E.W17:W0].mean((1, 2)) > b); t1 = gr[min(bad[-1] + 1, 89)] if len(bad) else gr[0]
    class R(Rolling):
        def threshold(s, w): return Rolling.threshold(s, w - E.W17)
    sim = lambda p: (simulate(F, p, 24, 36, start=W0)["tk"] * (t >= 0)).reshape(n, -1, 144).sum(2)
    mk = dict(ticket=lambda B: sim(Tracker(Static(t1), B, 1., np.inf, np.inf)), rolling=lambda B: sim(R(c[:, :, E.W17:], gr, B)), weekly=lambda B: weekly(v, B * B_PER_MONTH, 1., W0))
    for nm, f in mk.items():
        if targets: A[nm] = f(targets[nm]); continue
        best, lo, hi = None, .05, 3.
        for _ in range(9 if nm == "weekly" else 7):
            B = (lo * hi) ** .5; k = f(B); d = cnt(k) - N
            if best is None or abs(d) < abs(best[0]): best = (d, k, B)
            lo, hi = (lo, B) if d > 0 else (B, hi)
        A[nm], B_[nm] = best[1:]
    return A, B_, r["C"]

def met(k, sv, e0, e1, fl):
    x, inc = k[:, e0 * 7:e1 * 7].sum(0), BETA / 30.4375 * sv[:, e0 * 7:e1 * 7].sum(0); cs = np.r_[0, (x - inc).cumsum()]; w = np.ones(91); q = np.convolve(x, w, "valid") / np.convolve(inc, w, "valid"); q = q[np.isfinite(q)]
    return dict(inspections=int(x.sum()), load=x.sum() / inc.sum(), worst3m=q.max(), low3m=q.min(), excess=(cs - np.minimum.accumulate(cs)).max(), recall=np.mean([k[i, a // 144:z // 144].any() for i, a, z in fl]) if fl else np.nan)

def hits(k, fl): return [int(k[i, a // 144:z // 144].any()) for i, a, z in fl]

def sensor_warnings(root, farm, det, m, D, Xs, ok, drv, tgt, fit, S):
    """Add a ramp of DT degrees to one raw temperature channel per warning, rescore with the fitted detector m, keep the warned windows."""
    E_S, tr, sv, W0, e0, e1 = frame(root, farm, det); nd = len(drv) + NC; O = {}
    ch = [j for j, c in enumerate(tgt)]; rmp = np.linspace(0, 1, LD14)
    for rep in range(2):
        g = np.random.default_rng(rep); fl = place(tr, e0, e1, g); C = np.random.default_rng(100 + rep).choice(ch, len(fl)); O[f"fl{rep}"] = np.array(fl); O[f"ch{rep}"] = np.array([tgt[j] for j in C])
        for d in DT:
            W = np.full((len(fl), LD14), np.nan, "float32")
            for i in sorted({i for i, _, _ in fl}):
                Z = Xs[i].copy(); sg = D[i][tgt].to_numpy("float32")[ok[i] & fit].std(0) + 1e-6
                for q, (j, a, z) in enumerate(fl):
                    if j == i: Z[a:z, nd + C[q]] += (d * rmp / sg[C[q]]).astype("float32")
                y = np.full(len(Z), np.nan, "float32"); y[ok[i]] = m.score(Z[ok[i]])
                for q, (j, a, z) in enumerate(fl):
                    if j == i: W[q] = y[a:z]
            O[f"w{rep}_{d:g}"] = W
    np.savez_compressed(f"{root}/data/proc/sensor_{farm}_{det}.npz", **O); print("sensor warnings", det, {k: v.shape for k, v in O.items()})

if __name__ == "__main__" and sys.argv[1] != "sum":
    mode, root, farm, det = sys.argv[1:5]; S, tr, sv, W0, e0, e1 = frame(root, farm, det); rows, H = [], []; key = dict(farm=farm, det=det)
    def add(X, fl, rep, only=("account", "ticket", "rolling", "weekly"), **kw):
        A, _, C = policies(S, X, tr, fl, sv, W0, e0, e1)
        for p in only:
            rows.append(dict(**key, rep=rep, **kw, policy=p, C=C, **met(A[p], sv, e0, e1, fl))); H.extend(dict(**key, rep=rep, **kw, policy=p, warning=q, turbine=fl[q][0], hit=h) for q, h in enumerate(hits(A[p], fl)))
    if mode in ("shapes", "boot"):                                                             # boot: the main ramps again, keeping every warning's outcome
        for rep in range(2):
            fl = place(tr, e0, e1, np.random.default_rng(rep)); g = np.random.default_rng(50 + rep)
            for kind, f in ([(k, 1.5) for k in ("step", "late", "intermittent")] if mode == "shapes" else [("ramp", x) for x in FS[1:]]):
                X = S.copy()
                for i, a, z in fl: X[i, a:z] *= shape(kind, f, g)
                add(X, fl, rep, shape=kind, f=f)
    if mode == "sensor":
        O = np.load(f"{root}/data/proc/sensor_{farm}_{det}.npz", allow_pickle=False)
        for rep in range(2):
            fl = [tuple(int(v) for v in q) for q in O[f"fl{rep}"]]; assert fl == [tuple(map(int, q)) for q in place(tr, e0, e1, np.random.default_rng(rep))]
            for d in DT:
                X = S.copy()
                for q, (i, a, z) in enumerate(fl): X[i, a:z] = np.maximum(O[f"w{rep}_{d:g}"][q], 1e-6)
                assert (np.isfinite(X) == np.isfinite(S)).all(); add(X, fl, rep, dT=d)
    if mode == "drift":
        _, B, C = policies(S, S, tr, [], sv, W0, e0, e1); X = S.copy(); k = min(52, (e1 - W0) // 2); X[:, (e1 - k) * WEEK:] *= np.exp(np.log(1.5) * np.linspace(0, 1, k * WEEK)).astype("float32")
        for nm, Y in (("none", S), ("shared", X)):
            A, _, _ = policies(S, Y, tr, [], sv, W0, e0, e1, targets=B)
            for p, a in A.items(): rows.append(dict(**key, drift=nm, policy=p, C=C, **met(a, sv, e1 - k, e1, [])))
    if mode == "size":
        for draw in range(5):
            for n in (4, 6, 10, 14, len(S)):
                I = np.sort(np.random.default_rng(draw).permutation(len(S))[:n]); fl = place(tr[I], e0, e1, np.random.default_rng(draw)); X = S[I].copy()
                for i, a, z in fl: X[i, a:z] *= shape("ramp", 1.5, None)
                for rel in (True, False): r = run(np.where(sv[I], evidence(X, W0, rel), np.nan), sv[I], BETA, 1., start=W0 * 7); rows.append(dict(**key, draw=draw, size=n, rel=rel, C=r["C"], **met(r["tickets"], sv[I], e0, e1, fl)))
    if mode == "settings":
        for rep in range(2):
            fl = place(tr, e0, e1, np.random.default_rng(rep)); X = S.copy()
            for i, a, z in fl: X[i, a:z] *= shape("ramp", 1.5, None)
            v = np.where(sv, evidence(X, W0), np.nan)
            for be in (.25, .5, 1., 2.):
                for mo in (.5, 1., 2., 3.):
                    r = run(v, sv, be, mo, start=W0 * 7); m = met(r["tickets"], sv, e0, e1, fl); s = BETA / be
                    x, inc = r["tickets"][:, e0 * 7:e1 * 7].sum(0), be / 30.4375 * sv[:, e0 * 7:e1 * 7].sum(0); cs = np.r_[0, (x - inc).cumsum()]
                    rows.append(dict(**key, rep=rep, beta=be, months=mo, C=r["C"], load=m["load"] * s, worst3m=m["worst3m"] * s, excess=(cs - np.minimum.accumulate(cs)).max(), recall=m["recall"]))
    d = pd.DataFrame(rows); a = d[d.policy == "account"] if "policy" in d else d; assert (a.excess <= a.C + 1e-6).all(), "bound broken"
    d.to_csv(f"results/rob_{mode}_{farm}_{det}.csv", index=False)
    if H: pd.DataFrame(H).to_csv(f"results/robhit_{mode}_{farm}_{det}.csv", index=False)
    print("ALLDONE", mode, farm, det)

def report():
    pd.set_option("display.width", 220)
    for m, ix, vals in (("boot", ["farm", "f"], ["recall"]), ("sensor", ["farm", "dT"], ["recall"]), ("shapes", ["farm", "shape"], ["recall"]), ("drift", ["farm", "drift"], ["worst3m", "load", "excess"])):
        F = glob.glob(f"results/rob_{m}_*.csv")
        if not F: continue
        d = pd.concat(map(pd.read_csv, F)); print("==", m, len(F), "runs")
        for v in vals: print(v); print(d.pivot_table(index=ix, columns="policy", values=v).round(3).to_string())
        if m in ("boot", "sensor"): print(d.pivot_table(index=["farm", "det"], columns="policy", values="recall").round(3).to_string()); print(d.groupby(["farm", "policy"])[["worst3m", "excess"]].agg(["mean", "max"]).round(2).to_string())
    for m, ix, co in (("size", ["det", "size"], "rel"), ("settings", ["farm", "beta"], "months")):
        F = glob.glob(f"results/rob_{m}_*.csv")
        if not F: continue
        d = pd.concat(map(pd.read_csv, F)); print("==", m, len(F), "runs"); print(d.pivot_table(index=ix[-1:] if m == "size" else ix, columns=co, values="recall").round(3).to_string()); print(d.pivot_table(index=ix[-1:] if m == "size" else ix, columns=co, values="worst3m", aggfunc="max").round(2).to_string())
    F = glob.glob("results/robhit_boot_*.csv") + glob.glob("results/robhit_sensor_*.csv")
    if F:                                                                                       # L6: bootstrap over whole turbines
        for m in ("boot", "sensor"):
            G = glob.glob(f"results/robhit_{m}_*.csv")
            if not G: continue
            h = pd.concat(map(pd.read_csv, G)); g = np.random.default_rng(0)
            for farm, z in h.groupby("farm"):
                T = z.groupby(["turbine", "policy"]).hit.agg(["sum", "size"]).unstack(); s, c = T["sum"], T["size"]; I = g.integers(0, len(T), (4000, len(T)))
                for o in ("ticket", "rolling", "weekly"): f = lambda i: 100 * (s.account.to_numpy()[i].sum(-1) / c.account.to_numpy()[i].sum(-1) - s[o].to_numpy()[i].sum(-1) / c[o].to_numpy()[i].sum(-1)); bs = f(I); print(m, farm, "account minus", o, round(f(np.arange(len(T))), 1), np.quantile(bs, [.025, .975]).round(1))

if __name__ == "__main__" and sys.argv[1] == "sum": report()
