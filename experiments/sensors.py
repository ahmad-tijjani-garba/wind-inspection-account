"""Sensor-wise fleet evidence (PROTOCOL_CONFIRM.md); no detector is fitted.
python -m experiments.sensors cache ROOT FARM | dev ROOT | test ROOT FARM RULE | sum dev"""
from experiments.learn import *
import pickle
RULE = {f"{a}{w}-{s}": (w, s, (a, 90., 0.)) for a in ("max", "top2") for w in (3, 7, 14) for s in ("sd", "q99")} | {f"cusum{k}-{s}": (3, s, ("cusum", 90., k)) for k in (.5, 1., 2.) for s in ("sd", "q99")}

def temps(root, farm):
    """-> [channel names], function c -> (n, T) raw readings on the score grid."""
    if farm == "towie":
        from experiments.prep_towie import TEMPS
        d = pd.concat([pd.read_parquet(f, columns=TEMPS) for f in sorted(glob.glob(f"{root}/data/proc/towie_20*.parquet"))]); d = d[~d.index.duplicated()]; D = [d.loc[i].reindex(E.IDX) for i in range(21)]; return TEMPS, lambda c: np.stack([x[c].to_numpy("float32") for x in D])
    from experiments.confirm import farm as load
    _, D, _, tgt, *_ = load(root, farm); return tgt, lambda c: np.stack([x[c].to_numpy("float32") for x in D])

def daily_gap(X, ok, a=0, z=None):
    """Daily median of (reading - farm median at the same step), turbines in operation only, at least 3 of them and 3 h a day."""
    Y = np.where(ok, X, np.nan)[:, a:z]; Y = np.where(np.isfinite(Y).sum(0) >= 3, Y - np.nanmedian(Y, 0), np.nan); n = len(Y); Y = Y[:, :Y.shape[1] // 144 * 144].reshape(n, -1, 144); return np.where(np.isfinite(Y).sum(2) >= 18, np.nanmedian(Y, 2), np.nan).astype("float32")

def cache(root, farm):
    import warnings; warnings.simplefilter("ignore"); S, tr, sv, W0, e0, e1 = frame(root, farm, "pca"); ok = np.isfinite(S); ch, get = temps(root, farm); T = S.shape[1]; sets = {"test": (e0, e1)} | ({"dev": (W0, e0)} if farm == "towie" else {}); W = {}
    for nm, (a0, a1) in sets.items():
        for rep in range(2):
            t = tr[:, :a1 * WEEK] if nm == "dev" else tr; fl = place(t, a0, a1, np.random.default_rng(rep)); C = np.random.default_rng(100 + rep).choice(range(len(ch)), len(fl)); W[nm, rep] = dict(fl=fl, ch=C, new={})
    if farm == "penmanshiel":
        O = np.load(f"{root}/data/proc/sensor_{farm}_pca.npz")
        for rep in range(2): assert [tuple(map(int, q)) for q in O[f"fl{rep}"]] == W["test", rep]["fl"] and [str(x) for x in O[f"ch{rep}"]] == [ch[j] for j in W["test", rep]["ch"]]
    G = []; rmp = np.linspace(0, 1, LD14, dtype="float32")
    for c, name in enumerate(ch):
        X = get(name)[:, :T]; G.append(daily_gap(X, ok))
        for q in W.values():
            for j, (i, a, z) in enumerate(q["fl"]):
                if q["ch"][j] != c: continue
                for d in DT: Y = X[:, a:z].copy(); Y[i] += d * rmp; q["new"][j, d] = daily_gap(Y, ok[:, a:z])[i]
        print(farm, name, float(np.isfinite(G[-1]).mean().round(3)), flush=True)
    pickle.dump(dict(G=np.stack(G, 1), W=W, ch=ch), open(f"{root}/data/proc/sensorgap_{farm}.pkl", "wb")); print("ALLDONE cache", farm)

def standard(G, W0, scale):
    """Own baseline median; scale = own day-to-day sd, or that times the farm's 99 % baseline quantile per channel."""
    import warnings; warnings.simplefilter("ignore"); B = G[:, :, E.W17 * 7:W0 * 7]; m = np.nanmedian(B, 2, keepdims=True); s = np.nanstd(B, 2, keepdims=True) + .05
    if scale == "q99": s = s * np.nanquantile(np.abs(B - m) / s, .99, axis=(0, 2), keepdims=True)
    return m, s

def smooth3(Z, w): n, m, T = Z.shape; return smooth(Z.reshape(n * m, T), w).reshape(n, m, T)

def warned(G, q, d):
    X = G.copy()
    for j, (i, a, z) in enumerate(q["fl"]): X[i, q["ch"][j], a // 144:z // 144] = q["new"][j, d]
    return X

def go(G, ms, rule, sv, W0, **k): w, s, l = RULE[rule]; m, sd = ms[s]; return run(np.where(sv[:, None], smooth3((G - m) / sd, w), np.nan), sv, BETA, 1., start=W0 * 7, learn=l, **k)
def named(r, q): return [int(r["why"][i, a // 144:z // 144][r["tickets"][i, a // 144:z // 144] > 0][0] == q["ch"][j]) for j, (i, a, z) in enumerate(q["fl"]) if r["tickets"][i, a // 144:z // 144].any()]

def dev(root):
    S, tr, sv, W0, cut, _ = frame(root, "towie", "pca"); Q = pickle.load(open(f"{root}/data/proc/sensorgap_towie.pkl", "rb")); sv = sv[:, :cut * 7]; G = Q["G"][:, :, :cut * 7]; ms = {s: standard(G, W0, s) for s in ("sd", "q99")}; rows = []; _, _, fa = setup(root, "towie", "pca"); fa = [f for f in fa if W0 * WEEK <= f[1] and f[2] <= cut * WEEK]
    for ru in RULE:
        r = go(G, ms, ru, sv, W0); k = r["tickets"]; rows.append(dict(rule=ru, dT=0., rep=0, top=share(k, W0, cut), real=np.mean(hits(k, fa)), C=r["C"], **met(k, sv, W0, cut, [])))
        for rep in range(2):
            q = Q["W"]["dev", rep]
            for d in DT: r = go(warned(G, q, d), ms, ru, sv, W0); k = r["tickets"]; rows.append(dict(rule=ru, dT=d, rep=rep, late=late(k, q["fl"]), named=np.mean(named(r, q)), C=r["C"], **met(k, sv, W0, cut, q["fl"])))
        print(ru, flush=True)
    d = pd.DataFrame(rows); d.to_csv("results/sensors_dev.csv", index=False); assert (d.excess <= d.C + 1e-6).all(); w = d[d.dT > 0].pivot_table(index="rule", columns="dT", values="recall"); w["recall"] = w.mean(1); u = d[d.dT > 0].groupby("rule"); w["late"], w["named"] = u.late.mean(), u.named.mean(); z = d[d.dT == 0].set_index("rule"); w["top"], w["worst3m"], w["real"] = z.top, z.worst3m, z.real
    print(w.sort_values("recall").round(3).to_string()); q = w[w.recall >= w.recall.max() - .01]; print("faults", len(fa), "warnings", [len(Q["W"]["dev", r]["fl"]) for r in (0, 1)], "SELECTED", q.top.idxmin()); print("ALLDONE dev")

def test(root, farm, rule):
    S, tr, sv, W0, e0, e1 = frame(root, farm, "pca"); Q = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb")); G = Q["G"]; ms = {s: standard(G, W0, s) for s in ("sd", "q99")}; M, H = [], []; g = np.random.default_rng(0); w, sc, l = RULE[rule]; lim = None; N = 100
    if farm in ("penmanshiel", "kelmarsh"):
        from experiments.operations import limits
        wd, calm = limits(root, farm, *sv.shape); lim = wd & calm
    fake = [run(np.where(sv[:, None], smooth3(g.normal(size=G.shape), w), np.nan), sv, BETA, 1., start=W0 * 7, learn=l)["tickets"] for _ in range(N)]
    late1 = lambda X: np.concatenate([np.full(X.shape[:2] + (1,), np.nan, X.dtype), X[:, :, :-1]], 2)
    for rep in range(2):
        q = Q["W"]["test", rep]; fl = q["fl"]; null = np.array([np.mean(hits(k, fl)) for k in fake])
        for d in DT:
            for nm, k in (("sensor", {}), ("limits", dict(access=lim, crew=2))):
                if nm == "limits" and lim is None: continue
                X = warned(G, q, d); r = go(late1(X) if nm == "limits" else X, ms, rule, sv, W0, **k); t = r["tickets"]; m = met(t, sv, e0, e1, fl); M.append(dict(farm=farm, test=nm, rep=rep, f=d, C=r["C"], late=late(t, fl), named=np.mean(named(r, q)), top=share(t, e0, e1), random=null.mean(), p=(1 + (null >= m["recall"] - 1e-9).sum()) / (N + 1), **m))
                if nm == "sensor": H.extend(dict(farm=farm, rep=rep, f=d, warning=j, turbine=fl[j][0], channel=Q["ch"][q["ch"][j]], hit=h) for j, h in enumerate(hits(t, fl)))
    pd.DataFrame(M).to_csv(f"results/sensors_test_{farm}.csv", index=False); pd.DataFrame(H).to_csv(f"results/sensorshit_{farm}.csv", index=False)
    S, tr, fl = setup(root, farm, "pca"); ft = [x for x in fl if x[1] >= e0 * WEEK]; sv = (tr >= 0).reshape(len(S), -1, 144).mean(2) > .5; r = go(G, ms, rule, sv, W0); t = r["tickets"]; groups = {"all": ft}; T = S.shape[1] // WEEK
    if farm in ("penmanshiel", "kelmarsh"):
        f = pd.read_csv(f"results/fault_msgs_{farm}.csv", parse_dates=["start"]); pat = r"gear oil|gearbox oil|oil cooler|temp|therm|particle gear"; K = set(zip(f.i[(b := f["first"].str.contains(pat, case=False) | f.longest.str.contains(pat, case=False))], f.start[b])); groups["thermal"] = [x for x in ft if (x[0], E.IDX[x[2]]) in K]
    fake = [run(np.where(sv[:, None], smooth3(g.normal(size=G.shape), w), np.nan), sv, BETA, 1., start=W0 * 7, learn=l)["tickets"] for _ in range(N)]; out = []; q = met(t, sv, e0, T, []); q.pop("recall")
    for nm, F in groups.items(): null = np.array([sum(hits(k, F)) for k in fake]); h = sum(hits(t, F)); out.append(dict(farm=farm, group=nm, n=len(F), caught=h, random=null.mean(), p=(1 + (null >= h).sum()) / (N + 1), C=r["C"], top=share(t, e0, T), **q))
    pd.DataFrame(out).to_csv(f"results/sensors_real_{farm}.csv", index=False); print("ALLDONE test", farm)

def weekly3(raw, target, d0w, H=90.):
    """weekly_ref of learn_fair with one reference per sensor."""
    n, m, T = raw.shape; out = np.zeros((n, T), np.uint8); last = np.full(n, -99); th = np.nanquantile(np.nanmax(raw[:, :, :d0w * 7], 1), .99); w = 0.; ref = np.zeros((n, m))
    for d in range(d0w * 7, T):
        ref *= .5 ** (1 / H); x = np.nan_to_num(raw[:, :, d] - ref, nan=-np.inf); hit = (x.max(1) > th) & (d - last >= 7); out[hit, d] = 1; last[hit] = d; ref[hit] = np.maximum(0, np.nan_to_num(raw[hit, :, d])); w += hit.sum() / n
        if d % 7 == 6: th += w - target; w = 0.
    return out

def fair(root, farm, rule):
    import warnings; warnings.simplefilter("ignore"); S, tr, sv, W0, e0, e1 = frame(root, farm, "pca"); Q = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb")); w, sc, l = RULE[rule]; mu, sd = standard(Q["G"], W0, sc); cnt = lambda k: int(k[:, e0 * 7:e1 * 7].sum()); M = []
    for rep in range(2):
        q = Q["W"]["test", rep]; fl = q["fl"]
        for d in DT:
            v = np.where(sv[:, None], smooth3((warned(Q["G"], q, d) - mu) / sd, w), np.nan); k = run(v, sv, BETA, 1., start=W0 * 7, learn=l)["tickets"]
            A = {"account+rule": k, "weekly+rule": match(lambda B: weekly3(v, B * B_PER_MONTH, W0), cnt(k), cnt), "account, no rule": run(v, sv, BETA, 1., start=W0 * 7, learn=(l[0], 1e-3, 0.))["tickets"]}
            M.extend(dict(farm=farm, rep=rep, f=d, policy=p, late=late(a, fl), top=share(a, e0, e1), n=len(fl), **met(a, sv, e0, e1, fl)) for p, a in A.items())
    m = pd.DataFrame(M); m.to_csv(f"results/sensors_fair_{farm}.csv", index=False); print(m.groupby("policy", sort=False).agg(dict(recall="mean", late="mean", top="mean", inspections="mean", load="mean", worst3m="max", excess="max", n="max")).round(3).to_string()); print("ALLDONE fair", farm)

def report():
    rd = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(f"results/{p}")))); m, r = rd("sensors_test_*.csv"), rd("sensors_real_*.csv"); print("bound", (m.excess <= m.C + 1e-6).all(), (r.excess <= r.C + 1e-6).all(), "busiest", m.worst3m.max().round(3), r.worst3m.max().round(3)); print(m.groupby(["test", "farm"])[["recall", "random", "late", "named", "top", "load", "worst3m"]].mean().round(3).to_string()); print(m.groupby(["test", "farm"]).p.max()); print(m.pivot_table(index=["test", "farm"], columns="f", values="recall").round(3).to_string()); print(r.round(3).to_string())
    a = pd.read_csv("results/sensorshit_penmanshiel.csv"); o = rd("fairhit_penmanshiel_*.csv"); o = o[(o.test == "sensor") & (o.policy == "account+rule")]; J = ["rep", "f", "warning", "turbine"]; assert o.det.nunique() == 5
    z = a.set_index(J).hit.to_frame("new").join(o.pivot_table(index=J, columns="det", values="hit"), how="outer"); assert z.notna().all().all(); D = list(z.columns[1:]); z["mean5"] = z[D].mean(1); u = z.groupby("turbine"); s, c = u.sum(), u.size().to_numpy(); I = np.random.default_rng(0).integers(0, len(s), (4000, len(s))); print(z.mean().round(3).to_string())
    for b in ["mean5"] + D: g = lambda i: 100 * (s.new.to_numpy()[i] - s[b].to_numpy()[i]).sum(-1) / c[i].sum(-1); print("minus", b, round(g(np.arange(len(s))), 1), np.quantile(g(I), [.025, .975]).round(1))
    print(rd("sensorshit_*.csv").groupby(["farm", "channel"]).hit.agg(["mean", "size"]).round(2).to_string())

if __name__ == "__main__":
    if sys.argv[1] == "cache": cache(*sys.argv[2:4])
    if sys.argv[1] == "dev": dev(sys.argv[2])
    if sys.argv[1] == "test": test(*sys.argv[2:5])
    if sys.argv[1:3] == ["sum", "test"]: report()
    if sys.argv[1] == "fair": fair(*sys.argv[2:5])
