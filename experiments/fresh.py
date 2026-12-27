"""R-B: the frozen method on Hill of Towie, September 2024 to April 2026, never used before (PROTOCOL_CONFIRM.md).
python -m experiments.fresh truth ROOT | gap ROOT | score ROOT DET | eval ROOT | sum ROOT"""
from experiments.causal import *
from experiments.prep_towie import TEMPS, DRIVERS
IDX = pd.date_range("2016-01-01 00:10", "2026-04-30 23:50", freq="10min"); T = len(IDX) // WEEK * WEEK; W0 = E.W18; T0 = E.T
e0, e1 = int(np.ceil(np.searchsorted(IDX, pd.Timestamp("2024-09-01")) / WEEK)), T // WEEK; P = lambda root, x: f"{root}/data/proc/fresh_{x}"

def load(root):
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/proc/towie_20*.parquet"))]); d = d[~d.index.duplicated()]; return [d.loc[i].reindex(IDX) for i in range(21)]

def episodes(stop):
    """Stops of at least 48 h in total, gaps under 12 h joined -> [(turbine, start, end)]."""
    out = []
    for i in range(len(stop)):
        x = np.flatnonzero(stop[i])
        if len(x): cut = np.flatnonzero(np.diff(x) > 72); out += [(i, int(a), int(z) + 1) for a, z in zip(x[np.r_[0, cut + 1]], x[np.r_[cut, len(x) - 1]]) if stop[i, a:z + 1].sum() >= 288]
    return out

def truth(root):
    D = load(root); W = np.stack([d.ActPower.to_numpy("float32") for d in D]); med = np.nanmedian(W, 0); stop = (W <= 0) & (med > 100); pub = np.zeros_like(stop); sd = np.load(f"{root}/data/proc/shutdown.npy"); pub[:, :sd.shape[1]] = np.nan_to_num(sd) >= 300
    def mark(ep, lead=0):
        t = np.zeros((21, len(IDX)), np.int32)
        for i, a, z in ep: t[i, max(0, a - lead):z + 432] = -1
        return t
    a, z = [int(np.searchsorted(IDX, pd.Timestamp(x))) // 144 for x in ("2021-01-01", "2024-08-30")]; A, B = known(pub, 288)[:, a:z], known(stop, 288)[:, a:z]
    print("turbine-days out of service 2021 to August 2024: published", int((~A).sum()), "derived", int((~B).sum()), "both", int((~A & ~B).sum()), "same status", float((A == B).mean().round(4)), flush=True)
    s = int(np.searchsorted(IDX, pd.Timestamp("2024-08-30"))); stop[:, :s] = pub[:, :s]; ep = episodes(stop); new = [q for q in ep if q[1] >= e0 * WEEK]; print("derived long stops in the new period", len(new), "power missing", float(np.isnan(W[:, e0 * WEEK:]).mean().round(4))); q = {}
    q["service"], q["place"] = mark(ep)[:, :T], mark(ep, LD14)[:, :T]; q["stop"] = stop[:, :T]; np.savez_compressed(P(root, "truth.npz"), **q); print("ALLDONE truth")

def matrices(root):
    D = load(root); sd = np.nan_to_num(np.load(f"{root}/data/proc/shutdown.npy")); st = np.load(P(root, "truth.npz"))["stop"]; dn = np.zeros((21, len(IDX)), bool); dn[:, :T] = st; dn[:, :sd.shape[1]] = sd > 0; fit = IDX < "2017-01-01"; Xs, ok, sg_ = [], [], []
    for i, d in enumerate(D):
        d = d.copy(); d["pw1h"] = d.ActPower.rolling(6, min_periods=1).mean(); d["pw6h"] = d.ActPower.rolling(36, min_periods=1).mean(); d["amb6h"] = d.AmbieTmp.rolling(36, min_periods=1).mean(); X = d[DRIVERS + ["pw1h", "pw6h", "amb6h"] + TEMPS].to_numpy("float32")
        r = (d.ActPower > 20).to_numpy() & ~dn[i]; r &= pd.Series(r).rolling(18, min_periods=18).min().fillna(0).astype(bool).to_numpy(); g = r & np.isfinite(X).all(1); mu, sg = X[g & fit].mean(0), X[g & fit].std(0) + 1e-6; Xs.append((X - mu) / sg); ok.append(g); sg_.append(sg)
    return D, Xs, ok, sg_, fit

def warnings_(root):
    tr = np.load(P(root, "truth.npz"))["place"]; out = []
    for rep in range(2): fl = place(tr, e0, e1, np.random.default_rng(rep)); out.append((fl, np.random.default_rng(100 + rep).choice(range(len(TEMPS)), len(fl))))
    return out

def gap(root):
    D, _, ok, _, _ = matrices(root); ok = np.stack(ok)[:, :T]; ok[:, :E.W17 * WEEK] = False; W = warnings_(root); G, new = [], {}; rmp = np.linspace(0, 1, LD14, dtype="float32")
    for c, nm in enumerate(TEMPS):
        X = np.stack([d[nm].to_numpy("float32") for d in D])[:, :T]; G.append(daily_gap(X, ok)); print(nm, "days with a value in the new period", float(np.isfinite(G[-1][:, e0 * 7:]).mean().round(3)), flush=True)
        for rep, (fl, ch) in enumerate(W):
            for j, (i, a, z) in enumerate(fl):
                if ch[j] == c:
                    for d in DT: Y = X[:, a:z].copy(); Y[i] += d * rmp; new[rep, j, d] = daily_gap(Y, ok[:, a:z])[i]
    G = np.stack(G, 1); pickle.dump(dict(G=G, W=W, new=new), open(P(root, "gap.pkl"), "wb")); o = pickle.load(open(f"{root}/data/proc/sensorgap_towie.pkl", "rb"))["G"]; print("largest difference from the earlier gaps", float(np.nanmax(np.abs(o - G[:, :, :o.shape[2]]))), "ALLDONE gap")

def score_(root, det):
    from alarmbudget.detectors import make
    D, Xs, ok, sg_, fit = matrices(root); m = make(det).fit(np.concatenate([x[g & fit] for x, g in zip(Xs, ok)]), len(DRIVERS) + 3); nd = len(DRIVERS) + 3; S = np.full((21, len(IDX)), np.nan, "float32"); O = {}; lo = e0 * WEEK - 4000; rmp = np.linspace(0, 1, LD14)
    for i in range(21): S[i, ok[i]] = m.score(Xs[i][ok[i]])
    old = np.load(f"{root}/data/proc/score_{det.split('_e')[0]}.npy"); q = np.isfinite(old) & np.isfinite(S[:, :old.shape[1]]); print(det, "same samples", float((np.isfinite(old) == np.isfinite(S[:, :old.shape[1]])).mean()), "correlation with the earlier scores", float(np.corrcoef(old[q][::50], S[:, :old.shape[1]][q][::50])[0, 1]), flush=True)
    for rep, (fl, ch) in enumerate(warnings_(root)):
        for d in DT:
            W = np.full((len(fl), LD14), np.nan, "float32")
            for i in sorted({q[0] for q in fl}):
                Z = Xs[i][lo:].copy(); J = [j for j, q in enumerate(fl) if q[0] == i]; g = ok[i][lo:]
                for j in J: Z[fl[j][1] - lo:fl[j][2] - lo, nd + ch[j]] += (d * rmp / sg_[i][nd + ch[j]]).astype("float32")
                y = np.full(len(Z), np.nan, "float32"); y[g] = m.score(Z[g])
                for j in J: W[j] = y[fl[j][1] - lo:fl[j][2] - lo]
            O[f"w{rep}_{d:g}"] = W
    np.savez_compressed(P(root, f"score_{det}.npz"), S=S[:, :T], **O); print("ALLDONE score", det)

def evaluate(root):
    tz = np.load(P(root, "truth.npz")); D_ = T // 144; svk = known(tz["stop"], 288); n = 21; C = capacity(BETA, n); cnt = lambda k: int(k[:, e0 * 7:e1 * 7].sum()); M, HH = [], []; Q = pickle.load(open(P(root, "gap.pkl"), "rb")); G = Q["G"]; g = np.random.default_rng(0)
    def add(key, nm, k, fl, why=None, ch=None): M.append(dict(**key, policy=nm, named=np.nan if ch is None else np.mean([int(why[i, a // 144:z // 144][k[i, a // 144:z // 144] > 0][0] == ch[j]) for j, (i, a, z) in enumerate(fl) if k[i, a // 144:z // 144].any()]), **score(k, svk, e0, e1, fl, C))); HH.extend(dict(**key, policy=nm, warning=j, turbine=fl[j][0], channel=TEMPS[Q["W"][key["rep"]][1][j]], hit=h) for j, h in enumerate(hits(k, fl)))
    fake = [run(mask(g.normal(size=(n, D_)), svk), svk, BETA, 1., start=W0 * 7, learn=REF)["tickets"] for _ in range(100)]; b0 = int(np.searchsorted(IDX, pd.Timestamp("2023-09-01"))) // 144; w17, w18 = E.W17, E.W18
    for base in ("2017", "last year"):
        if base == "2017": mu, sd = standard(G, W0, "sd"); d0 = W0 * 7
        else: B = G[:, :, b0:e0 * 7]; mu, sd = np.nanmedian(B, 2, keepdims=True), np.nanstd(B, 2, keepdims=True) + .05; d0 = e0 * 7
        for rep, (fl, ch) in enumerate(Q["W"]):
            for d in DT:
                X = G.copy()
                for j, (i, a, z) in enumerate(fl): X[i, ch[j], a // 144:z // 144] = Q["new"][rep, j, d]
                v = mask(lag(smooth3((X - mu) / sd, 7)), svk); key = dict(kind="sensor", baseline=base, rep=rep, f=d); r = run(v, svk, BETA, 1., start=d0, learn=REFS); k = r["tickets"]; add(key, "account", k, fl, r["why"], ch); add(key, "weekly quota", quota(v, svk, 7, d0), fl); add(key, "at once", matched(lambda B: quota(v, svk, 1, d0, b=B * BETA), cnt(k), cnt), fl); add(key, "weekly threshold", match(threshold(v, d0 // 7), cnt(k), cnt), fl)
                if base == "2017":
                    for q in fake: M.append(dict(**key, policy="random", **score(q, svk, e0, e1, fl, C)))
    for det in ("pca", "iforest", "lgbm", "convae", "maskedae"):
        Z = np.load(P(root, f"score_{det}.npz")); S = np.maximum(Z["S"].astype("float64"), 1e-6); S[:, :E.W17 * WEEK] = np.nan
        for rep, (fl, ch) in enumerate(Q["W"]):
            for d in DT:
                X = S.copy()
                for j, (i, a, z) in enumerate(fl): X[i, a:z] = np.maximum(Z[f"w{rep}_{d:g}"][j], 1e-6)
                v = mask(lag(evidence(X, W0)), svk); add(dict(kind=det, baseline="2017", rep=rep, f=d), "account", run(v, svk, BETA, 1., start=W0 * 7, learn=REF)["tickets"], fl)
    pd.DataFrame(M).to_csv("results/fresh_runs.csv", index=False); pd.DataFrame(HH).to_csv("results/fresh_hits.csv.gz", index=False); print("ALLDONE eval")

def summary(root):
    m, h = pd.read_csv("results/fresh_runs.csv"), pd.read_csv("results/fresh_hits.csv.gz"); print(IDX[e0 * WEEK], IDX[T - 1], "warnings", h[h.kind == "sensor"].groupby("rep").warning.max().add(1).to_list(), "bound", (m[m.policy == "account"].eval("excess - C").max() <= 1e-6)); t = m.groupby(["kind", "baseline", "policy"], sort=False).agg(recall=("recall", "mean"), late=("late", "mean"), named=("named", "mean"), top=("top", "mean"), load=("load", "mean"), inspections=("inspections", "mean"), worst3m=("worst3m", "max"), low3m=("low3m", "min"), excess=("excess", "max")).reset_index(); t.to_csv("results/fresh_table.csv", index=False); print(t.round(3).to_string()); print(m[m.policy.isin(["account", "random"])].pivot_table(index=["kind", "baseline", "policy"], columns="f", values="recall").round(3).to_string()); rows = []
    a = h[(h.baseline == "2017") & (h.policy == "account")]; a = a.assign(k=np.where(a.kind == "sensor", "sensor", "det"))
    for b in ("mean of five", "pca", "iforest", "lgbm", "convae", "maskedae"): d = boot(a if b == "mean of five" else a[a.kind.isin(["sensor", b])], "sensor", "det", "k"); rows.append(dict(baseline="2017", what=f"per sensor minus {b}", diff=d[0], lo=d[1], hi=d[2]))
    for base in ("2017", "last year"):
        for p in ("weekly quota", "at once", "weekly threshold"): d = boot(h[(h.kind == "sensor") & (h.baseline == base)], "account", p); rows.append(dict(baseline=base, what=f"account minus {p}", diff=d[0], lo=d[1], hi=d[2]))
    r = pd.DataFrame(rows); r.to_csv("results/fresh_diff.csv", index=False); print(r.round(1).to_string()); s = t[(t.kind == "sensor") & (t.baseline == "2017") & (t.policy == "account")].iloc[0]
    print("N1", "PASS" if r.lo[0] > 0 else "not met", "| N2", "PASS" if r[(r.baseline == "2017") & (r.what == "account minus weekly quota")].lo.item() > 0 else "not met", "| N3", "PASS" if s.worst3m <= 1.5 and s.excess <= capacity(BETA, 21) + 1e-6 else "not met", "| N4", "PASS" if s.named >= .8 else "not met"); print(h[(h.kind == "sensor") & (h.baseline == "2017") & (h.policy == "account")].groupby("channel").hit.agg(["mean", "size"]).round(2).to_string()); print("ALLDONE sum")

if __name__ == "__main__": dict(truth=truth, gap=gap, score=score_, eval=evaluate, sum=summary)[sys.argv[1]](*sys.argv[2:])
