"""Evidence per sensor on CARE v6 (PROTOCOL_CONFIRM.md).  python -m experiments.care_sensors cache ROOT FARM | align ROOT"""
import sys, io, re, zipfile, pickle, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
WIND = dict(A="wind_speed_3_avg", B="wind_speed_61_avg", C="wind_speed_236_avg")

def meta(root, f):
    with zipfile.ZipFile(f"{root}/data/raw/care/CARE_To_Compare.zip") as z:
        p = f"CARE_To_Compare/Wind Farm {f}/"; e = pd.read_csv(z.open(p + "event_info.csv"), sep=";").rename(columns=dict(asset="asset_id")); d = pd.read_csv(io.StringIO(z.read(p + "feature_description.csv").decode("latin1")), sep=";")
        d.columns = [c.strip().lower() for c in d.columns]; have = set(z.namelist()); e = e[[f"{p}datasets/{i}.csv" in have for i in e.event_id]]
    return e.reset_index(drop=True), d

def one(a):
    root, f, ev, T = a
    with zipfile.ZipFile(f"{root}/data/raw/care/CARE_To_Compare.zip") as z, z.open(f"CARE_To_Compare/Wind Farm {f}/datasets/{ev}.csv") as h:
        d = pd.read_csv(h, sep=";", usecols=lambda c: c in ("time_stamp", "id", "train_test", "status_type_id") or c in T or (c.endswith("_avg") and ("wind_speed" in c or "power" in c)))
    d["time_stamp"] = pd.to_datetime(d.time_stamp); return ev, d.astype({c: "float32" for c in d if c.endswith("_avg")})

def cache(root, f):
    e, d = meta(root, f); nm = d.columns; s, desc = nm[0], nm[2]; T = {f"{r[s]}_avg": r[desc].strip() for _, r in d.iterrows() if "temp" in str(r[desc]).lower()}
    with ProcessPoolExecutor(4) as ex: D = dict(ex.map(one, [(root, f, i, T) for i in e.event_id]))
    pickle.dump(dict(ev=e, D=D, T=T), open(f"{root}/data/proc/caresens_{f}.pkl", "wb")); x = next(iter(D.values())); print(f, len(D), "cases", len(T), "temps", [c for c in x if c not in T]); print("ALLDONE")

def align(root):
    """Do cases share the same real weather at the same calendar time, up to whole years? Uses wind and ambient temperature only."""
    for f in "ABC":
        Q = pickle.load(open(f"{root}/data/proc/caresens_{f}.pkl", "rb")); e = Q["ev"]; amb = [c for c, n in Q["T"].items() if re.search("ambient temperature$|outside temperature$", n.strip(), re.I)][0]; x0 = next(iter(Q["D"].values())); w = [c for c in x0 if "wind_speed" in c][0]
        S = {i: d.set_index("time_stamp")[[w, amb]].resample("1h").mean() for i, d in Q["D"].items()}; I = list(e.event_id); L = []
        for a in range(len(I)):
            for b in range(a + 1, len(I)):
                for k in range(-2, 3):
                    y = S[I[b]].copy(); y.index = y.index + pd.DateOffset(years=k); y = y[~y.index.duplicated()]; j = S[I[a]].join(y, rsuffix="_y", how="inner").dropna()
                    if len(j) >= 500: L.append((I[a], I[b], k, len(j), np.corrcoef(j[w], j[w + "_y"])[0, 1]))
        L = pd.DataFrame(L, columns=["a", "b", "k", "hours", "r"]); L.to_csv(f"results/care_align_{f}.csv", index=False); print(f, w, amb, "pairs", len(L)); print(np.histogram(L.r, np.arange(-.3, 1.01, .1))); print(L[L.r > .7].groupby("k").size().to_dict())
    print("ALLDONE")


THERMAL = r"temp|oil|hydraul|cool|fan|transformer|pump|bearing|gearbox"; REF = 140

def load(root, f, cut=.7):
    """-> list of cases: day grid from the first time stamp; per-step residuals for the three references."""
    Q = pickle.load(open(f"{root}/data/proc/caresens_{f}.pkl", "rb")); T = Q["T"]; ch = list(T); amb = [c for c in ch if re.search("ambient temperature$|outside temperature$", T[c].strip(), re.I)][0]; use = [c for c in ch if c != amb]; C = {}
    for r in Q["ev"].itertuples():
        d = Q["D"][r.event_id]; d = d[~d.time_stamp.duplicated()].set_index("time_stamp").sort_index(); w = [c for c in d if "wind_speed" in c][0]; P = [c for c in d if "power" in c and c not in T]; p = max(P, key=lambda c: np.corrcoef(np.nan_to_num(d[c]), np.nan_to_num(d[w]))[0, 1])
        op = (d[p] > .05 * d[p].quantile(.99)).to_numpy(); p0 = d.index[(d.train_test != "train").to_numpy()][0]; base = np.asarray(d.index < p0 - pd.Timedelta(days=REF)); Z = d[[amb, w, p]].to_numpy("float64"); mu, sd = np.nanmean(Z[op & base], 0), np.nanstd(Z[op & base], 0) + 1e-9; Z = (Z - mu) / sd; B = np.c_[np.ones(len(Z)), Z, Z ** 2, Z[:, :1] * Z[:, 1:2]]
        X = np.where(op[:, None], d[use].to_numpy("float32"), np.nan); R = np.full_like(X, np.nan); zk = np.isfinite(B).all(1)
        for j in range(len(use)):
            k = zk & base & np.isfinite(X[:, j])
            if k.sum() >= 2000: R[:, j] = X[:, j] - B @ np.linalg.lstsq(B[k], X[k, j], rcond=None)[0]
        ids = d["id"].to_numpy(); C[r.event_id] = dict(ev=r, asset=r.asset_id, t=d.index, X=X, self=R, p0=p0, win=(d.index[ids >= r.event_start_id][0], d.index[ids <= r.event_end_id][-1]))
    L = pd.read_csv(f"results/care_align_{f}.csv"); L = L[L.r > cut]; N = {i: [] for i in C}
    for r in L.sort_values("r", ascending=False).itertuples(): N[int(r.a)].append((int(r.b), int(r.k))); N[int(r.b)].append((int(r.a), -int(r.k)))
    return C, use, N, T

def reference(C, N, i, key):
    """Median over neighbouring turbines (one case per turbine and step), at least 2 of them."""
    c = C[i]; got = {}
    for j, k in N[i]:
        o = C[j]
        if o["asset"] == c["asset"]: continue
        ix = o["t"] + pd.DateOffset(years=k); u = ~ix.duplicated(); Y = pd.DataFrame(o[key][u], index=ix[u]).reindex(c["t"]).to_numpy("float32"); a = o["asset"]; got[a] = Y if a not in got else np.where(np.isfinite(got[a]), got[a], Y)
    if len(got) < 2: return np.full_like(c[key], np.nan)
    G = np.stack(list(got.values())); m = np.nanmedian(G, 0); return np.where(np.isfinite(G).sum(0) >= 2, m, np.nan)

def evid(C, N, i, how):
    """-> days, evidence, channel index; day 0 = prediction start."""
    c = C[i]; Y = c["self"] if how == "self" else c["X"] - reference(C, N, i, "X") if how == "peers" else c["self"] - reference(C, N, i, "self")
    day = np.floor((c["t"] - c["p0"]) / pd.Timedelta(days=1)).astype(int).to_numpy(); D = pd.DataFrame(Y).groupby(day); n, m = D.count(), D.median(); m = m.where(n >= 18); m = m.reindex(range(day.min(), day.max() + 1)); b = m.loc[:-REF - 1]
    ok = b.count() >= 60; z = ((m - b.median()) / (b.std() + .05)).loc[:, ok]; z = z.rolling(7, min_periods=3).mean(); has = z.notna().any(axis=1); e = z.max(axis=1).where(has); w = pd.Series(-1, z.index); w[has] = z[has].idxmax(axis=1); return e, w

def score_cases(C, N, how):
    rows = []; E = {}
    for i, c in C.items():
        e, w = evid(C, N, i, how); E[i] = e; r = e.loc[-REF:-1].dropna(); a, z = [int(np.floor((x - c["p0"]) / pd.Timedelta(days=1))) for x in c["win"]]; v = e.loc[max(a, 0):z].dropna(); s = np.nan
        if len(r) >= 30 and len(v): s = np.mean([((r < x).mean() + (r <= x).mean()) / 2 for x in v])
        rows.append(dict(case=i, asset=c["asset"], fault=c["ev"].event_label == "anomaly", text=str(c["ev"].event_description), days=len(v), a=max(a, 0), z=z, score=s, top=w.loc[v.idxmax()] if len(v) else -1))
    return pd.DataFrame(rows), E

def auc(s, y): a, b = s[y], s[~y]; return ((a[:, None] > b).mean() + (a[:, None] >= b).mean()) / 2

def summary(d, seed=0, n=20000):
    d = d.dropna(subset=["score"]); s, y = d.score.to_numpy(), d.fault.to_numpy(); g = np.random.default_rng(seed); o = auc(s, y); p = (1 + sum(auc(s, g.permutation(y)) >= o - 1e-12 for _ in range(n))) / (n + 1); A = d.asset.unique(); I = {a: np.flatnonzero(d.asset == a) for a in A}; b = []
    for _ in range(2000):
        k = np.concatenate([I[a] for a in g.choice(A, len(A))])
        if 0 < y[k].sum() < len(k): b.append(auc(s[k], y[k]))
    return dict(faults=int(y.sum()), normal=int((~y).sum()), auc=o, p=p, lo=np.quantile(b, .025), hi=np.quantile(b, .975), mean_fault=s[y].mean(), mean_normal=s[~y].mean())

def visits(e, th):
    out, last = [], -99
    for d, v in e.items():
        if v > th and d - last >= 7: out.append(d); last = d
    return out

def practical(d, E, seed=0, n=5000):
    d = d.dropna(subset=["score"]); R = {i: E[i].loc[-REF:-1].dropna() for i in d.case}; P = {}
    for i in d.case: r = np.sort(R[i]); P[i] = E[i].dropna().map(lambda x: (np.searchsorted(r, x, "left") + np.searchsorted(r, x, "right")) / 2 / len(r) + max(0, x - r[-1]))      # own percentile, continued above the reference maximum
    months = sum(len(x) for x in R.values()) / 30.4375; g = np.unique(np.concatenate([x.loc[-REF:-1] for x in P.values()])); lo, hi = 0, len(g) - 1
    while lo < hi: m = (lo + hi) // 2; lo, hi = (lo, m) if sum(len(visits(x.loc[-REF:-1], g[m])) for x in P.values()) / months <= .5 else (m + 1, hi)
    G = np.random.default_rng(seed); out = {}
    for nm, q in (("fault", d[d.fault]), ("normal", d[~d.fault])):
        hit, k = [], 0; days = {}
        for r in q.itertuples(): x = P[r.case].loc[r.a:r.z]; v = visits(x, g[lo]); hit.append(len(v) > 0); k += len(v); days[r.case] = len(x)
        L = np.array(list(days.values())); null = np.array([(np.bincount(G.choice(len(L), k, p=L / L.sum()), minlength=len(L)) > 0).mean() for _ in range(n)]); rate = 1 - np.exp(-.5 / 30.4375 * L)
        out |= {f"{nm}_visited": np.mean(hit), f"{nm}_random_same_visits": null.mean(), f"{nm}_random_at_budget": rate.mean(), f"{nm}_visits_per_month": k / (L.sum() / 30.4375), f"{nm}_p_budget": np.mean([(G.random(len(rate)) < rate).mean() >= np.mean(hit) - 1e-12 for _ in range(n)])}
    return out

def dev(root):
    import warnings; warnings.simplefilter("ignore"); best = {}
    F = {f: load(root, f) for f in "AB"}; rows = []
    for h in ("self", "peers", "both"):
        S = {f: score_cases(x[0], x[2], h)[0] for f, x in F.items()}; a = pd.concat([d.assign(farm=f, asset=f + d.asset.astype(str)) for f, d in S.items()]); a.to_csv(f"results/care_sensors_dev_{h}.csv", index=False); cov = a.score.notna().mean(); r = dict(how=h, covered=cov)
        if cov > .3 and a.dropna(subset=["score"]).fault.nunique() == 2: r |= summary(a); best[h] = r["auc"] if cov >= .8 else -1
        rows.append(r)
    d = pd.DataFrame(rows); d.to_csv("results/care_sensors_dev.csv", index=False); print(d.round(3).to_string()); print("SELECTED", max(best, key=best.get)); print("ALLDONE dev")

def test(root, how, farms="CAB", others="yes"):
    import warnings; warnings.simplefilter("ignore"); rows = []
    for f in farms:
        C, use, N, T = load(root, f)
        for h in [x for x in ("self", "peers", "both") if (x == how) == (others == "no")]:
            d, E = score_cases(C, N, h); d["sensor"] = [T[use[int(j)]] if j >= 0 else "" for j in d.top]; d.to_csv(f"results/care_sensors_cases_{f}_{h}.csv", index=False)
            for g, q in (("all", d), ("thermal", d[~d.fault | d.text.str.contains(THERMAL, case=False)])):
                if q.dropna(subset=["score"]).fault.nunique() < 2: rows.append(dict(farm=f, how=h, group=g, covered=q.score.notna().mean())); continue
                rows.append(dict(farm=f, how=h, group=g, covered=q.score.notna().mean(), **summary(q), **practical(q, E)))
            if h == how: print(f); print(d[d.fault].sort_values("score")[["case", "asset", "days", "score", "sensor", "text"]].assign(text=lambda x: x.text.str[:60]).round(2).to_string())
    d = pd.DataFrame(rows); d.to_csv(f"results/care_sensors_test_{farms}_{others}.csv", index=False); print(d.round(3).T.to_string()); print("ALLDONE test")

if __name__ == "__main__": dict(cache=cache, align=align, dev=dev, test=test)[sys.argv[1]](*sys.argv[2:])
