"""Message evidence (PROTOCOL_CONFIRM.md).  python -m experiments.messages cache ROOT FARM | dev ROOT | test ROOT FARM RULE | sum"""
from experiments.learn import *
import pickle, zipfile
TH = np.log([2., 5., 15.]); GAP, PRI, W14 = 28, 60., 14
RULES_M = {f"h{h}-{c}-{r}": (h, c, r) for h in (7, 28) for c in ("days", "new") for r in ("both", "farm")}

def cache(root, farm):
    """-> codes, X (n, codes, days) bool, stopped hours (n, days), names."""
    S, tr, fl = setup(root, farm, "pca"); n, T = len(S), S.shape[1] // 144; t0 = E.IDX[0].floor("D")
    if farm == "towie":
        L = []
        for y in range(2016, 2025):
            with zipfile.ZipFile(f"{root}/data/raw/towie/{y}.zip") as z: L += [pd.read_csv(z.open(k), usecols=["TimeOn", "StationNr", "Alarmcode"]) for k in z.namelist() if "tblAlarmLog" in k]
        d = pd.concat(L); d["i"] = d.StationNr - 2304510; d["t"] = pd.to_datetime(d.TimeOn, errors="coerce"); d["c"] = d.Alarmcode; names = {}
        st = np.nan_to_num(np.load(f"{root}/data/proc/shutdown.npy")[:, :T * 144]).reshape(n, T, 144).sum(2) / 3600
    else:
        from experiments.confirm import farm as load
        down = load(root, farm)[6]; st = down[:, :T * 144].reshape(n, T, 144).sum(2) / 6
        d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/proc/{'kel' if farm == 'kelmarsh' else 'pen'}stat_20*.parquet"))]).drop_duplicates(); d["t"] = pd.to_datetime(d["Timestamp start"], errors="coerce"); d["c"] = pd.to_numeric(d.Code, errors="coerce"); d["i"] = pd.to_numeric(d.i, errors="coerce"); names = d.dropna(subset=["c"]).groupby("c").Message.first().to_dict()
    d = d.dropna(subset=["t", "c", "i"]); d["d"] = (d.t - t0).dt.days; d = d[(d.d >= 0) & (d.d < T) & d.i.between(0, n - 1)]; codes, k = np.unique(d.c.to_numpy(), return_inverse=True); X = np.zeros((n, len(codes), T), bool); X[d.i.astype(int), k, d.d] = True
    pickle.dump(dict(codes=codes, X=X, stop=st.astype("float32"), names=names), open(f"{root}/data/proc/msg_{farm}.pkl", "wb")); print(farm, X.shape, "code-days per turbine-day", (X.sum() / n / T).round(2)); print("ALLDONE cache")

def evidence_m(X, sv, h, count, ref):
    """-> evidence (n, days) and index of the leading code. Day d uses days up to d-1 and rates up to d-1-GAP."""
    n, C, T = X.shape; X = X & sv[:, None]; Y = X.copy()
    if count == "new":
        for k in range(1, 8): Y[:, :, k:] &= ~X[:, :, :-k]
    cs = np.zeros((n, C)); nd = np.zeros(n); M = np.zeros((n, C, len(TH)), "float32"); g = .5 ** (1 / h); ev = np.full((n, T), np.nan); top = np.full((n, T), -1, np.int32); a = (np.exp(TH) - 1)
    for d in range(T):
        if d > 0: m = M.reshape(n, -1); b = m.max(1); ev[:, d] = b + np.log(np.exp(m - b[:, None]).mean(1)); top[:, d] = m.argmax(1) // len(TH)
        if d >= GAP + 1: q = d - GAP - 1; cs += Y[:, :, q]; nd += sv[:, q]
        r = cs.sum(0) / max(nd.sum(), 1); own = (cs + PRI * r) / (nd[:, None] + PRI) if ref == "both" else np.repeat(r[None], n, 0)
        on = sv[:, d]; y = Y[:, :, d].astype(float); f = ((y * on[:, None]).sum(0) - y * on[:, None] + 1) / ((own * on[:, None]).sum(0) - own * on[:, None] + 1); lam = np.clip(own * f, .002, 1)
        N = g * np.maximum(0, M) + y[:, :, None] * TH - lam[:, :, None] * a; M = np.where(on[:, None, None], N, g * M).astype("float32")
    return ev, top

def trail(V, w=W14): c = np.cumsum(np.c_[np.zeros((len(V), 1)), np.nan_to_num(V)], 1); T = V.shape[1]; return np.stack([c[:, d] - c[:, max(0, d - w)] for d in range(T)], 1)      # sum over the w days before d
def base(Q, sv): return dict(stops=trail(Q["stop"]), codes=np.stack([Q["X"][:, :, max(0, d - W14):d].any(2).sum(1) for d in range(sv.shape[1])], 1).astype(float))
def pct(ev, sv): return pd.DataFrame(np.where(sv, ev, np.nan)).rank(pct=True).to_numpy() - .5 / np.maximum(sv.sum(0), 1)       # average rank, 0.5 = middle of the farm

def lift(P, ok, clean, fl, seed=0, n=5000):
    """P, ok (n, days); clean (n, days): fault-free. -> per outage: window mean minus the turbine's clean mean; n null sums."""
    V = np.where(ok, P, np.nan); k = trail(np.isfinite(V).astype(float)); m = np.where(k >= 5, trail(V) / np.maximum(k, 1), np.nan); allc = trail(clean.astype(float)) == W14; g = np.random.default_rng(seed); out, null = [], []
    for i, a, z in fl:
        e = z // 144; pool = m[i][allc[i] & np.isfinite(m[i])]
        if not np.isfinite(m[i, e]) or len(pool) < 30: continue
        out.append((i, m[i, e] - pool.mean(), m[i, e])); null.append(g.choice(pool, n) - pool.mean())
    return pd.DataFrame(out, columns=["turbine", "lift", "pct"]), np.array(null)

def pval(o, null): return (1 + (null.mean(0) >= o.lift.mean() - 1e-12).sum()) / (null.shape[1] + 1)

def context(root, farm, dev=False):
    S, tr, fl = setup(root, farm, "pca"); T = S.shape[1] // 144; tr = tr[:, :T * 144]; cut = np.searchsorted(E.IDX, pd.Timestamp("2021-01-01")) // WEEK; s0 = E.W18; e0, e1 = (s0, cut) if dev else (cut if farm == "towie" else s0, T // 7)
    sv = (tr >= 0).reshape(len(S), T, 144).mean(2) > .5; cl = (tr == 0).reshape(len(S), T, 144).all(2); per = np.zeros(T, bool); per[e0 * 7:e1 * 7] = True; F = [f for f in fl if f[1] >= e0 * WEEK and f[2] < e1 * WEEK]
    return pickle.load(open(f"{root}/data/proc/msg_{farm}.pkl", "rb")), sv, cl & per, F, s0, e0, e1

def dev(root):
    Q, sv, cl, F, s0, e0, e1 = context(root, "towie", True); z = e1 * 7; X, sv, cl = Q["X"][:, :, :z], sv[:, :z], cl[:, :z]; Q = dict(X=X, stop=Q["stop"][:, :z]); rows = []; A = {k: evidence_m(X, sv, *r)[0] for k, r in RULES_M.items()} | base(Q, sv)
    for k, v in A.items(): o, nl = lift(pct(v, sv), sv, cl, F); rows.append(dict(rule=k, n=len(o), lift=o.lift.mean(), pct=o.pct.mean(), p=pval(o, nl), above20=(v[cl] > np.log(20)).mean() if k in RULES_M else np.nan))
    d = pd.DataFrame(rows); d.to_csv("results/messages_dev.csv", index=False); print(d.round(4).to_string()); b = d[d.rule.isin(RULES_M)].sort_values("lift").iloc[-1]; print("SELECTED", b.rule, "GATE", "passed" if b.p < .05 else "NOT passed"); print("ALLDONE dev")

def test(root, farm, combo="ms"):
    """The frozen combination, its parts and the baselines; the account runs on the combination."""
    Q, sv, cl, F, s0, e0, e1 = context(root, farm); V = sources(root, farm, Q, sv, s0); top = evidence_m(Q["X"], sv, *RULES_M["h28-new-farm"])[1]; N = {k: normal_score(v, sv) for k, v in V.items()}; ev = sum(N[k] for k in combo)
    A = dict(message=ev, message_only=V["m"], stops=V["s"], codes=base(Q, sv)["codes"], sensor=V["t"]); O, nl = {}, {}
    for k, v in A.items(): O[k], nl[k] = lift(pct(v, sv), sv, cl, F)
    go = lambda v: run(np.where(sv, v, np.nan), sv, BETA, 1., start=s0 * 7, learn=("ref", 90.)); r = go(ev); t = r["tickets"]; g = np.random.default_rng(0); fake = np.array([hits(go(smooth(g.normal(size=ev.shape), 7))["tickets"], F) for _ in range(200)]); h = np.array(hits(t, F)); q = met(t, sv, e0, e1, F); assert q["excess"] <= r["C"] + 1e-6
    L = [str(Q["names"].get(Q["codes"][top[i, z // 144]], Q["codes"][top[i, z // 144]])) for i, a, z in F]
    pickle.dump(dict(O=O, null=nl, hits=h, hits_stops=np.array(hits(go(N["s"])["tickets"], F)), fake=fake, met=q, top=L, F=F, share=share(t, e0, e1), above20=(V["m"][cl] > np.log(20)).mean()), open(f"results/messages_test_{farm}.pkl", "wb")); print("ALLDONE test", farm)

def total():
    R = {f: pickle.load(open(f"results/messages_test_{f}.pkl", "rb")) for f in ("towie", "kelmarsh", "penmanshiel")}; rows = []; pool = {}
    for k in R["towie"]["O"]:
        o = pd.concat([r["O"][k].assign(farm=f) for f, r in R.items()]); nl = np.concatenate([r["null"][k] for r in R.values()]); pool[k] = o
        for f, r in R.items(): rows.append(dict(evidence=k, farm=f, n=len(r["O"][k]), lift=r["O"][k].lift.mean(), pct=r["O"][k].pct.mean(), p=pval(r["O"][k], r["null"][k])))
        rows.append(dict(evidence=k, farm="POOLED", n=len(o), lift=o.lift.mean(), pct=o.pct.mean(), p=pval(o, nl)))
    d = pd.DataFrame(rows); d.to_csv("results/messages_test.csv", index=False); print(d.round(4).to_string()); a = pool["message"]; g = np.random.default_rng(0)
    for b in ("stops", "codes"):
        x = a.lift.to_numpy() - pool[b].lift.to_numpy(); u = (a.farm + a.turbine.astype(str)).to_numpy(); I = [np.flatnonzero(u == v) for v in np.unique(u)]; B = [x[np.concatenate([I[j] for j in g.integers(0, len(I), len(I))])].mean() for _ in range(5000)]; print("M3 message -", b, x.mean().round(4), np.quantile(B, [.025, .975]).round(4))
    h, f = np.concatenate([r["hits"] for r in R.values()]), np.concatenate([r["fake"] for r in R.values()], 1); print("M2 visited", h.sum(), "of", len(h), "random", f.sum(1).mean().round(2), "p", ((1 + (f.sum(1) >= h.sum()).sum()) / (len(f) + 1)).round(4))
    for k, r in R.items(): print(k, "visited", r["hits"].sum(), "of", len(r["F"]), "random", r["fake"].sum(1).mean().round(1), {a: round(float(b), 3) for a, b in r["met"].items()}, "top turbine", round(float(r["share"]), 2), "above20", round(float(r["above20"]), 3)); print("   ", pd.Series(r["top"]).value_counts().head(8).to_dict())
    print("visited with stops alone", sum(r["hits_stops"].sum() for r in R.values())); print("ALLDONE sum")

SRC = dict(m="message", s="stops", t="sensor"); COMBOS = ("ms", "mt", "st", "mst")

def normal_score(v, sv):
    from scipy.stats import norm
    return np.nan_to_num(norm.ppf(pct(v, sv)))

def sensor_ev(root, farm, sv, s0):
    """Largest channel of the frozen evidence per sensor, lagged by one day."""
    from experiments.sensors import standard, smooth3; import warnings; warnings.simplefilter("ignore"); G = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb"))["G"]; mu, sd = standard(G, s0, "sd"); w = np.nanmax(smooth3((G - mu) / sd, 7), 1); out = np.full(sv.shape, np.nan); T = min(sv.shape[1], w.shape[1] + 1); out[:, 1:T] = w[:, :T - 1]; return out

def sources(root, farm, Q, sv, s0, rule="h28-new-farm"): return dict(m=evidence_m(Q["X"], sv, *RULES_M[rule])[0], s=base(Q, sv)["stops"], t=sensor_ev(root, farm, sv, s0))

def dev2(root):
    Q, sv, cl, F, s0, e0, e1 = context(root, "towie", True); z = e1 * 7; sv, cl = sv[:, :z], cl[:, :z]; Q = dict(X=Q["X"][:, :, :z], stop=Q["stop"][:, :z]); V = sources(root, "towie", Q, sv, s0); N = {k: normal_score(v, sv) for k, v in V.items()}; rows = []; L = {}
    for c in ("m", "s", "t") + COMBOS: o, nl = lift(pct(sum(N[k] for k in c), sv), sv, cl, F); L[c] = o.lift.to_numpy(); rows.append(dict(sources="+".join(SRC[k] for k in c), key=c, n=len(o), lift=o.lift.mean(), pct=o.pct.mean(), p=pval(o, nl), minus_stops=(L[c] - L["s"]).mean() if "s" in L else np.nan))
    d = pd.DataFrame(rows); d.to_csv("results/messages_dev2.csv", index=False); print(d.round(4).to_string()); b = d[d.key.isin(COMBOS)].sort_values("lift").iloc[-1]; print("SELECTED", b.sources, "GATE 2", "passed" if "m" in b.key and b.lift > d.lift[1] else "NOT passed"); print("ALLDONE dev2")

if __name__ == "__main__": dict(dev2=dev2, cache=cache, dev=dev, test=test, sum=total)[sys.argv[1]](*sys.argv[2:])
