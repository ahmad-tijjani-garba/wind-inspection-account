"""R-C (3)-(6): one residual per sensor from a fitted normal-behaviour model, in place of the raw temperature (PROTOCOL_CONFIRM.md).
python -m experiments.channels ROOT penmanshiel lgbm|maskedae"""
from experiments.causal import *
from experiments.confirm import farm as load
from alarmbudget.detectors import make

def residuals(m, X):
    """(samples, sensors): reading minus the model's expectation, sensors only."""
    if hasattr(m, "ms"): return np.stack([(X[:, m.nd + j] - q.predict(X[:, :m.nd])) / d for j, (q, d) in enumerate(zip(m.ms, m.sd))], 1).astype("float32")
    t = m.t; Z = t.as_tensor(np.clip(X, -30, 30), dtype=t.float32); p = Z.shape[1]; g = t.Generator().manual_seed(1); Q = (t.rand(4, p, generator=g) < .5).float(); Q = t.cat([Q, 1 - Q]); out = []
    with t.no_grad():
        for b in np.array_split(np.arange(len(Z)), len(Z) // 20000 + 1): x = Z[b]; out.append(sum((x - m.n(t.cat([x * (1 - M), M.expand_as(x)], 1))) * M for M in Q) / 4)
    return t.cat(out).numpy()[:, m.nd_:]

def keep(m, f):
    """Store a fitted model where it can be pickled, so that it need not be fitted again."""
    if os.path.exists(f): return
    try: b = pickle.dumps(m); open(f, "wb").write(b)
    except Exception as e: print("model not stored:", e)

def own_daily(R, ok): Y = np.where(ok, R, np.nan).reshape(len(R), -1, 144); return np.where(np.isfinite(Y).sum(2) >= 18, np.nanmedian(Y, 2), np.nan).astype("float32")

if __name__ == "__main__":
    root, name, det = sys.argv[1:4]; assert name == "penmanshiel"; idx, D, drv, tgt, pw, amb, down, out, oth, (a0, a1, a2) = load(root, name); n = len(D); fit = np.asarray((idx >= a0) & (idx < a1)); Xs, ok, sg_ = [], [], []
    for i, d in enumerate(D):
        d = d.copy(); d["pw1h"] = d[pw].rolling(6, min_periods=1).mean(); d["pw6h"] = d[pw].rolling(36, min_periods=1).mean(); d["amb6h"] = d[amb].rolling(36, min_periods=1).mean()
        X = d[drv + ["pw1h", "pw6h", "amb6h"] + tgt].to_numpy("float32"); r = pd.Series((d[pw] > 20).to_numpy() & ~down[i]); g = (r.rolling(18, min_periods=18).min().fillna(0).astype(bool).to_numpy()) & np.isfinite(X).all(1)
        mu, sg = X[g & fit].mean(0), X[g & fit].std(0) + 1e-6; Xs.append((X - mu) / sg); ok.append(g); sg_.append(sg)
    nd = len(drv) + 3; f_ = f"{root}/data/proc/{det}_sensors_{name}.pkl"; m = pickle.load(open(f_, "rb")) if os.path.exists(f_) else make(det).fit(np.concatenate([x[g & fit] for x, g in zip(Xs, ok)]), nd); m.nd_ = nd; keep(m, f_); print("fitted", det, len(tgt), "sensors", flush=True)
    L, sv, svk, W0, e0, e1, _, _ = prepare(root, name, "sensor"); T = sv.shape[1]; N = T * 144; ok = np.stack(ok)[:, :N]; R = np.full((len(tgt), n, N), np.nan, "float32")
    for i in range(n): R[:, i, ok[i]] = residuals(m, Xs[i][:N][ok[i]]).T
    G = {"own": np.stack([own_daily(r, ok) for r in R], 1), "fleet": np.stack([daily_gap(r, ok) for r in R], 1)}; ms = {k: standard(v, W0, "sd") for k, v in G.items()}; rmp = np.linspace(0, 1, LD14); M = []; Q = pickle.load(open(f"{root}/data/proc/sensorgap_{name}.pkl", "rb")); assert Q["ch"] == tgt
    for test, rep, f, v0, fl, ch in L:
        X = {k: v.copy() for k, v in G.items()}
        for j, (i, a, z) in enumerate(fl):
            Z = Xs[i][a:z].copy(); Z[:, nd + ch[j]] += (f * rmp / sg_[i][nd + ch[j]]).astype("float32"); o = ok[i, a:z]; new = np.full((len(tgt), LD14), np.nan, "float32"); new[:, o] = residuals(m, Z[o]).T if o.any() else new[:, o]
            for c in range(len(tgt)): Y = R[c][:, a:z].copy(); Y[i] = new[c]; X["own"][i, c, a // 144:z // 144] = own_daily(Y[i:i + 1], ok[i:i + 1, a:z])[0]; X["fleet"][i, c, a // 144:z // 144] = daily_gap(Y, ok[:, a:z])[i]
        for k, x in X.items():
            v = smooth3((x - ms[k][0]) / ms[k][1], 7); r = run(mask(lag(v), svk), svk, BETA, 1., start=W0 * 7, learn=REFS); q = r["tickets"]; w = r["why"]
            M.extend(dict(farm=name, rep=rep, f=f, policy=f"{det} residual, {'own past' if k == 'own' else 'fleet'}", warning=j, turbine=fl[j][0], hit=h, named=(w[fl[j][0], fl[j][1] // 144:fl[j][2] // 144] == ch[j]).any()) for j, h in enumerate(hits(q, fl)))
    d = pd.DataFrame(M); d.to_csv(f"results/channelhit_{name}_{det}.csv.gz", index=False); print(d.groupby(["policy", "f"]).hit.mean().unstack().round(3)); print("ALLDONE channels", det)
