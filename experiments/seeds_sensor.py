"""Training seeds of LightGBM per sensor, uncertain service records and block length (PROTOCOL_CONFIRM.md, last section).
python -m experiments.seeds_sensor fit ROOT FARM SEED | credit ROOT | blocks ROOT | sum"""
from experiments.stress import *

def signals(m, Xs, ok, sg, nd, N, lo):
    """-> residuals (sensors, turbines, N), merged score, daily evidence inputs against the own past and the fleet."""
    ns = Xs[0].shape[1] - nd; n = len(Xs); R = np.full((ns, n, N), np.nan, "float32"); S = np.full((n, N), np.nan)
    for i in range(n): R[:, i, ok[i]] = residuals(m, Xs[i][:N][ok[i]]).T; S[i, ok[i]] = np.maximum(top3(R[:, i, ok[i]].T), 1e-6)
    R[:, :, :lo] = np.nan; S[:, :lo] = np.nan; return R, S, dict(own=np.stack([own_daily(r, ok) for r in R], 1), fleet=np.stack([daily_gap(r, ok) for r in R], 1))

def replay(R, S, G, m, ok, sg, nd, svk, W0, lists, tag):
    """The account on every set of warnings; lists: (rep, f, warnings, sensors) -> runs and hits."""
    T = svk.shape[1]; ms = {k: standard(v, W0, "sd") for k, v in G.items()}; M, HH = [], []
    for rep, f, fl, ch in lists:
        X = {k: v.copy() for k, v in G.items()}; Z = S.copy()
        for j, (i, a, z) in enumerate(fl):
            c = ch[j]; p, u = a // 144, z // 144; Y = R[c][:, a:z].copy(); Y[i] = warm(Y[i], f, sg[i][nd + c], m.sd[c]); X["own"][i, c, p:u] = own_daily(Y[i:i + 1], ok[i:i + 1, a:z])[0]; X["fleet"][i, c, p:u] = daily_gap(Y, ok[:, a:z])[i]; B = R[:, i, a:z].copy(); B[c] = Y[i]; o = ok[i, a:z]; Z[i, a:z][o] = np.maximum(top3(B[:, o].T), 1e-6)
        ev = {"merged": (evidence(Z, W0)[:, :T], REF)} | {k: (smooth3((X[k] - ms[k][0]) / ms[k][1], 7)[:, :, :T], REFS) for k in X}
        for k, (v, l) in ev.items(): r = run(mask(lag(v), svk), svk, BETA, 1., start=W0 * 7, learn=l); h = hits(r["tickets"], fl); w = r.get("why"); HH.extend(dict(**tag, rep=rep, f=f, signal=k, warning=j, turbine=fl[j][0], hit=x, named=np.nan if w is None or not x else int(w[fl[j][0], fl[j][1] // 144:fl[j][2] // 144][r["tickets"][fl[j][0], fl[j][1] // 144:fl[j][2] // 144] > 0][0] == ch[j])) for j, x in enumerate(h)); M.append(dict(**tag, rep=rep, f=f, signal=k, visits=int(r["tickets"].sum()), excess=float((lambda x: max(x[j:].max() - x[j] for j in range(len(x))))(np.cumsum(np.r_[0, r["tickets"].sum(0) - r["income"]]))), C=r["C"]))
    return M, HH

def fit(root, farm, seed):
    seed = int(seed); Xs, ok, sg, fit_, nd, tgt = matrices(root, farm); f_ = f"{root}/data/proc/lgbm_sensors_{farm}" + (f"_s{seed}" if seed else "") + ".pkl"
    m = pickle.load(open(f_, "rb")) if os.path.exists(f_) else make(f"lgbm_s{seed}").fit(np.concatenate([x[g & fit_] for x, g in zip(Xs, ok)]), nd); keep(m, f_); print("model", farm, seed, flush=True); tag = dict(farm=farm, seed=seed)
    L, _, svk, W0, *_ = prepare(root, farm, "sensor"); lo = E.W17 * WEEK; N = min(len(ok[0]) // 144, svk.shape[1]) * 144; full = len(ok[0]) // WEEK * WEEK if farm == "towie" else N; R, S, G = signals(m, Xs, np.stack(ok)[:, :full], sg, nd, full, lo); del Xs
    ok = np.stack(ok)[:, :full]; M, HH = replay(R[:, :, :N], S[:, :N], {k: v[:, :, :N // 144] for k, v in G.items()}, m, ok[:, :N], sg, nd, svk, W0, [(r, f, fl, ch) for _, r, f, _, fl, ch in L], tag | dict(period="main"))
    if seed == 0 and not os.path.exists(f"{root}/data/proc/lgbmgap_{farm}.npz"): np.savez_compressed(f"{root}/data/proc/lgbmgap_{farm}.npz", **G)
    if farm == "towie":
        from experiments import fresh as F
        s2 = known(np.load(F.P(root, "truth.npz"))["stop"], 288); Q = pickle.load(open(F.P(root, "gap.pkl"), "rb")); a, b = replay(R, S, G, m, ok, sg, nd, s2, F.W0, [(r, f, fl, ch) for r, (fl, ch) in enumerate(Q["W"]) for f in DT], tag | dict(period="later")); M += a; HH += b
    pd.DataFrame(M).to_csv(f"results/seedsensor_{farm}_{seed}.csv", index=False); h = pd.DataFrame(HH); h.to_csv(f"results/seedsensorhit_{farm}_{seed}.csv.gz", index=False); print(h.groupby(["period", "signal"]).hit.mean().round(4)); print("ALLDONE seeds", farm, seed)

def producing(W, hours):
    """Proof of operation at midnight: some 10-minute mean power above zero in the last `hours` hours."""
    n, T = len(W), W.shape[1] // 144; x = np.cumsum(np.c_[np.zeros(n, int), np.nan_to_num(W[:, :T * 144]) > 0], 1); m = np.arange(T) * 144; return x[:, m] - x[:, np.maximum(m - hours * 6, 0)] > 0

def worst(x): x = np.cumsum(np.r_[0., x]); return float((x - np.minimum.accumulate(x)).max())
def busiest(k, y, w=91): c, i = np.cumsum(np.r_[0, k]), np.cumsum(np.r_[0., y]); return float(((c[w:] - c[:-w]) / (i[w:] - i[:-w])).max())

def credit(root):
    from experiments import fresh as F
    W = np.stack([d.ActPower.to_numpy("float32") for d in F.load(root)]); L, sv, svk, W0, e0, e1, _, _ = prepare(root, "towie", "sensor"); n, T = svk.shape; s = slice(e0 * 7, e1 * 7); y18 = slice(int(np.searchsorted(E.IDX, pd.Timestamp("2018-01-01"))) // 144, int(np.searchsorted(E.IDX, pd.Timestamp("2021-01-01"))) // 144)
    med = np.nanmedian(W, 0); d = known(((W <= 0) & (np.nan_to_num(med) > 100))[:, :T * 144], 288); q = float((d & ~svk)[:, y18].sum() / d[:, y18].sum()); print("share booked in error 2018-2020", q, "in the test period", float((d & ~svk)[:, s].sum() / d[:, s].sum())); C = capacity(BETA, n); r0 = BETA / 30.4375; M, HH = [], []
    rules_ = {"published": (svk, BETA), "derived": (d, BETA), "derived, income lowered": (d, BETA * (1 - q)), "produced in 24 h": (producing(W[:, :T * 144], 24), BETA), "produced in 48 h": (producing(W[:, :T * 144], 48), BETA)}
    for nm, (x, b) in rules_.items():
        true = r0 * svk[:, s].sum(0); book = b / 30.4375 * x[:, s].sum(0)
        for _, rep, f, v0, fl, ch in L:
            k = run(mask(lag(v0), x), x, b, 1., start=W0 * 7, learn=REFS, cap=C)["tickets"]; c = k[:, s].sum(0); h = hits(k, fl)
            M.append(dict(rule=nm, period="2021-2024", rep=rep, f=f, days_out=int((~x[:, s]).sum()), missed=int((x & ~svk)[:, s].sum()), wrong=int((~x & svk)[:, s].sum()), booked=book.sum(), true=true.sum(), E=worst(book - true), visits=int(c.sum()), beyond_booked=worst(c - book), beyond_true=worst(c - true), C=C, busiest_true=busiest(c, true), recall=np.mean(h))); HH.extend(dict(rule=nm, rep=rep, f=f, warning=j, turbine=fl[j][0], hit=x_) for j, x_ in enumerate(h))
    Q = pickle.load(open(F.P(root, "gap.pkl"), "rb")); mu, sd = standard(Q["G"], F.W0, "sd"); dn = known(np.load(F.P(root, "truth.npz"))["stop"], 288); T2 = dn.shape[1]; s = slice(F.e0 * 7, F.e1 * 7)
    for nm, x in (("derived", dn), ("produced in 24 h", producing(W[:, :T2 * 144], 24)), ("produced in 48 h", producing(W[:, :T2 * 144], 48))):
        for rep, (fl, ch) in enumerate(Q["W"]):
            for f in DT:
                X = Q["G"].copy()
                for j, (i, a, z) in enumerate(fl): X[i, ch[j], a // 144:z // 144] = Q["new"][rep, j, f]
                k = run(mask(lag(smooth3((X - mu) / sd, 7)), x), x, BETA, 1., start=F.W0 * 7, learn=REFS)["tickets"]; c = k[:, s].sum(0); y = r0 * x[:, s].sum(0); M.append(dict(rule=nm, period="later", rep=rep, f=f, days_out=int((~x[:, s]).sum()), booked=y.sum(), visits=int(c.sum()), beyond_booked=worst(c - y), C=C, busiest_booked=busiest(c, y), recall=np.mean(hits(k, fl))))
    m = pd.DataFrame(M); m.to_csv("results/credit_runs.csv", index=False); pd.DataFrame(HH).to_csv("results/credit_hits.csv.gz", index=False); assert (m.beyond_booked <= C + 1e-6).all() and (m.beyond_true.dropna() <= (m.E + C + 1e-6)[m.beyond_true.notna()]).all()
    o = m.groupby(["period", "rule"], sort=False).agg(days_out=("days_out", "first"), missed=("missed", "first"), wrong=("wrong", "first"), booked=("booked", "first"), true=("true", "first"), E=("E", "first"), visits=("visits", "mean"), beyond_true=("beyond_true", "max"), beyond_booked=("beyond_booked", "max"), busiest_true=("busiest_true", "max"), busiest_booked=("busiest_booked", "max"), recall=("recall", "mean")).reset_index(); o["C"] = C; o.to_csv("results/credit_table.csv", index=False); print(o.round(3).to_string()); print("ALLDONE credit")

def blocks(root):
    from experiments import fresh as F
    H = pd.concat(map(pd.read_csv, sorted(glob.glob("results/causalhit_*.csv.gz")))); H = H[H.case == "causal"].merge(pd.concat(map(pd.read_csv, sorted(glob.glob("results/stress_days_*.csv")))), on=["farm", "rep", "warning"]); H["ev"] = np.where(H.kind == "sensor", "sensor", "detectors"); H = H[(H.ev == "sensor") | (H.test == "score")]
    h = pd.read_csv("results/fresh_hits.csv.gz"); h = h[(h.kind == "sensor") & (h.baseline.astype(str) == "2017")]; W = pickle.load(open(F.P(root, "gap.pkl"), "rb"))["W"]; h["day"] = [W[r][0][j][1] // 144 for r, j in zip(h.rep, h.warning)]; h["farm"], h["ev"] = "later period", "sensor"; H = pd.concat([H, h]); rows = []
    for (ev, farm), g in H.groupby(["ev", "farm"], sort=False):
        for w in (60, 91, 180): x = g.assign(turbine=(g.day - g.day.min()) // w); d = boot(x, "account", "weekly quota"); rows.append(dict(ev=ev, farm=farm, block=w, blocks=x.turbine.nunique(), diff=d[0], lo=d[1], hi=d[2]))
    d = pd.DataFrame(rows); d.to_csv("results/blocklength.csv", index=False); print(d.round(1).to_string()); print("ALLDONE blocks")

def total():
    h = pd.concat(map(pd.read_csv, sorted(glob.glob("results/seedsensorhit_*.csv.gz")))); m = pd.concat(map(pd.read_csv, sorted(glob.glob("results/seedsensor_*.csv")))); print("bound", (m.excess <= m.C + 1e-6).all(), len(m), "runs"); J = ["farm", "rep", "f", "warning"]; rd = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(p))))
    a = rd("results/lgbmfarmhit_*.csv.gz"); a = a[(a.case == "causal") & (a.policy == "account")]; b = h[(h.period == "main") & (h.seed == 0)].merge(a, on=J + ["signal"]); print("seed 0 equal to the earlier run", len(b), float((b.hit_x == b.hit_y).mean()))
    l = pd.read_csv("results/stress_laterhit.csv.gz"); l = l[l.policy == "account"]; x = h[(h.period == "later") & (h.seed == 0)].assign(signal=lambda q: q.signal.map({"own": "LightGBM per sensor, own past", "fleet": "LightGBM per sensor, own past and fleet"})).merge(l, on=["rep", "f", "warning", "signal"]); print("later period, seed 0 equal", len(x), float((x.hit_x == x.hit_y).mean()))
    c = rd("results/causalhit_*_sensor.csv.gz"); c = c[(c.case == "causal") & (c.policy == "account")].assign(period="main"); t = l[l.signal == "Temperature, own past and fleet"].assign(farm="towie", period="later"); t = pd.concat([c, t]).assign(signal="temperature", seed=0); rows, out = [], []
    for (p, farm), g in h.groupby(["period", "farm"], sort=False):
        q = pd.concat([g, t[(t.period == p) & (t.farm == farm)]])
        for (s, k), y in g.groupby(["signal", "seed"], sort=False): out.append(dict(period=p, farm=farm, signal=s, seed=k, recall=100 * y.hit.mean(), caught=int(y.hit.sum()), warnings=len(y), named=int(y.named.sum())))
        for u, v in (("fleet", "temperature"), ("own", "temperature"), ("fleet", "merged"), ("fleet", "own"), ("own", "merged")): d = boot(q, u, v, "signal"); rows.append(dict(period=p, farm=farm, what=f"{u} minus {v}", diff=d[0], lo=d[1], hi=d[2]))
    o = pd.DataFrame(out); o.to_csv("results/seedsensorsum_recall.csv", index=False); print(o.pivot_table(index=["period", "farm", "signal"], columns="seed", values="recall").round(1).to_string()); print(o.groupby(["period", "farm", "signal"])[["caught", "warnings", "named"]].sum().to_string()); d = pd.DataFrame(rows); d.to_csv("results/seedsensorsum_diff.csv", index=False); print(d.round(1).to_string()); print("ALLDONE sum")

if __name__ == "__main__": dict(fit=fit, credit=credit, blocks=blocks, sum=total)[sys.argv[1]](*sys.argv[2:])
