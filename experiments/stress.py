"""Stress tests of the final method (PROTOCOL_CONFIRM.md, last section); fitted models and existing scores only.
python -m experiments.stress rules|shapes|power ROOT FARM | later ROOT | stops ROOT | null ROOT FARM sensor|causal|message CHUNK | sum"""
from experiments.channels_farms import *
FARMS = ["penmanshiel", "towie", "kelmarsh", "edp"]; DAYS = LD14 // 144; HZ = (1, 3, 7, 14, 30)
PRICE = {"rational": None, "linear": lambda u, r: 2 * r * u, "quadratic": lambda u, r: 4 * r * u * u, "logistic": lambda u, r: 1 / (1 + (1 - r) / r * np.exp(-10 * (u - .5))), "constant": lambda u, r: r, "none": lambda u, r: 1.}

def visits(k, w): c = np.c_[np.zeros(len(k), np.int32), np.cumsum(k, 1, dtype=np.int32)]; return c[w[..., 0], w[..., 2]] - c[w[..., 0], w[..., 1]]
def days(fl): return np.array([(i, a // 144, z // 144) for i, a, z in fl]).reshape(-1, 3)

def rules(root, farm):
    """T3, T4, T6, T9 and the first day of each warning for T8."""
    L, sv, svk, W0, e0, e1, _, _ = prepare(root, farm, "sensor"); n, T = sv.shape; C = capacity(BETA, n); d0 = W0 * 7; acc = access(root, farm, n, T) if farm in WIND else None; M, HH = [], []; Q = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb")); mu, sd = standard(Q["G"], W0, "sd"); s = slice(e0 * 7, e1 * 7)
    pd.DataFrame([dict(farm=farm, rep=rep, warning=j, day=q[1] // 144) for _, rep, f, _, fl, _ in L if f == DT[0] for j, q in enumerate(fl)]).to_csv(f"results/stress_days_{farm}.csv", index=False)
    for _, rep, f, v0, fl, ch in L:
        v = mask(lag(v0), svk); key = dict(farm=farm, rep=rep, f=f)
        def add(test, case, r, **more):
            k = r["tickets"] if isinstance(r, dict) else r; e = {}
            if isinstance(r, dict): e = dict(aborted=int(r["aborted"][:, s].sum()), lost=r["income"][s].sum() - k[:, s].sum() - r["balance"][s.stop - 1] + r["balance"][s.start - 1], tried3m=met((k | r["aborted"]), svk, e0, e1, [])["worst3m"])
            M.append(dict(**key, test=test, case=case, **e, **more, **score(k, svk, e0, e1, fl, C))); HH.extend(dict(**key, test=test, case=case, warning=j, turbine=fl[j][0], hit=h) for j, h in enumerate(hits(k, fl)))
        go_ = lambda l=REFS, **k: run(v, svk, BETA, 1., start=d0, learn=l, **k)
        for nm, p in PRICE.items(): add("price", nm, go_(price=p))
        add("price", "rational, evidence at least 3", go_(floor=3.))
        for m in (90, 365): add("memory", m, go_(memory=m))
        for h in (30., 60., 180., np.inf): add("half-life", h, go_(("max", h, 0.)))
        # the threshold receives 1.0 visits per turbine-month here instead of 0.5; the paper uses the corrected runs of experiments/regimes.py: budget
        add("fixed", "weekly threshold", threshold(v, W0)(1.)); add("fixed", "at once", quota(v, svk, 1, d0))
        if acc is not None:
            for c in (0., .5, 1.): add("abort", c, go_(access=acc[0], works=acc[1], crew=2, abort=c))
        X = Q["G"].copy()
        for j, (i, a, z) in enumerate(fl): p, q = a // 144, z // 144; X[i, ch[j], p:q] += f * RAMP; X[i, ch[j], q:q + 60] += f
        w = mask(lag(smooth3((X - mu) / sd, 7)[:, :, :T]), svk)
        for nm, l in (("reference", REFS), ("no reference", ("max", 1e-3, 0.)), ("named sensor", ("max-named", H, 0.))):
            k = go_(l)["tickets"]; c = visits(k, days(fl)); add("miss", nm, k, **{f"seen{q}": np.mean(1 - (1 - q) ** c) for q in (1., .8, .5)})
            k = run(w, svk, BETA, 1., start=d0, learn=l)["tickets"]; first = [np.flatnonzero(k[i, a:b]) + a for i, a, b in days(fl)]; ok = [(i, x[0], b) for (i, a, b), x in zip(days(fl), first) if len(x) and b + 60 <= T]
            M.append(dict(**key, test="stay", case=nm, caught=len(ok), **{f"again{g}": np.mean([k[i, x + 1:x + 1 + g].any() for i, x, b in ok]) if ok else np.nan for g in (30, 60)}))
    d = pd.DataFrame(M); d.to_csv(f"results/stress_rules_{farm}.csv", index=False); pd.DataFrame(HH).to_csv(f"results/stress_ruleshit_{farm}.csv.gz", index=False); a = d[d.test.isin(["price", "memory", "half-life", "abort"])]; assert (a.excess <= a.C + 1e-6).all(); print(d.groupby(["test", "case"]).recall.mean().round(3).to_string()); print("ALLDONE rules", farm)

def change(kind, f, base, rel):
    """Added degrees over a 14-day warning; base: the sensor's readings there, rel: power as a share of its usual maximum."""
    t = np.linspace(0, 1, LD14, dtype="float32")
    if kind == "stuck": x = np.flatnonzero(np.isfinite(base)); return (base[x[0]] if len(x) else np.nan) - base
    return {"one": f * t, "three": f * t, "accelerating": f * t * t, "on and off": f * t * (np.arange(LD14) // 288 % 2 == 0), "with load": f * t * np.nan_to_num(rel), "falling": -f * t, "offset": np.full(LD14, f)}[kind].astype("float32")

KINDS = ("one", "three", "accelerating", "on and off", "with load", "falling", "offset", "stuck")
def both(v, l): """Every sensor twice, with its departure and the negative of it: the largest absolute departure, one reference per direction."""; return np.concatenate([v, -v], 1), l

def shapes(root, farm, two=""):
    """T2; two: the two-sided variants and the merged score of upward residuals (X1) instead."""
    L, sv, svk, W0, e0, e1, _, _ = prepare(root, farm, "sensor"); n, T = sv.shape; N = T * 144; lo = E.W17 * WEEK; C = capacity(BETA, n); d0 = W0 * 7; Q = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb")); mt = standard(Q["G"], W0, "sd"); S, *_ = frame(root, farm, "pca"); okp = np.isfinite(S)[:, :N]; ch_, get = temps(root, farm); m = None
    if farm == "towie": P = pd.concat([pd.read_parquet(f, columns=["ActPower"]) for f in sorted(glob.glob(f"{root}/data/proc/towie_20*.parquet"))]); P = P[~P.index.duplicated()]; P = np.stack([P.loc[i].reindex(E.IDX).ActPower.to_numpy("float32")[:N] for i in range(n)])
    else: _, D, _, _, pw, *_ = load(root, farm); P = np.stack([d[pw].to_numpy("float32")[:N] for d in D]); del D
    P = np.clip(P / np.nanquantile(P, .99), 0, 1); X = np.stack([get(c)[:, :N] for c in ch_])
    if os.path.exists(f"{root}/data/proc/lgbmgap_{farm}.npz"):
        m = pickle.load(open(f"{root}/data/proc/lgbm_sensors_{farm}.pkl", "rb")); Xs, ok, sg_, _, nd, tgt = matrices(root, farm); assert list(tgt) == list(ch_); ok = np.stack(ok)[:, :N]; R = np.full((len(tgt), n, N), np.nan, "float32")
        for i in range(n): R[:, i, ok[i]] = residuals(m, Xs[i][:N][ok[i]]).T
        del Xs; Z0 = np.full((n, N), np.nan)
        for i in range(n): Z0[i, ok[i]] = np.maximum(top3(R[:, i, ok[i]].T), 1e-6)
        Z0[:, :lo] = np.nan; G = np.load(f"{root}/data/proc/lgbmgap_{farm}.npz")["fleet"]; ml = standard(G, W0, "sd")
    M, HH = [], []; up = (lambda x: np.maximum(x, 0)) if two else (lambda x: x)
    if two and m:
        for i in range(n): Z0[i, ok[i]] = np.maximum(top3(up(R[:, i, ok[i]].T)), 1e-6)
        Z0[:, :lo] = np.nan
    for test, rep, f, v0, fl, ch in L:
        g = np.random.default_rng(300 + rep); three = [np.r_[c, g.choice([x for x in range(len(ch_)) if x != c], 2, replace=False)] for c in ch]
        for kind in KINDS:
            if kind == "stuck" and f != DT[0]: continue
            A = Q["G"].copy(); B = G.copy() if m else None; Z = Z0.copy() if m else None
            for j, (i, a, z) in enumerate(fl):
                p, u = a // 144, z // 144; cs = three[j] if kind == "three" else [ch[j]]; F = R[:, i, a:z].copy() if m else None
                for c in cs:
                    dx = change(kind, f, X[c, i, a:z], P[i, a:z]); Y = X[c][:, a:z].copy(); Y[i] += dx; A[i, c, p:u] = daily_gap(Y, okp[:, a:z])[i]
                    if m: Y = R[c][:, a:z].copy(); Y[i] += dx / sg_[i][nd + c] / m.sd[c]; F[c] = Y[i]; B[i, c, p:u] = daily_gap(Y, ok[:, a:z])[i]
                if m: o = ok[i, a:z] & np.isfinite(F).all(0); Z[i, a:z][o] = np.maximum(top3(up(F[:, o].T)), 1e-6)
            ev = {"temperature": (mask(lag(smooth3((A - mt[0]) / mt[1], 7)[:, :, :T]), svk), REFS)}
            if m: ev |= {"lgbm per sensor": (mask(lag(smooth3((B - ml[0]) / ml[1], 7)[:, :, :T]), svk), REFS), "lgbm merged": (mask(lag(evidence(Z, W0)), svk), REF)}
            if two: ev = {f"{k}, {'two-sided' if v.ndim == 3 else 'upward'}": both(v, l) if v.ndim == 3 else (v, l) for k, (v, l) in ev.items()}
            for nm, (v, l) in ev.items(): k = run(v, svk, BETA, 1., start=d0, learn=l)["tickets"]; key = dict(farm=farm, rep=rep, f=f, kind=kind, signal=nm); M.append(dict(**key, **score(k, svk, e0, e1, fl, C))); HH.extend(dict(**key, warning=j, turbine=fl[j][0], hit=h) for j, h in enumerate(hits(k, fl)))
    d, h = pd.DataFrame(M), pd.DataFrame(HH)
    if two: d.to_csv(f"results/two_shapes_{farm}.csv", index=False); h.to_csv(f"results/two_shapeshit_{farm}.csv.gz", index=False); print(d.pivot_table(index="kind", columns="signal", values="recall").round(3).to_string()); print("ALLDONE two-sided", farm); return
    d.to_csv(f"results/stress_shapes_{farm}.csv", index=False); h.to_csv(f"results/stress_shapeshit_{farm}.csv.gz", index=False); print(d.pivot_table(index="kind", columns="signal", values="recall").round(3).to_string())
    o = pd.read_csv(f"results/causalhit_{farm}_sensor.csv.gz"); o = o[(o.case == "causal") & (o.policy == "account")].merge(h[(h.kind == "one") & (h.signal == "temperature")], on=["rep", "f", "warning"]); print("reference rows equal to the causal replay", len(o), float((o.hit_x == o.hit_y).mean())); print("ALLDONE shapes", farm)

def later(root, two=""):
    """T1; two: the two-sided variants (X1) instead."""
    from experiments import fresh as F
    svk = known(np.load(F.P(root, "truth.npz"))["stop"], 288); e0, e1, W0, N = F.e0, F.e1, F.W0, F.T; Q = pickle.load(open(F.P(root, "gap.pkl"), "rb")); D, Xs, ok, sg_, _ = F.matrices(root); nd = len(F.DRIVERS) + 3; m = pickle.load(open(f"{root}/data/proc/lgbm_sensors_towie.pkl", "rb")); ok = np.stack(ok)[:, :N]; ns = len(F.TEMPS); R = np.full((ns, 21, N), np.nan, "float32")
    for i in range(21): R[:, i, ok[i]] = residuals(m, Xs[i][:N][ok[i]]).T
    del Xs; ok[:, :E.W17 * WEEK] = False; raw = np.stack([own_daily(np.stack([d[c].to_numpy("float32")[:N] for d in D]), ok) for c in F.TEMPS], 1); del D
    G = dict(own=np.stack([own_daily(r, ok) for r in R], 1), fleet=np.stack([daily_gap(r, ok) for r in R], 1), raw=raw, temperature=Q["G"]); C = capacity(BETA, 21); M, HH = [], []
    def trail(x): y = pd.DataFrame(x.reshape(-1, x.shape[2]).T); return (x - y.rolling(28, min_periods=14).mean().shift(1).to_numpy().T.reshape(x.shape)).astype("float32")
    def robust(x): B = x[:, :, E.W17 * 7:W0 * 7]; c = np.nanmedian(B, 2, keepdims=True); return c, 1.4826 * np.nanmedian(np.abs(B - c), 2, keepdims=True) + .05
    ms = {k: standard(v, W0, "sd") for k, v in G.items()}; mt = standard(trail(raw), W0, "sd"); mr = robust(Q["G"])
    for rep, (fl, ch) in enumerate(Q["W"]):
        for f in DT:
            X = {k: v.copy() for k, v in G.items()}
            for j, (i, a, z) in enumerate(fl): c = ch[j]; p, u = a // 144, z // 144; Y = R[c][:, a:z].copy(); Y[i] = warm(Y[i], f, sg_[i][nd + c], m.sd[c]); X["own"][i, c, p:u] = own_daily(Y[i:i + 1], ok[i:i + 1, a:z])[0]; X["fleet"][i, c, p:u] = daily_gap(Y, ok[:, a:z])[i]; X["raw"][i, c, p:u] += f * RAMP; X["temperature"][i, c, p:u] = Q["new"][rep, j, f]
            z_ = {"LightGBM per sensor, own past": (X["own"], ms["own"]), "LightGBM per sensor, own past and fleet": (X["fleet"], ms["fleet"]), "Temperature, own past": (X["raw"], ms["raw"]), "Temperature, own last 28 days": (trail(X["raw"]), mt), "Temperature, own past and fleet": (X["temperature"], ms["temperature"]), "Temperature, own past and fleet, robust scale": (X["temperature"], mr)}
            for nm, (x, (c_, s_)) in z_.items():
                v = mask(lag(smooth3((x - c_) / s_, 7)), svk)
                if two:
                    if nm not in ("LightGBM per sensor, own past and fleet", "Temperature, own past and fleet"): continue
                    v, nm = both(v, None)[0], nm + ", two-sided"
                for pol, r in (("account", run(v, svk, BETA, 1., start=W0 * 7, learn=REFS)),) + ((("weekly quota", dict(tickets=quota(v, svk, 7, W0 * 7))),) if "fleet" in nm else ()):
                    k = r["tickets"]; key = dict(rep=rep, f=f, signal=nm, policy=pol)
                    if two and "why" in r: r["why"] = np.where(r["why"] < 0, -1, r["why"] % x.shape[1])
                    M.append(dict(**key, named=np.mean(named(r, dict(fl=fl, ch=ch))) if "why" in r else np.nan, **score(k, svk, e0, e1, fl, C))); HH.extend(dict(**key, warning=j, turbine=fl[j][0], hit=h) for j, h in enumerate(hits(k, fl)))
    d, h = pd.DataFrame(M), pd.DataFrame(HH)
    if two: d.to_csv("results/two_later.csv", index=False); h.to_csv("results/two_laterhit.csv.gz", index=False); print(d.groupby(["signal", "policy"]).agg(recall=("recall", "mean"), named=("named", "mean"), visits=("inspections", "mean"), worst3m=("worst3m", "max")).round(3).to_string()); print("ALLDONE two-sided later"); return
    d.to_csv("results/stress_later.csv", index=False); h.to_csv("results/stress_laterhit.csv.gz", index=False); print(d.groupby(["signal", "policy"]).agg(recall=("recall", "mean"), named=("named", "mean"), visits=("inspections", "mean"), worst3m=("worst3m", "max")).round(3).to_string())
    o = pd.read_csv("results/fresh_hits.csv.gz"); o = o[(o.kind == "sensor") & (o.baseline.astype(str) == "2017") & (o.policy == "account")].merge(h[(h.signal == "Temperature, own past and fleet") & (h.policy == "account")], on=["rep", "f", "warning"]); print("frozen rows equal to the earlier run", len(o), float((o.hit_x == o.hit_y).mean())); print("ALLDONE later")

def stops(root):
    """T5."""
    from experiments import fresh as F
    L, sv, svk, W0, e0, e1, _, _ = prepare(root, "towie", "sensor"); n, T = sv.shape; W = np.stack([d.ActPower.to_numpy("float32") for d in F.load(root)])[:, :T * 144]; med = np.nanmedian(W, 0); big = np.nan_to_num(med) > 100; C = capacity(BETA, n); M = []; s = slice(e0 * 7, e1 * 7)
    def service(stop): return known(stop, 288)
    Dv = {"published": svk, "power not above zero (used)": service((W <= 0) & big), "power below 5 % of the farm": service((W < .05 * med) & big), "also missing power": service(((W <= 0) | np.isnan(W)) & big)}
    for nm, x in Dv.items():
        o = dict(definition=nm, out=int((~x[:, s]).sum()), agree=int((~x & ~svk)[:, s].sum()), income=BETA / 30.4375 * x[:, s].sum())
        for _, rep, f, v0, fl, ch in L: k = run(mask(lag(v0), x), x, BETA, 1., start=W0 * 7, learn=REFS)["tickets"]; M.append(dict(**o, rep=rep, f=f, wasted=int((k.astype(bool) & ~svk)[:, s].sum()), **score(k, svk, e0, e1, fl, C)))
    d = pd.DataFrame(M); d.to_csv("results/stress_stops.csv", index=False); print(d.groupby("definition", sort=False).agg(out=("out", "first"), agree=("agree", "first"), income=("income", "first"), visits=("inspections", "mean"), wasted=("wasted", "mean"), recall=("recall", "mean"), worst3m=("worst3m", "max"), excess=("excess", "max")).round(3).to_string()); print("C", C, "ALLDONE stops")

def real(root, farm, kind):
    """-> evidence, service, first day, real outages in days, learning rule."""
    if kind == "message":
        from experiments.messages import context, sources, normal_score
        Q, sv, cl, F, s0, *_ = context(root, farm); V = sources(root, farm, Q, sv, s0); return np.where(sv, normal_score(V["m"], sv) + normal_score(V["s"], sv), np.nan), sv, s0 * 7, days(F), REF
    if kind == "causal": _, sv, svk, W0, _, _, r, fr = prepare(root, farm, "sensor"); return mask(lag(r), svk), svk, W0 * 7, days(fr), REFS
    from experiments.persist import held as h_
    S, sv, W0, F = h_(root, farm); G = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb"))["G"]; T = min(G.shape[2], sv.shape[1]); G, sv = G[:, :, :T], sv[:, :T]; m, sd = standard(G, W0, "sd"); return np.where(sv[:, None], smooth3((G - m) / sd, 7), np.nan), sv, W0 * 7, days(F), REFS

def sham(F, n, lo, T, sets, seed):
    """Outages without any signal: (sets, outages, 3) at random turbines and dates, and at the real turbines with random dates."""
    g = np.random.default_rng(seed); e = g.integers(lo + DAYS, T + 1, (2, sets, len(F))); i = np.stack([g.integers(0, n, (sets, len(F))), np.broadcast_to(F[:, 0], (sets, len(F)))]); return np.stack([i, e - DAYS, e], -1)

def season(L, g):
    """A shift of whole years, give or take 30 days, that is at least 30 days from both ends; short records only swap turbines."""
    y = [j for j in range(1, int(L // 365.25) + 1) if j * 365.25 + 30 < L - 30]; return int(g.choice(y) * 365.25 + g.integers(-30, 31)) if y else 0

def null(root, farm, kind, chunk, N=1000):
    """T7: visits to real outages at several horizons and to sham outages, for the evidence as it is and for N moved copies."""
    from experiments.persist import fill, move, EDGE
    v, sv, start, F, l = real(root, farm, kind); n, T = sv.shape; chunk = int(chunk); g = np.random.default_rng([chunk, 11]); W = fill(v); lo = max(start, int(F[:, 1].min()) - 30); Z = np.stack([np.c_[F[:, 0], np.maximum(F[:, 2] - h, 0), F[:, 2]] for h in HZ]); Sh = sham(F, n, lo, T, 1000, 5); go_ = lambda x: run(x, sv, BETA, 1., start=start, learn=l)["tickets"]
    def look(k): return (visits(k, Z) > 0), (visits(k, Sh) > 0).sum(2).astype(np.uint8)
    o, os_ = look(go_(v)); H_, S_, Y_ = [], [], []
    for _ in range(int(N)): h, s = look(go_(move(v, W, start, g.permutation(n), int(g.integers(EDGE, T - start - EDGE))))); H_.append(h); S_.append(s)
    for _ in range(int(N) // 5): Y_.append(look(go_(move(v, W, start, g.permutation(n), season(T - start, g))))[0])
    pickle.dump(dict(F=F, real=o, sham=os_, null=np.array(H_), nsham=np.array(S_), season=np.array(Y_), seasonal=season(T - start, np.random.default_rng(0)) > 0), open(f"results/stressnull_{kind}_{farm}_{chunk}.pkl", "wb")); print("ALLDONE null", kind, farm, chunk)

def power(root, farm, N=1000, sets=500):
    """T7, power: a share of the outages carries a warning of 6 degrees."""
    from experiments.persist import fill, move, EDGE
    L, sv, svk, W0, e0, e1, _, fr = prepare(root, farm, "sensor"); F = days(fr); n, T = svk.shape; start = W0 * 7; g = np.random.default_rng(3)
    v0, fl = next((v, fl) for _, rep, f, v, fl, _ in L if rep == 0 and f == 6); v = mask(lag(v0), svk); w = days(fl); W = fill(v); U = []
    for q in (0., .1, .2, .3, .5):
        x = sham(F, n, e0 * 7, T, sets, 9)[0]; c = int(round(q * len(F)))
        for s in range(sets): x[s, :c] = w[g.choice(len(w), c, replace=False)]
        U.append(x)
    U = np.stack(U); go_ = lambda x: (visits(run(x, svk, BETA, 1., start=start, learn=REFS)["tickets"], U) > 0).sum(2).astype(np.uint8); o = go_(v); R = [go_(move(v, W, start, g.permutation(n), int(g.integers(EDGE, T - start - EDGE)))) for _ in range(int(N))]; pickle.dump(dict(real=o, null=np.array(R)), open(f"results/stresspower_{farm}.pkl", "wb")); print("ALLDONE power", farm)

def total():
    rd = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(p)))); show = lambda t, x: print(f"\n== {t}\n" + x.to_string())
    m, h = rd("results/stress_rules_*.csv"), rd("results/stress_ruleshit_*.csv.gz"); m["case"], h["case"] = m.case.astype(str), h.case.astype(str); c = rd("results/causalhit_*_sensor.csv.gz"); c = c[(c.case == "causal") & (c.policy == "account")]; j = h[(h.test == "price") & (h.case == "rational")].merge(c, on=["farm", "rep", "f", "warning"]); print("account rows equal to the causal replay", len(j), (j.hit_x == j.hit_y).all())
    u = m[m.test != "stay"].groupby(["test", "case", "farm"], sort=False).agg(recall=("recall", "mean"), late=("late", "mean"), top=("top", "mean"), visits=("inspections", "mean"), aborted=("aborted", "mean"), lost=("lost", "mean"), load=("load", "mean"), worst3m=("worst3m", "max"), tried3m=("tried3m", "max"), low3m=("low3m", "min"), seen08=("seen0.8", "mean"), seen05=("seen0.5", "mean")).reset_index(); u.to_csv("results/stresssum_rules.csv", index=False); show("rules", u.round(3)); show("stay", m[m.test == "stay"].groupby(["case", "farm"])[["caught", "again30", "again60"]].mean().round(3)); rows = []
    for (farm, t), g in h[h.test.isin(["price", "memory", "half-life"])].groupby(["farm", "test"], sort=False):
        b = h[(h.farm == farm) & (h.test == "price") & (h.case == "rational")]
        for k in g.case.unique():
            if (t, k) != ("price", "rational"): d = boot(pd.concat([b.assign(p="base"), g[g.case == k].assign(p="alt")]), "alt", "base", "p"); rows.append(dict(farm=farm, test=t, case=k, diff=d[0], lo=d[1], hi=d[2]))
    d = pd.DataFrame(rows); d.to_csv("results/stresssum_rulesdiff.csv", index=False); show("against the setting used", d.round(1))
    h = rd("results/stress_shapeshit_*.csv.gz"); show("kinds of change", (100 * h.pivot_table(index=["farm", "kind"], columns="signal", values="hit", sort=False)).round(0)); rows = []
    for (farm, k), g in h.groupby(["farm", "kind"], sort=False):
        for a, b in (("temperature", "lgbm merged"), ("lgbm per sensor", "lgbm merged"), ("lgbm per sensor", "temperature")): d = boot(g, a, b, "signal"); rows.append(dict(farm=farm, kind=k, what=f"{a} minus {b}", diff=d[0], lo=d[1], hi=d[2]))
    d = pd.DataFrame(rows); d.to_csv("results/stresssum_shapes.csv", index=False); show("differences", d.round(1)); q = d[(d.kind == "three") & (d.what == "temperature minus lgbm merged") & d.farm.isin(["towie", "kelmarsh"])]; print("S1", "above on both" if (q.lo > 0).all() else "NOT above on both: advantage limited to single sensors")
    h = pd.read_csv("results/stress_laterhit.csv.gz"); a = h[h.policy == "account"]; b = "Temperature, own past and fleet"; d = pd.DataFrame([dict(signal=s, recall=100 * a[a.signal == s].hit.mean(), **dict(zip(("minus_frozen", "lo", "hi"), boot(a, s, b, "signal") if s != b else (0, 0, 0)))) for s in a.signal.unique()]); d.to_csv("results/stresssum_later.csv", index=False); show("later period", d.round(1)); x = pd.read_csv("results/stress_later.csv"); show("later runs", x.groupby(["signal", "policy"]).agg(recall=("recall", "mean"), named=("named", "mean"), worst3m=("worst3m", "max")).round(3))
    x = pd.read_csv("results/stress_stops.csv"); show("stops", x.groupby("definition", sort=False).agg(out=("out", "first"), agree=("agree", "first"), income=("income", "first"), visits=("inspections", "mean"), wasted=("wasted", "mean"), recall=("recall", "mean"), worst3m=("worst3m", "max"), excess=("excess", "max")).round(3)); D = rd("results/stress_days_*.csv"); H_ = rd("results/causalhit_*.csv.gz"); H_ = H_[H_.case == "causal"].merge(D, on=["farm", "rep", "warning"], how="left"); assert H_.day.notna().all(); H_["ev"] = np.where(H_.kind == "sensor", "sensor", "detectors"); H_["block"] = H_.day // 91; rows = []
    for (ev, te, farm), g in H_.groupby(["ev", "test", "farm"], sort=False):
        for b in ("weekly quota", "at once", "weekly threshold"):
            for unit in ("turbine", "block"): d = boot(g.assign(turbine=g[unit]), "account", b); rows.append(dict(ev=ev, test=te, farm=farm, what=f"account minus {b}", unit=unit, units=g[unit].nunique(), diff=d[0], lo=d[1], hi=d[2]))
    d = pd.DataFrame(rows); d.to_csv("results/stresssum_blocks.csv", index=False); show("dependence", d.round(1)); rows, fp = [], []; th = set()
    for f in ("penmanshiel", "kelmarsh"): q = pd.read_csv(f"results/fault_msgs_{f}.csv", parse_dates=["start"]); pat = r"gear oil|gearbox oil|oil cooler|temp|therm|particle gear"; q = q[q["first"].str.contains(pat, case=False) | q.longest.str.contains(pat, case=False)]; th |= {(f, i, (s - E.IDX[0]).days) for i, s in zip(q.i, q.start)}
    for kind in ("sensor", "causal", "message"):
        P = {f: [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"results/stressnull_{kind}_{f}_*.pkl"))] for f in FARMS}; P = {f: x for f, x in P.items() if x}; cat = lambda f, k: np.concatenate([x[k] for x in P[f]]); B = min(len(cat(f, "null")) for f in P)
        grp = {"all": {f: np.ones(len(P[f][0]["F"]), bool) for f in P}, "temperature message": {f: np.array([any((f, i, z + e) in th for e in (-1, 0, 1)) for i, a, z in P[f][0]["F"]]) for f in P if f in ("penmanshiel", "kelmarsh")}}; grp["other message"] = {f: ~x for f, x in grp["temperature message"].items()}
        for nm, G in grp.items():
            for hz, x in enumerate(HZ):
                if nm != "all" and x != 14: continue
                for fs in ([[f] for f in G] if nm == "all" else []) + [list(G)]:
                    for ref in ("null", "season"): o = sum(P[f][0]["real"][hz][G[f]].sum() for f in fs); nb = min(len(cat(f, ref)) for f in fs); z = sum(cat(f, ref)[:nb][:, hz][:, G[f]].sum(1) for f in fs); p = pv(o, z); rows.append(dict(kind=kind, group=nm, days=x, farm=fs[0] if len(fs) == 1 else "pooled", reference="moved" if ref == "null" else "moved by whole years", n=int(sum(G[f].sum() for f in fs)), caught=int(o), expected=z.mean(), lo=np.quantile(z, .025), hi=np.quantile(z, .975), draws=nb, p=p, p_se=np.sqrt(p * (1 - p) / nb)))
        for w, nm in enumerate(("random turbine and date", "real turbine, random date")): o = sum(P[f][0]["sham"][w].astype(int) for f in P); z = sum(cat(f, "nsham")[:B, w].astype(int) for f in P); p = (1 + (z >= o).sum(0)) / (B + 1); fp.append(dict(kind=kind, sham=nm, sets=len(p), below05=(p < .05).mean(), below01=(p < .01).mean()))
    d = pd.DataFrame(rows); d.to_csv("results/stresssum_null.csv", index=False); show("real outages", d.round(4)); d = pd.DataFrame(fp); d.to_csv("results/stresssum_false.csv", index=False); show("false alarms of the check", d.round(3)); P = [pickle.load(open(p, "rb")) for p in sorted(glob.glob("results/stresspower_*.pkl"))]; o, z = sum(x["real"].astype(int) for x in P), sum(x["null"].astype(int) for x in P); d = pd.DataFrame([dict(share=q, power=((1 + (z[:, i] >= o[i]).sum(0)) / (len(z) + 1) < .05).mean(), caught=o[i].mean(), expected=z[:, i].mean()) for i, q in enumerate((0, .1, .2, .3, .5))]); d.to_csv("results/stresssum_power.csv", index=False); show(f"power, {len(P)} farms", d.round(3)); print("ALLDONE sum")

if __name__ == "__main__": dict(rules=rules, shapes=shapes, power=power, later=later, stops=stops, null=null, sum=total)[sys.argv[1]](*sys.argv[2:])
