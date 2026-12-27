"""Budget fixed in advance, release day, upgrades at Hill of Towie, matched merging, outage audit, coverage (PROTOCOL_CONFIRM.md, last section).
Stored scores and fitted models only.  python -m experiments.regimes budget|phase|merge|audit ROOT FARM | upgrades ROOT | coverage | sum"""
from experiments.seeds_sensor import *
outages, seen_ = real, visits
BS = (.25, .375, .5, .75, 1., 2.); GROUP = [int(x) - 1 for x in (2, 3, 4, 5, 7, 8, 10, 11, 12, 14, 15, 16, 19, 21)]          # Dynamic Yaw test turbines of the published analysis settings
DAY = lambda s: int((pd.Timestamp(s) - pd.Timestamp("2016-01-01")).days); PRE, START, END = DAY("2025-10-28"), DAY("2026-01-07"), DAY("2026-05-01")

def later(root):
    """Period from September 2024 as in experiments.fresh: [(rep, f, evidence, warnings, sensors)], service, first day, test days."""
    from experiments import fresh as F
    Q = pickle.load(open(F.P(root, "gap.pkl"), "rb")); sv = known(np.load(F.P(root, "truth.npz"))["stop"], 288); mu, sd = standard(Q["G"], F.W0, "sd"); out = []
    for rep, (fl, ch) in enumerate(Q["W"]):
        for f in DT:
            X = Q["G"].copy()
            for j, (i, a, z) in enumerate(fl): X[i, ch[j], a // 144:z // 144] = Q["new"][rep, j, f]
            out.append((rep, f, mask(lag(smooth3((X - mu) / sd, 7)), sv), fl, ch))
    return out, sv, F.W0 * 7, slice(F.e0 * 7, F.e1 * 7), Q, F

def lists(root, farm, det="sensor"):
    if farm == "later": L, sv, d0, s, *_ = later(root); return L, sv, d0, s
    L, _, svk, W0, e0, e1, _, _ = prepare(root, farm, det); return [(rep, f, mask(lag(v), svk), fl, ch) for test, rep, f, v, fl, ch in L if det == "sensor" or test == "score"], svk, W0 * 7, slice(e0 * 7, e1 * 7)

def budget(root, farm):
    L, sv, d0, s = lists(root, farm); M = []; n = len(sv); old = pd.read_csv(f"results/stress_rules_{farm}.csv") if farm != "later" else None
    for rep, f, v, fl, ch in L:
        for B in BS:
            P = dict(account=run(v, sv, B, 1., start=d0, learn=REFS)["tickets"], quota=quota(v, sv, 7, d0, b=B), once=quota(v, sv, 1, d0, b=B), threshold=threshold(v, d0 // 7)(B))
            for p, k in P.items():
                q = met(k, sv, s.start // 7, s.stop // 7, fl); M.append(dict(farm=farm, rep=rep, f=f, budget=B, policy=p, recall=q["recall"], visits=q["inspections"], load=q["load"] * BETA / B, busiest=q["worst3m"] * BETA / B, rate=q["load"] * BETA, busyrate=q["worst3m"] * BETA))
    m = pd.DataFrame(M); m.to_csv(f"results/regime_budget_{farm}.csv", index=False)
    if old is not None:
        o = old[(old.test == "fixed")].set_index(["case", "rep", "f"]).inspections; g = m.set_index(["policy", "budget", "rep", "f"]).visits
        same = all(o["weekly threshold", r, f] == g["threshold", 1., r, f] and o["at once", r, f] == g["once", .5, r, f] for r in (0, 1) for f in DT); a = old[(old.test == "price") & (old.case == "rational")].set_index(["rep", "f"]).inspections; same &= all(a[r, f] == g["account", .5, r, f] for r in (0, 1) for f in DT); print("stored runs reproduced", same); assert same
    print(m.groupby(["policy", "budget"])[["recall", "load", "busiest"]].mean().round(3).to_string()); print("ALLDONE budget", farm)

def phase(root, farm):
    M = []
    for det in ("sensor",) + (() if farm == "later" else ("pca", "iforest", "lgbm", "convae", "maskedae")):
        L, sv, d0, s = lists(root, farm, det)
        for rep, f, v, fl, ch in L:
            a = hits(run(v, sv, BETA, 1., start=d0, learn=REFS if v.ndim == 3 else REF)["tickets"], fl)
            for o in range(7): M += [dict(farm=farm, kind=det, rep=rep, f=f, day=o, turbine=q[0], account=x, weekly=y) for q, x, y in zip(fl, a, hits(quota(v, sv, 7, d0 + o), fl))]
    pd.DataFrame(M).to_csv(f"results/regime_phase_{farm}.csv.gz", index=False); print("ALLDONE phase", farm)

def merged_day(S, ok, fleet): return daily_gap(S, ok) if fleet else own_daily(S, ok)

def merge(root, farm):
    Xs, ok, sg, _, nd, tgt = matrices(root, farm); m = pickle.load(open(f"{root}/data/proc/lgbm_sensors_{farm}.pkl", "rb")); L, _, svk, W0, *_ = prepare(root, farm, "sensor"); lo = E.W17 * WEEK; N = min(len(ok[0]) // 144, svk.shape[1]) * 144; full = len(ok[0]) // WEEK * WEEK if farm == "towie" else N
    ok = np.stack(ok)[:, :full]; R, S, G = signals(m, Xs, ok, sg, nd, full, lo); del Xs; HH = []; J = [("main", N, svk, W0, [(r, f, fl, ch) for _, r, f, _, fl, ch in L])]
    if farm == "towie":
        from experiments import fresh as F
        Q = pickle.load(open(F.P(root, "gap.pkl"), "rb")); J.append(("later", full, known(np.load(F.P(root, "truth.npz"))["stop"], 288), F.W0, [(r, f, fl, ch) for r, (fl, ch) in enumerate(Q["W"]) for f in DT]))
    for per, N_, sv, W, lst in J:
        T = sv.shape[1]; S_, ok_ = S[:, :N_], ok[:, :N_]; Gm = {k: merged_day(S_, ok_, k == "fleet")[:, None] for k in ("own", "fleet")}; ms = {k: standard(g, W, "sd") for k, g in Gm.items()}; Gs = {k: g[:, :, :N_ // 144] for k, g in G.items()}; mg = {k: standard(g, W, "sd") for k, g in Gs.items()}
        for rep, f, fl, ch in lst:
            X = {k: g.copy() for k, g in Gm.items()}; Y_ = {k: g.copy() for k, g in Gs.items()}; Z = S_.copy()
            for j, (i, a, z) in enumerate(fl):
                c = ch[j]; p, u = a // 144, z // 144; Y = R[c][:, a:z].copy(); Y[i] = warm(Y[i], f, sg[i][nd + c], m.sd[c]); B = R[:, i, a:z].copy(); B[c] = Y[i]; o = ok_[i, a:z]; new = np.full(LD14, np.nan); new[o] = np.maximum(top3(B[:, o].T), 1e-6); Z[i, a:z][o] = new[o]
                W_ = S_[:, a:z].copy(); W_[i] = new; X["own"][i, 0, p:u] = own_daily(W_[i:i + 1], ok_[i:i + 1, a:z])[0]; X["fleet"][i, 0, p:u] = daily_gap(W_, ok_[:, a:z])[i]
                Y_["own"][i, c, p:u] = own_daily(Y[i:i + 1], ok_[i:i + 1, a:z])[0]; Y_["fleet"][i, c, p:u] = daily_gap(Y, ok_[:, a:z])[i]
            pr = lambda x, q: mask(lag(smooth3((x - q[0]) / q[1], 7)[:, :, :T]), sv); V = {"merged": (mask(lag(evidence(Z, W)[:, :T]), sv), REF)} | {f"merged alike, {k}": (pr(X[k], ms[k]), REFS) for k in X} | {k: (pr(Y_[k], mg[k]), REFS) for k in Y_} | {"three largest, fleet": (pr(Y_["fleet"], mg["fleet"]), ("top3", H, 0.))}
            for k, (v, l) in V.items(): r = run(v, sv, BETA, 1., start=W * 7, learn=l); HH += [dict(farm=farm, period=per, rep=rep, f=f, signal=k, warning=j, turbine=fl[j][0], hit=x) for j, x in enumerate(hits(r["tickets"], fl))]
    h = pd.DataFrame(HH); h.to_csv(f"results/regime_merge_{farm}.csv.gz", index=False); o = pd.read_csv(f"results/seedsensorhit_{farm}_0.csv.gz").merge(h, on=["period", "rep", "f", "signal", "warning"]); print("stored results reproduced", len(o), (o.hit_x == o.hit_y).all()); assert len(o) and (o.hit_x == o.hit_y).all(); print(h.groupby(["period", "signal"]).hit.mean().round(3).to_string()); print("ALLDONE merge", farm)

def audit(root, farm):
    v, sv, start, F, l = outages(root, farm, "causal"); _, _, _, W0, e0, e1, _, _ = prepare(root, farm, "sensor"); E0 = E.IDX[0].normalize(); d = lambda x: str((E0 + pd.Timedelta(days=int(x))).date()); T = sv.shape[1]; k = run(v, sv, BETA, 1., start=start, learn=l)["tickets"]; use = np.isfinite(v).any(1) & sv; vis = seen_(k, F); rows = []
    for (i, a, z), x in zip(F, vis): rows.append(dict(farm=farm, turbine=int(i) + 1, first=d(a), onset=d(z), usable=int(use[i, a:z].sum()), evidence=int(np.isfinite(v[i, :, a:z]).any(0).sum()), service=int(sv[i, a:z].sum()), visited=int(x > 0)))
    r = pd.DataFrame(rows); r.to_csv(f"results/regime_outages_{farm}.csv", index=False); print(farm, "replay from", d(start), "test from", d(e0 * 7), "to", d(e1 * 7 - 1), "days", T, "visits whole replay", int(k[:, start:].sum()), "within test dates", int(k[:, e0 * 7:e1 * 7].sum()), "outages", len(F), "reached", int((vis > 0).sum())); a = use[:, e0 * 7:e1 * 7].mean(); print("share of turbine-days with evidence and in service", round(float(a), 3))
    if farm == "towie": print("left out since 2016", E.faults(root)[2])
    else:
        from experiments.confirm import farm as load
        *_, out, oth, _ = load(root, farm); print("outages or failures listed", len(out), "in the test dates", sum(e0 * 7 <= q[1] // 144 < e1 * 7 for q in out))
    pd.DataFrame([dict(farm=farm, start=d(e0 * 7), end=d(e1 * 7 - 1), visits=int(k[:, e0 * 7:e1 * 7].sum()), visits_replay=int(k[:, start:].sum()), outages=len(F), reached=int((vis > 0).sum()), usable=float(a))]).to_csv(f"results/regime_audit_{farm}.csv", index=False); print(r.usable.describe().round(1).to_dict()); print(r.to_string() if farm == "edp" else ""); print("ALLDONE audit", farm)

def upgrades(root):
    L, sv, d0, s, Q, F = later(root); M, X = [], []; old = pd.read_csv("results/fresh_hits.csv.gz"); old = old[(old.kind == "sensor") & (old.baseline.astype(str) == "2017")].set_index(["policy", "rep", "f", "warning"]).hit; cnt = lambda k: int(k[:, s].sum())
    b0 = DAY("2023-09-01"); B = Q["G"][:, :, b0:s.start]; mu, sd = np.nanmedian(B, 2, keepdims=True), np.nanstd(B, 2, keepdims=True) + .05
    for rep, f, v, fl, ch in L:
        G = Q["G"].copy()
        for j, (i, a, z) in enumerate(fl): G[i, ch[j], a // 144:z // 144] = Q["new"][rep, j, f]
        w = mask(lag(smooth3((G - mu) / sd, 7)), sv); r = run(v, sv, BETA, 1., start=d0, learn=REFS); q = run(w, sv, BETA, 1., start=s.start, learn=REFS); P = {"account": (r["tickets"], r["why"]), "weekly quota": (quota(v, sv, 7, d0), None), "weekly threshold": (match(threshold(v, d0 // 7), cnt(r["tickets"]), cnt), None), "account, recent baseline": (q["tickets"], q["why"])}
        for p, (k, why) in P.items():
            h = hits(k, fl)
            if "recent" not in p: assert all(old[p, rep, f, j] == x for j, x in enumerate(h))
            for j, (i, a, z) in enumerate(fl): a, z = a // 144, z // 144; M.append(dict(policy=p, rep=rep, f=f, warning=j, turbine=i, group=i in GROUP, day=a, end=z, hit=h[j], named=np.nan if why is None else int(h[j] and why[i, a:z][k[i, a:z] > 0][0] == ch[j])))
            for g in (True, False):
                I = [i for i in range(21) if (i in GROUP) == g]
                for nm, a, z in (("before", s.start, START), ("same months 2025", DAY("2025-01-07"), DAY("2025-05-01")), ("campaign", START, END)): z = min(z, s.stop); u = np.isfinite(v[I]).any(1) & sv[I]; X.append(dict(policy=p, rep=rep, f=f, group=g, period=nm, turbine_days=int(sv[I, a:z].sum()), usable=int(u[:, a:z].sum()), visits=int(k[I, a:z].sum()), median_top=float(np.nanmedian(np.nanmax(np.where(np.isfinite(v[I, :, a:z]), v[I, :, a:z], -np.inf), 1)[u[:, a:z]]))))
    h = pd.DataFrame(M); g = pd.read_csv("results/seedsensorhit_towie_0.csv.gz"); g = g[(g.period == "later") & (g.signal == "fleet")]; c = h[h.policy == "account"].merge(g[["rep", "f", "warning", "hit", "named"]], on=["rep", "f", "warning"], suffixes=("_t", "")); c["named"] = c.named.fillna(0); h = pd.concat([h, c.assign(policy="LightGBM per sensor")[h.columns]]); h.to_csv("results/regime_upgrades_hits.csv.gz", index=False); pd.DataFrame(X).to_csv("results/regime_upgrades_exposure.csv", index=False)
    c = pd.read_csv("results/causalhit_towie_sensor.csv.gz"); c = c[(c.case == "causal")].merge(pd.read_csv("results/stress_days_towie.csv"), on=["farm", "rep", "warning"]); I = pd.read_csv(f"{root}/data/raw/towie/Hill_of_Towie_AeroUp_install_dates.csv"); a, z = [np.array([DAY(x) for x in I.iloc[:, k]]) for k in (1, 2)]; t = c.turbine.to_numpy(); c["stage"] = np.where(c.day + 14 <= a[t], "before", np.where(c.day > z[t], "after", "during")); c["tuneup"] = c.day + 14 > DAY("2024-03-14"); c.to_csv("results/regime_retrofit_hits.csv.gz", index=False); print("ALLDONE upgrades")

def coverage():
    g = np.random.default_rng(0); rows = []
    for n in (4, 6, 14, 21):
        c = 0
        for _ in range(100): x = g.normal(size=(100, n)); I = g.integers(0, n, (2000, n)); b = x[:, I].mean(2); q = np.quantile(b, [.025, .975], axis=1); c += int(((q[0] <= 0) & (q[1] >= 0)).sum())
        rows.append(dict(turbines=n, repetitions=10000, coverage=c / 1e4)); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/regime_coverage.csv", index=False); print("ALLDONE coverage")

def shift(h, a, b, col="hit"):
    """Share in rows a minus share in rows b, in points, with an interval over turbines (each draw takes a turbine with all its rows)."""
    t = pd.DataFrame({"x": h[col] * a, "n": a.astype(int), "y": h[col] * b, "m": b.astype(int), "t": h.turbine}).groupby("t").sum().to_numpy(float); I = np.random.default_rng(0).integers(0, len(t), (4000, len(t))); s = t[I].sum(1); d = 100 * (s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]); o = t.sum(0); return (100 * (o[0] / o[1] - o[2] / o[3]), *np.nanquantile(d, [.025, .975]), int(o[1]), int(o[3]))

def total():
    rd = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(p)))); m = rd("results/regime_budget_*.csv"); t = m.groupby(["farm", "policy", "budget"]).agg(recall=("recall", "mean"), load=("load", "mean"), busiest=("busiest", "max"), rate=("rate", "mean"), busyrate=("busyrate", "max")).reset_index(); t.to_csv("results/regimesum_budget.csv", index=False); print(t[t.budget == .5].round(3).to_string()); print(t.pivot_table(index=["farm", "budget"], columns="policy", values=["recall", "rate", "busyrate"]).round(2).to_string())
    d = rd("results/regime_phase_*.csv.gz"); d["ev"] = np.where(d.kind == "sensor", "sensor", "detectors"); rows = []
    for (ev, farm), g in d.groupby(["ev", "farm"]): q = g.groupby("turbine").agg(a=("account", "sum"), w=("weekly", "sum"), n=("weekly", "size")).to_numpy(float); b = q[np.random.default_rng(0).integers(0, len(q), (4000, len(q)))].sum(1); b = 100 * (b[:, 0] - b[:, 1]) / b[:, 2]; y = 100 * g.groupby("day").weekly.mean(); rows.append(dict(ev=ev, farm=farm, account=100 * g.account.mean(), quota=100 * g.weekly.mean(), lowest=y.min(), highest=y.max(), used=y[0], diff=100 * (g.account.mean() - g.weekly.mean()), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
    r = pd.DataFrame(rows); r.to_csv("results/regimesum_phase.csv", index=False); print(r.round(1).to_string())
    h = rd("results/regime_merge_*.csv.gz"); o = h.groupby(["period", "farm", "signal"], sort=False).hit.mean().mul(100).reset_index(); o.to_csv("results/regimesum_merge.csv", index=False); print(o.pivot_table(index=["period", "farm"], columns="signal", values="hit").round(1).to_string()); rows = []
    for (p, farm), g in h.groupby(["period", "farm"], sort=False):
        for a, b in (("merged alike, fleet", "merged"), ("fleet", "merged alike, fleet"), ("own", "merged alike, own"), ("three largest, fleet", "merged alike, fleet"), ("fleet", "three largest, fleet"), ("fleet", "merged")): x = boot(g, a, b, "signal"); rows.append(dict(period=p, farm=farm, what=f"{a} minus {b}", diff=x[0], lo=x[1], hi=x[2]))
    r = pd.DataFrame(rows); r.to_csv("results/regimesum_mergediff.csv", index=False); print(r.round(1).to_string()); h = pd.read_csv("results/regime_upgrades_hits.csv.gz"); rows = []
    for p, g in h.groupby("policy", sort=False):
        D = g.end > START; W = dict(before=~D, campaign=D, untested=g.end <= PRE); W["same months 2025"] = (g.end > DAY("2025-01-07")) & (g.day < DAY("2025-05-01"))
        for nm, w in W.items():
            for gr, u in (("all", True), ("test turbines", g.group), ("others", ~g.group)): q = g[w & u]; rows.append(dict(policy=p, period=nm, group=gr, warnings=len(q), places=len(q.drop_duplicates(["rep", "warning"])), caught=int(q.hit.sum()), named=q.named.sum(), recall=100 * q.hit.mean(), turbines=q.turbine.nunique()))
        for nm, b in (("before", ~D), ("untested", g.end <= PRE), ("same months 2025", W["same months 2025"])):
            for col in ("hit", "named") if p != "weekly quota" and p != "weekly threshold" else ("hit",): x = shift(g, D, b, col); rows.append(dict(policy=p, period=f"campaign minus {nm}", group=col, recall=x[0], lo=x[1], hi=x[2], warnings=x[3]))
        if p in ("account", "LightGBM per sensor"): x = shift(g[g.group], D[g.group], ~D[g.group]); rows.append(dict(policy=p, period="campaign minus before", group="test turbines", recall=x[0], lo=x[1], hi=x[2]))
    a, q = h[h.policy == "account"].reset_index(drop=True), h[h.policy == "weekly quota"].reset_index(drop=True); c = a.assign(hit=a.hit - q.hit)
    for nm, w in (("before", c.end <= START), ("campaign", c.end > START)): y = c[w].groupby("turbine").hit.agg(["sum", "size"]).to_numpy(float); b = y[np.random.default_rng(0).integers(0, len(y), (4000, len(y)))].sum(1); b = 100 * b[:, 0] / b[:, 1]; rows.append(dict(policy="account minus weekly quota", period=nm, group="all", recall=100 * c[w].hit.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975), warnings=int(w.sum())))
    r = pd.DataFrame(rows); r.to_csv("results/regimesum_upgrades.csv", index=False); print(r.round(1).to_string()); e = pd.read_csv("results/regime_upgrades_exposure.csv"); print(e.groupby(["policy", "period", "group"])[["turbine_days", "usable", "visits", "median_top"]].mean().round(2).to_string())
    c = pd.read_csv("results/regime_retrofit_hits.csv.gz"); print(c.groupby(["policy", "stage"]).hit.agg(["mean", "size"]).round(3).to_string()); rows = [dict(policy=p, what=w, **dict(zip(("diff", "lo", "hi", "n", "m"), shift(g, x, y)))) for p, g in c[c.policy.isin(["account", "weekly quota"])].groupby("policy") for w, x, y in (("after minus before", g.stage == "after", g.stage == "before"), ("TuneUp minus rest after", g.tuneup & (g.stage == "after"), ~g.tuneup & (g.stage == "after")))]; r = pd.DataFrame(rows); r.to_csv("results/regimesum_retrofit.csv", index=False); print(r.round(1).to_string())
    a, o = rd("results/regime_audit_*.csv"), rd("results/regime_outages_*.csv"); N = {f: pickle.load(open(f"results/scope_chrono_{f}_sensor.pkl", "rb")) for f in FARMS}; rows = []
    for f in FARMS + ["pooled"]:
        q = o if f == "pooled" else o[o.farm == f]; x = sum(N[k]["null"][:, 1] for k in FARMS) if f == "pooled" else N[f]["null"][:, 1]; b = a if f == "pooled" else a[a.farm == f]; rows.append(dict(farm=f, start=b.start.min(), end=b.end.max(), outages=len(q), reached=int(q.visited.sum()), expected=x.mean(), lo=np.quantile(x, .025), hi=np.quantile(x, .975), sd=x.std(), visits=int(b.visits.sum()), visits_replay=int(b.visits_replay.sum()), usable=q.usable.mean(), none=int((q.usable == 0).sum()), few=int((q.usable < 7).sum()), reached_some=int(q[q.usable > 0].visited.sum())))
    r = pd.DataFrame(rows); r.to_csv("results/regimesum_audit.csv", index=False); print(r.round(2).to_string()); print("ALLDONE sum")

if __name__ == "__main__": globals()[dict(sum="total").get(sys.argv[1], sys.argv[1])](*sys.argv[2:])
