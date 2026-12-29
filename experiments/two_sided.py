"""Service rules in the held-out period, immediate spending near its budget, fleet blocks and two-sided evidence (PROTOCOL_CONFIRM.md, last section).
Stored scores and fitted models only.  python -m experiments.two_sided service ROOT | naming ROOT | near ROOT FARM | blocks ROOT | sum
The two-sided replays themselves: python -m experiments.stress shapes ROOT FARM two | later ROOT two"""
from experiments.regimes import *
from experiments.spread import moved_blocks, earlier, DRAWS
from experiments.causal import matched

def heldout(root):
    """-> [(rep, f, unmasked evidence, warnings, sensors)], known status, first day, test days, power."""
    from experiments import fresh as F
    Q = pickle.load(open(F.P(root, "gap.pkl"), "rb")); mu, sd = standard(Q["G"], F.W0, "sd"); L = []
    for rep, (fl, ch) in enumerate(Q["W"]):
        for f in DT:
            X = Q["G"].copy()
            for j, (i, a, z) in enumerate(fl): X[i, ch[j], a // 144:z // 144] = Q["new"][rep, j, f]
            L.append((rep, f, lag(smooth3((X - mu) / sd, 7)), fl, ch))
    return L, F

def right(r, fl, ch): """1: visited with the altered sensor named, 0: visited with another, nan: not visited."""; k = r["tickets"]; return [np.nan if not k[i, a // 144:z // 144].any() else float(r["why"][i, a // 144:z // 144][k[i, a // 144:z // 144] > 0][0] == ch[j]) for j, (i, a, z) in enumerate(fl)]

def service(root):
    L, F = heldout(root); W = np.stack([d.ActPower.to_numpy("float32") for d in F.load(root)]); dn = known(np.load(F.P(root, "truth.npz"))["stop"], 288); T = dn.shape[1]; d0, s = F.W0 * 7, slice(F.e0 * 7, F.e1 * 7); HH, M = [], []
    for nm, x in (("power rule", dn), ("produced in 24 h", producing(W[:, :T * 144], 24)), ("produced in 48 h", producing(W[:, :T * 144], 48))):
        for rep, f, v0, fl, ch in L:
            v = mask(v0, x); r = run(v, x, BETA, 1., start=d0, learn=REFS); P = {"account": r["tickets"]} | {f"weekly quota, day {o}": quota(v, x, 7, d0 + o) for o in range(7)}; n = right(r, fl, ch)
            for p, k in P.items(): c = k[:, s].sum(0); y = BETA / 30.4375 * x[:, s].sum(0); M.append(dict(rule=nm, rep=rep, f=f, policy=p, visits=int(c.sum()), busiest=busiest(c, y), recall=np.mean(hits(k, fl)))); HH += [dict(rule=nm, rep=rep, f=f, policy=p, warning=j, turbine=fl[j][0], hit=h, named=n[j] if p == "account" else np.nan) for j, h in enumerate(hits(k, fl))]
    pd.DataFrame(M).to_csv("results/two_service.csv", index=False); pd.DataFrame(HH).to_csv("results/two_servicehit.csv.gz", index=False); o = pd.read_csv("results/credit_runs.csv"); o = o[o.period == "later"].groupby("rule").recall.mean(); print("earlier recall", o.round(4).to_dict()); print(pd.DataFrame(M).groupby(["rule", "policy"]).recall.mean().round(4).to_string()); print("ALLDONE service")

def naming(root):
    """The 20 draws of experiments.spread for the held-out period, with the sensor named."""
    L, F = heldout(root); tz = np.load(F.P(root, "truth.npz")); T = F.T // 144; new, old = known(tz["stop"], 288), earlier(tz["service"], T, 288); d0, e = F.W0 * 7, F.e1 * 7; diff = np.zeros_like(new); diff[:, d0:e] = (old != new)[:, d0:e]; g = np.random.default_rng(0); alt = [moved_blocks(new, diff, g) for _ in range(DRAWS)]; o = pd.read_csv("results/spread_later.csv"); o = o[(o.policy == "account") & (o.test == "warnings")].set_index(["rep", "f"]); R = []
    for rep, f, v0, fl, ch in L:
        for k, x in [(-1, new)] + list(enumerate(alt)):
            r = run(mask(v0, x), x, BETA, 1., start=d0, learn=REFS); h = sum(q > 0 for q in hits(r["tickets"], fl)); assert h == o.loc[(rep, f), "caught_new" if k < 0 else f"draw{k}"]; n = right(r, fl, ch); R.append(dict(draw=k, rep=rep, f=f, reached=h, named=np.nansum(n), share=np.nanmean(n)))
    d = pd.DataFrame(R); d.to_csv("results/two_naming.csv", index=False); q = d.groupby("draw").agg(reached=("reached", "sum"), named=("named", "sum"), mean_of_runs=("share", "mean")); q["pooled"] = q.named / q.reached; print("stored counts reproduced"); print(q.round(4).to_string()); print("ALLDONE naming")

def near(root, farm):
    """Immediate spending for 41 budgets around the nominal one."""
    L, sv, d0, s = lists(root, farm); R = []
    for rep, f, v, fl, ch in L:
        N = int(run(v, sv, BETA, 1., start=d0, learn=REFS)["tickets"][:, s].sum()); cnt = lambda k: int(k[:, s].sum()); m = matched(lambda B: quota(v, sv, 1, d0, b=B * BETA), N, cnt); R.append(dict(farm=farm, rep=rep, f=f, factor=np.nan, account=N, visits=cnt(m), recall=np.mean(hits(m, fl))))
        for c in np.linspace(.9, 1.1, 41): k = quota(v, sv, 1, d0, b=c * BETA); R.append(dict(farm=farm, rep=rep, f=f, factor=round(c, 4), account=N, visits=cnt(k), recall=np.mean(hits(k, fl))))
    d = pd.DataFrame(R); d.to_csv(f"results/two_near_{farm}.csv", index=False); q = d.groupby(d.factor.fillna(-1)).recall.mean(); print(farm, "matched", round(q[-1], 4), "nominal", round(q[1.], 4), "| range", q[q.index > 0].min().round(4), q[q.index > 0].max().round(4), "mean", q[q.index > 0].mean().round(4)); print("ALLDONE near", farm)

def blocks_(root):
    from experiments import fresh as F
    rd = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(p)))); D = rd("results/stress_days_*.csv"); W = pickle.load(open(F.P(root, "gap.pkl"), "rb"))["W"]; Dl = pd.DataFrame([dict(farm="later", rep=r, warning=j, day=q[1] // 144) for r, (fl, _) in enumerate(W) for j, q in enumerate(fl)]); D = pd.concat([D, Dl])
    H = rd("results/causalhit_*.csv.gz"); H = H[H.case == "causal"]; h = pd.read_csv("results/fresh_hits.csv.gz"); h = h[h.baseline.astype(str) == "2017"].assign(farm="later", test="sensor"); H = pd.concat([H, h]); s = rd("results/seedsensorhit_*.csv.gz"); s = s[s.seed == 0]; s = s.assign(farm=np.where(s.period == "later", "later", s.farm)); J = ["rep", "f", "warning", "turbine", "hit"]; C = []
    for farm in D.farm.unique():
        a = H[H.farm == farm]; t = a[a.kind == "sensor"]; d = a[(a.kind != "sensor") & ((a.test == "score") if farm != "later" else True)]; g = s[s.farm == farm]
        for ev, x in (("sensor", t), ("detectors", d)):
            for p in ("weekly quota", "at once", "weekly threshold"):
                if ev == "detectors" and farm == "later": continue
                C.append((farm, f"{ev}: account minus {p}", x[x.policy == "account"], x[x.policy == p]))
        q = a[(a.kind != "sensor") & (a.test == "sensor") & (a.policy == "account")]
        if len(q): C.append((farm, "sensor minus detectors", t[t.policy == "account"], q))
        for u in ("temperature", "merged"): C.append((farm, f"LightGBM per sensor minus {u}", g[g.signal == "fleet"], t[t.policy == "account"] if u == "temperature" else g[g.signal == "merged"]))
    R = []
    for farm, what, a, b in C:
        for w in ("turbine", 60, 91, 180):
            x = pd.concat([a[J].assign(side="a"), b[J].assign(side="b")]).merge(D[D.farm == farm][["rep", "warning", "day"]], on=["rep", "warning"])
            if w != "turbine": x["turbine"] = (x.day - x.day.min()) // w
            q = boot(x, "a", "b", "side"); R.append(dict(farm=farm, what=what, block=w, units=x.turbine.nunique(), diff=q[0], lo=q[1], hi=q[2]))
    d = pd.DataFrame(R); d.to_csv("results/two_blocks.csv", index=False); print(d.assign(ci=[f"{a:.1f} ({b:.1f} to {c:.1f})" for a, b, c in zip(d["diff"], d.lo, d.hi)]).pivot(index=["what", "farm"], columns="block", values="ci").to_string()); print("ALLDONE blocks")

def total():
    rd = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(p)))); h = pd.concat([rd("results/two_shapeshit_*.csv.gz"), rd("results/stress_shapeshit_*.csv.gz")]); show = lambda t, x: print("\n##", t, "\n" + x.to_string()); R = []
    show("recall by change", (100 * h.pivot_table(index=["farm", "kind"], columns="signal", values="hit")).round(1)); show("mean of six rising changes", (100 * h[~h.kind.isin(["falling", "stuck"])].pivot_table(index="farm", columns="signal", values="hit")).round(1))
    for (farm, kind), g in h.groupby(["farm", "kind"], sort=False):
        for a, b in (("temperature, two-sided", "temperature"), ("lgbm per sensor, two-sided", "lgbm per sensor"), ("lgbm merged, upward", "lgbm merged"), ("temperature, two-sided", "lgbm merged"), ("lgbm per sensor, two-sided", "lgbm merged"), ("lgbm per sensor, two-sided", "temperature, two-sided")):
            if {a, b} <= set(g.signal): d = boot(g, a, b, "signal"); R.append(dict(farm=farm, kind=kind, what=f"{a} minus {b}", diff=d[0], lo=d[1], hi=d[2]))
    d = pd.DataFrame(R); d.to_csv("results/twosum_shapes.csv", index=False); d["ci"] = [f"{a:.1f} ({b:.1f} to {c:.1f})" for a, b, c in zip(d["diff"], d.lo, d.hi)]; show("differences", d.pivot(index=["what", "kind"], columns="farm", values="ci"))
    l = pd.concat([pd.read_csv("results/two_laterhit.csv.gz"), pd.read_csv("results/stress_laterhit.csv.gz")]); l = l[l.policy == "account"]; f = pd.read_csv("results/fresh_hits.csv.gz"); f = f[(f.kind != "sensor") & (f.policy == "account") & (f.baseline.astype(str) == "2017")].assign(signal="five detectors"); l = pd.concat([l, f]); t, g = "Temperature, own past and fleet", "LightGBM per sensor, own past and fleet"; show("held-out recall", (100 * l.groupby("signal").hit.mean()).round(1).to_frame()); R = [dict(what=f"{a} minus {b}", **dict(zip(("diff", "lo", "hi"), boot(l, a, b, "signal")))) for a, b in ((t + ", two-sided", t), (g + ", two-sided", g), (t + ", two-sided", "five detectors"), (g + ", two-sided", t + ", two-sided"))]; d = pd.DataFrame(R); d.to_csv("results/twosum_later.csv", index=False); show("held-out differences", d.round(1)); x = pd.read_csv("results/two_later.csv"); show("held-out runs", x.groupby(["signal", "policy"]).agg(recall=("recall", "mean"), named=("named", "mean"), worst3m=("worst3m", "max"), visits=("inspections", "mean")).round(3))
    s = pd.read_csv("results/two_servicehit.csv.gz"); R = []
    for nm, q in s.groupby("rule", sort=False):
        a = q[q.policy == "account"]; w = q[q.policy != "account"].assign(policy="quota"); y = pd.concat([q, w]); u, m = boot(y, "account", "weekly quota, day 0"), boot(y, "account", "quota"); n = a[a.hit > 0]; R.append(dict(rule=nm, recall=100 * a.hit.mean(), named_runs=100 * n.groupby(["rep", "f"]).named.mean().mean(), named_pooled=100 * n.named.mean(), quota=100 * q[q.policy == "weekly quota, day 0"].hit.mean(), lead=u[0], lo=u[1], hi=u[2], quota7=100 * w.hit.mean(), lead7=m[0], lo7=m[1], hi7=m[2]))
    d = pd.DataFrame(R); d.to_csv("results/twosum_service.csv", index=False); show("service rules, held-out period", d.round(1)); n = rd("results/two_near_*.csv"); q = n.assign(factor=n.factor.fillna(-1)).groupby(["farm", "factor"]).agg(recall=("recall", "mean"), visits=("visits", "mean"), account=("account", "mean")); show("immediate spending", pd.DataFrame({f: dict(matched=q.loc[(f, -1.), "recall"], nominal=q.loc[(f, 1.), "recall"], low=q.loc[f].iloc[1:].recall.min(), high=q.loc[f].iloc[1:].recall.max(), mean=q.loc[f].iloc[1:].recall.mean(), visits_lo=q.loc[f].iloc[1:].visits.min(), visits_hi=q.loc[f].iloc[1:].visits.max(), account=q.loc[f].account.mean()) for f in n.farm.unique()}).T.round(3)); print("ALLDONE sum")

if __name__ == "__main__": dict(service=service, naming=naming, near=near, blocks=blocks_, sum=total)[sys.argv[1]](*sys.argv[2:])
