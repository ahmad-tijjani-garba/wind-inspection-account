"""Main tests for each training seed.  python -m experiments.seeds eval ROOT FARM DETECTOR[_sK]  |  python -m experiments.seeds sum"""
import sys, os
from scipy.stats import binom
from experiments.latchlimit import *

def evaluate(root, farm, det):
    S, tr, fl = setup(root, farm, det); W17, W18 = E.W17, E.W18; f = Fleet(S, tr, fl); ft = [q for q in fl if q[1] >= W18 * WEEK]
    g = np.geomspace(np.nanquantile(S[:, W17 * WEEK:W18 * WEEK], .3), np.nanquantile(S, .9999) * 20, 90); c = static_counts(f, g, 24, 36); bad = np.flatnonzero(c[:, :, W17:W18].mean((1, 2)) > b)
    t1 = g[min(bad[-1] + 1, 89)] if len(bad) else g[0]
    class R(Rolling):
        def threshold(s, w): return Rolling.threshold(s, w - W17)
    go = lambda p: simulate(f, p, 24, 36, start=W18); load = lambda r: r["tickets"].mean() / b; rep = go(Tracker(Static(t1), BETA, 1., np.inf, np.inf))
    A = {"static": go(Static(t1)), "rolling": go(R(c[:, :, W17:], g, BETA)), "repaired": rep, "rolling, matched load": min((go(R(c[:, :, W17:], g, BETA * x)) for x in np.arange(.4, 2.01, .05)), key=lambda r: abs(load(r) - load(rep)))}
    base, _, k = det.partition("_s"); key = dict(farm=farm, det=base, seed=int(k or 0)); rows, faults = [], []
    for n, r in A.items():
        d, ch = r["detected"], E.chance(r["tk"], tr, [q[0] for q in ft], W18)
        rows.append(dict(**key, policy=n, tickets_x=load(r), worst3m_x=np.convolve(r["tickets"], np.ones(13) / 13, "valid").max() / b, detected=int(d.sum()), n=len(d), chance=ch, p=binom.sf(d.sum() - 1, len(d), ch)))
        faults += [dict(**key, policy=n, fault=q, turbine=ft[q][0], detected=int(d[q])) for q in range(len(ft))]
    rows = pd.DataFrame(rows); t0 = np.nanquantile(S[:, W17 * WEEK:W18 * WEEK], .99); L = (26 if farm == "edp" else 52) * WEEK
    lk = pd.DataFrame([dict(**key, latch=nm, **cell([single(X, tr, fl, i) for i in range(len(S))], t0, L, 24, 36, 1., ru)) for nm, X in (("3.5 days", hold(S, 504)), ("unlimited", hold(S))) for ru in ("original", "repaired")])
    if key["seed"] == 0:                                   # must reproduce the results already reported
        o = pd.read_csv(f"results/towie_{base}.csv" if farm == "towie" else f"results/confirm_{farm}_{base}.csv")
        if farm == "towie": o = o[(o.scen == "none") & (o.beta == .5) & (o.k == 24)]
        o = o.set_index("policy")
        for n, m in (("static", "static"), ("rolling", "rolling"), ("repaired", "repaired eta=1.0")):
            x = rows[rows.policy == n].iloc[0]; assert x.detected == o.loc[m, "detected"] and abs(x.tickets_x - o.loc[m, "tickets_x"]) < 1e-9, (n, x.tickets_x)
        o = pd.read_csv(f"results/f3_{farm}_{base}.csv"); o = o[(o.days == 3.5) & (o.k == 24) & (o.eta == 1) & (o.rule == "original")].iloc[0]; assert o.locked == lk[(lk.latch == "3.5 days") & (lk.rule == "original")].locked.iloc[0]
    for n, d in (("load", rows), ("faults", pd.DataFrame(faults)), ("lock", lk)): d.to_csv(f"results/seed_{n}_{farm}_{base}_{key['seed']}.csv", index=False)
    print("ALLDONE", farm, det)

def report():
    J = lambda n: pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f"results/seed_{n}_*.csv"))); d, q, l = J("load"), J("faults"), J("lock"); assert len(d.groupby(["farm", "det", "seed"])) == 39
    r = d[d.policy == "repaired"]; print("repaired load: runs", len(r), "above 1.2:", int((r.tickets_x > 1.2).sum())); print(r.groupby("farm").agg(lo=("tickets_x", "min"), hi=("tickets_x", "max"), w_lo=("worst3m_x", "min"), w_hi=("worst3m_x", "max"), p_min=("p", "min")).round(3).to_string())
    print(d.groupby(["farm", "policy"]).agg(lo=("tickets_x", "min"), hi=("tickets_x", "max"), w_lo=("worst3m_x", "min"), w_hi=("worst3m_x", "max"), w_mean=("worst3m_x", "mean")).round(2).to_string())
    for v in ("detected", "chance", "p"): print("repaired", v); print(r.pivot_table(index=["farm", "det"], columns="seed", values=v).round(3).to_string())
    for v in ("locked", "events_x", "tickets_x"): print(v); print(l.pivot_table(index=["rule", "farm", "det"], columns=["latch", "seed"], values=v).round(2).to_string())
    print("locked, all detectors"); print(l[l.det != "pca"].pivot_table(index=["rule", "farm"], columns=["latch", "seed"], values="locked", aggfunc="sum").to_string())
    for o in ("rolling", "rolling, matched load"):
        w = q.pivot_table(index=["farm", "turbine", "fault", "det", "seed"], columns="policy", values="detected"); z = (w["repaired"] - w[o]).groupby(level=[0, 1, 2, 3]).mean().groupby(level=[0, 1, 2]).mean().reset_index(name="x")
        for nm, m in (("towie", z.farm == "towie"), ("kelmarsh", z.farm == "kelmarsh"), ("edp", z.farm == "edp"), ("kelmarsh+edp", z.farm != "towie")): print("repaired minus", o, nm, int(m.sum()), [round(float(v), 3) for v in boot(z.x[m].to_numpy(), z.turbine[m].to_numpy(), z.farm[m].to_numpy())])

if __name__ == "__main__": evaluate(*sys.argv[2:5]) if sys.argv[1] == "eval" else report()
