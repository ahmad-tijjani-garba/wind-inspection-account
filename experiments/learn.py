"""Rules that learn from visits (PROTOCOL_CONFIRM.md).  python -m experiments.learn dev|test ROOT FARM DET | sum dev|test"""
from experiments.robust import *
RULES = {"none": None, **{f"wait-{m}": ("wait", m) for m in (28, 56, 112)}, **{f"ref-{h}": ("ref", h) for h in (30, 90, 180, np.inf)}}

def late(k, fl): return np.mean([k[i, z // 144 - 5:z // 144].any() for i, a, z in fl])
def share(k, e0, e1): v = k[:, e0 * 7:e1 * 7].sum(1); return v.max() / max(1, v.sum())

def dev(root, farm, det):
    assert farm == "towie"; S, tr, sv, W0, cut, _ = frame(root, farm, det); T = cut * WEEK; S, tr, sv = S[:, :T], tr[:, :T], sv[:, :cut * 7]; rows = []
    for rep in range(2):
        fl = place(tr, W0, cut, np.random.default_rng(rep))
        for f in FS:
            X = S.copy()
            for i, a, z in fl: X[i, a:z] *= shape("ramp", f, None)
            v = np.where(sv, evidence(X, W0), np.nan)
            for nm, l in RULES.items(): r = run(v, sv, BETA, 1., start=W0 * 7, learn=l); k = r["tickets"]; rows.append(dict(farm=farm, det=det, rep=rep, f=f, rule=nm, C=r["C"], late=late(k, fl), top=share(k, W0, cut), blocked=int(r["blocked"].sum()), **met(k, sv, W0, cut, fl)))
    return rows

def test(root, farm, det, rule):
    S, tr, sv, W0, e0, e1 = frame(root, farm, det); rows, R2, d0 = [], {"none": None, rule: RULES[rule]}, W0 * 7; go = lambda v, l, **k: run(v, sv, BETA, 1., start=d0, learn=l, **k)
    def add(X, fl, test, **kw):
        v = np.where(sv, evidence(X, W0), np.nan)
        for nm, l in R2.items(): r = go(v, l); k = r["tickets"]; rows.append(dict(farm=farm, det=det, test=test, rule=nm, C=r["C"], late=late(k, fl), top=share(k, e0, e1), **kw, **met(k, sv, e0, e1, fl)))
        return v
    lim = None
    if farm in ("penmanshiel", "kelmarsh"):
        from experiments.operations import limits
        wd, calm = limits(root, farm, *sv.shape); lim = wd & calm
    for rep in range(2):
        fl = place(tr, e0, e1, np.random.default_rng(rep))
        for f in FS:
            X = S.copy()
            for i, a, z in fl: X[i, a:z] *= shape("ramp", f, None)
            v = add(X, fl, "score", rep=rep, f=f)
            if f == 1.5 and lim is not None:
                for nm, l in R2.items(): r = go(np.c_[np.full((len(v), 1), np.nan), v[:, :-1]], l, access=lim, crew=2); k = r["tickets"]; rows.append(dict(farm=farm, det=det, test="limits", rule=nm, C=r["C"], late=late(k, fl), top=share(k, e0, e1), rep=rep, f=f, **met(k, sv, e0, e1, fl)))
        if farm == "penmanshiel":
            O = np.load(f"{root}/data/proc/sensor_{farm}_{det}.npz"); assert [tuple(map(int, q)) for q in O[f"fl{rep}"]] == [tuple(map(int, q)) for q in fl]
            for d in DT:
                X = S.copy()
                for q, (i, a, z) in enumerate(fl): X[i, a:z] = np.maximum(O[f"w{rep}_{d:g}"][q], 1e-6)
                add(X, fl, "sensor", rep=rep, f=d)
    pd.DataFrame(rows).to_csv(f"results/learn_test_{farm}_{det}.csv", index=False)
    S, tr, fl = setup(root, farm, det); ft = [q for q in fl if q[1] >= e0 * WEEK]; sv = (tr >= 0).reshape(len(S), -1, 144).mean(2) > .5; v = np.where(sv, evidence(S, W0), np.nan); T = S.shape[1] // WEEK; out = []
    h = lambda k: np.mean(hits(k, ft)); g = np.random.default_rng(0)
    for nm, l in R2.items():
        r = go(v, l); k = r["tickets"]; null = np.array([h(go(np.where(np.isfinite(v), g.normal(size=v.shape), np.nan), l)["tickets"]) for _ in range(100)]); q = met(k, sv, e0, T, []); q.pop("recall")
        out.append(dict(farm=farm, det=det, rule=nm, C=r["C"], top=share(k, e0, T), most=int(k[:, e0 * 7:].sum(1).max()), detected=int(sum(hits(k, ft))), n=len(ft), random=null.mean(), p=(1 + (null >= h(k) - 1e-9).sum()) / 101, **q))
    pd.DataFrame(out).to_csv(f"results/learn_real_{farm}_{det}.csv", index=False)

def report():
    r = pd.concat(map(pd.read_csv, glob.glob("results/learn_real_*.csv"))); d = pd.concat(map(pd.read_csv, glob.glob("results/learn_test_*.csv"))); print(len(r) // 2, "real,", d.groupby(["farm", "det"]).ngroups, "test runs"); r["recall"] = r.detected / r.n; print("bound", (r.excess <= r.C + 1e-6).all(), (d.excess <= d.C + 1e-6).all(), "busiest", r.worst3m.max().round(3), d.worst3m.max().round(3))
    print(r.groupby(["farm", "rule"])[["top", "most", "load", "worst3m", "low3m", "recall", "random"]].mean().round(3).to_string()); print(r.pivot_table(index=["farm", "det"], columns="rule", values=["top", "detected", "p"]).round(3).to_string())
    w = d[(d.test != "score") | (d.f > 1)]; print(w.groupby(["test", "farm", "rule"])[["recall", "late", "load", "worst3m", "inspections"]].mean().round(4).to_string()); print(w[w.test == "score"].pivot_table(index=["farm", "det"], columns="rule", values=["recall", "late"]).round(3).to_string())

if __name__ == "__main__":
    if sys.argv[1] == "test": test(*sys.argv[2:6]); print("ALLDONE", sys.argv[3:]); sys.exit()
    if sys.argv[1:3] == ["sum", "test"]: report(); sys.exit()
    if sys.argv[1] == "sum":
        d = pd.concat(map(pd.read_csv, sorted(glob.glob(f"results/learn_{sys.argv[2]}_*.csv")))); assert (d.excess <= d.C + 1e-6).all(); print(d.det.nunique(), "detectors"); w = d[d.f > 1].groupby("rule")[["recall", "late", "load"]].mean(); w["top"] = d[d.f == 1].groupby("rule").top.mean(); w["topmax"] = d[d.f == 1].groupby("rule").top.max(); w["worst3m"] = d.groupby("rule").worst3m.max(); print(w.round(4).to_string())
        q = w[w.late >= w.late["none"] - 1e-9]; q = q[q.recall >= q.recall.max() - .01]; print("SELECTED", q.top.idxmin()); print(d[d.f > 1].pivot_table(index="det", columns="rule", values="recall").round(3).to_string())
    else: r = pd.DataFrame(dev(*sys.argv[2:5])); r.to_csv(f"results/learn_dev_{sys.argv[3]}_{sys.argv[4]}.csv", index=False); print("ALLDONE", sys.argv[4])
