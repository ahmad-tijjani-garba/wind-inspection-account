"""Follow-up analyses F1 and F2 of PROTOCOL_CONFIRM.md, on scores already computed.
python -m experiments.followup lock|pair ROOT FARM DETECTOR     python -m experiments.followup sum"""
import sys, glob, numpy as np, pandas as pd
import experiments.eval_towie as E
from alarmbudget.engine import *; from alarmbudget.engine import static_counts
from alarmbudget.policies import *
FARMS, DETS = ("towie", "kelmarsh", "edp"), ("pca", "iforest", "lgbm", "convae", "maskedae"); BETA = .5; b = BETA * B_PER_MONTH

def setup(root, farm, det):
    """Scores, truth and faults exactly as in the main evaluations; sets the week constants of eval_towie."""
    if farm == "towie":
        S = np.load(f"{root}/data/proc/score_{det}.npy")[:, :E.T].astype(float); tr, fl, _ = E.faults(root)
    else:
        from experiments.confirm import farm as load, truth
        import os; cache = f"{root}/data/proc/truth_{farm}.npz"
        if farm == "penmanshiel" and os.path.exists(cache):                                     # same objects, without reloading all signals
            Q = np.load(cache); E.IDX = pd.DatetimeIndex(Q["idx"]); E.T, E.W17, E.W18 = (int(v) for v in Q["w"]); S = np.load(f"{root}/data/proc/score_{farm}_{det}.npy")[:, :E.T].astype(float); S[:, :E.W17 * WEEK] = np.nan
            return np.maximum(S, 1e-6), Q["tr"], [tuple(int(v) for v in q) for q in Q["fl"]]
        idx, D, *_, down, out, oth, (e0, e1, e2) = load(root, farm); T = len(idx) // WEEK * WEEK
        E.IDX, E.T = idx, T; E.W17, E.W18 = (int(np.ceil(np.searchsorted(idx, pd.Timestamp(e)) / WEEK)) for e in (e1, e2))
        S = np.load(f"{root}/data/proc/score_{farm}_{det}.npy")[:, :T].astype(float); tr, fl = truth(len(D), T, out, oth, E.LEAD)
        if farm == "penmanshiel": tmp = f"{cache}.{os.getpid()}.npz"; np.savez_compressed(tmp, idx=idx.to_numpy(), w=[E.T, E.W17, E.W18], tr=tr, fl=np.array(fl).reshape(-1, 3)); os.replace(tmp, cache); print("truth cached; faults in test", sum(q[1] >= E.W18 * WEEK for q in fl), "of", len(fl))
    S[:, :E.W17 * WEEK] = np.nan; return np.maximum(S, 1e-6), tr, fl

def hold(S, limit=None, clear=None):
    """Carry the last score through stops of at most `limit` steps (None = any length); `clear` marks steps where the latch is released."""
    X = S.copy()
    for x, c in zip(X, clear if clear is not None else [None] * len(X)):
        ok = np.isfinite(x)
        if c is not None: ok = ok | c
        last = np.maximum.accumulate(np.where(ok, np.arange(len(x)), -1)); nxt = np.minimum.accumulate(np.where(ok, np.arange(len(x)), len(x))[::-1])[::-1]
        f = ~ok & (last >= 0) & ((nxt - last - 1 <= limit) if limit else True); x[f] = x[last[f]]
        if c is not None: x[c] = np.nan
    return X

def longest(on):
    """Longest unbroken run of 1s."""
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0])); return int((e[1::2] - e[::2]).max()) if len(e) else 0

def single(S, tr, fl, i):
    t = tr[i:i + 1]; o = Fleet(S[i:i + 1], np.where(t > 0, 0, t).astype(np.int32), [(0, a, z) for j, a, z in fl if j == i])
    for q, (_, a, z) in enumerate(o.faults): o.truth[0, a:z][t[0, a:z] > 0] = q + 1
    return o

def lock(root, farm, det):
    S, tr, fl = setup(root, farm, det); t0 = np.nanquantile(S[:, E.W17 * WEEK:E.W18 * WEEK], .99); L = (26 if farm == "edp" else 52) * WEEK; out = []
    for mode, X in (("never", S), ("up to 1 day", hold(S, 144)), ("always", hold(S)), ("until repair", hold(S, clear=tr == -1))):
        F = [single(X, tr, fl, i) for i in range(len(S))]
        for k, m in ((1, 1), (12, 18), (24, 36), (72, 144)):
            for eta in (.1, .3, 1., 3.):
                for rule in ("original", "repaired"):
                    R = []
                    for o in F:
                        r = simulate(o, Proposed(t0, BETA, eta) if rule == "original" else Tracker(Static(t0), BETA, eta, np.inf, np.inf), k, m, start=E.W18)
                        R.append((r["on"][0, -L:][o.truth[0, -L:] == 0].mean(), longest(r["on"][0]) / WEEK, r["events"].mean() / b, r["tickets"].mean() / b))
                    R = np.array(R); out.append(dict(farm=farm, det=det, latch=mode, k=k, m=m, eta=eta, rule=rule, turbines=len(R), locked=int((R[:, 0] > .9).sum()), run13w=int((R[:, 1] >= 13).sum()),
                                                     longest_weeks=R[:, 1].max(), events_x=R[:, 2].mean(), tickets_x=R[:, 3].mean()))
    pd.DataFrame(out).to_csv(f"results/f1_{farm}_{det}.csv", index=False); print("ALLDONE", farm, det)

def pair(root, farm, det):
    S, tr, fl = setup(root, farm, det); W17, W18 = E.W17, E.W18; f = Fleet(S, tr, fl); ft = [q for q in fl if q[1] >= W18 * WEEK]
    g = np.geomspace(np.nanquantile(S[:, W17 * WEEK:W18 * WEEK], .3), np.nanquantile(S, .9999) * 20, 90); c = static_counts(f, g, 24, 36); bad = np.flatnonzero(c[:, :, W17:W18].mean((1, 2)) > b)
    t1 = g[min(bad[-1] + 1, 89)] if len(bad) else g[0]
    class R(Rolling):
        def threshold(s, w): return Rolling.threshold(s, w - W17)
    go = lambda p: simulate(f, p, 24, 36, start=W18); load = lambda r: r["tickets"].mean() / b
    rep = go(Tracker(Static(t1), BETA, 1., np.inf, np.inf)); target = load(rep)
    ro1 = go(R(c[:, :, W17:], g, BETA)); old = pd.read_csv(f"results/towie_{det}.csv" if farm == "towie" else f"results/confirm_{farm}_{det}.csv")
    if farm == "towie": old = old[(old.scen == "none") & (old.beta == .5) & (old.k == 24)]
    old = old.set_index("policy")
    for n, r in (("repaired eta=1.0", rep), ("rolling", ro1)):
        assert int(r["detected"].sum()) == old.loc[n, "detected"] and abs(load(r) - old.loc[n, "tickets_x"]) < 1e-9, n     # reproduces the main results
    best = lambda P: min((go(p) for p in P), key=lambda r: abs(load(r) - target))
    sg = np.geomspace(t1 / 30, t1 * 30, 80)
    A = {"repaired": rep, "rolling, same budget": ro1, "rolling, matched load": best([R(c[:, :, W17:], g, BETA * x) for x in np.arange(.4, 2.01, .05)]), "static, matched load": best([Static(x) for x in sg])}
    # the lowest static thresholds can also match the load through permanent alarm: exclude that branch
    if A["static, matched load"]["alarm_time"] > .2: A["static, matched load"] = min((r for r in (go(Static(x)) for x in sg) if r["alarm_time"] <= .2), key=lambda r: abs(load(r) - target))
    rows = [dict(farm=farm, det=det, policy=n, fault=q, turbine=ft[q][0], detected=int(r["detected"][q]), load=load(r), worst3m=np.convolve(r["tickets"], np.ones(13) / 13, "valid").max() / b, chance=ch, lead=r["lead"][q])
            for n, r in A.items() for ch in [E.chance(r["tk"], tr, [q[0] for q in ft], W18)] for q in range(len(ft))]
    pd.DataFrame(rows).to_csv(f"results/f2_{farm}_{det}.csv", index=False); print("ALLDONE", farm, det)

def boot(x, turb, farm, n=10000, seed=0):
    """Mean of x per fault; 95 % interval from resampling whole turbines within farms. Farms keep their weight (their number of faults)."""
    r = np.random.default_rng(seed); tot = np.zeros(n); N = len(x)
    for f in np.unique(farm):
        u = np.unique(turb[farm == f]); s = np.array([x[(farm == f) & (turb == t)].sum() for t in u]); c = np.array([((farm == f) & (turb == t)).sum() for t in u])
        i = r.integers(0, len(u), (n, len(u))); tot += s[i].sum(1) / c[i].sum(1) * c.sum() / N
    return x.mean(), *np.quantile(tot, [.025, .975])

def summary():
    d = pd.concat(pd.read_csv(f) for f in glob.glob("results/f2_*_*.csv")); assert len(d.groupby(["farm", "det"])) == 15
    p = d.groupby(["farm", "policy"]).agg(faults=("fault", "nunique"), recall=("detected", "mean"), chance=("chance", "mean"), load_min=("load", "min"), load_max=("load", "max"), worst3m=("worst3m", "mean")).round(3); print(p.to_string())
    print("recall by detector\n", d.pivot_table(index=["farm", "det"], columns="policy", values="detected").round(3).to_string()); rows = []
    for o in ("rolling, same budget", "rolling, matched load", "static, matched load"):
        for farm in ("all",) + FARMS:
            q = d if farm == "all" else d[d.farm == farm]; w = q.pivot_table(index=["farm", "turbine", "fault", "det"], columns="policy", values="detected"); z = (w["repaired"] - w[o]).groupby(level=[0, 1, 2]).mean().reset_index(name="x")
            m, lo, hi = boot(z.x.to_numpy(), z.turbine.to_numpy(), z.farm.to_numpy()); rows.append(dict(against=o, farm=farm, faults=len(z), turbines=len(z.groupby(["farm", "turbine"])), diff=m, lo=lo, hi=hi))
    r = pd.DataFrame(rows); r.to_csv("results/f2_summary.csv", index=False); print(r.round(3).to_string())
    l = pd.concat(pd.read_csv(f) for f in glob.glob("results/f1_*_*.csv")); assert len(l.groupby(["farm", "det"])) == 15; l["km"] = l.k.astype(str) + "/" + l.m.astype(str)
    for o in ("locked", "run13w"):
        print(o, "turbine x detector cases (of", l.groupby(["farm", "det"]).turbines.first().groupby("farm").sum().to_dict(), ")"); print(l.pivot_table(index=["rule", "farm", "latch"], columns=["km", "eta"], values=o, aggfunc="sum").to_string())
    print(l[l.rule == "repaired"].groupby(["farm", "eta"]).agg(longest=("longest_weeks", "max"), lo=("tickets_x", "min"), hi=("tickets_x", "max")).round(2).to_string())

if __name__ == "__main__":
    {"lock": lock, "pair": pair}[sys.argv[1]](*sys.argv[2:5]) if sys.argv[1] != "sum" else summary()
