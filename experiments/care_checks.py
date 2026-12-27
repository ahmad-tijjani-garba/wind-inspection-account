"""Post-hoc checks of the CARE Farm C result (PROTOCOL_CONFIRM.md).  python -m experiments.care_checks ROOT FARM"""
import sys, pickle, warnings, numpy as np, pandas as pd
from experiments import care_sensors as cs

def within(d, seed=0, n=20000):
    """Labels permuted inside each turbine; turbines with one kind of window stay fixed."""
    s, y, a = d.score.to_numpy(), d.fault.to_numpy(), d.asset.to_numpy(); g = np.random.default_rng(seed); o = cs.auc(s, y); I = [np.flatnonzero(a == k) for k in np.unique(a)]; c = 0
    for _ in range(n):
        z = y.copy()
        for i in I: z[i] = y[g.permutation(i)]
        c += cs.auc(s, z) >= o - 1e-12
    return (1 + c) / (n + 1), sum(len(set(y[i])) == 2 for i in I)

def same_visits(hit, L, k, seed=0, n=20000):
    """p that k visits on random days of these windows reach at least the observed share of windows."""
    g = np.random.default_rng(seed); L = np.asarray(L); x = np.array([(np.bincount(g.choice(len(L), k, p=L / L.sum()), minlength=len(L)) > 0).mean() for _ in range(n)]); return x.mean(), (1 + (x >= hit - 1e-12).sum()) / (n + 1)

def main(root, f):
    warnings.simplefilter("ignore"); C, use, N, T = cs.load(root, f); Q = pickle.load(open(f"{root}/data/proc/caresens_{f}.pkl", "rb"))["D"]; d, E = cs.score_cases(C, N, "both")
    P = cs.practical(d, E); k = d.dropna(subset=["score"]); q = k[k.fault]; nv = round(P["fault_visits_per_month"] * q.days.sum() / 30.4375); m, p = same_visits(P["fault_visited"], q.days, nv)
    print(f"K2 as written: visited {P['fault_visited']:.3f}, {nv} visits, random {m:.3f}, p {p:.4f}")
    rows = []
    for i, c in C.items():
        x = Q[i]; x = x[~x.time_stamp.duplicated()].set_index("time_stamp").sort_index(); day = np.floor((x.index - c["p0"]) / pd.Timedelta(days=1)).astype(int); st = x.status_type_id.to_numpy(); op = np.isfinite(c["X"]).any(1); u = (x.index >= c["win"][0]) & (x.index <= c["win"][1])
        bad = pd.Series(np.isin(st, (3, 4, 5)) & u).groupby(np.asarray(day)).sum(); first = min([t for t, v in bad.items() if v >= 6], default=999); ops = pd.Series(op).groupby(np.asarray(day)).sum()
        r = E[i].loc[-cs.REF:-1].dropna(); w = d[d.case == i].iloc[0]; v = E[i].loc[w.a:w.z].dropna(); pc = pd.Series([((r < z).mean() + (r <= z).mean()) / 2 for z in v], v.index, dtype=float) if len(r) >= 30 else pd.Series(dtype=float)
        rows.append(dict(case=i, asset=c["asset"], fault=w.fault, all=w.score, first_stop=first - w.a if first < 999 else np.nan, days_before=int((pc.index < first).sum()), before=pc[pc.index < first].mean(), full_days=pc[ops.reindex(pc.index).fillna(0) >= 72].mean(), stop_share=np.isin(st[u], (3, 4, 5)).mean(), operating=op[u].mean(), peers=len({C[j]["asset"] for j, _ in N[i]})))
    r = pd.DataFrame(rows); r.to_csv(f"results/care_checks_{f}.csv", index=False)
    for c in ("all", "before", "full_days"):
        z = r.assign(score=r[c]).dropna(subset=["score"]); s = cs.summary(z); w, nt = within(z); print(f"{c:10s}", {a: round(float(b), 4) for a, b in s.items()}, f"within-turbine p {w:.4f} ({nt} turbines with both)")
    j = r[r["all"].notna()]
    for c, sg in (("stop_share", 1), ("operating", -1), ("peers", 1)): z = j.assign(score=sg * j[c]); s = cs.summary(z); print(f"{c:10s} AUC {s['auc']:.3f} p {s['p']:.4f}; mean faulty {j[j.fault][c].mean():.3f}, normal {j[~j.fault][c].mean():.3f}")
    print(j[j.fault].sort_values("all").round(2).to_string()); print("ALLDONE checks")

if __name__ == "__main__": main(*sys.argv[1:])
