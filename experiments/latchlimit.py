"""F3 of PROTOCOL_CONFIRM.md.  python -m experiments.latchlimit ROOT FARM DETECTOR  |  python -m experiments.latchlimit sum"""
import sys
from experiments.followup import *
DAYS = (2, 3, 3.5, 7, 14, 30)

def cell(F, t0, L, k, m, eta, rule):
    R = []
    for o in F:
        r = simulate(o, Proposed(t0, BETA, eta) if rule == "original" else Tracker(Static(t0), BETA, eta, np.inf, np.inf), k, m, start=E.W18)
        on, t = r["on"][0], o.truth[0]; R.append((on[-L:][t[-L:] == 0].mean(), longest(on.astype(bool) & (t != -1)) / WEEK, r["events"].mean() / b, r["tickets"].mean() / b))
    R = np.array(R); return dict(k=k, m=m, eta=eta, rule=rule, turbines=len(R), locked=int((R[:, 0] > .9).sum()), run13w=int((R[:, 1] >= 13).sum()), longest_weeks=R[:, 1].max(), max_last_year=R[:, 0].max(), events_x=R[:, 2].mean(), tickets_x=R[:, 3].mean())

def main(root, farm, det):
    S, tr, fl = setup(root, farm, det); t0 = np.nanquantile(S[:, E.W17 * WEEK:E.W18 * WEEK], .99); L = (26 if farm == "edp" else 52) * WEEK; view = lambda X: [single(X, tr, fl, i) for i in range(len(S))]
    f1 = pd.read_csv(f"results/f1_{farm}_{det}.csv"); q = f1[(f1.latch == "always") & (f1.k == 24) & (f1.eta == 1) & (f1.rule == "original")].iloc[0]; c = cell(view(hold(S)), t0, L, 24, 36, 1., "original")
    assert c["locked"] == q.locked and abs(c["tickets_x"] - q.tickets_x) < 1e-9          # reproduces F1
    g = np.concatenate([np.diff(np.flatnonzero(np.isfinite(s[E.W18 * WEEK:]))) - 1 for s in S]) / 144; out = []
    for d in DAYS:
        F = view(hold(S, int(d * 144)))
        out += [dict(farm=farm, det=det, days=d, gaps_longer_per_turbine_year=(g > d).sum() / len(S) / ((S.shape[1] - E.W18 * WEEK) / 52596), **cell(F, t0, L, k, m, e, r)) for k, m in ((12, 18), (24, 36), (72, 144)) for e in (.3, 1., 3.) for r in ("original", "repaired")]
    pd.DataFrame(out).to_csv(f"results/f3_{farm}_{det}.csv", index=False); print("ALLDONE", farm, det)

if __name__ == "__main__":
    if sys.argv[1] != "sum": main(*sys.argv[1:4]); sys.exit()
    d = pd.concat(pd.read_csv(f) for f in glob.glob("results/f3_*_*.csv")); assert len(d.groupby(["farm", "det"])) == 15; d["km"] = d.k.astype(str) + "/" + d.m.astype(str)
    for o, a in (("locked", "sum"), ("run13w", "sum"), ("longest_weeks", "max")): print(o); print(d.pivot_table(index=["rule", "farm", "days"], columns=["km", "eta"], values=o, aggfunc=a).round(1).to_string())
    print(d.groupby(["farm", "days"]).gaps_longer_per_turbine_year.mean().unstack().round(2).to_string()); x = d[(d.km == "24/36") & (d.eta == 1) & (d.rule == "original")]
    print(x.pivot_table(index=["farm", "det"], columns="days", values="locked").to_string()); print(d[d.rule == "repaired"].groupby("farm").tickets_x.agg(["min", "max"]).round(2).to_string())
