"""Synthetic studies.  python -m experiments.sim {pilotA|budget:<scenario>|curve} """
import sys, json, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from alarmbudget.engine import *; from alarmbudget.engine import static_counts
from alarmbudget.policies import *; from alarmbudget.synth import fleet; from alarmbudget.ltt import fixed_sequence
K, M_, BETA = 12, 18, .5
GRID = np.geomspace(.8, 12, 48)
SC = dict(season={}, drift30=dict(drift=1.3), offset3x=dict(drift=3.), stuck=dict(drift=1.3, stuck=2))

def one(a):
    sc, seed = a
    f = fleet(seed, **SC[sc]); W0 = 52
    c = static_counts(f, GRID, K, M_)
    def tune(c, lo, hi):
        bad = np.flatnonzero(c[:, :, lo:hi].mean((1, 2)) > BETA * B_PER_MONTH)
        return GRID[min(bad[-1] + 1, len(GRID) - 1)] if len(bad) else GRID[0]
    t1 = tune(c, 0, 52)
    src = fleet(seed + 5000, weeks=52, n_faults=0); src.scores *= .75     # other farm, lower score level
    ts = tune(static_counts(src, GRID, K, M_), 0, 52)
    roll = lambda: Rolling(c, GRID, BETA)
    P = {"source-calibrated static": Static(ts), "static (target year 1)": Static(t1), "rolling recalibration": roll(),
         **{f"proposed eta={e}": Proposed(t1, BETA, e) for e in (.1, .3, 1., 3.)},
         "proposed eta=1, source start": Proposed(ts, BETA, 1.),
         "ledger(static)": Ledger(Static(t1), BETA), "ledger(static), mute only": Ledger(Static(t1), BETA, gain=0),
         "ledger(rolling)": Ledger(roll(), BETA), "ledger(rolling), mute only": Ledger(roll(), BETA, gain=0),
         "tracker(static)": Tracker(Static(t1), BETA), "tracker(rolling)": Tracker(roll(), BETA), "tracker(source)": Tracker(Static(ts), BETA),
         **{f"tracker(static) eta={e} cap={c_}": Tracker(Static(t1), BETA, e, c_) for e, c_ in ((.1, .5), (1., .5), (.3, 1.), (.3, .25))},
         **{f"repaired eta={e}": Tracker(Static(t1), BETA, e, np.inf, np.inf) for e in (.1, .3, 1.)},
         "proposed eta=0.3, low start": Proposed(.2, BETA, .3), "repaired eta=0.3, low start": Tracker(Static(.2), BETA, .3, np.inf, np.inf),
         "tracker(static), no labels": Tracker(Static(t1), BETA),
         "ledger(rolling), no labels": Ledger(roll(), BETA)}
    out = []
    for name, p in P.items():
        r = simulate(f, p, K, M_, start=W0, label_rate=0. if "no labels" in name else 1.)
        b = BETA * B_PER_MONTH; roll3 = np.convolve(r["tickets"], np.ones(13) / 13, "valid").max()
        out.append(dict(policy=name, seed=seed, events_x=r["events"].mean() / b, tickets_x=r["tickets"].mean() / b,
            worst3m_x=roll3 / b, alarm_time=r["alarm_time"], recall=r["detected"].mean(), nf=len(r["detected"]),
            lead=np.nanmean(r["lead"]) if r["detected"].any() else np.nan, muted=getattr(p, "muted", 0)))
    return out

def pilotA_one(a, n=20, mo=12, cap=4):
    """LTT on turbine-months vs turbines; 'true' risk = same settings on a 200-turbine population."""
    seed, sd = a; qs = np.geomspace(6 * np.exp(2 * sd), .9, 60); mw = 4                 # months of 4 weeks; budget per 4 weeks
    out = {}
    for norm in (0, 1):
        def L(s, n):
            f = fleet(s, scale_sd=sd, n=n, weeks=mo * mw + 12, n_faults=0)
            if norm: f.scores /= np.median(f.scores[:, :12 * WEEK], 1, keepdims=True)
            c = static_counts(f, qs, K, M_)[:, :, 12:]
            return np.minimum(c.reshape(len(qs), n, mo, mw).sum(-1), cap) / cap
        l = L(seed, n)
        pop = L(10**6 + seed, 200).mean((1, 2))
        for unit, x in (("month", l.reshape(len(qs), -1)), ("turbine", l.mean(-1))):
            j = fixed_sequence(x, BETA / cap, .1)
            out[f"{unit}/{'norm' if norm else 'raw'}"] = (j >= 0, j >= 0 and pop[j] > BETA / cap)
    return out

if __name__ == "__main__":
    a = sys.argv[1]; 
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
        if a.startswith("pilotA"):
            r = list(ex.map(pilotA_one, [(s, float(a[7:])) for s in range(60)]))
            d = {k: dict(certified=int(sum(x[k][0] for x in r)), violated=float(np.mean([x[k][1] for x in r]))) for k in r[0]}
            json.dump(d, open(f"results/pilotA_{a[7:]}.json", "w"), indent=1); print(json.dumps(d))
        elif a.startswith("budget:"):
            sc = a[7:]; d = pd.DataFrame(sum(ex.map(one, [(sc, s) for s in range(20)]), []))
            d.to_csv(f"results/budget_{sc}.csv", index=False)
            g = d.groupby("policy", sort=False)
            t = g[["events_x", "tickets_x", "worst3m_x", "alarm_time", "recall", "lead", "muted"]].mean(); t.insert(2, "tickets_x_max", g.tickets_x.max())
            print(sc); print(t.round(3).to_string())
        else:
            f = fleet(0, weeks=104, n_faults=0); g = np.geomspace(.05, 8, 40); rows = []
            for x in g:
                r = simulate(f, Static(x), K, M_); rows.append((x, r["events"].mean() / B_PER_MONTH, r["tickets"].mean() / B_PER_MONTH, r["alarm_time"]))
            d = pd.DataFrame(rows, columns=["tau", "events_pm", "tickets_pm", "alarm_time"]); d.to_csv("results/curve.csv", index=False); print(d.iloc[::3].round(3).to_string())
