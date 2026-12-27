"""Does the proposed controller lock into permanent alarm on REAL scores?  python -m experiments.lockin ROOT DETECTOR
reset: an alarm ends when the turbine stops (no score). hold: the alarm stays latched through stops (scores forward-filled)."""
import sys, numpy as np, pandas as pd
from experiments.eval_towie import *

root, det = sys.argv[1:3]; S0 = np.load(f"{root}/data/proc/score_{det}.npy")[:, :T].astype(float); S0[:, :W17 * WEEK] = np.nan; S0 = np.maximum(S0, 1e-6)
tr, fl, _ = faults(root); b = .5 * B_PER_MONTH; ref = S0[:, W17 * WEEK:W18 * WEEK]; out, cur = [], []
for mode in ("reset", "hold"):
    S = S0 if mode == "reset" else pd.DataFrame(S0.T).ffill().to_numpy().T.copy()
    f = Fleet(S, tr, fl)
    for q in (.01, .1, .3, .5, .7, .9, .99, .999):
        r = simulate(f, Static(np.nanquantile(ref, q)), 24, 36, start=W18)
        cur.append(dict(det=det, mode=mode, q=q, events_x=r["events"].mean() / b, tickets_x=r["tickets"].mean() / b, alarm_time=r["alarm_time"]))
    one = [Fleet(S[i:i + 1], tr[i:i + 1], [(0, x, y) for j, x, y in fl if j == i]) for i in range(21)]
    for i, o in enumerate(one):                       # renumber fault ids for the single-turbine view
        t = o.truth.copy(); o.truth = np.where(t > 0, 0, t).astype(np.int32)
        for n, (_, x, y) in enumerate(o.faults): o.truth[0, x:y][t[0, x:y] > 0] = n + 1
    for q in (.1, .3, .5, .7, .9, .99):
        t0 = np.nanquantile(ref, q)
        for name, mk in (("proposed eta=0.3", lambda: Proposed(t0, .5, .3)), ("proposed eta=1", lambda: Proposed(t0, .5, 1.)), ("repaired eta=1", lambda: Tracker(Static(t0), .5, 1., np.inf, np.inf))):
            for scope, fs in (("fleet", [f]), ("per-turbine", one)):
                rs = [simulate(x, mk(), 24, 36, start=W18) for x in fs]
                # locked = in alarm > 90 % of assessable normal time during the last 52 weeks
                last = np.concatenate([[r["on"][j, -52 * WEEK:][x.truth[j, -52 * WEEK:] == 0].mean() for j in range(len(x.scores))] for r, x in zip(rs, fs)])
                out.append(dict(det=det, mode=mode, start_q=q, scope=scope, policy=name, events_x=np.mean([r["events"].mean() for r in rs]) / b, tickets_x=np.mean([r["tickets"].mean() for r in rs]) / b,
                                alarm_time=np.mean([r["alarm_time"] for r in rs]), locked=int((last > .9).sum())))
pd.DataFrame(cur).to_csv(f"results/lockin_curve_{det}.csv", index=False); d = pd.DataFrame(out); d.to_csv(f"results/lockin_{det}.csv", index=False)
print(pd.DataFrame(cur).round(3).to_string()); print(d.round(3).to_string())
