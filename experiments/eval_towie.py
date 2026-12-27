"""python -m experiments.eval_towie ROOT DETECTOR"""
import sys, numpy as np, pandas as pd
from alarmbudget.engine import *; from alarmbudget.engine import static_counts
from alarmbudget.policies import *
IDX = pd.date_range("2016-01-01 00:10", "2024-08-31 00:00", freq="10min"); T = len(IDX) // WEEK * WEEK
W17, W18 = 53, 105                                  # score from 2017, evaluate from 2018 (whole weeks)
LEAD = 14 * 144

def faults(root, min_h=48):
    """Fault PROXY: single-turbine downtime episodes >= min_h hours. Towie publishes no failure labels."""
    sd = np.nan_to_num(np.load(f"{root}/data/proc/shutdown.npy")[:, :T]); down = sd >= 300; nd = down.sum(0)
    ins = pd.read_csv(f"{root}/data/raw/towie/Hill_of_Towie_AeroUp_install_dates.csv", index_col=0, parse_dates=[1, 2])
    tr = np.zeros((21, T), np.int32); fl = []; why = dict(short=0, farmwide=0, aeroup=0, overlap=0)
    for i in range(21):
        x = np.flatnonzero(down[i])
        if not len(x): continue
        cut = np.flatnonzero(np.diff(x) > 72); a = x[np.r_[0, cut + 1]]; b = x[np.r_[cut, len(x) - 1]] + 1
        a0, a1 = ins.iloc[i, 0] - pd.Timedelta("2D"), ins.iloc[i, 1] + pd.Timedelta("3D"); prev = -1
        for s, e in zip(a, b):
            h = down[i, s:e].sum() / 6
            if h < min_h: why["short"] += 1; continue
            bad = "farmwide" if np.median(nd[s:s + 36]) >= 5 else "aeroup" if a0 <= IDX[s] <= a1 else "overlap" if s - LEAD < prev else None
            tr[i, s:min(T, e + 432)] = -1; prev = e + 432
            if bad: why[bad] += 1; continue
            fl.append((i, s - LEAD, s)); tr[i, s - LEAD:s][tr[i, s - LEAD:s] == 0] = len(fl)
    fl2 = [f for f in fl if f[1] >= 0]
    return tr, fl2 if len(fl2) == len(fl) else fl, why

def chance(tk, tr, turbines, start, n=4000, seed=0):
    """P(a ticket falls in a random 14-day fault-free window of the same turbines)."""
    r = np.random.default_rng(seed); c = np.cumsum(tk, 1, dtype=np.int64); hit = []
    while len(hit) < n:
        i, t = r.choice(turbines), r.integers(start * WEEK + LEAD, T)
        if (tr[i, t - LEAD:t:72] != 0).any(): continue
        hit.append(c[i, t - 1] - c[i, t - LEAD - 1] > 0)
    return np.mean(hit)

def run(S, tr, fl, beta, k, m, scen, det, full=True):
    S = S.copy(); d0 = np.searchsorted(IDX, pd.Timestamp("2021-01-01"))
    if scen == "x1.3": S[:, d0:] *= 1.3
    if scen == "x3": S[:, d0:] *= 3
    if scen == "stuck2": S[:2, d0:] = np.nanmax(S) * 2
    f = Fleet(S, tr, fl); g = np.geomspace(np.nanquantile(S[:, W17 * WEEK:W18 * WEEK], .3), np.nanquantile(S, .9999) * 20, 90)
    c = static_counts(f, g, k, m); b = beta * B_PER_MONTH
    bad = np.flatnonzero(c[:, :, W17:W18].mean((1, 2)) > b); t1 = g[min(bad[-1] + 1, 89)] if len(bad) else g[0]
    roll = lambda: Rolling(c[:, :, W17:], g, beta)
    class R(Rolling):
        def threshold(s, w): return Rolling.threshold(s, w - W17)
    roll = lambda: R(c[:, :, W17:], g, beta)
    P = {"static": Static(t1), "rolling": roll(), "ledger(rolling)": Ledger(roll(), beta), "ledger(static)": Ledger(Static(t1), beta)}
    P |= {"tracker(static)": Tracker(Static(t1), beta), "tracker(rolling)": Tracker(roll(), beta)}
    P |= {"proposed eta=0.3": Proposed(t1, beta, .3), "repaired eta=0.3": Tracker(Static(t1), beta, .3, np.inf, np.inf), "repaired(rolling) eta=0.3": Tracker(roll(), beta, .3, np.inf, np.inf)}
    if full: P |= {"repaired eta=0.1": Tracker(Static(t1), beta, .1, np.inf, np.inf), "repaired eta=1.0": Tracker(Static(t1), beta, 1., np.inf, np.inf), "tracker(static) no labels": Tracker(Static(t1), beta), **{f"proposed eta={e}": Proposed(t1, beta, e) for e in (.1, 1., 3.)}, "ledger(rolling) mute only": Ledger(roll(), beta, gain=0),
                   "ledger(static) mute only": Ledger(Static(t1), beta, gain=0), "ledger(rolling) no labels": Ledger(roll(), beta)}
    out = []
    for n, p in P.items():
        r = simulate(f, p, k, m, start=W18, label_rate=0. if "no labels" in n else 1.)
        x = r["tickets"]; ft = [q[0] for q in fl if q[1] >= W18 * WEEK]
        out.append(dict(det=det, scen=scen, beta=beta, k=k, m=m, policy=n, tickets_x=x.mean() / b, events_x=r["events"].mean() / b,
            worst3m_x=np.convolve(x, np.ones(13) / 13, "valid").max() / b, worst12m_x=np.convolve(x, np.ones(52) / 52, "valid").max() / b, alarm_time=r["alarm_time"],
            detected=int(r["detected"].sum()), n=len(r["detected"]), recall=r["detected"].mean(), chance=chance(r["tk"], tr, ft, W18),
            lead=np.nanmedian(r["lead"]) if r["detected"].any() else np.nan, muted=getattr(p, "muted", 0), weeks=len(x)))
    return out

if __name__ == "__main__":
    root, det = sys.argv[1:3]; S = np.load(f"{root}/data/proc/score_{det}.npy")[:, :T].astype(float); S[:, :W17 * WEEK] = np.nan; S = np.maximum(S, 1e-6)
    tr, fl, why = faults(root); print(det, "proxy faults", len(fl), "excluded", why)
    out = []
    for sc in ("none", "x1.3", "x3", "stuck2"): out += run(S, tr, fl, .5, 24, 36, sc, det)
    for be in (.1, .25, 1., 2.): out += run(S, tr, fl, be, 24, 36, "none", det, False)
    for k, m in ((12, 18), (72, 144)): out += run(S, tr, fl, .5, k, m, "none", det, False)
    d = pd.DataFrame(out); d.to_csv(f"results/towie_{det}.csv", index=False)
    print(d[(d.beta == .5) & (d.k == 24)].drop(columns=["det", "beta", "k", "m", "n", "weeks"]).round(3).to_string())
