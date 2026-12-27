"""Confirmatory runs (PROTOCOL_CONFIRM.md).
python -m experiments.confirm score ROOT FARM DETECTOR | eval ROOT FARM DETECTOR      FARM = kelmarsh | edp"""
import sys, glob, os, json, numpy as np, pandas as pd
from scipy.stats import binom
import experiments.eval_towie as E
from alarmbudget.engine import *; from alarmbudget.policies import *

def farm(root, name):
    """-> idx, [DataFrame per turbine], drivers, targets, down (n,T bool), outages [(i, start, end)], other_long [(i, s, e)], (fit_start, fit_end, cal_end)"""
    P = f"{root}/data/proc"
    if name in ("kelmarsh", "penmanshiel"):
        from experiments.prep_kelmarsh import DRV, TMP
        pre, n, y0, y1 = ("kel", 6, 2017, 2024) if name == "kelmarsh" else ("pen", 14, 2019, 2023)
        d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{P}/{pre}_20*.parquet"))]); d = d[~d.index.duplicated()]; DRV, TMP = [c for c in DRV if c in d], [c for c in TMP if c in d]
        idx = pd.date_range("2016-01-01", f"{y1}-12-31 23:50", freq="10min")
        D = [d.loc[i].reindex(idx) for i in range(n)]
        # channel rule (no labels used): keep a channel if missing in < 20 % of producing samples in every year
        run = [x["Power (kW)"] > 20 for x in D]; yr = idx.year
        bad = {c for c in TMP + DRV for y in range(y0, y1 + 1) if np.mean(np.concatenate([x[c].isna().to_numpy()[r.to_numpy() & (yr == y)] for x, r in zip(D, run)])) >= .2}
        print("dropped channels", sorted(bad)); drv, tgt, pw, amb = [c for c in DRV if c not in bad], [c for c in TMP if c not in bad], "Power (kW)", "Nacelle ambient temperature (°C)"
        s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{P}/{pre}stat_20*.parquet"))]); s = s[s.Status == "Stop"].drop_duplicates()
        s["a"] = pd.to_datetime(s["Timestamp start"], errors="coerce"); s["b"] = pd.to_datetime(s["Timestamp end"], errors="coerce").fillna(s.a); s = s[s.a.notna() & (s.b >= s.a)]
        down, fo = np.zeros((n, len(idx)), bool), np.zeros((n, len(idx)), bool)
        for i, a, b, c in zip(s.i.astype(int), s.a, s.b, s["IEC category"]):
            u, v = np.searchsorted(idx, a.floor("10min")), np.searchsorted(idx, b.ceil("10min")); down[i, u:v] = True
            if c == "Forced outage": fo[i, u:v] = True
        ep = lambda M: [(i, x[p], x[q] + 1) for i in range(n) for x in [np.flatnonzero(M[i])] if len(x) for p, q in zip(np.r_[0, np.flatnonzero(np.diff(x) > 72) + 1], np.r_[np.flatnonzero(np.diff(x) > 72), len(x) - 1])]
        out = [(i, a, b) for i, a, b in ep(fo) if fo[i, a:b].sum() >= 144]; oth = [(i, a, b) for i, a, b in ep(down) if down[i, a:b].sum() >= 144]
        wide = [o for o in out if np.median(fo[:, o[1]:o[1] + 36].sum(0)) >= n / 2]; out = [o for o in out if o not in wide]; print("forced outages >= 24 h", len(out), "farm-wide excluded", len(wide))
        return idx, D, drv, tgt, pw, amb, down, out, oth, tuple(f"{y0 + k}-01-01" for k in range(3))
    from experiments.edp import load
    return load(root)

def truth(n, T, out, oth, L):
    """Lead window -> fault id; during any long stop and 3 days after -> ignored. Same rules as Hill of Towie."""
    tr = np.zeros((n, T), np.int32); fl = []; last = {}
    for i, a, b in oth: tr[i, a:min(T, b + 432)] = -1
    for i, a, b in sorted(out, key=lambda o: (o[0], o[1])):
        tr[i, a:min(T, b + 432)] = -1
        if a >= T or a - L < 0 or a - L < last.get(i, -1): last[i] = b + 432; continue
        last[i] = b + 432; fl.append((i, a - L, a)); w = tr[i, a - L:a]; w[w == 0] = len(fl)
    return tr, fl

if __name__ == "__main__":
    mode, root, name, det = sys.argv[1:5]; idx, D, drv, tgt, pw, amb, down, out, oth, (e0, e1, e2) = farm(root, name); n, T = len(D), len(idx); f = f"{root}/data/proc/score_{name}_{det}.npy"
    if mode == "score":
        from alarmbudget.detectors import make
        fit = np.asarray((idx >= e0) & (idx < e1)); Xs, ok = [], []
        for i, d in enumerate(D):
            d = d.copy(); d["pw1h"] = d[pw].rolling(6, min_periods=1).mean(); d["pw6h"] = d[pw].rolling(36, min_periods=1).mean(); d["amb6h"] = d[amb].rolling(36, min_periods=1).mean()
            X = d[drv + ["pw1h", "pw6h", "amb6h"] + tgt].to_numpy("float32"); r = pd.Series((d[pw] > 20).to_numpy() & ~down[i])
            g = (r.rolling(18, min_periods=18).min().fillna(0).astype(bool).to_numpy()) & np.isfinite(X).all(1)
            mu, sg = X[g & fit].mean(0), X[g & fit].std(0) + 1e-6; Xs.append((X - mu) / sg); ok.append(g)
        F = np.concatenate([x[g & fit] for x, g in zip(Xs, ok)]); print(name, det, "train", F.shape, flush=True)
        m = make(det).fit(F, len(drv) + 3); S = np.full((n, T), np.nan, "float32")
        for i in range(n): S[i, ok[i]] = m.score(Xs[i][ok[i]])
        np.save(f, S)
        if name == "penmanshiel":                                                            # L1: sensor-level warnings, rescored with the same fitted detector
            from experiments.robust import sensor_warnings
            sensor_warnings(root, name, det, m, D, Xs, ok, drv, tgt, fit, S)
        print("OK", name, det, "valid", np.isfinite(S).mean().round(3)); sys.exit()
    w1, w2 = int(np.ceil(np.searchsorted(idx, pd.Timestamp(e1)) / WEEK)), int(np.ceil(np.searchsorted(idx, pd.Timestamp(e2)) / WEEK)); T = T // WEEK * WEEK
    E.IDX, E.T, E.W17, E.W18 = idx, T, w1, w2
    S = np.load(f)[:, :T].astype(float); S[:, :w1 * WEEK] = np.nan; S = np.maximum(S, 1e-6); tr, fl = truth(n, T, out, oth, E.LEAD); ft = [q for q in fl if q[1] >= w2 * WEEK]
    print(name, det, "faults in test", len(ft), "weeks", T // WEEK - w2)
    d = pd.DataFrame(E.run(S, tr, fl, .5, 24, 36, "none", det)); d["p"] = [binom.sf(x - 1, m, c) if m else np.nan for x, m, c in zip(d.detected, d.n, d.chance)]; d.insert(0, "farm", name)
    d.to_csv(f"results/confirm_{name}_{det}.csv", index=False); print(d.drop(columns=["farm", "det", "scen", "beta", "k", "m"]).round(3).to_string())
    b = .5 * B_PER_MONTH; H = pd.DataFrame(S.T).ffill().to_numpy().T.copy(); t0 = np.nanquantile(S[:, w1 * WEEK:w2 * WEEK], .99); last = 26 if name == "edp" else 52; rows = []
    for md, X in (("reset", S), ("hold", H)):
        for pol, mk in (("proposed eta=0.3", lambda: Proposed(t0, .5, .3)), ("proposed eta=1", lambda: Proposed(t0, .5, 1.)), ("repaired eta=1", lambda: Tracker(Static(t0), .5, 1., np.inf, np.inf))):
            R = []
            for i in range(n):
                t = tr[i:i + 1]; o = Fleet(X[i:i + 1], np.where(t > 0, 0, t).astype(np.int32), [(0, a, z) for j, a, z in fl if j == i])
                for q, (_, a, z) in enumerate(o.faults): o.truth[0, a:z][t[0, a:z] > 0] = q + 1
                r = simulate(o, mk(), 24, 36, start=w2); u = o.truth[0, -last * WEEK:] == 0; R.append((r["on"][0, -last * WEEK:][u].mean(), r["events"].mean() / b, r["tickets"].mean() / b))
            R = np.array(R); rows.append(dict(farm=name, det=det, mode=md, policy=pol, locked=int((R[:, 0] > .9).sum()), of=n, max_alarm_time=R[:, 0].max(), events_x=R[:, 1].mean(), tickets_x=R[:, 2].mean()))
    d = pd.DataFrame(rows); d.to_csv(f"results/confirm_lock_{name}_{det}.csv", index=False); print(d.round(3).to_string())
