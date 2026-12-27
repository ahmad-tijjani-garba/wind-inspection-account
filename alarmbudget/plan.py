"""Daily inspection list for an operator.
python -m alarmbudget.plan scores.csv --baseline 2023-01-01 2023-12-31 --budget 0.5 [--capacity MONTHS] [--crew N] [--weekdays] [--no-learn] [--out plan.csv]

scores.csv: columns time, turbine, score (10-minute anomaly scores of any detector, larger = more unusual; leave out rows while a turbine is not producing).
No detector? Leave out the score column and give one column per temperature sensor instead (rows only while the turbine has been producing for 3 h). Each sensor is then compared with the same sensor on the other turbines, and every visit names the sensor to look at.
A turbine counts as in service on a day with at least 3 h of scores. Uses no fault labels. After a visit the turbine's current level becomes its reference (fading with a 90-day half-life), so a healthy but unusual turbine is not visited again and again; --no-learn switches this off. Output: one row per proposed visit with its reason and the balance left."""
import argparse, numpy as np, pandas as pd
from alarmbudget.account import run, capacity

def evidence(d, base):
    """Long table -> (evidence, own departure), turbines x days; same steps as the paper."""
    t = pd.to_datetime(d.time); d = d.assign(day=t.dt.floor("D"))[np.isfinite(d.score) & (d.score > 0)]; g = d.groupby(["day", "turbine"]).score
    q = g.quantile(.9).where(g.size() >= 18).unstack(); q = q.reindex(pd.date_range(q.index.min(), q.index.max())); L = np.log(q); B = L.loc[base[0]:base[1]]
    if (B.notna().sum() < 30).any(): raise SystemExit("Fewer than 30 baseline days for: " + ", ".join(map(str, B.columns[B.notna().sum() < 30])))
    z = (L - B.median()) / (B.std() + 1e-3); e = z.sub(z.median(axis=1), axis=0); f = lambda x: x.rolling(3, min_periods=1).mean().where(x.notna())
    return f(e), f(z)

def evidence_sensors(d, base, days=7):
    """Long table with one column per sensor -> (evidence, names), evidence is turbines x sensors x days; same steps as the paper."""
    names = [c for c in d.columns if c not in ("time", "turbine")]; t = pd.to_datetime(d.time); day = t.dt.floor("D"); E, turb = [], sorted(d.turbine.unique()); cal = pd.date_range(day.min(), day.max())
    for c in names:
        x = d[c].astype(float); g = x.groupby(t); y = (x - g.transform("median")).where(g.transform("count") >= 3); g = y.groupby([day, d.turbine])
        G = g.median().where(g.count() >= 18).unstack().reindex(index=cal, columns=turb); B = G.loc[base[0]:base[1]]
        if (B.notna().sum() < 30).any(): raise SystemExit(f"Fewer than 30 baseline days of {c} for: " + ", ".join(map(str, B.columns[B.notna().sum() < 30])))
        z = (G - B.median()) / (B.std(ddof=0) + .05); E.append(z.rolling(days, min_periods=1).mean().where(z.notna()).to_numpy().T)
    return np.stack(E, 1), names, cal, turb

def plan_sensors(d, base, budget=.5, months=1., crew=None, weekdays=False, H=90.):
    V, names, cal, turb = evidence_sensors(d, base); s = int(cal.searchsorted(pd.Timestamp(base[1]) + pd.Timedelta(days=1))); sv = np.isfinite(V).any(1); acc = np.broadcast_to((cal.dayofweek < 5) | (not weekdays), sv.shape)
    r = run(V, sv, budget, months, start=s, access=acc, crew=crew, learn=("max", H, 0.)); D, I = np.nonzero(r["tickets"].T); W = r["why"][I, D]
    return pd.DataFrame(dict(day=cal[D].date, turbine=[turb[i] for i in I], look_at=[names[w] for w in W], above_own_and_fleet=V[I, W, D].round(2), balance_left=r["balance"][D].round(2))), r

def plan(d, base, budget=.5, months=1., crew=None, weekdays=False, learn=("ref", 90.)):
    e, z = evidence(d, base); s = int(e.index.searchsorted(pd.Timestamp(base[1]) + pd.Timedelta(days=1))); V = e.to_numpy().T; acc = np.broadcast_to((e.index.dayofweek < 5) | (not weekdays), V.shape)
    r = run(V, np.isfinite(V), budget, months, start=s, access=acc, crew=crew, learn=learn); D, I = np.nonzero(r["tickets"].T)
    return pd.DataFrame(dict(day=e.index[D].date, turbine=e.columns[I], above_fleet=V[I, D].round(2), above_own_baseline=z.to_numpy().T[I, D].round(2), balance_left=r["balance"][D].round(2))), r

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("scores"); a.add_argument("--baseline", nargs=2, required=True); a.add_argument("--budget", type=float, default=.5); a.add_argument("--capacity", type=float, default=1.); a.add_argument("--crew", type=int); a.add_argument("--weekdays", action="store_true"); a.add_argument("--no-learn", action="store_true"); a.add_argument("--out", default="plan.csv"); a = a.parse_args()
    d = pd.read_csv(a.scores)
    if "score" in d: p, r = plan(d, a.baseline, a.budget, a.capacity, a.crew, a.weekdays, None if a.no_learn else ("ref", 90.))
    else: p, r = plan_sensors(d, a.baseline, a.budget, a.capacity, a.crew, a.weekdays, 1e-3 if a.no_learn else 90.)
    p.to_csv(a.out, index=False)
    print(f"{len(p)} visits proposed, {r['income'].sum():.1f} earned; never more than {r['C']:.1f} above the budget in any period. Written to {a.out}")
