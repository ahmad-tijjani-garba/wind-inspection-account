"""Fit on 2016, score everything after.  python -m experiments.score_towie ROOT DETECTOR"""
import sys, os, zipfile, glob, numpy as np, pandas as pd
from alarmbudget.detectors import make
from experiments.prep_towie import TEMPS, DRIVERS
root, det = sys.argv[1:3]; P = f"{root}/data/proc"
idx = pd.date_range("2016-01-01 00:10", "2024-08-31 00:00", freq="10min"); T = len(idx)

def load():
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{P}/towie_20*.parquet"))])
    d = d[~d.index.duplicated()]
    return [d.loc[i].reindex(idx) if i in d.index.levels[0] else None for i in range(21)]

def shutdown():
    f = f"{P}/shutdown.npy"
    if os.path.exists(f): return np.load(f)
    z = zipfile.ZipFile(f"{root}/data/raw/towie/Hill_of_Towie_ShutdownDuration.zip")
    s = pd.read_csv(z.open(z.namelist()[0])); t = pd.to_datetime(s.TimeStamp_StartFormat, format="ISO8601", utc=True).dt.tz_localize(None) + pd.Timedelta("10min")
    a = s.assign(t=t, i=s.TurbineName.str[1:].astype(int) - 1).pivot_table(index="i", columns="t", values="ShutdownDuration").reindex(index=range(21), columns=idx).to_numpy("float32")
    np.save(f, a); return a

D = load(); sd = shutdown(); S = np.full((21, T), np.nan); tr = idx < "2017-01-01"; Xs, ok = [], []
for i, d in enumerate(D):
    d = d.copy(); d["pw1h"] = d.ActPower.rolling(6, min_periods=1).mean(); d["pw6h"] = d.ActPower.rolling(36, min_periods=1).mean(); d["amb6h"] = d.AmbieTmp.rolling(36, min_periods=1).mean()
    X = d[DRIVERS + ["pw1h", "pw6h", "amb6h"] + TEMPS].to_numpy("float32")
    run = (d.ActPower > 20).to_numpy() & ~(sd[i] > 0); run &= pd.Series(run).rolling(18, min_periods=18).min().fillna(0).astype(bool).to_numpy()   # 3 h since restart
    g = run & np.isfinite(X).all(1); mu, sg = X[g & tr].mean(0), X[g & tr].std(0) + 1e-6
    Xs.append((X - mu) / sg); ok.append(g)
F = np.concatenate([x[g & tr] for x, g in zip(Xs, ok)]); print(det, "train", F.shape, flush=True)
m = make(det).fit(F, len(DRIVERS) + 3)
for i in range(21): S[i, ok[i]] = m.score(Xs[i][ok[i]])
np.save(f"{P}/score_{det}.npy", S.astype("float32")); print("OK", det, np.nanquantile(S, [.5, .9, .99, .999]).round(3), "valid", np.isfinite(S).mean().round(3))
