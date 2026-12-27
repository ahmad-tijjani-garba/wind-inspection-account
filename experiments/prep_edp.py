"""EDP mirror (Mendeley zjxjnjp3xs v2) -> parquet per turbine + failure log.  python -m experiments.prep_edp ROOT TURBINE"""
import sys, io, zipfile, numpy as np, pandas as pd
from alarmbudget import xlsx
if __name__ == "__main__":
    root, t = sys.argv[1:3]; z = zipfile.ZipFile(f"{root}/data/raw/edp/zjxjnjp3xs-2.zip")
    g = lambda s: list(xlsx.read(io.BytesIO(z.read(next(n for n in z.namelist() if s in n)))))
    r = g("Failure-Logbook"); f = pd.DataFrame(r[1:], columns=r[0]); f["Timestamp"] = (pd.Timestamp("1899-12-30") + pd.to_timedelta(f.Timestamp.astype(float), unit="D")).dt.round("min")
    if t == "T01": f.to_parquet(f"{root}/data/proc/edp_failures.parquet")
    idx = pd.date_range("2016-01-01", "2017-12-31 23:50", freq="10min"); C = {}
    for tag in ("F99", "F95"):
        r = g(f"{t}_{tag}"); w = len(r[0]); d = pd.DataFrame([x + [None] * (w - len(x)) for x in r[1:] if x], columns=r[0])
        d.index = pd.to_datetime(d.pop("Timestamp"), format="ISO8601", utc=True).dt.tz_localize(None); d = d.drop(columns="Turbine_ID").apply(pd.to_numeric, errors="coerce").astype("float32")
        dup = int(d.index.duplicated().sum()); C[tag] = d[~d.index.duplicated()].reindex(idx); print(t, tag, "rows", len(d), "of", len(idx), "dup", dup)
    d = C["F99"]; d.to_parquet(f"{root}/data/proc/edp_{t}.parquet"); pw = d["Grd_Prod_Pwr_Avg"]; ws = d["Amb_WindSpeed_Avg"]; miss = d.isna().all(axis=1)
    m = miss.to_numpy(); e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])); L = e[1::2] - e[::2]
    print(t, "missing rows %.3f" % m.mean(), "gaps >=1 d:", int((L >= 144).sum()), "| power <=0: %.3f" % (pw <= 0).mean(), "| power <=0 with wind >5: %.3f" % ((pw <= 0) & (ws > 5)).mean(), "| pw quantiles", pw.quantile([.01, .5, .99]).round(1).tolist())
    print(t, "missing by month", miss.groupby(miss.index.to_period("M")).mean().round(2).tolist())
    for _, q in f[f.Turbine_ID == t].iterrows():
        a = q.Timestamp; s = lambda u, v: miss[a + pd.Timedelta(days=u):a + pd.Timedelta(days=v)].mean()
        run = pw[a:a + pd.Timedelta(days=3)] > 20
        print("  ", a, q.Component, "| missing 14d before %.2f, 1d before %.2f, 3d after %.2f | running 3d after %.2f" % (s(-14, 0), s(-1, 0), s(0, 3), run.mean()))
    print("nan cols", {c: round(float(v), 2) for c, v in d[~miss].isna().mean().items() if v > .01}); print("OK", t)
