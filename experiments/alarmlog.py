"""How long do REAL alarms stay open?  python -m experiments.alarmlog ROOT   (Kelmarsh event log 2016-2024)
Alarm = event with Status 'Warning' or 'Stop'. Long pause = no production (power <= 20 kW or no data) for more than 24 h.
Question: is an alarm that is open when a long pause begins still open when production resumes?"""
import sys, glob, numpy as np, pandas as pd

def pauses(power, min_steps=144):
    """[(start, end)) of stretches longer than min_steps without production."""
    e = np.flatnonzero(np.diff(np.r_[0, (~(power > 20)).astype(np.int8), 0])); return [(a, z) for a, z in zip(e[::2], e[1::2]) if z - a > min_steps]

def through(a, z, p0, p1, tol):
    """Alarm [a, z] against pause [p0, p1]: None if not open at the pause's start, else (already open before it, still open after it)."""
    if a > p0 + tol or z < p0: return None
    return a < p0 - tol, z > p1

if __name__ == "__main__":
    P = f"{sys.argv[1]}/data/proc"; s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{P}/kelstat_20*.parquet"))]); n0 = len(s); s = s.drop_duplicates()
    s["a"] = pd.to_datetime(s["Timestamp start"], errors="coerce"); s["z"] = pd.to_datetime(s["Timestamp end"], errors="coerce"); s["open_end"] = s.z.isna()
    print("events", n0, "unique", len(s), "| no end time by status:", s.groupby("Status").open_end.agg(["sum", "size"]).to_dict("index")); print("unparsed end values", s[s.open_end]["Timestamp end"].value_counts().head(3).to_dict())
    al = s[s.Status.isin(["Warning", "Stop"]) & s.a.notna()].copy(); al["d"] = (al.z - al.a).dt.total_seconds() / 86400
    ny = al[al.z.notna()]; edge = ((ny.z.dt.month == 1) & (ny.z.dt.day == 1) & (ny.z.dt.hour == 0) & (ny.z.dt.minute == 0)); print("alarms ending exactly at a year boundary (cut by the export):", int(edge.sum()))
    print("duration in days\n", al.groupby("Status").d.describe(percentiles=[.5, .9, .99, .999]).round(3).to_string()); print("longer than 1/7/30/90 days:", {k: [int((g.d > x).sum()) for x in (1, 7, 30, 90)] for k, g in al.groupby("Status")})
    pw = pd.concat([pd.read_parquet(f, columns=["Power (kW)"]) for f in sorted(glob.glob(f"{P}/kel_20*.parquet"))])["Power (kW)"]; pw = pw[~pw.index.duplicated()]; idx = pd.date_range("2016-01-01", "2024-12-31 23:50", freq="10min"); tol = pd.Timedelta("30min"); R = []
    for i in range(6):
        g = al[(al.i.astype(int) == i) & al.z.notna()]; pp = pauses(pw.loc[i].reindex(idx).to_numpy())
        for a, z in pp:
            p0, p1 = idx[a], idx[z - 1] + pd.Timedelta("10min")
            if p0 < pd.Timestamp("2016-06-01"): continue
            for r in g[(g.a <= p0 + tol) & (g.z >= p0)].itertuples():
                q = through(r.a, r.z, p0, p1, tol); R.append(dict(turbine=i + 1, pause=p0, pause_days=(z - a) / 144, status=r.Status, code=r.Code, message=r.Message, before=q[0], after=q[1], days_before=(p0 - r.a).total_seconds() / 86400, days_after=(r.z - p1).total_seconds() / 86400, days=r.d))
        print("turbine", i + 1, "long pauses", len(pp), "median days %.1f" % np.median([(z - a) / 144 for a, z in pp]))
    R = pd.DataFrame(R); R.to_csv("results/alarmlog_pauses.csv", index=False)
    print("alarms open at the start of a long pause; still open once production resumed\n", R.groupby(["status", "before"]).after.agg(["size", "sum", "mean"]).round(3).to_string())
    print("pauses with at least one such alarm:", R.groupby(["turbine", "pause"]).ngroups, "| pauses crossed by one:", R[R.after].groupby(["turbine", "pause"]).ngroups)
    x = R[R.after & R.before]; print("alarms open before, during and after a long pause: pauses", x.groupby(["turbine", "pause"]).ngroups, "\n", x.groupby(["status", "code", "message"]).agg(n=("days", "size"), turbines=("turbine", "nunique"), med_days=("days", "median"), max_days=("days", "max")).sort_values("n", ascending=False).head(25).round(1).to_string())
    print("longest alarms\n", al.sort_values("d", ascending=False)[["i", "a", "z", "d", "Status", "Code", "Message", "IEC category"]].head(20).to_string())
    t = al[al.Message.str.contains("temp|hot|bearing", case=False)]; print("temperature or bearing alarms", len(t), "\n", t.groupby(["Status", "Message"]).d.agg(["size", "median", "max"]).sort_values("size", ascending=False).head(15).round(2).to_string())
    # repeated re-opening: same turbine and code within 10 min of closing
    al = al.sort_values(["i", "Code", "a"]); gap = (al.a - al.groupby(["i", "Code"]).z.shift()).dt.total_seconds(); print("alarms re-opened within 10 min of closing: %.3f" % ((gap >= 0) & (gap <= 600)).mean()); print("ALLDONE")
