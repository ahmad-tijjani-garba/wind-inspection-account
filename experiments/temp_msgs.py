"""Temperature-related messages in the event logs, counted as episodes (new if > 30 days since the last on that turbine). No scores used.  python -m experiments.temp_msgs ROOT"""
import sys, glob, pandas as pd
root = sys.argv[1]
for pre in ("kel", "pen"):
    s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/proc/{pre}stat_20*.parquet")) if "chk" not in f]).drop_duplicates(); s["a"] = pd.to_datetime(s["Timestamp start"], errors="coerce"); s = s[s.a.notna()]
    q = s[s.Message.str.contains(r"temp|°|overheat|\bhot\b|cool|therm|oil", case=False)]; R = []
    for (m, st), g in q.groupby(["Message", "Status"]):
        g = g.sort_values(["i", "a"]); new = g.groupby("i").a.diff().isna() | (g.groupby("i").a.diff() > pd.Timedelta("30D")); R.append((st, m, len(g), int(new.sum()), g.i.nunique(), str(g.a.min())[:10], str(g.a.max())[:10]))
    print(pre, s.i.nunique(), "turbines"); print(pd.DataFrame(R, columns=["status", "message", "rows", "episodes", "turbines", "first", "last"]).sort_values("episodes", ascending=False).head(60).to_string())
print("ALLDONE")
