"""Which messages open the assessed forced outages? Uses event logs only, no scores.  python -m experiments.fault_msgs ROOT FARM"""
import sys
from experiments.confirm import *
root, name = sys.argv[1:3]; idx, D, drv, tgt, pw, amb, down, out, oth, (e0, e1, e2) = farm(root, name); T = len(idx) // WEEK * WEEK; tr, fl = truth(len(D), T, out, oth, E.LEAD)
s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/proc/{'kel' if name == 'kelmarsh' else 'pen'}stat_20*.parquet"))]); s = s[(s.Status == "Stop") & (s["IEC category"] == "Forced outage")].drop_duplicates(); s["a"] = pd.to_datetime(s["Timestamp start"], errors="coerce"); s["b"] = pd.to_datetime(s["Timestamp end"], errors="coerce").fillna(s.a); s["i"] = s.i.astype(int); R = []
for i, a, z in fl:
    t = idx[z]; q = s[(s.i == i) & (s.a >= t - pd.Timedelta("20min")) & (s.a <= t + pd.Timedelta("24h"))]; q = q.assign(h=(q.b - q.a).dt.total_seconds() / 3600); m = q.groupby("Message").h.sum().sort_values(ascending=False); first = q.sort_values("a").Message.iloc[0] if len(q) else "?"
    R.append(dict(farm=name, i=i, start=t, test=t >= pd.Timestamp(e2), first=first, longest=m.index[0] if len(m) else "?", hours=round(m.iloc[0], 0) if len(m) else 0))
r = pd.DataFrame(R); r.to_csv(f"results/fault_msgs_{name}.csv", index=False); print(r.drop(columns="farm").to_string()); print("ALLDONE")
