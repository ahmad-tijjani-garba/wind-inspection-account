"""CARE to Compare v6.  score: python -m experiments.care score ROOT FARM | eval: python -m experiments.care eval ROOT
Each case is one stream: PRE weeks of held-out normal operation, then the prediction period. CARE shifts the
timestamps of every case separately, so streams are aligned on prediction start, NOT on calendar time."""
import sys, io, zipfile, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from alarmbudget.engine import *; from alarmbudget.engine import static_counts
from alarmbudget.policies import *; from alarmbudget.detectors import DETECTORS
PRE, POST = 20, 14; DETS = ("pca", "iforest", "maskedae"); L = (PRE + POST) * WEEK

def case(a):
    root, farm, ev = a
    import torch; torch.set_num_threads(1)
    with zipfile.ZipFile(f"{root}/data/raw/care/CARE_To_Compare.zip") as z, z.open(f"CARE_To_Compare/Wind Farm {farm}/datasets/{ev['event_id']}.csv") as f:
        d = pd.read_csv(f, sep=";", usecols=lambda c: c in ("id", "train_test", "status_type_id") or c.endswith("_avg"))
    X = d.filter(like="_avg").to_numpy("float32"); st = d.status_type_id.to_numpy(); ids = d.id.to_numpy(); tr = (d.train_test == "train").to_numpy()
    ok = np.isin(st, (0, 2)); p0 = int(np.flatnonzero(~tr)[0]); s0 = max(0, p0 - PRE * WEEK); fit = ok & (np.arange(len(d)) < s0)
    X = np.where(np.isfinite(X), X, np.nanmedian(X[fit], 0)); X = np.nan_to_num(X)
    mu, sd = X[fit].mean(0), X[fit].std(0); keep = sd > 1e-6; X = np.clip((X[:, keep] - mu[keep]) / sd[keep], -30, 30)
    inev = np.zeros(len(d), bool); anom = ev["event_label"] == "anomaly"
    if anom: inev = (ids >= ev["event_start_id"]) & (ids <= ev["event_end_id"])
    use = ok | (inev & (farm == "A"))                 # Farm A status codes mark the 14 pre-fault days
    truth = np.where(inev, 1, np.where(ok, 0, -1)); 
    if anom: truth[(ids > ev["event_end_id"])] = -1
    o = PRE * WEEK - (p0 - s0); n = min(len(d) - s0, L - o); res = {}
    for k in DETS:
        m = DETECTORS[k]()
        if k == "maskedae": m.epochs = 4
        F = X[fit]; m.fit(F, 0); s = m.score(X); s = np.where(use, s / np.median(s[fit]), np.nan)
        v = np.full(L, np.nan, "float32"); v[o:o + n] = s[s0:s0 + n]; res[k] = v
    t = np.full(L, -1, np.int8); t[o:o + n] = truth[s0:s0 + n]; return ev["event_id"], ev["asset"] if "asset" in ev else ev["asset_id"], anom, t, res

def score(root, farm, procs):
    with zipfile.ZipFile(f"{root}/data/raw/care/CARE_To_Compare.zip") as z:
        e = pd.read_csv(z.open(f"CARE_To_Compare/Wind Farm {farm}/event_info.csv"), sep=";").to_dict("records")
    with zipfile.ZipFile(f"{root}/data/raw/care/CARE_To_Compare.zip") as z: e = [x for x in e if f"CARE_To_Compare/Wind Farm {farm}/datasets/{x['event_id']}.csv" in z.namelist()]
    with ProcessPoolExecutor(procs) as ex: r = list(ex.map(case, [(root, farm, x) for x in e]))
    np.savez_compressed(f"{root}/data/proc/care_{farm}.npz", ev=[x[0] for x in r], asset=[x[1] for x in r], anom=[x[2] for x in r], truth=np.stack([x[3] for x in r]), **{k: np.stack([x[4][k] for x in r]) for k in DETS})
    print("OK", farm, len(r), "anomaly", sum(x[2] for x in r))

def evaluate(root, k=24, m=36, beta=.5, CAL=10):
    D = {f: dict(np.load(f"{root}/data/proc/care_{f}.npz")) for f in "ABC"}; b = beta * B_PER_MONTH; out = []; W = PRE + POST
    for det in DETS:
        g = np.geomspace(.8, 200, 120); C = {}; E = {}; FL = {}
        for f, d in D.items():
            t = d["truth"].astype(np.int32); fl = []
            for i in np.flatnonzero(d["anom"]):
                x = np.flatnonzero(t[i] == 1)
                if len(x): fl.append((i, x[0], x[-1] + 1)); t[i][x] = len(fl)
            FL[f] = Fleet(np.maximum(d[det].astype(float), 1e-6), t, fl); C[f] = static_counts(FL[f], g, k, m)
            E[f] = ((t == 0) & np.isfinite(d[det])).reshape(len(t), W, WEEK).mean(2)       # exposure, turbine-weeks
        def tune(fs, lo, hi):
            r = sum(C[f][:, :, lo:hi].sum((1, 2)) for f in fs) / sum(E[f][:, lo:hi].sum() for f in fs)
            x = np.flatnonzero(r > b); return g[min(x[-1] + 1, len(g) - 1)] if len(x) else g[0]
        for f in "ABC":
            src, own = tune([x for x in "ABC" if x != f], 0, PRE), tune([f], 0, CAL)
            for n, p in {"source static": Static(src), "own static": Static(own), "proposed eta=0.3 (source)": Proposed(src, beta, .3),
                         "ledger(source)": Ledger(Static(src), beta), "ledger(own)": Ledger(Static(own), beta), "tracker(source)": Tracker(Static(src), beta), "tracker(own)": Tracker(Static(own), beta), "repaired(source)": Tracker(Static(src), beta, .3, np.inf, np.inf), "repaired(own)": Tracker(Static(own), beta, .3, np.inf, np.inf)}.items():
                r = simulate(FL[f], p, k, m, start=CAL); ex = E[f][:, CAL:].sum(); fa = int((r["tk"] * (FL[f].truth == 0)).sum())
                out.append(dict(det=det, farm=f, policy=n, tau0=own if "own" in n else src, false_tickets=fa, exposure_months=ex * B_PER_MONTH, tickets_x=fa / ex / b, weekly_x=r['tickets'].mean() / b, worst_window_debt=max(np.r_[0, np.cumsum(r['tickets'] - b)] - np.minimum.accumulate(np.r_[0, np.cumsum(r['tickets'] - b)])), detected=int(r["detected"].sum()), n=len(r["detected"]), muted=getattr(p, "muted", 0)))
    d = pd.DataFrame(out); d.to_csv("results/care_transfer.csv", index=False); print(d.round(2).to_string())

if __name__ == "__main__":
    score(sys.argv[2], sys.argv[3], int(sys.argv[4])) if sys.argv[1] == "score" else evaluate(sys.argv[2])
