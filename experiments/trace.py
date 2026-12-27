"""Weekly trace of every turbine for one detector with the published counter (6/12), eta 1, one controller per turbine.  python -m experiments.trace ROOT FARM DETECTOR"""
from experiments.counter import *

def trace(root, farm, det):
    S, tr, fl = setup(root, farm, det); t0 = np.nanquantile(S[:, E.W17 * WEEK:E.W18 * WEEK], .99); N = np.isfinite(S).astype(np.uint8); out = []
    for i in range(len(S)):
        o = single(S, tr, fl, i); no = o.truth[0] == 0
        for rule in ("original", "repaired"):
            r = simulate(o, Proposed(t0, BETA, 1.) if rule == "original" else Tracker(Static(t0), BETA, 1., np.inf, np.inf), 0, 0, start=E.W18, counter=(6, 12, N[i:i + 1])); on = r["on"][0]
            for w in range(E.W18, o.weeks):
                s = slice(w * WEEK, (w + 1) * WEEK); q = no[s]; x = S[i, s][np.isfinite(S[i, s])]
                out.append(dict(farm=farm, det=det, turbine=i + 1, rule=rule, week=w - E.W18, start=str(E.IDX[w * WEEK])[:10], tau0=t0, tau=r["tau"][w - E.W18], in_alarm=on[s][q].mean() if q.any() else np.nan, events=r["events"][w - E.W18], tickets=r["tickets"][w - E.W18],
                                score_min=x.min() if len(x) else np.nan, score_med=np.median(x) if len(x) else np.nan, score_max=x.max() if len(x) else np.nan))
    pd.DataFrame(out).to_csv(f"results/trace_{farm}_{det}.csv", index=False); print("ALLDONE", farm, det)

if __name__ == "__main__": trace(*sys.argv[1:4])
