"""Development of fleet-relative evidence on Hill of Towie, faults before 2021 only.  python -m experiments.evidence ROOT"""
import warnings; warnings.filterwarnings("ignore")
from experiments.followup import *

def daily(S, q):
    D = S.shape[1] // 144; X = S[:, :D * 144].reshape(len(S), D, 144); ok = np.isfinite(X).sum(2) >= 18          # at least 3 h of scores
    return np.where(ok, np.nanquantile(X, q, axis=2), np.nan)

def normalise(X, mode, cal):
    L = pd.DataFrame(np.log(X).T)
    if mode == "raw": return L.T.to_numpy()
    if mode == "own2017": m, s = L.iloc[cal].median(), L.iloc[cal].std()
    else: r = L.shift(14).rolling(90, min_periods=30); m, s = r.median(), r.std()                                     # causal, ends 14 days earlier
    return ((L - m) / (s + 1e-3)).T.to_numpy()

def smooth(X, n): return pd.DataFrame(X.T).rolling(n, min_periods=1).mean().where(np.isfinite(X.T)).to_numpy().T
def rank(X): return pd.DataFrame(X).rank(pct=True).to_numpy()

def percentiles(X, faults):
    """Mid-rank percentile among turbines in service, averaged over the 14 days before onset."""
    R = (pd.DataFrame(X).rank() - .5).to_numpy() / np.maximum(np.isfinite(X).sum(0), 1); out = []
    for i, a, z in faults:
        v = R[i, a // 144:z // 144]; out.append(np.nanmean(v) if np.isfinite(v).any() else np.nan)
    return np.array(out)

def load_daily(root, farm, dets=DETS, qs=(.5, .9)):
    """Daily summaries, one detector in memory at a time."""
    D = {}
    for d in dets:
        S, tr, fl = setup(root, farm, d); D.update({(q, d): daily(S, q) for q in qs}); del S
    return D, tr, fl

if __name__ == "__main__":
    root = sys.argv[1]; DD, tr, fl = load_daily(root, "towie"); cut = np.searchsorted(E.IDX, pd.Timestamp("2021-01-01"))
    dev = [f for f in fl if f[1] >= E.W18 * WEEK and f[2] < cut]; print("development faults", len(dev)); cal = slice(E.W17 * 7, E.W18 * 7); rows = []
    for q in (.5, .9):
        Dd = {d: DD[q, d] for d in DETS}
        for mode in ("raw", "own2017", "own90"):
            N = {d: normalise(Dd[d], mode, cal) for d in DETS}
            for rel in (False, True):
                G = {d: (N[d] - np.nanmedian(N[d], 0) if rel else N[d]) for d in DETS}
                for n in (1, 3, 7, 14):
                    M = {d: smooth(G[d], n) for d in DETS}; M["ensemble"] = np.nanmean([rank(M[d]) for d in DETS], 0)
                    for d, X in M.items(): p = percentiles(X, dev); p = p[np.isfinite(p)]; rows.append(dict(q=q, mode=mode, rel=rel, days=n, det=d, n=len(p), pct=p.mean(), z=(p.mean() - .5) / (p.std(ddof=1) / len(p) ** .5)))
    d = pd.DataFrame(rows); d.to_csv("results/evidence_dev.csv", index=False)
    print(d.pivot_table(index=["q", "mode", "rel", "days"], columns="det", values="pct").round(3).to_string()); print(d.sort_values("pct", ascending=False).head(12).round(3).to_string())
