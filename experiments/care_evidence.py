"""Fleet-relative evidence on CARE.  python -m experiments.care_evidence dev ROOT  |  test ROOT Q MODE DAYS DET"""
from experiments.evidence import *
from experiments.care import PRE, POST
CD = ("pca", "iforest", "maskedae")

def evidence(z, q, mode, n, det):
    if det == "ensemble": return np.nanmean([rank(evidence(z, q, mode, n, d)) for d in CD], 0)
    X = daily(np.maximum(z[det].astype(float), 1e-6), q); return smooth(normalise(X, "raw" if mode == "raw" else "own2017", slice(0, PRE * 7)), n)

def percentile(z, X):
    t = z["truth"].reshape(len(X), -1, 144); inev = (t == 1).any(2); nrm = ~z["anom"]; out = []
    for i in np.flatnonzero(z["anom"]):
        v = []
        for d in np.flatnonzero(inev[i] & np.isfinite(X[i])):
            y = X[nrm, d]; y = y[np.isfinite(y)]
            if len(y) >= 3: v.append(((y < X[i, d]).sum() + .5 * (y == X[i, d]).sum()) / len(y))
        out.append(np.mean(v) if v else np.nan)
    return np.array(out)

def pval(p, n=20000):
    x = p[np.isfinite(p)] - .5; g = np.random.default_rng(0); return ((g.choice([-1, 1], (n, len(x))) * x).mean(1) >= x.mean()).mean()

if __name__ == "__main__":
    root = sys.argv[2]; load = lambda f: dict(np.load(f"{root}/data/proc/care_{f}.npz"))
    if sys.argv[1] == "dev":
        Z = {f: load(f) for f in "AB"}; rows = []
        for q in (.5, .9):
            for mode in ("raw", "own"):
                for n in (1, 3, 7):
                    for det in CD + ("ensemble",):
                        P = {f: percentile(z, evidence(z, q, mode, n, det)) for f, z in Z.items()}; a = np.concatenate(list(P.values()))
                        rows.append(dict(q=q, mode=mode, days=n, det=det, n=np.isfinite(a).sum(), A=np.nanmean(P["A"]), B=np.nanmean(P["B"]), both=np.nanmean(a), p=pval(a)))
        d = pd.DataFrame(rows).sort_values("both", ascending=False); d.to_csv("results/care_evidence_dev.csv", index=False); print(d.round(3).to_string())
    else:
        q, mode, n, det = float(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]; z = load("C"); p = percentile(z, evidence(z, q, mode, n, det)); print("Farm C cases", np.isfinite(p).sum(), "mean percentile", np.nanmean(p), "p", pval(p)); np.save("results/care_evidence_C.npy", p)
