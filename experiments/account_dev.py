"""Development of the inspection account, faults and time before 2021 only.  python -m experiments.account_dev ROOT Q MODE REL DAYS DET"""
from experiments.evidence import *
from alarmbudget.account import run

def score(tk, sv, fl, start, end, C=np.nan):
    """tk (n, days) inspections. Load over [start, end), recall, worst quarter, largest excess in any window (in inspections)."""
    r = BETA / 30.4375; x = tk[:, start:end].sum(0) - r * sv[:, start:end].sum(0); c = np.r_[0, x.cumsum()]; inc = r * sv[:, start:end].sum(0); n = tk[:, start:end].sum(0)
    q = np.convolve(n, np.ones(91), "valid") / np.convolve(inc, np.ones(91), "valid"); hit = np.array([tk[i, a // 144:z // 144].any() for i, a, z in fl])
    return dict(load=n.sum() / inc.sum(), worst3m=q.max(), low3m=q.min(), excess=(c - np.minimum.accumulate(c)).max(), C=C, detected=int(hit.sum()), n=len(hit), recall=hit.mean())

def keep_faults(t, fl, dev):
    """Renumber the truth to the kept faults; time that belongs to any other fault is not assessed."""
    m = np.full(len(fl) + 2, -1); m[0] = 0
    for q, f in enumerate(dev): m[fl.index(f) + 1] = q + 1
    return m[t.astype(int)].astype(t.dtype)                    # index -1 stays -1

if __name__ == "__main__":
    root, q, mode, rel, n, det = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4] == "True", int(sys.argv[5]), sys.argv[6]
    DD, tr, fl = load_daily(root, "towie", qs=(q,)); cut = np.searchsorted(E.IDX, pd.Timestamp("2021-01-01")) // WEEK * WEEK; cal = slice(E.W17 * 7, E.W18 * 7); s0, s1 = E.W18 * 7, cut // 144
    M = {}
    for d in DETS: X = normalise(DD[q, d], mode, cal); M[d] = smooth(X - np.nanmedian(X, 0) if rel else X, n)
    M["ensemble"] = np.nanmean([rank(M[d]) for d in DETS], 0); ev = M[det]; sv = np.isfinite(ev); ev = ev[:, :s1]; sv = sv[:, :s1]; dev = [f for f in fl if f[1] >= s0 * 144 and f[2] <= cut]; rows = []
    for months in (.5, 1., 2.):
        for sharp in (.5, 1., 2.):
            r = run(ev, sv, BETA, months, start=s0, sharp=sharp); rows.append(dict(policy=f"account C={months} s={sharp}", blocked=r["blocked"][s0:].mean(), **score(r["tickets"], sv, dev, s0, s1, r["C"])))
    g = np.random.default_rng(0); Z = [score(run(np.where(sv, g.normal(size=ev.shape), np.nan), sv, BETA, 1., start=s0)["tickets"], sv, dev, s0, s1)["recall"] for _ in range(200)]
    print("random account recall", np.mean(Z), np.quantile(Z, [.025, .975]))
    for d in DETS:                                        # threshold policies on the same period
        X = setup(root, "towie", d)[0][:, :cut].copy(); t = keep_faults(tr[:, :cut], fl, dev); f = Fleet(X, t, dev); gr = np.geomspace(np.nanquantile(X[:, E.W17 * WEEK:E.W18 * WEEK], .3), np.nanquantile(X, .9999) * 20, 90); c = static_counts(f, gr, 24, 36); bad = np.flatnonzero(c[:, :, E.W17:E.W18].mean((1, 2)) > b); t1 = gr[min(bad[-1] + 1, 89)] if len(bad) else gr[0]
        class R(Rolling):
            def threshold(s, w): return Rolling.threshold(s, w - E.W17)
        for nm, p in (("ticket controller", Tracker(Static(t1), BETA, 1., np.inf, np.inf)), ("rolling", R(c[:, :, E.W17:], gr, BETA))):
            r = simulate(f, p, 24, 36, start=E.W18); k = r["tk"].reshape(len(X), -1, 144).sum(2); rows.append(dict(policy=f"{nm} {d}", **score(k, sv, dev, s0, s1)))
    d = pd.DataFrame(rows); d.to_csv("results/account_dev.csv", index=False); print(d.round(3).to_string())
