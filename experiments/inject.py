"""Injected warnings.  python -m experiments.inject dev|test ROOT FARM DET [DAYS REL SHARP]"""
from experiments.evidence import *
from alarmbudget.account import run
FS = (1., 1.1, 1.25, 1.5, 2.); LD = 14

def place(tr, e0, e1, rng, gap=60):
    """Random assessed 14-day windows inside weeks [e0, e1)."""
    out = []
    for i in range(len(tr)):
        want = max(1, round(2 * (e1 - e0) / 52.2)); got = []
        for _ in range(4000):
            a = int(rng.integers(e0 * 7, e1 * 7 - LD)) * 144
            if len(got) < want and (tr[i, a:a + LD * 144] == 0).mean() > .95 and all(abs(a - x) > (gap + LD) * 144 for x in got): got.append(a)
        out += [(i, a, a + LD * 144) for a in sorted(got)]
    return out

def main(mode, root, farm, det, days=7, rel=True, sharp=1.):
    S, tr, _ = setup(root, farm, det); cut = np.searchsorted(E.IDX, pd.Timestamp("2021-01-01")) // WEEK; W0 = E.W18
    e0, e1 = (W0, cut) if mode == "dev" else (cut if farm == "towie" else W0, E.T // WEEK); S = S[:, :e1 * WEEK].astype("float32"); tr = np.where(tr[:, :e1 * WEEK] == 0, 0, -1).astype(np.int32); cal = slice(E.W17 * 7, W0 * 7)
    sv = (tr == 0).reshape(len(S), -1, 144).mean(2) > .5; d0, d1 = e0 * 7, e1 * 7; rows = []; rate = BETA / 30.4375; L0 = daily(S, .9)
    def count(tk): return int(tk[:, d0:d1].sum())
    def met(tk, fl):
        n, inc = tk[:, d0:d1].sum(0), rate * sv[:, d0:d1].sum(0); x = np.r_[0, (n - inc).cumsum()]; w = np.ones(91)
        return dict(inspections=int(n.sum()), load=n.sum() / inc.sum(), worst3m=(np.convolve(n, w, "valid") / np.convolve(inc, w, "valid")).max(), excess=(x - np.minimum.accumulate(x)).max(), recall=np.mean([tk[i, a // 144:z // 144].any() for i, a, z in fl]))
    for rep in range(2):
        fl = place(tr, e0, e1, np.random.default_rng(rep)); t = tr.copy(); ramp = np.linspace(0, 1, LD * 144)
        for q, (i, a, z) in enumerate(fl): t[i, a:z][t[i, a:z] == 0] = q + 1
        svr = sv; null = None
        for f in FS:
            X = S.copy()
            for i, a, z in fl: X[i, a:z] *= np.exp(np.log(f) * ramp).astype("float32")
            Y = normalise(daily(X, .9), "own2017", cal); key = dict(farm=farm, det=det, rep=rep, f=f, faults=len(fl))
            def ev(n, r): v = smooth(Y - np.nanmedian(Y, 0) if r else Y, n); return np.where(svr, v, np.nan)
            if mode == "dev":
                for n in (1, 3, 7):
                    for r in (False, True):
                        v = ev(n, r)
                        for s in (.5, 1., 2.): rows.append(dict(**key, policy="account", days=n, rel=r, sharp=s, **met(run(v, svr, BETA, 1., start=W0 * 7, sharp=s)["tickets"], fl)))
                continue
            v = ev(days, rel); r = run(v, svr, BETA, 1., start=W0 * 7, sharp=sharp); A = {"account": r["tickets"], "naive": run(v, svr, BETA, 1., start=W0 * 7, sharp=1e12)["tickets"]}; N = count(A["account"])
            if null is None: g = np.random.default_rng(rep); null = np.array([met(run(np.where(np.isfinite(v), g.normal(size=v.shape), np.nan), svr, BETA, 1., start=W0 * 7, sharp=sharp)["tickets"], fl)["recall"] for _ in range(100)])
            F = Fleet(X.astype(float), t, fl); gr = np.geomspace(np.nanquantile(S[:, E.W17 * WEEK:W0 * WEEK], .3), np.nanquantile(S, .9999) * 20, 90); c = static_counts(F, gr, 24, 36); bad = np.flatnonzero(c[:, :, E.W17:W0].mean((1, 2)) > b); t1 = gr[min(bad[-1] + 1, 89)] if len(bad) else gr[0]
            class R(Rolling):
                def threshold(s, w): return Rolling.threshold(s, w - E.W17)
            for nm, mk in (("ticket", lambda B: Tracker(Static(t1), B, 1., np.inf, np.inf)), ("rolling", lambda B: R(c[:, :, E.W17:], gr, B))):
                best = None; lo, hi = .05, 3.
                for _ in range(7):
                    B = (lo * hi) ** .5; k = (simulate(F, mk(B), 24, 36, start=W0)["tk"] * (t >= 0)).reshape(len(S), -1, 144).sum(2); d = count(k) - N
                    if best is None or abs(d) < abs(best[0]): best = (d, k)
                    if d > 0: hi = B
                    else: lo = B
                A[nm] = best[1]
            m = {n: met(k, fl) for n, k in A.items()}; p = (1 + (null >= m["account"]["recall"]).sum()) / 101
            rows += [dict(**key, policy=n, p=p if n == "account" else np.nan, C=r["C"], **x) for n, x in m.items()] + [dict(**key, policy="random", recall=null.mean())]
    pd.DataFrame(rows).to_csv(f"results/inj_{mode}_{farm}_{det}.csv", index=False); print("ALLDONE", mode, farm, det)

def summary(mode):
    d = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f"results/inj_{mode}_*.csv")))
    if mode == "dev": print(len(d.groupby("det")), "detectors"); print(d[d.f > 1].groupby(["days", "rel", "sharp"]).recall.mean().sort_values(ascending=False).round(3).to_string()); return
    print(d.pivot_table(index=["farm", "f"], columns="policy", values="recall").round(3).to_string()); print(d[d.f > 1].pivot_table(index=["farm", "det"], columns="policy", values="recall").round(3).to_string())
    print(d.groupby(["farm", "policy"])[["inspections", "load", "worst3m", "excess", "C"]].agg(["mean", "max"]).round(2).to_string()); a = d[d.policy == "account"]; print("share of runs with p < 0.05"); print((a.p < .05).groupby([a.farm, a.f]).mean().unstack().round(2).to_string())

if __name__ == "__main__":
    a = sys.argv
    if a[1] == "sum": summary(a[2])
    else: main(a[1], a[2], a[3], a[4], *([int(a[5]), a[6] == "True", float(a[7])] if len(a) > 5 else []))
