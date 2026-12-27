"""Exploratory: why does the account catch fewer Penmanshiel outages than random visits?  python -m experiments.why_real ROOT FARM   (existing scores, no training)"""
from experiments.account_real import *
root, farm = sys.argv[1:3]; T = {}
for det in ("pca", "iforest", "lgbm", "convae", "maskedae"):
    S, tr, fl = setup(root, farm, det); W0 = E.W18; d0 = W0 * 7; ft = [q for q in fl if q[1] >= W0 * WEEK]; sv = (tr >= 0).reshape(len(S), -1, 144).mean(2) > .5
    Y = normalise(daily(S, .9), "own2017", slice(E.W17 * 7, d0)); v = np.where(sv, smooth(Y - np.nanmedian(Y, 0), 3), np.nan); k = run(v, sv, BETA, 1., start=d0)["tickets"]; n = len(S); g = np.random.default_rng(0)
    N = [run(np.where(np.isfinite(v), g.normal(size=v.shape), np.nan), sv, BETA, 1., start=d0)["tickets"] for _ in range(200)]
    hit = np.array([k[i, a // 144:z // 144].any() for i, a, z in ft]); nh = np.array([[q[i, a // 144:z // 144].any() for i, a, z in ft] for q in N]); I = np.array([q[0] for q in ft])
    rank = np.argsort(np.argsort(np.where(np.isfinite(v), v, -np.inf), 0), 0) / (n - 1); pc = np.array([np.nanmean(np.where(np.isfinite(v[i, a // 144:z // 144]), rank[i, a // 144:z // 144], np.nan)) if np.isfinite(v[i, a // 144:z // 144]).any() else np.nan for i, a, z in ft])
    vis = k[:, d0:].sum(1); nf = np.bincount(I, minlength=n)
    # null 2: keep each turbine's own number of visits, shuffle their days within its serviceable days
    n2 = []
    for _ in range(500):
        q = np.zeros_like(k)
        for i in range(n): days = np.flatnonzero(np.isfinite(v[i, d0:])) + d0; q[i, g.choice(days, vis[i], replace=False)] = 1
        n2.append(np.mean([q[i, a // 144:z // 144].any() for i, a, z in ft]))
    n2 = np.array(n2); lo = (1 + (nh.mean(1) <= hit.mean() + 1e-9).sum()) / 201
    print(f"{det}: hit {hit.sum()}/{len(hit)} random {nh.mean():.3f} lower-tail p {lo:.3f} | same visits per turbine, shuffled days {n2.mean():.3f} lower p {(1+(n2<=hit.mean()+1e-9).sum())/501:.3f} | evidence percentile mean {np.nanmean(pc):.2f} | corr visits,faults {np.corrcoef(vis,nf)[0,1]:.2f}")
    print("   faults/turbine", nf.tolist(), "visits", vis.tolist(), "random", np.mean([q[:, d0:].sum(1) for q in N], 0).round(0).astype(int).tolist()); T[det] = hit
print("days with scores in the 14 days before", [int(np.isfinite(v[i, a // 144:z // 144]).sum()) for i, a, z in ft]); print("same outages caught by all", int(np.all(list(T.values()), 0).sum()), "by any", int(np.any(list(T.values()), 0).sum()))
print("start dates", [str((pd.Timestamp("2016-01-01") + pd.Timedelta(minutes=10 * int(z))).date()) for i, a, z in ft][:60]); print("ALLDONE")
