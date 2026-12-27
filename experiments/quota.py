"""Fixed quotas and rotation against the inspection account (PROTOCOL_CONFIRM.md); existing scores only.
python -m experiments.quota det ROOT FARM DET | sensor ROOT FARM | sum | phases ROOT FARM KIND | days"""
from experiments.learn import *
from alarmbudget.account import capacity
import pickle
ORDERS, H = 20, 90.
PERIOD = {"weekly quota": 7, "monthly quota": 30, "at once": 1}

def quota(ev, sv, every, start, access=None, crew=None, rest=7, rotate=None, works=None, b=BETA, learn=True):
    """Every `every` days the whole credits held are released to the turbines with the strongest evidence beyond their visit reference; the rest stays released.
    ev (n, days) or (n, sensors, days). rotate: a random generator; then the turbine visited longest ago is taken and ev is ignored."""
    n, T = sv.shape; X = ev[:, None] if ev is not None and ev.ndim == 2 else ev; r = b / 30.4375; C = capacity(BETA, n); cap = C + every * r * n; A = C / 2; free = 0
    out = np.zeros((n, T), np.uint8); last = np.full(n, -10.**6) if rotate is None else -10.**6 - rotate.permutation(n); ref = 0. if X is None else np.zeros(X.shape[:2])
    for d in range(start, T):
        A = min(cap, A + r * sv[:, d].sum()); ref = ref * .5 ** (1 / H); ok = sv[:, d] & (d - last >= rest); made = back = 0
        if (d - start) % every == 0: free = int(A + 1e-9)
        if rotate is None: x = X[:, :, d] - ref; e = np.where(np.isfinite(x), x, -np.inf).max(1); ok &= np.isfinite(e)
        else: e = -last
        if access is not None: ok = ok & access[:, d]
        for i in sorted(np.flatnonzero(ok), key=lambda j: -e[j]):
            if free < 1 or (crew is not None and made >= crew): break
            if works is not None and not works[i, d]: made += 1; free -= 1; back += 1; continue          # planned in the morning: the released credit is free again on the next day only
            out[i, d] = 1; last[i] = d; A -= 1; free -= 1; made += 1
            if rotate is None and learn: ref[i] = np.where(np.isfinite(X[i, :, d]), np.maximum(0, np.nan_to_num(X[i, :, d])), ref[i])
        free += back
    return out

def policies(v, sv, start, learn, **k):
    out = {"account": [run(v, sv, BETA, 1., start=start, learn=learn, **k)["tickets"]]}
    for nm, p in PERIOD.items(): out[nm] = [quota(v, sv, p, start, **k)]
    g = np.random.default_rng(1); out["rotation"] = [quota(None, sv, 1, start, rotate=g, **k) for _ in range(ORDERS)]; return out

def month(k, sv, e0, e1):
    x, y, w = k[:, e0 * 7:e1 * 7].sum(0), BETA / 30.4375 * sv[:, e0 * 7:e1 * 7].sum(0), np.ones(30); return (np.convolve(x, w, "valid") / np.maximum(np.convolve(y, w, "valid"), 1e-9)).max()

class Book:
    def __init__(s, **k): s.k, s.M, s.H = k, [], []
    def add(s, P, sv, e0, e1, fl, test, rep=0, f=0.):
        for nm, K in P.items():
            for o, k in enumerate(K): s.M.append(dict(**s.k, test=test, rep=rep, f=f, policy=nm, order=o, C=capacity(BETA, len(sv)), top=share(k, e0, e1), late=late(k, fl), month=month(k, sv, e0, e1), **met(k, sv, e0, e1, fl)))
            for j, h in enumerate(np.mean([hits(k, fl) for k in K], 0)): s.H.append(dict(**s.k, test=test, rep=rep, f=f, policy=nm, warning=j, turbine=fl[j][0], hit=h))
    def save(s, nm): pd.DataFrame(s.M).to_csv(f"results/quota_{nm}.csv", index=False); pd.DataFrame(s.H).to_csv(f"results/quotahit_{nm}.csv.gz", index=False); print("ALLDONE", nm)

def allowed(root, farm, shape_):
    if farm not in ("penmanshiel", "kelmarsh"): return None
    from experiments.operations import limits
    wd, calm = limits(root, farm, *shape_); return wd & calm
def lag(v): return np.concatenate([np.full(v.shape[:-1] + (1,), np.nan), v[..., :-1]], -1)
def held(root, farm, e0): S, tr, fl = setup(root, farm, "pca"); return (tr >= 0).reshape(len(S), -1, 144).mean(2) > .5, [q for q in fl if q[1] >= e0 * WEEK]

def det(root, farm, det):
    S, tr, sv, W0, e0, e1 = frame(root, farm, det); B, L, lim = Book(farm=farm, kind=det), ("ref", H), allowed(root, farm, sv.shape)
    for rep in range(2):
        fl = place(tr, e0, e1, np.random.default_rng(rep))
        for f in FS[1:]:
            X = S.copy()
            for i, a, z in fl: X[i, a:z] *= shape("ramp", f, None)
            v = np.where(sv, evidence(X, W0), np.nan); B.add(policies(v, sv, W0 * 7, L), sv, e0, e1, fl, "added", rep, f)
            if f == 1.5 and lim is not None: B.add(policies(lag(v), sv, W0 * 7, L, access=lim, crew=2), sv, e0, e1, fl, "limits", rep, f)
    sv, fl = held(root, farm, e0); S = setup(root, farm, det)[0]; B.add(policies(np.where(sv, evidence(S, W0), np.nan), sv, W0 * 7, L), sv, e0, S.shape[1] // WEEK, fl, "real"); B.save(f"{farm}_{det}")

def sensor(root, farm):
    import warnings; warnings.simplefilter("ignore"); from experiments.sensors import standard, smooth3, warned, DT
    S, tr, sv, W0, e0, e1 = frame(root, farm, "pca"); Q = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb")); mu, sd = standard(Q["G"], W0, "sd"); L = ("max", H, 0.); B, lim = Book(farm=farm, kind="sensor"), allowed(root, farm, sv.shape); ev = lambda G, s: np.where(s[:, None], smooth3((G - mu) / sd, 7), np.nan)
    for rep in range(2):
        q = Q["W"]["test", rep]; fl = q["fl"]
        for d in DT:
            v = ev(warned(Q["G"], q, d), sv); B.add(policies(v, sv, W0 * 7, L), sv, e0, e1, fl, "added", rep, d)
            if lim is not None: B.add(policies(lag(v), sv, W0 * 7, L, access=lim, crew=2), sv, e0, e1, fl, "limits", rep, d)
    sv, fl = held(root, farm, e0); T = min(sv.shape[1], Q["G"].shape[2]); sv = sv[:, :T]; B.add(policies(ev(Q["G"][:, :, :T], sv), sv, W0 * 7, L), sv, e0, T // 7, fl, "real"); B.save(f"{farm}_sensor")

def total():
    rd = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(p)))); d, h = rd("results/quota_*_*.csv"), rd("results/quotahit_*.csv.gz"); d = d.assign(ev=np.where(d.kind == "sensor", "sensor", "detectors")); h = h.assign(ev=np.where(h.kind == "sensor", "sensor", "detectors")); print(d.groupby("farm").kind.nunique().to_dict())
    d = d.groupby(["ev", "test", "farm", "kind", "rep", "f", "policy"], sort=False).agg(**{c: (c, "mean") for c in ("recall", "late", "top", "load", "inspections")}, month=("month", "max"), worst3m=("worst3m", "max"), low3m=("low3m", "min"), excess=("excess", "max"), C=("C", "first")).reset_index()
    a = d[d.policy == "account"]; print("account within bound", (a.excess <= a.C + 1e-6).all())
    M = d.groupby(["ev", "test", "farm", "policy"], sort=False).agg(recall=("recall", "mean"), late=("late", "mean"), top=("top", "mean"), load=("load", "mean"), inspections=("inspections", "mean"), month=("month", "max"), worst3m=("worst3m", "max"), worst3m_mean=("worst3m", "mean"), low3m=("low3m", "min"), excess=("excess", "max")).reset_index(); print(M.round(3).to_string()); rows = []
    for (ev, t, farm), g in h.groupby(["ev", "test", "farm"], sort=False):
        s = g.pivot_table(index="turbine", columns="policy", values="hit", aggfunc="sum"); c = g[g.policy == "account"].groupby("turbine").size().to_numpy(); I = np.random.default_rng(0).integers(0, len(s), (4000, len(s)))
        for p in s.columns.drop("account"): x = (s.account - s[p]).to_numpy(); b = 100 * x[I].sum(1) / c[I].sum(1); rows.append(dict(ev=ev, test=t, farm=farm, minus=p, diff=100 * x.sum() / c.sum(), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
    R = pd.DataFrame(rows); print(R.round(1).to_string()); M.to_csv("results/quotasum_table.csv", index=False); R.to_csv("results/quotasum_diff.csv", index=False)
    for ev in ("detectors", "sensor"): q = R[(R.ev == ev) & (R.test == "added") & (R.minus == "weekly quota") & (R.farm != "edp")]; print("PRIMARY", ev, "above zero on", int((q.lo > 0).sum()), "of", len(q), "PASS" if (q.lo > 0).sum() >= 2 else "not passed")
    r = h[h.test == "real"].groupby(["ev", "farm", "kind", "policy"]).hit.agg(["sum", "size"]).reset_index(); print(r.groupby(["ev", "farm", "policy"])[["sum", "size"]].mean().round(2).to_string()); print("ALLDONE sum")

def phases(root, farm, kind):
    """Added after the comparison was seen: the weekly quota with each of the 7 possible release days, on the added warnings."""
    S, tr, sv, W0, e0, e1 = frame(root, farm, "pca" if kind == "sensor" else kind); rows = []; week = lambda v, L, fl, rep, f: rows.extend(dict(farm=farm, kind=kind, rep=rep, f=f, day=o, turbine=q[0], account=a, weekly=b) for A in [hits(run(v, sv, BETA, 1., start=W0 * 7, learn=L)["tickets"], fl)] for o in range(7) for q, a, b in zip(fl, A, hits(quota(v, sv, 7, W0 * 7 + o), fl)))
    if kind == "sensor":
        import warnings; warnings.simplefilter("ignore"); from experiments.sensors import standard, smooth3, warned, DT
        Q = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb")); mu, sd = standard(Q["G"], W0, "sd")
        for rep in range(2):
            q = Q["W"]["test", rep]
            for d in DT: week(np.where(sv[:, None], smooth3((warned(Q["G"], q, d) - mu) / sd, 7), np.nan), ("max", H, 0.), q["fl"], rep, d)
    else:
        for rep in range(2):
            fl = place(tr, e0, e1, np.random.default_rng(rep))
            for f in FS[1:]:
                X = S.copy()
                for i, a, z in fl: X[i, a:z] *= shape("ramp", f, None)
                week(np.where(sv, evidence(X, W0), np.nan), ("ref", H), fl, rep, f)
    pd.DataFrame(rows).to_csv(f"results/quotaday_{farm}_{kind}.csv.gz", index=False); print("ALLDONE", farm, kind)

def days():
    d = pd.concat(map(pd.read_csv, sorted(glob.glob("results/quotaday_*.csv.gz")))); d["ev"] = np.where(d.kind == "sensor", "sensor", "detectors"); d = d.astype(dict(account=float, weekly=float)); out = []
    for (ev, farm), g in d.groupby(["ev", "farm"]):
        t = g.groupby("turbine").agg(a=("account", "sum"), w=("weekly", "sum"), n=("weekly", "size")); I = np.random.default_rng(0).integers(0, len(t), (4000, len(t))); a, w, n = t.to_numpy().T; b = 100 * (a - w)[I].sum(1) / n[I].sum(1); by = 100 * g.groupby("day").weekly.mean()
        out.append(dict(ev=ev, farm=farm, account=100 * g.account.mean(), weekly=100 * g.weekly.mean(), worst_day=by.min(), best_day=by.max(), diff=100 * (a - w).sum() / n.sum(), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
    R = pd.DataFrame(out); print(R.round(1).to_string()); R.to_csv("results/quotaday_table.csv", index=False); print("ALLDONE days")

if __name__ == "__main__": dict(det=det, sensor=sensor, sum=total, phases=phases, days=days)[sys.argv[1]](*sys.argv[2:])
