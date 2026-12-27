"""Tests R-A, R-C (without training) and R-D (PROTOCOL_CONFIRM.md); existing scores only.
python -m experiments.causal causal ROOT FARM DET|sensor | parts ROOT FARM | named ROOT FARM | sum"""
import os, warnings; warnings.simplefilter("ignore")
from experiments.sensors import *
from experiments.quota import quota, held
from experiments.learn_fair import weekly_ref
from experiments.persist import check, pv
from alarmbudget.account import capacity
H, NR, LIMIT = 90., 50, 12.
REF, REFS = ("ref", H), ("max", H, 0.)
WIND = dict(towie="PrWindSp", penmanshiel="Wind speed (m/s)", kelmarsh="Wind speed (m/s)")

def lag(v): return np.concatenate([np.full(v.shape[:-1] + (1,), np.nan), v[..., :-1]], -1)

def known(down, wait, gap=72):
    """Service as known at midnight, from the stop signal (n, steps) up to that moment -> (n, days). Out if the turbine is stopped then and its stop, counted over restarts of at most `gap` steps, has already `wait` steps of downtime."""
    n, T = len(down), down.shape[1] // 144; out = np.zeros((n, T), bool); m = np.arange(1, T) * 144 - 1
    for i in range(n):
        x = np.flatnonzero(down[i, :T * 144])
        if len(x): first = np.r_[0, np.flatnonzero(np.diff(x) > gap) + 1]; acc = np.zeros(T * 144, np.int64); acc[x] = np.arange(len(x)) - first[np.searchsorted(first, np.arange(len(x)), "right") - 1] + 1; out[i, 1:] = acc[m] >= wait
    return ~out

def stopped(root, farm, N):
    """Stop signal (n, N steps); EDP has none."""
    if farm == "towie": return np.nan_to_num(np.load(f"{root}/data/proc/shutdown.npy")[:, :N]) >= 300
    f = f"{root}/data/proc/down_{farm}.npy"
    if not os.path.exists(f):
        from experiments.confirm import farm as load
        d = load(root, farm)[6]; tmp = f"{f}.{os.getpid()}.npy"; np.save(tmp, d); os.replace(tmp, f)
    return np.load(f)[:, :N]

def access(root, farm, n, T):
    """-> planned access (weekday and calm night), real access (calm working hours)."""
    if farm == "towie": d = pd.concat([pd.read_parquet(f, columns=[WIND[farm]]) for f in sorted(glob.glob(f"{root}/data/proc/towie_20*.parquet"))]); d = d[~d.index.duplicated()]; X = [d.loc[i].reindex(E.IDX)[WIND[farm]].to_numpy() for i in range(n)]
    else:
        from experiments.confirm import farm as load
        X = [x[WIND[farm]].to_numpy() for x in load(root, farm)[1]]
    W = np.stack([x[:T * 144].reshape(T, 144) for x in X]); m = lambda a, z: np.nan_to_num(np.nanmean(W[:, :, a:z], 2), nan=99.) <= LIMIT
    return np.asarray(E.IDX[:T * 144:144].dayofweek < 5) & m(0, 36), m(48, 96)

def matched(mk, N, cnt, lo=.8, hi=1.25): return match(mk, N, cnt, lo=lo, hi=hi, steps=10)

def score(k, sv, e0, e1, fl, C): return dict(C=C, late=late(k, fl) if fl else np.nan, top=share(k, e0, e1), **met(k, sv, e0, e1, fl))

def prepare(root, farm, det):
    """-> list of (test, rep, f, evidence, warnings, sensor of each warning), ideal service, causal service, limits, evidence without warnings and the real faults."""
    S, tr, sv, W0, e0, e1 = frame(root, farm, "pca" if det == "sensor" else det); T = sv.shape[1]; Sr, trs, fr = setup(root, farm, "pca" if det == "sensor" else det); svk = known(stopped(root, farm, T * 144), 288 if farm == "towie" else 144); out = []; fr = [q for q in fr if q[1] >= e0 * WEEK and q[2] <= T * 144]
    if det == "sensor":
        Q = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb")); mu, sd = standard(Q["G"], W0, "sd"); ev = lambda G: smooth3((G - mu) / sd, 7); real = ev(Q["G"])[:, :, :T]
        for rep in range(2):
            q = Q["W"]["test", rep]; out += [("sensor", rep, d, ev(warned(Q["G"], q, d))[:, :, :T], q["fl"], q["ch"]) for d in DT]
    else:
        O = np.load(f"{root}/data/proc/sensor_{farm}_{det}.npz") if farm == "penmanshiel" else None; real = evidence(S, W0)
        for rep in range(2):
            fl = place(tr, e0, e1, np.random.default_rng(rep))
            for f in FS[1:]:
                X = S.copy()
                for i, a, z in fl: X[i, a:z] *= shape("ramp", f, None)
                out.append(("score", rep, f, evidence(X, W0), fl, None))
            for d in DT if O is not None else ():
                X = S.copy()
                for q, (i, a, z) in enumerate(fl): X[i, a:z] = np.maximum(O[f"w{rep}_{d:g}"][q], 1e-6)
                out.append(("sensor", rep, d, evidence(X, W0), fl, None))
    return out, sv, svk, W0, e0, e1, real, fr

mask = lambda v, s: np.where(s[:, None] if v.ndim == 3 else s, v, np.nan)
def threshold(v, W0): return (lambda B: weekly3(v, B * B_PER_MONTH, W0)) if v.ndim == 3 else (lambda B: weekly_ref(v, B * B_PER_MONTH, 1., W0))

def causal(root, farm, det):
    L, sv, svk, W0, e0, e1, real, fr = prepare(root, farm, det); d0, (n, T) = W0 * 7, sv.shape; ln = REFS if det == "sensor" else REF; C = capacity(BETA, n); M, HH = [], []; cnt = lambda k: int(k[:, e0 * 7:e1 * 7].sum()); acc = access(root, farm, n, T) if farm in WIND else None; g = np.random.default_rng(0)
    fake = [run(mask(g.normal(size=(n, T)), svk), svk, BETA, 1., start=d0, learn=REF)["tickets"] for _ in range(NR)]
    for test, rep, f, v0, fl, ch in L:
        key = dict(farm=farm, kind=det, test=test, rep=rep, f=f)
        def add(case, policy, k, s, why=None):
            nm = np.mean(named(dict(tickets=k, why=why), dict(fl=fl, ch=ch))) if why is not None and ch is not None and any(hits(k, fl)) else np.nan
            M.append(dict(**key, case=case, policy=policy, named=nm, **score(k, s, e0, e1, fl, C))); HH.extend(dict(**key, case=case, policy=policy, warning=j, turbine=fl[j][0], hit=h) for j, h in enumerate(hits(k, fl)))
        for case, v, s in (("ideal", mask(v0, sv), sv), ("lag", lag(mask(v0, sv)), sv), ("service", mask(v0, svk), svk), ("causal", mask(lag(v0), svk), svk)):
            r = run(v, s, BETA, 1., start=d0, learn=ln); k = r["tickets"]; add(case, "account", k, s, r.get("why"))
            if case in ("ideal", "causal"): add(case, "at once", matched(lambda B: quota(v, s, 1, d0, b=B * BETA), cnt(k), cnt), s)
            if case == "causal":
                add(case, "weekly quota", quota(v, s, 7, d0), s); add(case, "weekly threshold", match(threshold(v, W0), cnt(k), cnt), s)
                for j, k_ in enumerate(fake): M.append(dict(**key, case=case, policy="random", named=np.nan, **score(k_, s, e0, e1, fl, C)))
            if det != "sensor" and test == "score" and case in ("ideal", "causal"):
                k = run(v, s, BETA, 1., start=d0)["tickets"]; add(case, "account, no reference", k, s); add(case, "at once, no reference", matched(lambda B: quota(v, s, 1, d0, b=B * BETA, learn=False), cnt(k), cnt), s)
        if acc is not None:
            v = mask(lag(v0), svk); k = dict(access=acc[0], works=acc[1], crew=2); r = run(v, svk, BETA, 1., start=d0, learn=ln, **k); add("limits", "account", r["tickets"], svk, r.get("why")); add("limits", "weekly quota", quota(v, svk, 7, d0, **k), svk)
    pd.DataFrame(M).to_csv(f"results/causal_{farm}_{det}.csv", index=False); pd.DataFrame(HH).to_csv(f"results/causalhit_{farm}_{det}.csv.gz", index=False)
    v = mask(lag(real), svk); o, null, top = check(v, svk, d0, fr, ln, 200, ("moved", "noise"), 7 if det == "sensor" else 0); pickle.dump(dict(caught=o, n=len(fr), null=null, **score(run(v, svk, BETA, 1., start=d0, learn=ln)["tickets"], svk, e0, e1, [], C)), open(f"results/causalreal_{farm}_{det}.pkl", "wb")); print("ALLDONE causal", farm, det)

def raw_daily(root, farm):
    """Daily median raw temperature (n, sensors, days) under the same rule as daily_gap, without the fleet; warned days follow by adding the ramp."""
    f = f"{root}/data/proc/sensorraw_{farm}.npy"; S, *_ = frame(root, farm, "pca"); ok = np.isfinite(S); ch, get = temps(root, farm); T = S.shape[1]; R = []
    for c in ch: Y = np.where(ok, get(c)[:, :T], np.nan).reshape(len(S), -1, 144); R.append(np.where(np.isfinite(Y).sum(2) >= 18, np.nanmedian(Y, 2), np.nan).astype("float32"))
    np.save(f, np.stack(R, 1)); return np.stack(R, 1)

RAMP = np.linspace(0, 1, LD14).reshape(-1, 144).mean(1)
def parts(root, farm):
    """How the sensors are combined, and the raw temperature without the fleet."""
    L, sv, svk, W0, e0, e1, _, _ = prepare(root, farm, "sensor"); R = raw_daily(root, farm); mu, sd = standard(R, W0, "sd"); M = []
    for test, rep, f, v0, fl, ch in L:
        X = R.copy()
        for j, (i, a, z) in enumerate(fl): X[i, ch[j], a // 144:z // 144] += f * RAMP
        for nm, v, how in (("frozen: maximum", v0, "max"), ("three largest", v0, "top3"), ("mean over sensors", v0, "mean"), ("own past only", smooth3((X - mu) / sd, 7)[:, :, :v0.shape[2]], "max")):
            k = run(mask(lag(v), svk), svk, BETA, 1., start=W0 * 7, learn=(how, H, 0.))["tickets"]; M.extend(dict(farm=farm, rep=rep, f=f, policy=nm, warning=j, turbine=fl[j][0], hit=h) for j, h in enumerate(hits(k, fl)))
    pd.DataFrame(M).to_csv(f"results/partshit_{farm}.csv.gz", index=False); print("ALLDONE parts", farm)

def named_only(root, farm):
    L, sv, svk, W0, e0, e1, real, _ = prepare(root, farm, "sensor"); C = capacity(BETA, len(sv)); M = []; rl = {"all sensors": REFS, "named only": ("max-named", H, 0.)}; Q = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb")); mu, sd = standard(Q["G"], W0, "sd"); T = sv.shape[1]
    for test, rep, f, v0, fl, ch in L:
        for nm, l in rl.items(): r = run(mask(lag(v0), svk), svk, BETA, 1., start=W0 * 7, learn=l); k = r["tickets"]; M.append(dict(farm=farm, test="one", rep=rep, f=f, rule=nm, named=np.mean(named(r, dict(fl=fl, ch=ch))), **score(k, svk, e0, e1, fl, C)))
        X = Q["G"].copy(); g = np.random.default_rng(200 + rep); B = [int(g.choice([c for c in range(X.shape[1]) if c != ch[j]])) for j in range(len(fl))]                    # second sensor: same ramp, then stays high for 14 days
        for j, (i, a, z) in enumerate(fl): p, q = a // 144, z // 144; X[i, ch[j], p:q] += f * RAMP; X[i, B[j], p:q] += f * RAMP; X[i, B[j], q:q + 14] += f
        v = mask(lag(smooth3((X - mu) / sd, 7)[:, :, :T]), svk)
        for nm, l in rl.items():
            r = run(v, svk, BETA, 1., start=W0 * 7, learn=l); W = r["why"]; s = lambda c: np.mean([(W[i, a // 144:z // 144 + 14] == c[j]).any() for j, (i, a, z) in enumerate(fl)]); M.append(dict(farm=farm, test="two", rep=rep, f=f, rule=nm, first_named=s(ch), second_named=s(B), both=np.mean([(W[i, a // 144:z // 144 + 14] == ch[j]).any() and (W[i, a // 144:z // 144 + 14] == B[j]).any() for j, (i, a, z) in enumerate(fl)]), visited=np.mean([(W[i, a // 144:z // 144 + 14] >= 0).any() for i, a, z in fl])))
    pd.DataFrame(M).to_csv(f"results/named_{farm}.csv", index=False); print("ALLDONE named", farm)

def boot(h, a, b, key="policy"):
    """Difference of recall a - b in points with a 95 % interval over turbines; h: hits with turbine and `key`."""
    s = h.pivot_table(index="turbine", columns=key, values="hit", aggfunc="sum"); c = h[h[key] == a].groupby("turbine").size().to_numpy(); r = h[h[key] == b].groupby("turbine").size().to_numpy(); A, B = s[a].to_numpy(), s[b].to_numpy(); I = np.random.default_rng(0).integers(0, len(s), (4000, len(s))); x = 100 * (A[I].sum(1) / c[I].sum(1) - B[I].sum(1) / r[I].sum(1))
    return 100 * (A.sum() / c.sum() - B.sum() / r.sum()), *np.quantile(x, [.025, .975])

def total():
    rd = lambda p: pd.concat(map(pd.read_csv, sorted(glob.glob(p)))); m, h = rd("results/causal_*.csv"), rd("results/causalhit_*.csv.gz"); D = ["pca", "iforest", "lgbm", "convae", "maskedae"]
    for x in (m, h): x["ev"] = np.where(x.kind == "sensor", "sensor", "detectors")
    print("runs", m.groupby("farm").kind.nunique().to_dict(), "bound", (m[m.policy.str.startswith("account")].eval("excess - C").max() <= 1e-6))
    t = m.groupby(["ev", "test", "farm", "case", "policy"], sort=False).agg(recall=("recall", "mean"), late=("late", "mean"), named=("named", "mean"), top=("top", "mean"), load=("load", "mean"), inspections=("inspections", "mean"), worst3m=("worst3m", "max"), low3m=("low3m", "min")).reset_index(); t.to_csv("results/causalsum_table.csv", index=False); print(t.round(3).to_string()); rows = []
    for (ev, te, farm, case), g in h.groupby(["ev", "test", "farm", "case"], sort=False):
        for a, b in (("account", "weekly quota"), ("account", "at once"), ("account", "weekly threshold"), ("account, no reference", "at once, no reference")):
            if {a, b} <= set(g.policy): d = boot(g, a, b); rows.append(dict(ev=ev, test=te, farm=farm, case=case, what=f"{a} minus {b}", diff=d[0], lo=d[1], hi=d[2]))
    p = h[(h.farm == "penmanshiel") & (h.test == "sensor") & (h.policy == "account")]
    for case, g in p.groupby("case"):
        for b in ["mean of five"] + D: q = g[(g.kind == "sensor") | (g.kind.isin(D) if b == "mean of five" else g.kind == b)]; d = boot(q.assign(k=np.where(q.kind == "sensor", "sensor", "det")), "sensor", "det", "k"); rows.append(dict(ev="sensor", test="sensor", farm="penmanshiel", case=case, what=f"per sensor minus {b}", diff=d[0], lo=d[1], hi=d[2]))
    for (ev, te, farm), g in h[h.policy == "account"].groupby(["ev", "test", "farm"], sort=False): d = boot(g, "causal", "ideal", "case"); rows.append(dict(ev=ev, test=te, farm=farm, case="causal", what="causal minus ideal", diff=d[0], lo=d[1], hi=d[2]))
    r = pd.DataFrame(rows); r.to_csv("results/causalsum_diff.csv", index=False); print(r.round(1).to_string()); P = {f[len("results/causalreal_"):-4]: pickle.load(open(f, "rb")) for f in sorted(glob.glob("results/causalreal_*.pkl"))}; F = list(dict.fromkeys(k.split("_")[0] for k in P)); out = []
    for nm, ks in (("five detectors", D), ("per sensor", ["sensor"])):
        for fm in F + ["pooled"]:
            q = [P[f"{f}_{k}"] for f in (F if fm == "pooled" else [fm]) for k in ks]; o, n = sum(x["caught"] for x in q), sum(x["n"] for x in q)
            for ref in ("moved", "noise"): z = sum(x["null"][ref] for x in q); out.append(dict(evidence=nm, farm=fm, reference=ref, caught=o, n=n, expected=z.mean(), p=pv(o, z)))
    o = pd.DataFrame(out); o.to_csv("results/causalsum_real.csv", index=False); print(o.round(3).to_string()); x = rd("results/partshit_*.csv.gz"); rows = []
    for farm, g in x.groupby("farm", sort=False):
        for b in g.policy.unique(): q = g[g.policy == b]; d = boot(g, "frozen: maximum", b) if b != "frozen: maximum" else (0, 0, 0); rows.append(dict(farm=farm, policy=b, recall=100 * q.hit.mean(), frozen_minus=d[0], lo=d[1], hi=d[2]))
    o = pd.DataFrame(rows); o.to_csv("results/partssum.csv", index=False); print(o.round(1).to_string()); x = rd("results/named_*.csv"); o = x.groupby(["test", "farm", "rule"])[["recall", "named", "top", "worst3m", "first_named", "second_named", "both", "visited"]].mean().reset_index(); o.to_csv("results/namedsum.csv", index=False); print(o.round(3).to_string()); print("ALLDONE sum")

if __name__ == "__main__": dict(causal=causal, parts=parts, named=named_only, sum=total)[sys.argv[1]](*sys.argv[2:])
