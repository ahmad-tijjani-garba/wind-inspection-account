"""Randomisation check with evidence that keeps its persistence and concentration (PROTOCOL_CONFIRM.md); existing scores only.
python -m experiments.persist det ROOT FARM DET | sensor ROOT FARM | message ROOT FARM | sum"""
from experiments.learn import *
import pickle, sys
N, NW, EDGE = 500, 200, 30

def fill(v):
    """Gaps take the series' last value (its first one at the start); an empty series becomes 0."""
    X = v.reshape(-1, v.shape[-1]); return np.nan_to_num(pd.DataFrame(X.T).ffill().bfill().to_numpy().T).reshape(v.shape)

def move(v, F, start, perm, k):
    """Evidence of turbine perm[i], shifted circularly by k days inside [start, T), with the missing days of v. F = fill(v)."""
    T = v.shape[-1]; d = np.r_[np.arange(start), start + (np.arange(T - start) + k) % (T - start)]; return np.where(np.isfinite(v), F[perm][..., d], np.nan)

def draws(n, L, N, seed):
    """Same moves for every kind of evidence on a farm."""
    g = np.random.default_rng(seed); return [(g.permutation(n), int(g.integers(EDGE, L - EDGE))) for _ in range(N)]

def check(v, sv, start, F, learn, N=N, kinds=("moved", "shifted", "noise"), smooth_noise=0):
    """-> faults visited with the real evidence, {kind: faults visited in each draw}, share of visits to the top turbine {kind: mean}."""
    n, T = sv.shape; W = fill(v); go = lambda x: run(x, sv, BETA, 1., start=start, learn=learn)["tickets"]; top = lambda t: t[:, start:].sum(1).max() / max(t[:, start:].sum(), 1); t = go(v); D = draws(n, T - start, N, 7); g = np.random.default_rng(0); out, tp = {}, {"real": top(t)}
    for k in kinds:
        R = []
        for p, s in D:
            if k == "noise": z = g.normal(size=v.shape); z = smooth(z.reshape(-1, T), smooth_noise).reshape(v.shape) if smooth_noise else z; x = np.where(np.isfinite(v), z, np.nan)
            else: x = move(v, W, start, p if k == "moved" else np.arange(n), s)
            q = go(x); R.append((sum(hits(q, F)), top(q)))
        R = np.array(R); out[k] = R[:, 0]; tp[k] = R[:, 1].mean()
    return int(sum(hits(t, F))), out, tp

def pv(o, null): return (1 + (null >= o).sum()) / (len(null) + 1)
def save(name, **k): pickle.dump(k, open(f"results/persist_{name}.pkl", "wb")); print("ALLDONE", name)

def held(root, farm, det="pca"):
    *_, W0, e0, _ = frame(root, farm, det); S, tr, fl = setup(root, farm, det); return S, (tr >= 0).reshape(len(S), -1, 144).mean(2) > .5, W0, [q for q in fl if q[1] >= e0 * WEEK]

def det(root, farm, det):
    S, sv, W0, F = held(root, farm, det); v = np.where(sv, evidence(S, W0), np.nan); R = {nm: check(v, sv, W0 * 7, F, l) for nm, l in (("ref", ("ref", 90)), ("none", None))}
    S, tr, sv, W0, e0, e1 = frame(root, farm, det); fl = place(tr, e0, e1, np.random.default_rng(0)); X = S.copy()
    for i, a, z in fl: X[i, a:z] *= shape("ramp", 1.5, None)
    R["added"] = check(np.where(sv, evidence(X, W0), np.nan), sv, W0 * 7, fl, ("ref", 90), NW, ("moved",)); save(f"det_{farm}_{det}", R=R, n=len(F), n_added=len(fl))

def sensor(root, farm):
    from experiments.sensors import standard, smooth3
    S, sv, W0, F = held(root, farm); G = pickle.load(open(f"{root}/data/proc/sensorgap_{farm}.pkl", "rb"))["G"]; T = min(G.shape[2], sv.shape[1]); G, sv = G[:, :, :T], sv[:, :T]; m, sd = standard(G, W0, "sd"); v = np.where(sv[:, None], smooth3((G - m) / sd, 7), np.nan)
    save(f"sensor_{farm}", R=dict(ref=check(v, sv, W0 * 7, F, ("max", 90., 0.), smooth_noise=7)), n=len(F))

def message(root, farm):
    from experiments.messages import context, sources, normal_score
    Q, sv, cl, F, s0, e0, e1 = context(root, farm); V = sources(root, farm, Q, sv, s0); ev = normal_score(V["m"], sv) + normal_score(V["s"], sv); save(f"message_{farm}", R=dict(ref=check(np.where(sv, ev, np.nan), sv, s0 * 7, F, ("ref", 90.), smooth_noise=7)), n=len(F))

def total():
    P = {p[len("results/persist_"):-4]: pickle.load(open(p, "rb")) for p in sorted(glob.glob("results/persist_*.pkl"))}; rows, pool = [], {}
    for k, d in P.items():
        kind, farm = k.split("_")[:2]
        for rule, (o, null, top) in d["R"].items():
            n = d["n_added"] if rule == "added" else d["n"]
            for ref, x in null.items():
                rows.append(dict(kind=kind, farm=farm, det=k.split("_")[2] if kind == "det" else "", rule=rule, reference=ref, n=n, caught=o, expected=x.mean(), p=pv(o, x), top_real=top["real"], top_reference=top[ref]))
                for f in (farm, "POOLED"): a = pool.setdefault((kind, f, rule, ref), [0, 0, 0]); a[0] += o; a[1] = a[1] + x; a[2] += n
    for (kind, f, rule, ref), (o, x, n) in pool.items(): rows.append(dict(kind=kind, farm=f, det="ALL", rule=rule, reference=ref, n=n, caught=o, expected=x.mean(), p=pv(o, x), sd=x.std()))
    d = pd.DataFrame(rows); d.to_csv("results/persist_summary.csv", index=False); print(len(P), "files"); print(d[d.det == "ALL"].round(4).to_string(index=False)); w = d[(d.rule == "added") & (d.det != "ALL")]; print("added warnings: p < 0.05 in", (w.p < .05).sum(), "of", len(w))
    q = d[(d.farm == "POOLED") & (d.rule == "ref") & (d.reference == "moved")].sort_values("p"); ok = True
    for j, r in enumerate(q.itertuples()): adj = min(1, r.p * (len(q) - j)); ok &= adj < .05; print("PRIMARY", r.kind, f"{r.caught} of {r.n}, expected {r.expected:.1f}, p {r.p:.4f}, Holm {adj:.4f}", "PASS" if ok else "not passed")
    u = d[(d.kind == "det") & (d.det != "ALL")]; print(u.groupby(["rule", "reference"]).agg(runs=("p", "size"), below05=("p", lambda x: (x < .05).sum()), top_real=("top_real", "mean"), top_reference=("top_reference", "mean")).round(3).to_string()); print("ALLDONE sum")

if __name__ == "__main__": dict(det=det, sensor=sensor, message=message, sum=total)[sys.argv[1]](*sys.argv[2:])
