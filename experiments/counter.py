"""F4 of PROTOCOL_CONFIRM.md.  python -m experiments.counter ROOT FARM DETECTOR[_sK]  |  python -m experiments.counter sum"""
import sys
from experiments.followup import *

def stopped(root, farm, T):
    if farm == "towie": return np.nan_to_num(np.load(f"{root}/data/proc/shutdown.npy")[:, :T]) > 0
    from experiments.confirm import farm as load
    idx, D, drv, tgt, pw, amb, down, *_ = load(root, farm); return down[:, :T]

def main(root, farm, det):
    S, tr, fl = setup(root, farm, det); t0 = np.nanquantile(S[:, E.W17 * WEEK:E.W18 * WEEK], .99); L = (26 if farm == "edp" else 52) * WEEK; ok = np.isfinite(S); n = len(S)
    V = {"A default 6/12": (6, 12, ok), "B CARE 72/78": (72, 78, ok), "C release 72/1000": (72, 1000, ok)}
    if farm != "edp": V["D idle clears 6/12"] = (6, 12, ok | ~stopped(root, farm, S.shape[1]))
    one = [single(S, tr, fl, i) for i in range(n)]; base, _, sd = det.partition("_s"); out = []
    for v, (thr, cm, N) in V.items():
        N = N.astype(np.uint8)
        for scope in ("turbine", "fleet"):
            for eta in (.3, 1., 3.):
                for rule in ("original", "repaired"):
                    mk = lambda: Proposed(t0, BETA, eta) if rule == "original" else Tracker(Static(t0), BETA, eta, np.inf, np.inf)
                    rs = [simulate(o, mk(), 0, 0, start=E.W18, counter=(thr, cm, N[i:i + 1])) for i, o in enumerate(one)] if scope == "turbine" else [simulate(Fleet(S, tr, fl), mk(), 0, 0, start=E.W18, counter=(thr, cm, N))]
                    on = np.concatenate([r["on"] for r in rs]).astype(bool); nm = tr != -1; no = tr == 0; share = np.array([on[i, -L:][no[i, -L:]].mean() for i in range(n)])
                    out.append(dict(farm=farm, det=base, seed=int(sd or 0), variant=v, scope=scope, eta=eta, rule=rule, turbines=n, locked=int((share > .9).sum()), which=" ".join(str(i + 1) for i in np.flatnonzero(share > .9)),
                                    longest_weeks=max(longest(on[i] & nm[i]) for i in range(n)) / WEEK, events_x=np.mean([r["events"].mean() for r in rs]) / b, tickets_x=np.mean([r["tickets"].mean() for r in rs]) / b))
    pd.DataFrame(out).to_csv(f"results/f4_{farm}_{base}_{int(sd or 0)}.csv", index=False); print("ALLDONE", farm, det)

def summary():
    d = pd.concat(pd.read_csv(f, dtype={"which": str}) for f in glob.glob("results/f4_*.csv")); assert len(d.groupby(["farm", "det", "seed"])) == 39; q = d[d.det != "pca"]
    print("locked cases, four seeded detectors, by seed (of: towie 84, kelmarsh 24, edp 16)"); print(q.pivot_table(index=["rule", "scope", "farm", "variant"], columns=["eta", "seed"], values="locked", aggfunc="sum").to_string())
    print("PCA"); print(d[d.det == "pca"].pivot_table(index=["rule", "scope", "farm", "variant"], columns="eta", values="locked", aggfunc="sum").to_string())
    x = d[(d.scope == "turbine") & (d.eta == 1) & (d.rule == "original")]; print("by detector, eta 1"); print(x.pivot_table(index=["variant", "farm", "det"], columns="seed", values=["locked", "events_x", "tickets_x"]).round(2).to_string())
    for (v, f), g in x.groupby(["variant", "farm"]): print("distinct locked turbines", v, f, sorted({int(i) for w in g.which.dropna() for i in w.split()}))
    print(d.groupby(["rule", "farm", "variant"]).agg(cells=("locked", "size"), locked=("locked", "sum"), longest=("longest_weeks", "max")).round(1).to_string())
    r = d[(d.rule == "repaired") & (d.eta == 1)]; print("repaired eta 1 load"); print(r.groupby(["scope", "farm", "variant"]).tickets_x.agg(["min", "max"]).round(2).to_string())

if __name__ == "__main__": summary() if sys.argv[1] == "sum" else main(*sys.argv[1:4])
