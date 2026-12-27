"""How the correction of the service status spread through the visits, and how a chance change of the same size does (PROTOCOL_CONFIRM.md, last section).
python -m experiments.spread farm ROOT penmanshiel|towie|kelmarsh|later | sum"""
from experiments.causal import *
DRAWS = 20

def earlier(tr, T, wait):
    """The first service rule: out from `wait` steps after the start of a stop until the end of the marked days (truth = -1, which joins stops less than three days apart) minus three days."""
    out = np.zeros((len(tr), T), bool); day = np.arange(T) * 144
    for i in range(len(tr)):
        x = np.r_[0, tr[i] < 0, 0].astype(int)
        for s, e in zip(np.flatnonzero(np.diff(x) == 1), np.flatnonzero(np.diff(x) == -1)): out[i] |= (day >= s + wait) & (day < e - 432)
    return ~out

def moved_blocks(sv, diff, g):
    """The changed turbine-days, block by block, marked as out of service at random places that were in service."""
    out = sv.copy(); n, T = sv.shape
    for i in range(n):
        x = np.r_[0, diff[i], 0].astype(int)
        for a, z in zip(np.flatnonzero(np.diff(x) == 1), np.flatnonzero(np.diff(x) == -1)):
            while True:
                j, b = int(g.integers(n)), int(g.integers(T - (z - a) + 1))
                if out[j, b:b + z - a].all(): out[j, b:b + z - a] = False; break
    return out

def farm(root, name):
    if name == "later":
        from experiments import fresh as F
        tz = np.load(F.P(root, "truth.npz")); T = F.T // 144; new, old = known(tz["stop"], 288), earlier(tz["service"], T, 288); Q = pickle.load(open(F.P(root, "gap.pkl"), "rb")); mu, sd = standard(Q["G"], F.W0, "sd"); L = []; d0, s, IDX = F.W0 * 7, slice(F.e0 * 7, F.e1 * 7), F.IDX; real, fr = None, []
        for rep, (fl, ch) in enumerate(Q["W"]):
            for f in DT:
                X = Q["G"].copy()
                for j, (i, a, z) in enumerate(fl): X[i, ch[j], a // 144:z // 144] = Q["new"][rep, j, f]
                L.append(("warnings", rep, f, smooth3((X - mu) / sd, 7), fl))
    else:
        W, sv, new, W0, e0, e1, real, fr = prepare(root, name, "sensor"); T = sv.shape[1]; old = earlier(setup(root, name, "pca")[1][:, :T * 144], T, 288 if name == "towie" else 144); d0, s, IDX = W0 * 7, slice(e0 * 7, e1 * 7), E.IDX; L = [("outages", 0, 0., real, fr)] + [("warnings", rep, f, v, fl) for _, rep, f, v, fl, _ in W]
    pol = {"account": lambda v, x: run(v, x, BETA, 1., start=d0, learn=REFS)["tickets"], "weekly quota": lambda v, x: quota(v, x, 7, d0)}; diff = np.zeros_like(new); diff[:, d0:s.stop] = (old != new)[:, d0:s.stop]; g = np.random.default_rng(0); M = []
    day = lambda x: str((IDX[0] + pd.Timedelta(days=int(x))).date()) if x >= 0 else ""; first = lambda x: int(np.flatnonzero(x)[0]) if x.any() else -1; alt = [moved_blocks(new, diff, g) for _ in range(DRAWS)]
    for test, rep, f, v0, fl in L:
        for nm, go_ in pol.items():
            K = [go_(mask(lag(v0), x), x)[:, :s.stop] > 0 for x in (old, new)]; a, b = (k[:, s] for k in K); h = [np.asarray(hits(k.astype(np.uint8), fl)) > 0 for k in K]; R = [go_(mask(lag(v0), x), x) for x in alt] if test == "warnings" else []
            M.append(dict(period=name, test=test, rep=rep, f=f, policy=nm, turbine_days=int(new[:, s].size), changed_days=int(diff[:, s].sum()), first_status=day(first(diff.any(0))), first_visit=day(first((K[0] != K[1]).any(0))), visits_old=int(a.sum()), visits_new=int(b.sum()), only_old=int((a & ~b).sum()), only_new=int((b & ~a).sum()), other_choice=int((a != b).any(0).sum()), days_with_visit=int((a | b).any(0).sum()),
                          events=len(fl), caught_old=int(h[0].sum()), caught_new=int(h[1].sum()), lost=int((h[0] & ~h[1]).sum()), gained=int((h[1] & ~h[0]).sum()), **{f"draw{k}": int(sum(x > 0 for x in hits(r, fl))) for k, r in enumerate(R)}))
    pd.DataFrame(M).to_csv(f"results/spread_{name}.csv", index=False); print(pd.DataFrame(M).drop(columns=[c for c in M[-1] if c.startswith("draw")]).to_string()); print("ALLDONE spread", name)

def total():
    m = pd.concat([pd.read_csv(f"results/spread_{f}.csv") for f in ("penmanshiel", "towie", "kelmarsh", "later")]); D = [c for c in m if c.startswith("draw")]; R = []
    for (p, t, k), g in m.groupby(["period", "test", "policy"], sort=False):
        x = 100 * g[D].sum() / g.events.sum() if t == "warnings" else pd.Series([np.nan]); R.append(dict(period=p, test=t, policy=k, changed_days=g.changed_days.iloc[0], first_status=g.first_status.iloc[0], first_visit=g.first_visit.min(), visits=g.visits_new.mean(), only_old=g.only_old.mean(), only_new=g.only_new.mean(), share_changed=100 * g.only_new.sum() / g.visits_new.sum(), other_choice=g.other_choice.mean(), days_with_visit=g.days_with_visit.mean(), events=g.events.sum(), old=g.caught_old.sum(), new=g.caught_new.sum(), lost=g.lost.sum(), gained=g.gained.sum(), recall_old=100 * g.caught_old.sum() / g.events.sum(), recall_new=100 * g.caught_new.sum() / g.events.sum(), draw_mean=x.mean(), draw_sd=x.std(), draw_lo=x.min(), draw_hi=x.max()))
    r = pd.DataFrame(R); r.to_csv("results/spreadsum.csv", index=False); print(r.round(2).to_string()); print("ALLDONE spread sum")

if __name__ == "__main__": farm(*sys.argv[2:]) if sys.argv[1] == "farm" else total()
