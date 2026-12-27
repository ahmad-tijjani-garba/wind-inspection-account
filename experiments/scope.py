"""Visit counts of the randomised runs, credit lost under crew limits, CARE on common periods and length of training (PROTOCOL_CONFIRM.md, last section).
python -m experiments.scope counts ROOT chrono|ideal|causal FARM KIND | credit ROOT FARM | care | curve ROOT FARM DET | longer ROOT | sum"""
from experiments.causal import *
from experiments.persist import fill, move, draws, EDGE
from experiments.stress import real as outages, visits as seen_, days
KINDS = ("pca", "iforest", "lgbm", "convae", "maskedae"); NC_ = dict(chrono=500, ideal=500, causal=200)

def counts(root, how, farm, kind):
    """Same draws as the reported check: visits and outages reached for the evidence as it is and for each moved copy."""
    if how == "chrono": v, sv, start, F, l = outages(root, farm, "causal")
    elif how == "causal": _, _, sv, W0, _, _, r, fr = prepare(root, farm, kind); v, start, F, l = mask(lag(r), sv), W0 * 7, days(fr), REF
    elif kind == "sensor": v, sv, start, F, l = outages(root, farm, "sensor")
    elif kind == "message": v, sv, start, F, l = outages(root, farm, "message")
    else:
        from experiments.persist import held
        S, sv, W0, fr = held(root, farm, kind); v, start, F, l = np.where(sv, evidence(S, W0), np.nan), W0 * 7, days(fr), REF
    n, T = sv.shape; W = fill(v); N = NC_[how]; g = np.random.default_rng([0, 11]); D = [(g.permutation(n), int(g.integers(EDGE, T - start - EDGE))) for _ in range(N)] if how == "chrono" else draws(n, T - start, N, 7)
    def go(x): k = run(x, sv, BETA, 1., start=start, learn=l)["tickets"]; return int(k[:, start:].sum()), int((seen_(k, F) > 0).sum())
    o = go(v); R = np.array([go(move(v, W, start, p, s)) for p, s in D]); f = dict(chrono=f"stressnull_causal_{farm}_0", ideal=f"persist_{kind}_{farm}" if kind in ("sensor", "message") else f"persist_det_{farm}_{kind}", causal=f"causalreal_{farm}_{kind}")[how]; old = pickle.load(open(f"results/{f}.pkl", "rb"))
    if how == "chrono": s = old["null"][:N]; print("stored", s.shape); H14 = [j for j in range(s.shape[1]) if (s[:, j].sum(1) == R[:, 1]).all()]; same = bool(H14)
    else: q = old["R"]["ref"] if how == "ideal" else (old["caught"], old["null"]); same = q[0] == o[1] and bool((np.asarray(q[1]["moved"]) == R[:, 1]).all())
    print(how, farm, kind, "same outages as stored:", same, "visits", o[0], "moved", R[:, 0].min(), R[:, 0].mean().round(1), R[:, 0].max()); assert same
    pickle.dump(dict(real=o, null=R, n=len(F)), open(f"results/scope_{how}_{farm}_{kind}.pkl", "wb")); print("ALLDONE counts")

def credit(root, farm):
    M = []
    for det in ("sensor",) + KINDS:
        L, sv, svk, W0, e0, e1, _, _ = prepare(root, farm, det); n, T = sv.shape; acc = access(root, farm, n, T); a, z = e0 * 7, e1 * 7
        for test, rep, f, v0, fl, ch in L:
            v = mask(lag(v0), svk)
            for case, kw in (("no crew limits", {}), ("crew limits, no charge", dict(access=acc[0], works=acc[1], crew=2)), ("crew limits, full charge", dict(access=acc[0], works=acc[1], crew=2, abort=1.))):
                r = run(v, svk, BETA, 1., start=W0 * 7, learn=REFS if det == "sensor" else REF, **kw); C = r["C"]; A = np.r_[C / 2, r["balance"][W0 * 7:]]; A0, A1 = A[a - W0 * 7], A[z - W0 * 7]; I, N, B = r["income"][a:z].sum(), int(r["tickets"][:, a:z].sum()), int(r["aborted"][:, a:z].sum()); c = kw.get("abort", 0.); lost = I - N - c * B - (A1 - A0)
                M.append(dict(farm=farm, kind=det, test=test, rep=rep, f=f, case=case, C=C, income=I, visits=N, aborted=B, charge=c, lost=lost, lower=max(0, I - C - lost), full_days=r["blocked"][a:z].mean())); assert lost > -1e-6 and max(0, I - C - lost) - 1e-6 <= N + c * B <= I + C + 1e-6
    d = pd.DataFrame(M); d.to_csv(f"results/scope_credit_{farm}.csv", index=False); print(d.groupby(["case", "kind"], sort=False)[["income", "visits", "aborted", "lost", "lower"]].mean().round(2).to_string()); print("ALLDONE credit", farm)

def care():
    from experiments.care_sensors import summary
    P = {k: pd.read_csv(f"results/care_sensors_cases_C_{k}.csv") for k in ("both", "peers", "self")}; both = set.intersection(*[set(d.dropna(subset=["score"]).case) for d in P.values()]); R = []
    for k, d in P.items():
        for nm, x in (("all it can score", d.dropna(subset=["score"])), ("common", d[d.case.isin(both)])): R.append(dict(reference=k, periods=nm, **summary(x), turbines=x.asset.nunique(), turbines_fault=x[x.fault].asset.nunique(), turbines_normal=x[~x.fault].asset.nunique(), turbines_both=len(set(x[x.fault].asset) & set(x[~x.fault].asset))))
    d = pd.DataFrame(R); d.to_csv("results/scope_care.csv", index=False); print(d.round(4).to_string())

def curve(root, farm, det, epochs=40):
    """Loss on withheld weeks of the fitting year (every tenth) after each epoch."""
    from alarmbudget.detectors import make
    from experiments.channels_farms import matrices
    Xs, ok, _, fit, nd, _ = matrices(root, farm); wk = np.arange(len(fit)) // WEEK % 10 == 9; m = make(f"{det}_e{epochs}"); m.watch = np.concatenate([x[g & fit & wk] for x, g in zip(Xs, ok)]); m.fit(np.concatenate([x[g & fit & ~wk] for x, g in zip(Xs, ok)]), nd); m.watch = None
    pd.DataFrame(dict(farm=farm, det=det, epoch=np.arange(1, epochs + 1), loss=m.log)).to_csv(f"results/scope_curve_{farm}_{det}.csv", index=False); print(farm, det, np.round(m.log, 4), "ALLDONE curve")

def longer(root, dets=("convae", "convae_e32", "maskedae", "maskedae_e32")):
    """Period from September 2024 as in fresh.evaluate, for 8 and 32 epochs."""
    from experiments import fresh as F
    tz = np.load(F.P(root, "truth.npz")); svk = known(tz["stop"], 288); C = capacity(BETA, 21); W = pickle.load(open(F.P(root, "gap.pkl"), "rb"))["W"]; M, HH = [], []
    for det in dets:
        Z = np.load(F.P(root, f"score_{det}.npz")); S = np.maximum(Z["S"].astype("float64"), 1e-6); S[:, :E.W17 * WEEK] = np.nan
        for rep, (fl, ch) in enumerate(W):
            for d in DT:
                X = S.copy()
                for j, (i, a, z) in enumerate(fl): X[i, a:z] = np.maximum(Z[f"w{rep}_{d:g}"][j], 1e-6)
                k = run(mask(lag(evidence(X, F.W0)), svk), svk, BETA, 1., start=F.W0 * 7, learn=REF)["tickets"]; M.append(dict(det=det, rep=rep, f=d, **score(k, svk, F.e0, F.e1, fl, C))); HH.extend(dict(det=det, rep=rep, f=d, warning=j, turbine=fl[j][0], hit=h) for j, h in enumerate(hits(k, fl)))
    m, h = pd.DataFrame(M), pd.DataFrame(HH); m.to_csv("results/scope_longer.csv", index=False); print(m.groupby("det", sort=False)[["recall", "inspections", "worst3m"]].mean().round(3).to_string())
    o = pd.read_csv("results/fresh_runs.csv"); o = o[(o.policy == "account") & o.kind.isin(["convae", "maskedae"])]; print("stored recall", o.groupby("kind").recall.mean().round(3).to_dict()); R = [dict(det=b, **dict(zip(("diff", "lo", "hi"), boot(h[h.det.str.startswith(b)], b + "_e32", b, "det")))) for b in ("convae", "maskedae")]; pd.DataFrame(R).to_csv("results/scope_longer_diff.csv", index=False); print(pd.DataFrame(R).round(1).to_string(), "\nALLDONE longer")

def total():
    R, P = [], {}
    for p in sorted(glob.glob("results/scope_*_*_*.pkl")):
        how, farm, kind = p[14:-4].split("_"); d = pickle.load(open(p, "rb")); x = d["null"][:, 0]; o = d["real"][0]; R.append(dict(check=how, farm=farm, kind=kind, visits=o, lo=x.min(), mean=x.mean(), hi=x.max(), mean_pct=100 * (x.mean() / o - 1), lo_pct=100 * (x.min() / o - 1), hi_pct=100 * (x.max() / o - 1), corr=np.corrcoef(d["null"].T)[0, 1]))
        a = P.setdefault((how, "detectors" if kind in KINDS else kind), [0, 0]); a[0] += o; a[1] = a[1] + x
    d = pd.DataFrame(R); d.to_csv("results/scope_counts.csv", index=False); print(d.round(2).to_string()); q = pd.DataFrame([dict(check=h, kind=k, visits=o, mean=x.mean(), lo=x.min(), hi=x.max(), mean_pct=100 * (x.mean() / o - 1), lo_pct=100 * (x.min() / o - 1), hi_pct=100 * (x.max() / o - 1)) for (h, k), (o, x) in P.items()]); q.to_csv("results/scope_counts_pooled.csv", index=False); print(q.round(2).to_string())
    c = pd.concat([pd.read_csv(f) for f in glob.glob("results/scope_credit_*.csv")]).assign(kind=lambda x: np.where(x.kind == "sensor", "sensor", "detectors")); t = c.groupby(["farm", "case", "kind"], sort=False).agg(income=("income", "mean"), visits=("visits", "mean"), aborted=("aborted", "mean"), lost=("lost", "mean"), lost_max=("lost", "max"), lower=("lower", "mean"), C=("C", "first")).reset_index(); t["lost_pct"] = 100 * t.lost / t.income; t.to_csv("results/scope_credit.csv", index=False); print(t.round(2).to_string()); print("ALLDONE sum")

if __name__ == "__main__": dict(counts=counts, credit=credit, care=care, curve=curve, longer=longer, sum=total)[sys.argv[1]](*sys.argv[2:])
