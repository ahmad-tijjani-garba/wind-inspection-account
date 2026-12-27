"""LightGBM with separate sensors on the other farms (PROTOCOL_CONFIRM.md, last section).
python -m experiments.channels_farms run ROOT towie|kelmarsh|edp | sum"""
from experiments.channels import *
from alarmbudget.detectors import top3

def matrices(root, name):
    """-> standardised inputs, usable samples, sensor scales, fit mask, number of drivers, sensor names (same steps as the detector scoring of each farm)."""
    if name == "towie":
        from experiments import fresh as F
        _, Xs, ok, sg_, fit = F.matrices(root); return Xs, ok, sg_, fit, len(F.DRIVERS) + 3, F.TEMPS
    idx, D, drv, tgt, pw, amb, down, *_, (a0, a1, a2) = load(root, name); fit = np.asarray((idx >= a0) & (idx < a1)); Xs, ok, sg_ = [], [], []
    for i, d in enumerate(D):
        d = d.copy(); d["pw1h"] = d[pw].rolling(6, min_periods=1).mean(); d["pw6h"] = d[pw].rolling(36, min_periods=1).mean(); d["amb6h"] = d[amb].rolling(36, min_periods=1).mean()
        X = d[drv + ["pw1h", "pw6h", "amb6h"] + tgt].to_numpy("float32"); r = pd.Series((d[pw] > 20).to_numpy() & ~down[i]); g = (r.rolling(18, min_periods=18).min().fillna(0).astype(bool).to_numpy()) & np.isfinite(X).all(1)
        mu, sg = X[g & fit].mean(0), X[g & fit].std(0) + 1e-6; Xs.append((X - mu) / sg); ok.append(g); sg_.append(sg)
    return Xs, ok, sg_, fit, len(drv) + 3, tgt

def warm(r, f, sg, sd): """Residual of one sensor over a warning: LightGBM predicts from the drivers only, so the ramp of f degrees adds f / scale / residual sd."""; return r + (f * np.linspace(0, 1, r.shape[-1]) / sg / sd).astype("float32")

def main(root, name):
    Xs, ok, sg_, fit, nd, tgt = matrices(root, name); f_ = f"{root}/data/proc/lgbm_sensors_{name}.pkl"; m = pickle.load(open(f_, "rb")) if os.path.exists(f_) else make("lgbm").fit(np.concatenate([x[g & fit] for x, g in zip(Xs, ok)]), nd); keep(m, f_); print(name, len(tgt), "sensors", flush=True)
    L, sv, svk, W0, e0, e1, _, fr = prepare(root, name, "sensor"); T, n = sv.shape[1], len(Xs); N = T * 144; ok = np.stack(ok)[:, :N]; R = np.full((len(tgt), n, N), np.nan, "float32")
    for i in range(n): R[:, i, ok[i]] = residuals(m, Xs[i][:N][ok[i]]).T
    lo = E.W17 * WEEK; S = np.full((n, N), np.nan)
    for i in range(n): S[i, ok[i]] = top3(R[:, i, ok[i]].T)
    old = np.load(f"{root}/data/proc/score_{'' if name == 'towie' else name + '_'}lgbm.npy")[:, :N]; q = np.isfinite(old) & np.isfinite(S); print("merged score: same samples", float((np.isfinite(old) == np.isfinite(S)).mean()), "largest difference", float(np.abs(old[q] - S[q]).max()), "correlation", float(np.corrcoef(old[q], S[q])[0, 1]), flush=True)
    S = np.maximum(S, 1e-6); S[:, :lo] = np.nan; R[:, :, :lo] = np.nan; G = {"own": np.stack([own_daily(r, ok) for r in R], 1), "fleet": np.stack([daily_gap(r, ok) for r in R], 1)}; ms = {k: standard(v, W0, "sd") for k, v in G.items()}; np.savez_compressed(f"{root}/data/proc/lgbmgap_{name}.npz", **G)
    Q = pickle.load(open(f"{root}/data/proc/sensorgap_{name}.pkl", "rb")); assert list(Q["ch"]) == list(tgt); C = capacity(BETA, n); d0 = W0 * 7; acc = access(root, name, n, T) if name in WIND else None; M, HH = [], []
    for test, rep, f, v0, fl, ch in L:
        X = {k: v.copy() for k, v in G.items()}; Z = S.copy()
        for j, (i, a, z) in enumerate(fl):
            c = ch[j]; Y = R[c][:, a:z].copy(); Y[i] = warm(Y[i], f, sg_[i][nd + c], m.sd[c]); p, u = a // 144, z // 144
            X["own"][i, c, p:u] = own_daily(Y[i:i + 1], ok[i:i + 1, a:z])[0]; X["fleet"][i, c, p:u] = daily_gap(Y, ok[:, a:z])[i]; B = R[:, i, a:z].copy(); B[c] = Y[i]; o = ok[i, a:z]; Z[i, a:z][o] = np.maximum(top3(B[:, o].T), 1e-6)
        def add(sig, case, pol, k, why=None):
            key = dict(farm=name, rep=rep, f=f, signal=sig, case=case, policy=pol); h = hits(k, fl); M.append(dict(**key, named=np.mean(named(dict(tickets=k, why=why), dict(fl=fl, ch=ch))) if why is not None and any(h) else np.nan, **score(k, svk, e0, e1, fl, C))); HH.extend(dict(**key, warning=j, turbine=fl[j][0], sensor=tgt[ch[j]], hit=x) for j, x in enumerate(h))
        ev = {k: mask(lag(smooth3((x - ms[k][0]) / ms[k][1], 7)), svk) for k, x in X.items()} | {"temperature": mask(lag(v0), svk)}; go_ = lambda v, **k: run(v, svk, BETA, 1., start=d0, learn=REFS, **k)
        for k, v in ev.items(): r = go_(v); add(k, "causal", "account", r["tickets"], r["why"])
        add("merged", "causal", "account", run(mask(lag(evidence(Z, W0)), svk), svk, BETA, 1., start=d0, learn=REF)["tickets"]); add("fleet", "causal", "weekly quota", quota(ev["fleet"], svk, 7, d0))
        if acc is not None:
            k = dict(access=acc[0], works=acc[1], crew=2)
            for s in ("fleet", "temperature"): r = go_(ev[s], **k); add(s, "limits", "account", r["tickets"], r["why"])
    d, h = pd.DataFrame(M), pd.DataFrame(HH); d.to_csv(f"results/lgbmfarm_{name}.csv", index=False); h.to_csv(f"results/lgbmfarmhit_{name}.csv.gz", index=False)
    v = mask(lag(smooth3((G["fleet"] - ms["fleet"][0]) / ms["fleet"][1], 7)), svk); o, null, top = check(v, svk, d0, fr, REFS, 200, ("moved", "noise"), 7); pickle.dump(dict(caught=o, n=len(fr), null=null, **score(run(v, svk, BETA, 1., start=d0, learn=REFS)["tickets"], svk, e0, e1, [], C)), open(f"results/lgbmfarmreal_{name}.pkl", "wb"))
    print(d.groupby(["case", "signal", "policy"]).recall.mean().round(3).to_string()); print("ALLDONE lgbmfarm", name)

def total():
    m = pd.concat(map(pd.read_csv, sorted(glob.glob("results/lgbmfarm_*.csv")))); h = pd.concat(map(pd.read_csv, sorted(glob.glob("results/lgbmfarmhit_*.csv.gz")))); u = m[m.policy == "account"]; print("bound", (u.excess - u.C).max() <= 1e-6)
    t = m.groupby(["farm", "case", "signal", "policy"], sort=False).agg(recall=("recall", "mean"), late=("late", "mean"), named=("named", "mean"), top=("top", "mean"), inspections=("inspections", "mean"), load=("load", "mean"), worst3m=("worst3m", "max"), low3m=("low3m", "min")).reset_index(); t.to_csv("results/lgbmfarmsum_table.csv", index=False); print(t.round(3).to_string()); print(m[(m.case == "causal") & (m.policy == "account")].pivot_table(index=["farm", "signal"], columns="f", values="recall").round(3).to_string())
    old = pd.concat(map(pd.read_csv, sorted(glob.glob("results/causalhit_*_sensor.csv.gz")))); old = old[(old.case == "causal") & (old.policy == "account")]; J = ["farm", "rep", "f", "warning"]; x = h[(h.signal == "temperature") & (h.case == "causal")].merge(old[J + ["hit"]], on=J, suffixes=("", "_old")); print("temperature rows equal to the earlier replay", len(x), (x.hit == x.hit_old).all()); rows = []
    for farm, g in h.groupby("farm", sort=False):
        a = g[(g.case == "causal") & (g.policy == "account")]
        for p, q in (("fleet", "temperature"), ("own", "temperature"), ("fleet", "merged"), ("own", "merged"), ("fleet", "own"), ("temperature", "merged")): d = boot(a, p, q, "signal"); rows.append(dict(farm=farm, case="causal", what=f"{p} minus {q}", diff=d[0], lo=d[1], hi=d[2], turbines=a.turbine.nunique(), warnings=int((a.signal == p).sum())))
        d = boot(g[(g.case == "causal") & (g.signal == "fleet")], "account", "weekly quota"); rows.append(dict(farm=farm, case="causal", what="fleet: account minus weekly quota", diff=d[0], lo=d[1], hi=d[2]))
        if (g.case == "limits").any(): d = boot(g[g.case == "limits"], "fleet", "temperature", "signal"); rows.append(dict(farm=farm, case="limits", what="fleet minus temperature", diff=d[0], lo=d[1], hi=d[2]))
    r = pd.DataFrame(rows); r.to_csv("results/lgbmfarmsum_diff.csv", index=False); print(r.round(1).to_string()); P = {f[len("results/lgbmfarmreal_"):-4]: pickle.load(open(f, "rb")) for f in sorted(glob.glob("results/lgbmfarmreal_*.pkl"))}; out = []
    for k in list(P) + ["pooled"]:
        q = list(P.values()) if k == "pooled" else [P[k]]; o, n = sum(x["caught"] for x in q), sum(x["n"] for x in q)
        for ref in ("moved", "noise"): z = sum(x["null"][ref] for x in q); out.append(dict(farm=k, reference=ref, caught=o, n=n, expected=z.mean(), p=pv(o, z), worst3m=max(x["worst3m"] for x in q)))
    o = pd.DataFrame(out); o.to_csv("results/lgbmfarmsum_real.csv", index=False); print(o.round(3).to_string()); L = lambda w: all(r[(r.farm == f) & (r.case == "causal") & (r.what == w)].lo.item() > 0 for f in ("towie", "kelmarsh")); v = m[(m.signal == "fleet") & (m.policy == "account")]
    print("L1", "MET" if L("fleet minus temperature") else "not met", "| L2", "MET" if L("fleet minus merged") else "not met", "| L3", "MET" if v.worst3m.max() <= 1.5 and (v.excess - v.C).max() <= 1e-6 else "not met"); print("ALLDONE sum")

if __name__ == "__main__": total() if sys.argv[1] == "sum" else main(*sys.argv[2:4])
