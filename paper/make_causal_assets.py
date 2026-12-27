"""Tables of the later tests (causal replay, untouched period, residuals per sensor).  Run in the repo root; results/*.csv only."""
import pandas as pd, numpy as np
def tab(n, L): open(f"paper/tab/{n}.tex", "w", newline="\n").write("\n".join(L) + "\n")
def iv(r): return "$%+.1f$ ($%+.1f$ to $%+.1f$)" % (r["diff"], r.lo, r.hi)
t, d = pd.read_csv("results/causalsum_table.csv"), pd.read_csv("results/causalsum_diff.csv"); F = dict(penmanshiel="Penmanshiel", towie="Hill of Towie", kelmarsh="Kelmarsh", edp="EDP"); L = []
for ev, te, nm in (("detectors", "score", "Five detectors, warning in the score"), ("sensor", "sensor", "Evidence per sensor, warning in one sensor")):
    L.append(r"\multicolumn{10}{l}{\emph{%s}}\\" % nm)
    for k, n in F.items():
        g = t[(t.ev == ev) & (t.test == te) & (t.farm == k)]; v = lambda c, p, m="recall": g[(g.case == c) & (g.policy == p)][m].item(); q = d[(d.ev == ev) & (d.test == te) & (d.farm == k) & (d.case == "causal")].set_index("what")
        L.append(" & ".join([n] + ["%.0f" % (100 * v(c, p)) for c, p in (("ideal", "account"), ("causal", "account"), ("causal", "weekly quota"), ("causal", "at once"), ("causal", "weekly threshold"), ("causal", "random"))] + [iv(q.loc["account minus weekly quota"])] + ["%.2f" % v("causal", p, "worst3m") for p in ("account", "weekly threshold")]) + r"\\")
tab("causal", L)
t, L = pd.read_csv("results/fresh_runs.csv"), []; N = dict(pca="PCA", iforest="Isolation forest", lgbm="LightGBM", convae="Convolutional autoencoder", maskedae="Masked autoencoder")
def row(nm, g): p = g.groupby("f").recall.mean(); return " & ".join([nm] + ["%.0f" % (100 * p[x]) for x in (3., 6., 10.)] + ["%.0f" % (100 * g.recall.mean()), "%.0f" % g.inspections.mean(), "%.2f" % g.worst3m.max()]) + r"\\"
s = t[(t.kind == "sensor") & (t.baseline == "2017")]
for p, nm in (("account", "Evidence per sensor, account"), ("weekly quota", r"\quad weekly quota"), ("at once", r"\quad spending at once"), ("weekly threshold", r"\quad weekly threshold")): L.append(row(nm, s[s.policy == p]))
for k, nm in N.items(): L.append(row(nm + ", account", t[t.kind == k]))
L.append(row("Random evidence, account", s[s.policy == "random"]))
x = pd.read_csv("results/stress_later.csv"); x = x[x.policy == "account"]; L.append(r"\addlinespace")
for k, nm in (("Temperature, own past", "Temperature per sensor, own past only"), ("Temperature, own last 28 days", "Temperature per sensor, own last 28 days"), ("LightGBM per sensor, own past", "LightGBM per sensor, own past only"), ("LightGBM per sensor, own past and fleet", "LightGBM per sensor, own past and fleet")): L.append(row(nm, x[x.signal == k]))
tab("fresh", L); L = []
h = pd.concat(pd.read_csv(f"results/stress_shapes_{f}.csv") for f in F).groupby(["kind", "farm", "signal"]).recall.mean() * 100
for k, nm in (("one", "One sensor, steady ramp"), ("three", "Three sensors, steady ramp"), ("accelerating", "Accelerating ramp"), ("on and off", "Ramp, on and off every two days"), ("with load", "Ramp in proportion to power"), ("offset", "Constant offset from day 1"), ("falling", "Falling ramp"), ("stuck", "Reading stuck at its last value")):
    L.append(" & ".join([nm, "%.0f" % h[k, "penmanshiel", "temperature"]] + ["%.0f" % h[k, f, q] for f in ("towie", "kelmarsh", "edp") for q in ("temperature", "lgbm merged", "lgbm per sensor")]) + r"\\")
tab("kinds", L)
rd, FF, L = lambda p: pd.read_csv(f"results/{p}.csv.gz"), ["penmanshiel", "towie", "kelmarsh", "edp"], []
def hits(f):
    p = rd(f"partshit_{f}"); o = {n: p[p.policy == q] for q, n in (("frozen: maximum", "t"), ("three largest", "t3"), ("mean over sensors", "tm"), ("own past only", "to"))}
    if f == "penmanshiel":
        c = rd("causalhit_penmanshiel_lgbm"); o["m"] = c[(c.case == "causal") & (c.test == "sensor") & (c.policy == "account")]
        for d, x in (("lgbm", "l"), ("maskedae", "a")): h = rd(f"channelhit_{f}_{d}"); o[x + "o"] = h[h.policy == f"{d} residual, own past"]; o[x + "f"] = h[h.policy == f"{d} residual, fleet"]
    else:
        h = rd(f"lgbmfarmhit_{f}"); h = h[(h.case == "causal") & (h.policy == "account")]
        for q, n in (("merged", "m"), ("own", "lo"), ("fleet", "lf")): o[n] = h[h.signal == q]
        assert abs(h[h.signal == "temperature"].hit.mean() - o["t"].hit.mean()) < 1e-9
    return o
def mark(a, b):
    s = pd.concat([a.groupby("turbine").hit.agg(["sum", "size"]), b.groupby("turbine").hit.agg(["sum", "size"])], axis=1).to_numpy(float); I = np.random.default_rng(0).integers(0, len(s), (4000, len(s))); x = s[I].sum(1); lo, hi = np.quantile(x[:, 0] / x[:, 1] - x[:, 2] / x[:, 3], [.025, .975]); return "$^{+}$" if lo > 0 else "$^{-}$" if hi < 0 else ""
O = {f: hits(f) for f in FF}
for k, a, b, c in (("t", "Temperature", "own past and fleet", "maximum"), ("t3", "Temperature", "own past and fleet", "mean of three largest"), ("tm", "Temperature", "own past and fleet", "mean"), ("to", "Temperature", "own past", "maximum"), ("m", "LightGBM, merged score", "own past and fleet", "mean of three largest"), ("lo", "LightGBM residual", "own past", "maximum"), ("lf", "LightGBM residual", "own past and fleet", "maximum"), ("ao", "Masked autoencoder residual", "own past", "maximum"), ("af", "Masked autoencoder residual", "own past and fleet", "maximum")):
    L.append(" & ".join([a, b, c] + ["%.0f" % (100 * O[f][k].hit.mean()) + (mark(O[f][k], O[f]["t"]) if k != "t" and f != "edp" else "") if k in O[f] else "--" for f in FF]) + r"\\")
    if k in ("to", "lf"): L.append(r"\addlinespace")
tab("channels", L); [print(open(f"paper/tab/{n}.tex").read()) for n in ("fresh", "kinds")]
