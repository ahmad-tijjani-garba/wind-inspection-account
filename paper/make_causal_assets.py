"""Tables of the later tests (causal replay, untouched period, residuals per sensor).  Run in the repo root; results/*.csv only."""
import pandas as pd, numpy as np
def tab(n, L): open(f"paper/tab/{n}.tex", "w", newline="\n").write("\n".join(L) + "\n")
def iv(r, few=False): return "$%+.1f$" % r["diff"] if few else "$%+.1f$ ($%+.1f$ to $%+.1f$)" % (r["diff"], r.lo, r.hi)          # few: no interval over the four turbines of EDP
t, d = pd.read_csv("results/causalsum_table.csv"), pd.read_csv("results/causalsum_diff.csv"); F = dict(penmanshiel="Penmanshiel", towie="Hill of Towie", kelmarsh="Kelmarsh", edp="EDP"); L = []; ph = pd.read_csv("results/regimesum_phase.csv").set_index(["ev", "farm"])
for ev, te, nm in (("detectors", "score", "Five detectors, warning in the score"), ("sensor", "sensor", "Evidence per sensor, warning in one sensor")):
    L.append(r"\multicolumn{10}{l}{\emph{%s}}\\" % nm)
    for k, n in F.items():
        g = t[(t.ev == ev) & (t.test == te) & (t.farm == k)]; v = lambda c, p, m="recall": g[(g.case == c) & (g.policy == p)][m].item(); q = d[(d.ev == ev) & (d.test == te) & (d.farm == k) & (d.case == "causal")].set_index("what")
        L.append(" & ".join([n] + ["%.0f" % (100 * v(c, p)) for c, p in (("causal", "account"), ("causal", "weekly quota"), ("causal", "at once"), ("causal", "weekly threshold"), ("causal", "random"))] + [iv(q.loc["account minus weekly quota"], k == "edp"), iv(ph.loc[ev, k], k == "edp")] + ["%.2f" % v("causal", p, "worst3m") for p in ("account", "weekly threshold")]) + r"\\")
tab("causal", L)
t, L = pd.read_csv("results/fresh_runs.csv"), []; N = dict(pca="PCA", iforest="Isolation forest", lgbm="LightGBM", convae="Convolutional autoencoder", maskedae="Masked autoencoder")
def row(nm, g): p = g.groupby("f").recall.mean(); return " & ".join([nm] + ["%.0f" % (100 * p[x]) for x in (3., 6., 10.)] + ["%.0f" % (100 * g.recall.mean()), "%.0f" % g.inspections.mean(), "%.2f" % g.worst3m.max()]) + r"\\"
s = t[(t.kind == "sensor") & (t.baseline == "2017")]
for p, nm in (("account", "Evidence per sensor, account"), ("weekly quota", r"\quad weekly quota"), ("at once", r"\quad immediate spending"), ("weekly threshold", r"\quad WTC")):
    L.append(row(nm, s[s.policy == p]))
    if p == "weekly quota": w = pd.read_csv("results/two_service.csv"); w = w[(w.rule == "power rule") & w.policy.str.startswith("weekly")].rename(columns=dict(visits="inspections", busiest="worst3m")); L.append(row(r"\quad weekly quota, mean of seven release days", w))
for k, nm in N.items(): L.append(row(nm + ", account", t[t.kind == k]))
L.append(row("Random evidence, account", s[s.policy == "random"]))
x = pd.read_csv("results/stress_later.csv"); x = x[x.policy == "account"]; L.append(r"\addlinespace"); y = pd.read_csv("results/scope_longer.csv")
for k in ("convae", "maskedae"): L.append(row(N[k] + ", 32 epochs", y[y.det == k + "_e32"]))
for k, nm in (("Temperature, own past", "Temperature per sensor, own past only"), ("Temperature, own last 28 days", "Temperature per sensor, own last 28 days"), ("LightGBM per sensor, own past", "LightGBM per sensor, own past only"), ("LightGBM per sensor, own past and fleet", "LightGBM per sensor, own past and fleet")): L.append(row(nm, x[x.signal == k]))
tab("fresh", L); L = []
h = pd.concat(pd.read_csv(f"results/stress_shapes_{f}.csv") for f in F).groupby(["kind", "farm", "signal"]).recall.mean() * 100
for k, nm in (("one", "One sensor, steady ramp"), ("three", "Three sensors, steady ramp"), ("accelerating", "Accelerating ramp"), ("on and off", "Ramp, on and off every two days"), ("with load", "Ramp in proportion to power"), ("offset", "Constant offset from day 1"), ("falling", "Falling ramp"), ("stuck", "Reading stuck at its last value")):
    L.append(" & ".join([nm] + ["%.0f" % h[k, f, q] if (k, f, q) in h.index else "--" for f in F for q in ("temperature", "lgbm merged", "lgbm per sensor")]) + r"\\")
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

# ---------- supplement: budget fixed in advance, service records, block length, training seeds ----------
c = pd.read_csv("results/causalsum_table.csv"); c = c[(c.ev == "sensor") & (c.test == "sensor") & (c.case == "causal") & (c.policy == "account")].set_index("farm")
B, L = pd.read_csv("results/regimesum_budget.csv").set_index(["farm", "policy", "budget"]).sort_index(), []; G = F | dict(later="Held-out period")
for f, n in G.items(): L.append(" & ".join([n] + ["%.0f & %.2f & %.2f" % (100 * x.recall, x["load"], x.busiest) for x in (B.loc[f, p, .5] for p in ("account", "threshold", "once", "quota"))]) + r"\\")
tab("fixed", L); L = []
for p, n in (("account", "Account"), ("threshold", "WTC"), ("quota", "Weekly quota"), ("once", "Immediate spending")):
    for f in ("penmanshiel", "towie", "kelmarsh", "later"): x = [B.loc[f, p, k] for k in (.25, .375, .5, .75, 1., 2.)]; L.append(" & ".join([n, G[f]] + ["%.0f / %.2f" % (100 * y.recall, y.busiest) for y in x]) + r"\\"); n = ""
    L.append(r"\addlinespace")
tab("tradeoff", L[:-1]); x, L = pd.read_csv("results/regimesum_phase.csv").set_index(["ev", "farm"]), []
for e, n in (("detectors", "Five detectors"), ("sensor", "Evidence per sensor")):
    for f in list(G)[:3] + ["edp"] + (["later"] if e == "sensor" else []): y = x.loc[e, f]; L.append(" & ".join([n, G[f], "%.0f" % y.account, "%.0f" % y.used, "%.0f" % y.quota, "%.0f--%.0f" % (y.lowest, y.highest), iv(y, f == "edp")]) + r"\\"); n = ""
tab("phases", L); m, w, L = pd.read_csv("results/regimesum_merge.csv").set_index(["period", "farm", "signal"]).sort_index().hit, pd.read_csv("results/regimesum_mergediff.csv").set_index(["period", "farm", "what"]).sort_index(), []; Z = [("main", f) for f in ("penmanshiel", "towie", "kelmarsh", "edp")] + [("later", "towie")]
for k, n in (("merged", "Merged score, processed as for the detectors"), ("merged alike, own", "Merged score, processed like a sensor, own past"), ("merged alike, fleet", "Merged score, processed like a sensor, own past and fleet"), ("own", "Separate sensors, own past"), ("three largest, fleet", "Separate sensors, own past and fleet, mean of three largest"), ("fleet", "Separate sensors, own past and fleet, largest")): L.append(" & ".join([n] + ["%.0f" % m[z][k] for z in Z]) + r"\\")
L.append(r"\addlinespace")
for k, n in (("own minus merged alike, own", "Separating the sensors, own past"), ("fleet minus merged alike, fleet", "Separating the sensors, own past and fleet")): L.append(" & ".join([n] + ["$%+.0f$" % w.loc[z + (k,)]["diff"] if z[1] == "edp" else "$%+.0f$ ($%.0f$, $%.0f$)" % tuple(w.loc[z + (k,)][["diff", "lo", "hi"]]) for z in Z]) + r"\\")
y = pd.read_csv("results/two_later.csv"); y = y[y.policy == "account"].groupby("signal").recall.mean() * 100; z = pd.read_csv("results/stress_later.csv"); z = z[z.policy == "account"].groupby("signal").recall.mean() * 100
V = pd.concat(pd.read_csv(f"results/{p}_shapes_{f}.csv") for p in ("stress", "two") for f in F); V = V[V.kind == "one"].groupby(["signal", "farm"]).recall.mean() * 100; L.append(r"\addlinespace")          # direction of the departure
for k, n, l in (("lgbm merged, upward", "Merged score as for the detectors, rising residuals only", None), ("lgbm per sensor, two-sided", "Separate sensors, own past and fleet, both directions", y["LightGBM per sensor, own past and fleet, two-sided"]), ("temperature", "Temperatures per sensor, rising only (proposed)", z["Temperature, own past and fleet"] if "Temperature, own past and fleet" in z else pd.read_csv("results/two_service.csv").query("rule == 'power rule' and policy == 'account'").recall.mean() * 100), ("temperature, two-sided", "Temperatures per sensor, both directions", y["Temperature, own past and fleet, two-sided"])): L.append(" & ".join([n] + ["%.0f" % V[k, f] for f in ("penmanshiel", "towie", "kelmarsh", "edp")] + ["--" if l is None else "%.0f" % l]) + r"\\")
tab("merge", L); u, L = pd.read_csv("results/regimesum_upgrades.csv"), []; u = u[u.group.isin(["all", "test turbines", "others"])]
for p, n in (("account", "Evidence per sensor, account"), ("weekly quota", r"\quad weekly quota"), ("weekly threshold", r"\quad WTC"), ("account, recent baseline", r"\quad account, recent baseline"), ("LightGBM per sensor", "LightGBM per sensor, account")):
    y = u[u.policy == p].drop_duplicates(["period", "group"]).set_index(["period", "group"]); L.append(" & ".join([n] + ["%.0f" % y.recall[c] for c in (("untested", "all"), ("before", "all"), ("campaign", "all"), ("same months 2025", "all"), ("before", "test turbines"), ("campaign", "test turbines"), ("before", "others"), ("campaign", "others"))]) + r"\\")
tab("upgrades", L); y, L = pd.read_csv("results/regimesum_audit.csv"), []
for z in y.itertuples(): L.append(" & ".join([F.get(z.farm, "All four"), "%s to %s" % (z.start, z.end) if z.farm in F else "", "%d" % z.outages, "%d" % z.reached, "%.1f" % z.expected, "%.0f--%.0f" % (z.lo, z.hi), "%d" % z.visits, "%.1f" % z.usable, "%d" % z.few]) + r"\\")
tab("outages", L); s, L = pd.read_csv("results/credit_table.csv"), []
for p, k, n in (("2021-2024", "published", "are in service by the published stops"), ("2021-2024", "derived", "are in service by the power rule"), ("2021-2024", "derived, income lowered", r"\quad the same, income lowered"), ("2021-2024", "produced in 24 h", r"produced power in the last 24\,h"), ("2021-2024", "produced in 48 h", r"produced power in the last 48\,h"), ("later", "derived", "are in service by the power rule"), ("later", "produced in 24 h", r"produced power in the last 24\,h"), ("later", "produced in 48 h", r"produced power in the last 48\,h")):
    x = s[(s.period == p) & (s.rule == k)].iloc[0]
    if k == "published": L.append(r"\multicolumn{9}{l}{\emph{2021 to August 2024}}\\")
    if p == "later" and k == "derived": L.append(r"\multicolumn{9}{l}{\emph{Held-out period, from September 2024}}\\")
    v = lambda y, q: "--" if pd.isna(y) else q % y; L.append(" & ".join([n, "%d" % x.days_out, v(x.missed, "%d"), v(x.wrong, "%d"), v(x.E, "%.1f"), "%.0f" % x.visits, v(x.beyond_true, "%.1f"), v(x.busiest_true, "%.2f") if p != "later" else "%.2f*" % x.busiest_booked, "%.0f" % (100 * x.recall)]) + r"\\")
tab("credit", L); s, L = pd.read_csv("results/blocklength.csv"), []
for e, n in (("detectors", "Five detectors"), ("sensor", "Evidence per sensor")):
    for f, m in list(F.items())[:3] + ([("later period", "Held-out period")] if e == "sensor" else []):
        x = s[(s.ev == e) & (s.farm == f)].set_index("block"); L.append(" & ".join([n, m, "$%+.1f$" % x.loc[91, "diff"]] + ["$%+.1f$ to $%+.1f$" % (x.loc[w, "lo"], x.loc[w, "hi"]) for w in (60, 91, 180)]) + r"\\"); n = ""
y = pd.read_csv("results/two_blocks.csv").set_index(["what", "farm", "block"]).sort_index()          # further comparisons, blocks of 91 days fixed beforehand
for t_, C_ in (("Account minus immediate spending", (("Five detectors", "detectors: account minus at once", ("penmanshiel", "towie", "kelmarsh")), ("Evidence per sensor", "sensor: account minus at once", ("penmanshiel", "towie", "kelmarsh", "later")))), ("Evidence per sensor minus the five detectors", (("Account", "sensor minus detectors", ("penmanshiel", "later")),)), ("LightGBM per sensor minus temperatures", (("Account", "LightGBM per sensor minus temperature", ("penmanshiel", "towie", "kelmarsh", "later")),))):
    L.append(r"\multicolumn{6}{l}{\emph{%s}}\\" % t_)
    for n, w, fs in C_:
        for f in fs: x = y.loc[w, f]; L.append(" & ".join([n, G[f], "$%+.1f$" % x.loc["91", "diff"]] + ["$%+.1f$ to $%+.1f$" % (x.loc[k, "lo"], x.loc[k, "hi"]) for k in ("60", "91", "180")]) + r"\\"); n = ""
L.insert(0, r"\multicolumn{6}{l}{\emph{Account minus weekly quota}}\\"); tab("blocks", L); L = []
import os
if os.path.exists("results/seedsensorsum_recall.csv"):
    s, d = pd.read_csv("results/seedsensorsum_recall.csv"), pd.read_csv("results/seedsensorsum_diff.csv"); tm = dict(c.recall * 100) | {"later": 100 * pd.read_csv("results/stress_later.csv").query("signal == 'Temperature, own past and fleet' and policy == 'account'").recall.mean()}
    for p, f, n in [("main", f, n) for f, n in F.items()] + [("later", "towie", "Held-out period")]:
        g = s[(s.period == p) & (s.farm == f)]; q = d[(d.period == p) & (d.farm == f) & (d.what == "fleet minus temperature")].iloc[0]; L.append(" & ".join([n] + [" / ".join("%.0f" % v for v in g[g.signal == k].sort_values("seed").recall) for k in ("merged", "own", "fleet")] + ["%.0f" % tm["later" if p == "later" else f], iv(q, f == "edp")]) + r"\\")
    tab("seeds", L)
if os.path.exists("results/spreadsum.csv"):
    s, L = pd.read_csv("results/spreadsum.csv"), []; s = s[s.test == "warnings"]; dt = lambda x: pd.Timestamp(x).strftime("%-d %b %Y" if os.name != "nt" else "%#d %b %Y")
    for p in ("account", "weekly quota"):
        L.append(r"\multicolumn{9}{l}{\emph{%s}}\\" % p.capitalize())
        for f, n in (("penmanshiel", "Penmanshiel"), ("towie", "Hill of Towie"), ("kelmarsh", "Kelmarsh"), ("later", "Held-out period")):
            r = s[(s.policy == p) & (s.period == f)].iloc[0]; L.append(" & ".join([n, "%d" % r.changed_days, dt(r.first_status), dt(r.first_visit), "%.0f of %.0f" % (r.only_new, r.visits), "%.0f of %.0f" % (r.other_choice, r.days_with_visit), "%d / %d of %d" % (r.lost, r.gained, r.events), "%.1f / %.1f" % (r.recall_old, r.recall_new), "%.1f--%.1f" % (r.draw_lo, r.draw_hi)]) + r"\\")
    tab("spread", L)
if os.path.exists("results/scope_credit.csv"):
    s, L = pd.read_csv("results/scope_credit.csv").query("kind == 'sensor'"), []; nm = {"no crew limits": "None", "crew limits, no charge": "Crew, $a=0$", "crew limits, full charge": "Crew, $a=1$"}
    for f, n in (("penmanshiel", "Penmanshiel"), ("towie", "Hill of Towie"), ("kelmarsh", "Kelmarsh")):
        for k, (c, q) in enumerate(nm.items()):
            r = s[(s.farm == f) & (s.case == c)].iloc[0]; w = r.visits + (r.aborted if "full" in c else 0); L.append(" & ".join([n if k == 0 else "", q, "%.1f" % r.income, "%.1f" % r.visits, "%.1f" % r.aborted, "%.1f" % w, "%.1f" % r.lost, "%.1f" % r.lost_pct, "$%+.1f$" % (r.income - r.lost - w)]) + r"\\")
    tab("lost", L)
