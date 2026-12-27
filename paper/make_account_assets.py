"""Figures, tables and macros for the inspection account.  Run in the repo root: PYTHONPATH=. python paper/make_account_assets.py"""
import glob, numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
C = ["#2a78d6", "#eb6834", "#1baf7a"]; INK, MUTE, GRID = "#191919", "#666666", "#e4e4e4"; FN = dict(penmanshiel="Penmanshiel", towie="Hill of Towie", kelmarsh="Kelmarsh", edp="EDP"); KEY = dict(penmanshiel="P", towie="T", kelmarsh="K", edp="E"); FARMS = list(FN)
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
rd = lambda p: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"results/{p}"))], ignore_index=True); M = {}
def save(f, n): f.savefig(f"paper/fig/{n}.pdf", bbox_inches="tight"); f.savefig(f"paper/fig/{n}.png", dpi=170, bbox_inches="tight"); plt.close(f)
def tab(n, L): open(f"paper/tab/{n}.tex", "w", newline="\n").write("\n".join(L) + "\n")
P3 = [("account", "Inspection account", C[0], "o"), ("ticket", "Ticket controller", C[2], "s"), ("rolling", "Rolling recalibration", C[1], "^")]

# Schematic
f, ax = plt.subplots(figsize=(7.2, 2.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 38); ax.axis("off")
def box(x, y, w, h, head, body, fc="#f4f6f9", ec="#9c9c9c"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1)); ax.text(x + w / 2, y + h - 2.6, head, ha="center", va="center", weight="bold", color=INK, fontsize=8); ax.text(x + w / 2, y + (h - 4.2) / 2, body, ha="center", va="center", color=INK, fontsize=7.2, linespacing=1.35)
ar = lambda a, z, **k: ax.annotate("", z, a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0, **k))
box(0, 21, 17, 14, "Any detector", "10-minute scores\nper turbine"); box(22, 21, 24, 14, "Evidence", "daily 90 % quantile\nminus own baseline\nminus fleet median"); box(51, 21, 20, 14, "Rank", "strongest evidence\nfirst; must clear\nthe price"); box(76, 21, 24, 14, "Inspect", "costs 1; same turbine\nagain after 7 days\nat the earliest")
box(51, 1, 20, 13.5, "Account", "\n", fc="#eaf2fc", ec=C[0]); box(0, 1, 34, 13.5, "Income", "each turbine in service earns\n$\\beta$/30.44 inspections per day")
ax.add_patch(Rectangle((54, 5.6), 14, 3, fc="white", ec=C[0], lw=1)); ax.add_patch(Rectangle((54, 5.6), 8.5, 3, fc=C[0], ec="none")); ax.text(61, 3.2, "balance $\\leq C$", ha="center", va="center", fontsize=7.2, color=INK)
for a, z in (((17, 28), (22, 28)), ((46, 28), (51, 28)), ((71, 28), (76, 28)), ((34, 7.7), (51, 7.7))): ar(a, z)
ar((61, 14.5), (61, 21)); ax.text(60, 17.7, "price: high when nearly empty,\nzero when full", ha="right", va="center", fontsize=7, color=INK); ax.plot([88, 88], [21, 7.7], color=INK, lw=1.2); ar((88, 7.7), (71, 7.7)); ax.text(79.5, 9.6, "pay 1", ha="center", fontsize=7, color=INK)
save(f, "method")

# Real scores: balance of inspections and three-month load
r = rd("real_*.csv"); assert len(r) == 132; t = pd.read_csv("results/realtrace_towie.csv"); CT = float(r[r.farm == "towie"].C.iloc[0]); x = pd.Timestamp("2016-01-01") + pd.to_timedelta(t.day, "D")
f, A = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.5)); ax = A[0]
ax.axhspan(-CT / 2, CT / 2, color=C[0], alpha=.15, lw=0)
for p, n, c, _ in P3[::-1]: y = (t[p] - t.income).cumsum(); ax.plot(x, y, color=c, lw=1.5, label=n); M["Dev" + p.capitalize()] = f"{y.abs().max():.0f}"
ax.set_ylabel("Inspections made minus earned"); ax.set_title("(a) Hill of Towie, one detector"); ax.xaxis.set_major_locator(mpl.dates.YearLocator()); ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
ax = A[1]; k = 0; tk = []
for fm in FARMS:
    for p, n, c, mk in P3:
        w = r[(r.farm == fm) & (r.policy == p)]; ax.plot([w.low3m.min(), w.worst3m.max()], [-k] * 2, color=c, lw=1, alpha=.5); ax.scatter(w.low3m, [-k] * len(w), s=13, color=c, marker=mk, ec="white", lw=.3, zorder=3); ax.scatter(w.worst3m, [-k] * len(w), s=13, color=c, marker=mk, ec="white", lw=.3, zorder=3); tk.append(-k); k += 1
    k += .8
ax.axvline(1, color=INK, lw=1); ax.set_yticks(tk[1::3], [FN[q] for q in FARMS]); ax.grid(axis="y", visible=False); ax.set_xlabel("Load over three months (× budget)"); ax.set_title("(b) Quietest and busiest three months"); h, l = A[0].get_legend_handles_labels(); f.legend(h[::-1], l[::-1], loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.07)); save(f, "budget")
R = []
for fm in FARMS:
    for i, (p, n, _, _) in enumerate(P3):
        w = r[(r.farm == fm) & (r.policy == p)]; g = lambda c, q=2: f"{w[c].mean():.{q}f} ({w[c].max():.{q}f})"; m_ = len(w)
        R.append((f"{FN[fm]}, $C={w.C.iloc[0]:g}$" if i == 0 else "") + f" & {n.split()[-1].capitalize() if i == 0 else n.split()[0]} & {w.load.min():.2f}--{w.load.max():.2f} & {w.low3m.mean():.2f} ({w.low3m.min():.2f}) & {g('worst3m')} & {g('excess',1)} & {100*(w.detected/w.n).mean():.0f} & {100*w.random.mean():.0f} & {int((w.p < .05).sum())} of {m_}" + r" \\" + (r"\midrule" if i == 2 and fm != "edp" else ""))
tab("real", R); a = r[r.policy == "account"]; assert (a.excess <= a.C + 1e-9).all()
for p, k in (("account", "A"), ("ticket", "T"), ("rolling", "R")): w = r[r.policy == p]; M.update({f"Real{k}Lo": f"{w.low3m.min():.2f}", f"Real{k}Hi": f"{w.worst3m.max():.2f}", f"Real{k}Ex": f"{w.excess.max():.1f}"})
M.update(RealALoadLo=f"{a.load.min():.3f}", RealALoadHi=f"{a.load.max():.3f}", RealASig=int((a.p < .05).sum()), RealTSig=int((r[r.policy == "ticket"].p < .05).sum()), RealRSig=int((r[r.policy == "rolling"].p < .05).sum()), Blocked=int(a.blocked.max()))

# Injected warnings
d = rd("inj_test_*.csv"); assert len(d[d.policy == "account"]) == 200; f, A = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True, sharex=True, gridspec_kw=dict(wspace=.16)); FS = sorted(d.f.unique())
for ax, fm in zip(A, FARMS):
    ax.axhline(100 * d[(d.farm == fm) & (d.policy == "random")].recall.mean(), color=MUTE, lw=1.2, ls=(0, (4, 3)), label="Random inspection")
    for p, n, c, mk in P3[::-1]: y = d[(d.farm == fm) & (d.policy == p)].groupby("f").recall.mean(); ax.plot(range(5), 100 * y, color=c, lw=1.8, marker=mk, ms=5, mec="white", mew=.7, label=n)
    ax.set_title(f"{FN[fm]}\nn = {int(d[d.farm == fm].faults.iloc[0])}"); ax.set_xticks(range(5), ["none", "1.1", "1.25", "1.5", "2"], fontsize=7); ax.set_ylim(0, 100)
A[0].set_ylabel("Added warnings caught (%)"); f.supxlabel("Factor by which the score has risen after 14 days", fontsize=8, y=-.06); h, l = A[0].get_legend_handles_labels(); f.legend(h[::-1], l[::-1], loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.17)); save(f, "injected")
q = d[d.f > 1]; m = q.groupby(["farm", "policy"]).recall.mean(); per = q.pivot_table(index=["farm", "det"], columns="policy", values="recall")
for fm, s in KEY.items():
    for p, k in (("account", "A"), ("ticket", "T"), ("rolling", "R"), ("naive", "N"), ("random", "Z")): M[f"Inj{s}{k}"] = f"{100*m[fm, p]:.0f}"
    g = 100 * (per.loc[fm].account - per.loc[fm].ticket); M[f"Gain{s}"] = f"{g.min():+.0f} to {g.max():+.0f}".replace("-", "$-$"); print(fm, (per.loc[fm].account > per.loc[fm]["rolling"]).to_dict())
w = d[d.policy == "account"]; s = (w.p < .05).groupby([w.farm, w.f]).mean(); print(s.unstack()); M["Null"] = f"{int((w[w.f == 1].p < .05).sum())} of {len(w[w.f == 1])}"
for fk, k in ((1.1, "Low"), (1.25, "Mid"), (1.5, "High"), (2., "Top")): z = w[w.f == fk]; M["Pow" + k] = f"{int((z.p < .05).sum())} of {len(z)}"

# Ablation
b = rd("abl_*.csv"); o_ = b[b.farm != "penmanshiel"].reset_index(drop=True); v1 = pd.concat(pd.read_csv(x) for x in sorted(glob.glob("results/abl_v1/abl_*.csv"))).reset_index(drop=True); assert np.allclose(o_.recall, v1.recall) and len(o_) == len(v1) == 600 and len(b) == 800
W = "weekly threshold, same evidence, eta="; N = [("account", "Inspection account"), (None, "\\quad spending at once (no price)"), ("account, no fleet median", "\\quad without the fleet median"), (W + "0.3", "Weekly threshold, same evidence, $\\eta=0.3$"), (W + "1.0", "Weekly threshold, same evidence, $\\eta=1$")]; R = []
for p, n in N:
    z = b[b.policy == p] if p else d[d.policy == "naive"]; y = z[z.f > 1].groupby("farm").recall.mean(); e = z.groupby("farm").excess.max(); u = z.groupby("farm").worst3m.max(); R.append(n + " & " + " & ".join(f"{100*y[k]:.0f}" for k in FARMS) + " & " + " & ".join(f"{u[k]:.2f}" for k in FARMS) + " & " + " & ".join(f"{e[k]:.1f}" for k in FARMS) + r" \\")
tab("ablation", R)

# Limitation tests and working conditions
CI = lambda x: f"[{x[0]:+.1f}, {x[1]:+.1f}]".replace("-", "$-$"); R = []; sg = lambda v: f"{v:+.1f}".replace("-", "$-$")
def boot(z, o, g):
    T = z.groupby(["turbine", "policy"]).hit.agg(["sum", "size"]).unstack(); a, c = T["sum"], T["size"]; I = g.integers(0, len(T), (4000, len(T))); f = lambda i: 100 * (a.account.to_numpy()[i].sum(-1) / c.account.to_numpy()[i].sum(-1) - a[o].to_numpy()[i].sum(-1) / c[o].to_numpy()[i].sum(-1)); return f(np.arange(len(T))), np.quantile(f(I), [.025, .975])
hb, hs = rd("robhit_boot_*.csv"), rd("robhit_sensor_*.csv")
for lab, z, fm in [("Added to the score", hb[hb.farm == q], q) for q in FARMS] + [("Added to a sensor", hs, "penmanshiel")]:
    m = 100 * z.groupby("policy").hit.mean(); g = np.random.default_rng(0); c = [boot(z, o, g) for o in ("ticket", "rolling", "weekly")]
    R.append(f"{lab if fm == 'penmanshiel' else ''} & {FN[fm]} & {m.account:.0f} & " + " & ".join(f"{sg(x)} {CI(y)}" for x, y in c) + r" \\" + (r"\midrule" if fm == "edp" else ""))
tab("gain", R)
sh, dr, sz, op = rd("rob_shapes_*.csv"), rd("rob_drift_*.csv"), rd("rob_size_*.csv"), rd("ops_*.csv")
f, A = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=.28)); ax = A[0]; X = np.arange(4)
for (p, n, c, mk) in P3:
    y = [dr[(dr.farm == q) & (dr.policy == p)].groupby("drift").worst3m.mean() for q in FARMS]; dx = dict(account=-.22, ticket=0, rolling=.22)[p]
    for x, v in zip(X, y): ax.plot([x + dx] * 2, [v["none"], v["shared"]], color=c, lw=1.6)
    ax.scatter(X + dx, [v["none"] for v in y], s=20, fc="white", ec=c, marker=mk, lw=1.2, zorder=3); ax.scatter(X + dx, [v["shared"] for v in y], s=20, color=c, marker=mk, zorder=4, label=n)
ax.axhline(1, color=INK, lw=1); ax.set_xticks(X, ["Penmanshiel", "Hill of Towie", "Kelmarsh", "EDP"], fontsize=6.8); ax.set_ylim(0, 4); ax.grid(axis="x", visible=False); ax.set_ylabel("Busiest 3 months (× budget)"); ax.set_title("(a) Fleet-wide score drift")
ax = A[1]; z = sz[sz.rel].groupby("size").recall.agg(["mean", "std"]); y0 = sz[~sz.rel].groupby("size").recall.mean(); ax.plot(z.index, 100 * z["mean"], color=C[0], marker="o", ms=5, mec="white", mew=.7); ax.plot(y0.index, 100 * y0, color=MUTE, marker="o", ms=5, mec="white", mew=.7, ls=(0, (4, 3))); ax.text(21, 100 * z["mean"].iloc[-1] + 2.5, "with fleet median", ha="right", color=INK, fontsize=7); ax.text(21, 100 * y0.iloc[-1] - 7, "without", ha="right", color=INK, fontsize=7); ax.set_ylim(40, 100); ax.set_xticks([4, 6, 10, 14, 21]); ax.set_xlabel("Turbines in the fleet"); ax.set_ylabel("Added warnings caught (%)"); ax.set_title("(b) Fleet size, Hill of Towie")
cs = [("none", "No limits"), ("late data", "Scores a day late"), ("weekdays", "Weekdays only"), ("wind limit", "Wind limit"), ("two visits a day", "Two visits a day"), ("all", "All limits")]
h, l = A[0].get_legend_handles_labels(); f.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.1)); save(f, "robust")
R = []
for k, n in cs:
    R.append(n + " & " + " & ".join(f"{100*w.recall.mean():.0f} & {w.load.mean():.2f} & {w.worst3m.mean():.2f} & {(w.inspections.sum()/(w.recall*w.nw).sum()):.1f}" for w in [op[(op.farm == q) & (op.case == k)].assign(nw=dict(penmanshiel=84, kelmarsh=72)[q]) for q in ("penmanshiel", "kelmarsh")]) + r" \\")
tab("ops", R); R = []
for k, n in (("step", "Sudden"), ("late", "Last 5 days only"), ("intermittent", "On and off")): v = 100 * sh[sh["shape"] == k].pivot_table(index="farm", columns="policy", values="recall"); R.append(n + " & " + " & ".join(" & ".join(f"{v.loc[q, p]:.0f}" for p in ("account", "ticket", "rolling")) for q in FARMS) + r" \\")
tab("shapes", R)
z = op[(op.farm == "penmanshiel") & (op.case == "all")]; rv = d[(d.farm == "penmanshiel") & (d.policy == "random")].recall.mean(); k = a[a.farm == "penmanshiel"]
M.update(AccRuns=len(a), VisAll=f"{z.inspections.sum()/(z.recall*84).sum():.0f}", VisRnd=f"{z.inspections.mean()/(rv*84):.0f}", VisReal=f"{k.inspections.sum()/k.detected.sum():.0f}", VisRealRnd=f"{(k.inspections/(k.random*k.n)).mean():.0f}")
e = pd.read_csv("results/example_plan_penmanshiel.csv"); mo = pd.to_datetime(e.day).dt.to_period("M").value_counts(); tv = e.turbine.value_counts(); M.update(PlanN=len(e), PlanLo=mo.min(), PlanHi=mo.max(), PlanTop=tv.iloc[0], PlanTopT=tv.index[0])
tab("plan", [f"{pd.Timestamp(q.day).strftime('%a %d %b %Y')} & {q.turbine} & {q.above_fleet:.1f} & {q.above_own_baseline:.1f} & {q.balance_left:.1f}" + r" \\" for q in e.head(8).itertuples()])

# Learning from visits
lt, lr = rd("learn_test_*.csv"), rd("learn_real_*.csv"); assert len(lr) == 40 and (lt.excess <= lt.C + 1e-6).all() and (lr.excess <= lr.C + 1e-6).all(); u = lt[(lt.test == "score") & (lt.f > 1)]; R = []
def two(w, c, k=100, q=0): g = w.groupby("rule")[c].mean(); return f"{k*g['none']:.{q}f} & {k*g['ref-90']:.{q}f}"
for fm in FARMS: a_, b_ = lr[lr.farm == fm].assign(rec=lambda x: x.detected / x.n), u[u.farm == fm]; R.append(f"{FN[fm]} & " + " & ".join([two(a_, "top"), two(b_, "recall"), two(b_, "late"), two(a_, "worst3m", 1, 2), two(a_, "rec")]) + f" & {100*a_.random.mean():.0f}" + r" \\")
tab("learn", R); z = lt[(lt.test == "limits") & (lt.farm == "penmanshiel")]; z = z[z.rule == "ref-90"]; k = lr[(lr.farm == "penmanshiel") & (lr.rule == "ref-90")]
M.update(LrnBusy=f"{max(lt.worst3m.max(), lr.worst3m.max()):.2f}", LrnVis=f"{z.inspections.sum()/(z.recall*84).sum():.0f}", LrnReal=f"{k.inspections.sum()/k.detected.sum():.0f}")
fs = pd.read_csv("results/fair_summary.csv").set_index(["test", "farm", "minus"]); R = []
for t, lab, F in (("score", "Added to the score", FARMS), ("sensor", "Added to a sensor", ["penmanshiel"])):
    for fm in F: R.append(f"{lab if fm == 'penmanshiel' else ''} & {FN[fm]} & " + " & ".join(f"{sg(q.diff_)} {CI((q.lo, q.hi))}" for q in (fs.loc[(t, fm, o)].rename({"diff": "diff_"}) for o in ("account", "ticket", "rolling", "weekly+rule"))) + r" \\" + (r"\midrule" if fm == "edp" else ""))
tab("fair", R)

# Fixed quotas and rotation
qt = pd.read_csv("results/quotasum_table.csv"); qt = qt[qt.test == "added"].set_index(["ev", "farm", "policy"]); qd = pd.read_csv("results/quotasum_diff.csv").rename(columns={"diff": "diff_"}); qd = qd[qd.test == "added"].set_index(["ev", "farm", "minus"]); R = []; PQ = ["account", "weekly quota", "monthly quota", "at once", "rotation"]
for ev, lab in (("detectors", "Five detectors, mean"), ("sensor", "Evidence per sensor")):
    R.append(rf"\multicolumn{{10}}{{l}}{{\emph{{{lab}}}}}\\")
    for fm in FARMS: R.append(f"{FN[fm]} & " + " & ".join(f"{100 * qt.recall[ev, fm, p]:.0f}" for p in PQ) + " & " + " & ".join(f"{sg(q.diff_)} {CI((q.lo, q.hi))}" for q in (qd.loc[(ev, fm, p)] for p in ("weekly quota", "at once"))) + " & " + " & ".join(f"{qt.worst3m[ev, fm, p]:.2f}" for p in ("account", "weekly quota")) + r" \\" + (r"\midrule" if ev == "detectors" and fm == "edp" else ""))
tab("quota", R)

# Evidence per sensor
se, sf, sr, sh_ = rd("sensors_test_*.csv"), rd("sensors_fair_*.csv"), rd("sensors_real_*.csv"), pd.read_csv("results/sensorshit_penmanshiel.csv"); assert (se.excess <= se.C + 1e-6).all() and (sr.excess <= sr.C + 1e-6).all() and se.farm.nunique() == sf.farm.nunique() == 4; R = []
u, v, al = se[se.test == "sensor"].groupby("farm"), sf.groupby(["policy", "farm"]), sr[sr.group == "all"].set_index("farm"); rc, bz = 100 * v.recall.mean(), v.worst3m.max()
assert np.allclose(rc["account+rule"], 100 * u.recall.mean())
for fm in FARMS: R.append(f"{FN[fm]} & {rc['account+rule', fm]:.0f} & {rc['weekly+rule', fm]:.0f} & {rc['account, no rule', fm]:.0f} & {100*u.random.mean()[fm]:.0f} & {100*u.named.mean()[fm]:.0f} & {bz['account+rule', fm]:.2f} & {bz['weekly+rule', fm]:.2f} & {al.caught[fm]} of {al.n[fm]} & {al.random[fm]:.1f} & {al.p[fm]:.2f}" + r" \\")
M["SenLateP"] = f"{100*se[(se.test == 'sensor') & (se.farm == 'penmanshiel')].late.mean():.0f}"; _l = rd("learn_test_*.csv"); M["DetLateP"] = f"{100*_l[(_l.test == 'sensor') & (_l.farm == 'penmanshiel') & (_l.rule != 'none')].late.mean():.0f}"
tab("sensors", R); L_ = se[se.test == "limits"].groupby("farm").recall.mean() * 100; M.update(SenBusy=f"{max(se.worst3m.max(), sr.worst3m.max()):.2f}", SenLimP=f"{L_['penmanshiel']:.0f}", SenLimK=f"{L_['kelmarsh']:.0f}")
o = rd("fairhit_penmanshiel_*.csv"); o = o[(o.test == "sensor") & (o.policy == "account+rule")]; J = ["rep", "f", "warning", "turbine"]; z = sh_.set_index(J).hit.to_frame("new").join(o.pivot_table(index=J, columns="det", values="hit"), how="outer"); assert z.notna().all().all() and len(z) == 504; D_ = list(z.columns[1:]); z["mean"] = z[D_].mean(axis=1)
g = z.groupby("turbine"); s_, c_ = g.sum(), g.size().to_numpy(); I = np.random.default_rng(0).integers(0, len(s_), (4000, len(s_))); best = z[D_].mean().idxmax()
for b_, k in (("mean", "Mean"), (best, "Best")): h_ = lambda i: 100 * (s_.new.to_numpy()[i] - s_[b_].to_numpy()[i]).sum(-1) / c_[i].sum(-1); q = np.quantile(h_(I), [.025, .975]); M.update({f"SenG{k}": f"{h_(np.arange(len(s_))):.1f}", f"SenG{k}Lo": f"{q[0]:.1f}", f"SenG{k}Hi": f"{q[1]:.1f}", f"Sen{k}": f"{100*z[b_].mean():.0f}"})
for fm, k in KEY.items(): M.update({f"Sen{k}": f"{rc['account+rule', fm]:.0f}", f"SenN{k}": f"{100*u.named.mean()[fm]:.0f}"})
f, A = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=.3)); ax = A[0]; w = z.groupby("f").mean() * 100; X = np.arange(3); rn = 100 * u.random.mean()["penmanshiel"]
ax.fill_between(X, w[D_].min(axis=1), w[D_].max(axis=1), color=C[1], alpha=.18, lw=0); ax.plot(X, w["mean"], color=C[1], lw=2, marker="^", ms=6, mec="white", mew=.8, label="Five detectors: mean and range"); ax.plot(X, w.new, color=C[0], lw=2, marker="o", ms=6, mec="white", mew=.8, label="Evidence per sensor"); ax.axhline(rn, color=MUTE, lw=1.2, ls=(0, (4, 3)), label="Random inspection")
ax.set_xticks(X, ["3 °C", "6 °C", "10 °C"]); ax.set_xlabel("Rise of one sensor over 14 days"); ax.set_ylabel("Warnings caught (%)"); ax.set_ylim(0, 100); ax.set_title("(a) Penmanshiel, same warnings"); h, l = ax.get_legend_handles_labels(); ax.legend([h[1], h[0], h[2]], [l[1], l[0], l[2]], loc="upper left", fontsize=7)
ax = A[1]; mk = dict(penmanshiel="o", towie="s", kelmarsh="^", edp="D")
for fm in FARMS:
    for q, c in (("weekly+rule", C[1]), ("account+rule", C[0])): ax.scatter(bz[q, fm], rc[q, fm], s=36, color=c, marker=mk[fm], ec="white", lw=.8, zorder=3)
    ax.plot([bz["account+rule", fm], bz["weekly+rule", fm]], [rc["account+rule", fm], rc["weekly+rule", fm]], color="#9c9c9c", lw=.8); ax.text(bz["account+rule", fm] - .04, rc["account+rule", fm], FN[fm], ha="right", va="center", fontsize=7, color=INK)
ax.axvline(4 / 3, color=INK, lw=1, ls=(0, (4, 3))); ax.text(4 / 3 + .02, 4, "4/3: planning limit", fontsize=7, color=INK); ax.set_xlim(.75, 2.3); ax.set_ylim(0, 100); ax.set_xlabel("Busiest 3 months (× budget)"); ax.set_title("(b) Same evidence, two ways to spend"); ax.text(1.27, 92, "Account", ha="right", weight="bold", fontsize=7.5, color=INK); ax.text(2.0, 92, "Weekly threshold", ha="center", weight="bold", fontsize=7.5, color=INK)
save(f, "sensors"); print(w.round(1), open("paper/tab/sensors.tex").read(), best)
try: e = pd.read_csv("results/example_sensor_plan_penmanshiel.csv"); tv = e.turbine.value_counts(); M.update(SPlanN=len(e), SPlanTop=tv.iloc[0]); tab("splan", [f"{pd.Timestamp(q.day).strftime('%a %d %b %Y')} & {q.turbine} & {q.look_at.replace(' (°C)', '')} & {q.above_own_and_fleet:.1f} & {q.balance_left:.1f}" + r" \\" for q in e.head(8).itertuples()])
except FileNotFoundError: print("no example yet")
M["VisZ"] = M["InjPZ"]
open("paper/numbers2.tex", "w", newline="\n").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())); print(open("paper/numbers2.tex").read())
for n in ("real", "ablation", "gain", "ops", "shapes", "learn", "fair"): print(open(f"paper/tab/{n}.tex").read())
