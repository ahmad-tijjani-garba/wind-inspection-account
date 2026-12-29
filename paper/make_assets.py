"""Every figure, table and number macro of the paper, from results/*.csv.  Run in the repo root: python paper/make_assets.py"""
import glob, numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
C = ["#2a78d6", "#eb6834", "#1baf7a"]; INK, MUTE, GRID = "#191919", "#666666", "#e4e4e4"; FN = dict(towie="Hill of Towie", kelmarsh="Kelmarsh", edp="EDP"); FARMS = list(FN); DN = dict(pca="PCA", iforest="Isolation forest", lgbm="LightGBM", convae="Conv. autoencoder", maskedae="Masked autoencoder")
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
rd = lambda p: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"results/{p}"))], ignore_index=True); M = {}
def save(f, n): f.savefig(f"paper/fig/{n}.pdf", bbox_inches="tight"); f.savefig(f"paper/fig/{n}.png", dpi=170, bbox_inches="tight"); plt.close(f)
def tab(n, L): open(f"paper/tab/{n}.tex", "w", newline="\n").write("\n".join(L) + "\n")
b = .5 * 7 / 30.4375

# Fig 1: one turbine
d = pd.read_csv("results/trace_towie_iforest.csv"); T = 17; d = d[d.turbine == T]; o, r = (d[d.rule == x].reset_index() for x in ("original", "repaired")); x = pd.to_datetime(o.start)
f, A = plt.subplots(3, 1, figsize=(6.6, 3.0), sharex=True, gridspec_kw=dict(hspace=.42, height_ratios=[1.25, .8, 1.15]))
M.update(TrSlo=f"{(o.score_min/o.tau0).min():.1f}", TrShi=f"{(o.score_max/o.tau0).max():.1f}"); A[0].plot(x, o.tau / o.tau0, color=C[1], lw=1.8); A[0].plot(x, r.tau / r.tau0, color=C[0], lw=1.8); A[0].set_yscale("log"); A[0].set_ylabel("Relative\nthreshold"); A[0].set_title("(a) Alarm threshold")
A[0].annotate("EBC", (x[200], o.tau[200] / o.tau0[0]), (-8, -14), textcoords="offset points", ha="right", color=INK); A[0].annotate("TBC", (x[300], 1), (0, 9), textcoords="offset points", ha="center", color=INK)
A[1].plot(x, 100 * o.in_alarm, color=C[1], lw=1.4); A[1].plot(x, 100 * r.in_alarm, color=C[0], lw=1.4); A[1].set_ylabel("In alarm (%)"); A[1].set_title("(b) Share of assessable time in alarm, by week"); A[1].set_ylim(-4, 106)
bud = b * np.arange(1, len(x) + 1); A[2].plot(x, bud, color=MUTE, lw=1.2, ls=(0, (4, 3))); A[2].plot(x, o.events.cumsum(), color=C[1], lw=1.8); A[2].plot(x, o.tickets.cumsum(), color=C[1], lw=1.8, ls=(0, (1.2, 1.2))); A[2].plot(x, r.tickets.cumsum(), color=C[0], lw=1.8)
A[2].set_ylabel("Count"); A[2].set_title("(c) Events reported and inspections due")
for y, t, dy in ((o.tickets.sum(), "EBC: inspections due", 0), (o.events.sum(), "EBC: events reported", -6), (r.tickets.sum(), "TBC: inspections due", 9), (bud[-1], "Budget", 1)): A[2].annotate(t, (x.iloc[-1], y), (5, dy), textcoords="offset points", va="center", color=INK, fontsize=7.5)
save(f, "trace"); M.update(TrEv=f"{o.events.mean()/b:.2f}", TrTk=f"{o.tickets.mean()/b:.1f}", TrRep=f"{r.tickets.mean()/b:.2f}")

# Fig 2: latching
a, c = rd("f1_*_*.csv"), rd("f3_*_*.csv"); q = lambda z: z[(z.k == 24) & (z.m == 36) & (z.eta == 1)]; a, c = q(a), q(c); lab = ["Never", "1", "2", "3", "3.5", "7", "14", "30", "Any"]; tot = dict(towie=105, kelmarsh=30, edp=20)
def ser(fm, ru):
    A_, C_ = a[(a.farm == fm) & (a.rule == ru)], c[(c.farm == fm) & (c.rule == ru)]; g = lambda k: int(A_[A_.latch == k].locked.sum()); return [g("never"), g("up to 1 day")] + [int(C_[C_.days == v].locked.sum()) for v in (2, 3, 3.5, 7, 14, 30)] + [g("always")]
f, ax = plt.subplots(figsize=(6.2, 2.2)); L = {}
for fm, col, mk in zip(FARMS, ("#4a3aa7", "#d55181", "#8a6d00"), "osD"):                    # not blue, orange or green, which stand for policies elsewhere
    L[fm] = ser(fm, "original"); y = [100 * v / tot[fm] for v in L[fm]]; ax.plot(range(9), y, color=col, lw=1.8, marker=mk, ms=5.5, mec="white", mew=.8, clip_on=False, zorder=4); ax.annotate(f"{FN[fm]} (of {tot[fm]})", (8, y[-1]), (9, 0 if fm != "edp" else 1), textcoords="offset points", va="center", color=INK); assert sum(ser(fm, "repaired")) == 0
ax.set_xticks(range(9), lab); ax.set_xlabel("Longest stop an alarm survives (days)"); ax.set_ylabel("Cases in permanent alarm (%)"); ax.set_ylim(-1, 25); save(f, "latching")
tab("latching", [f"{FN[k]} (of {tot[k]}) & " + " & ".join(map(str, L[k])) + r" \\" for k in FARMS])

# Table: published counter
F4 = rd("f4_*.csv"); z = F4[(F4.scope == "turbine") & (F4.eta == 1) & (F4.det != "pca")]; V = {"A default 6/12": "Package default & 6 / 12", "B CARE 72/78": "CARE threshold & 72 / 78", "C release 72/1000": "CARE threshold, slow to clear & 72 / 1000", "D idle clears 6/12": "Default, idle time clears alarm & 6 / 12"}; R = []
for v, n in V.items():
    s = [n]
    for fm in FARMS: w = z[(z.variant == v) & (z.farm == fm) & (z.rule == "original")].groupby("seed").locked.sum(); s.append(" / ".join(map(str, w)) if len(w) else "--")
    R.append(" & ".join(s) + r" \\")
tab("counter", R); assert F4[F4.rule == "repaired"].locked.sum() == 0
M.update(CounterCombos=int((F4.rule == "repaired").sum())); w = F4[(F4.rule == "repaired") & (F4.eta == 1)].tickets_x; M.update(CounterLo=f"{w.min():.2f}", CounterHi=f"{w.max():.2f}")
w = F4[(F4.rule == "original") & (F4.eta == 1) & (F4.scope == "turbine") & (F4.variant.str[0] == "D")].tickets_x; M.update(IdleLo=f"{w.min():.2f}", IdleHi=f"{w.max():.2f}")
for u, n in ((rd("f1_*_*.csv"), "MapCombos"), (rd("f3_*_*.csv"), "LatchCombos")): M[n] = int((u.rule == "repaired").sum()); assert u[u.rule == "repaired"].locked.sum() == 0

# Table: pausing the event controller while a turbine is down
F5 = rd("f5_*.csv"); assert len(F5.groupby(["farm", "det", "seed"])) == 39; R = []
for v, n in (("A", "Package default"), ("B", "CARE threshold"), ("C", "Slow to clear")):
    for i, (md, t) in enumerate((("plain", "every week"), ("freeze", "paused when down"), ("prorated", "budget pro rata"))):
        z = F5[(F5.variant == v) & (F5["mode"] == md)]; w = z[z.farm != "edp"].tickets_x
        R.append((n if i == 0 else "") + f" & {t} & " + " & ".join(" / ".join(map(str, z[(z.farm == fm) & (z.det != "pca")].groupby("seed").locked.sum())) for fm in FARMS) + f" & {w.min():.1f}--{w.max():.1f}" + r" \\" + (r"\midrule" if i == 2 and v != "C" else ""))
tab("freeze", R); w = F5[(F5.variant == "A") & (F5["mode"] == "freeze") & (F5.farm != "edp")]; M.update(FrzLo=f"{w.tickets_x.min():.2f}", FrzHi=f"{w.tickets_x.max():.2f}"); assert w.locked.sum() == 0; w = F5[(F5.variant == "A") & (F5["mode"] == "prorated") & (F5.farm != "edp")]; M.update(FrzPLo=f"{w.tickets_x.min():.2f}", FrzPHi=f"{w.tickets_x.max():.2f}"); assert w.locked.sum() == 0

# Table: repair clears alarm and persistence
u = rd("f1_*_*.csv"); u = u[u.rule == "original"]; R = []
for lt, n in (("never", "Never"), ("up to 1 day", "Stops up to 1 day"), ("until repair", "Any stop, cleared at a repair"), ("always", "Any stop")):
    R.append(n + " & " + " & ".join(" / ".join(str(int(u[(u.farm == fm) & (u.latch == lt) & (u.k == 24) & (u.eta == e)].locked.sum())) for e in (.3, 1, 3)) for fm in FARMS) + r" \\")
tab("map", R); R = []
for k, m in ((1, 1), (12, 18), (24, 36), (72, 144)): R.append(f"{k}-of-{m} & " + " & ".join(str(int(u[(u.farm == fm) & (u.latch == "always") & (u.k == k) & (u.eta == 1)].locked.sum())) for fm in FARMS) + r" \\")
tab("persist", R)

# Fig 3 and table: load
D = rd("seed_load_*.csv"); PN = [("static", "Fixed threshold"), ("rolling", "RRC"), ("rolling, matched load", "RRC, matched load"), ("repaired", "TBC")]; R = []
f, A = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True, sharex=True, gridspec_kw=dict(wspace=.1))
for ax, fm in zip(A, FARMS):
    for i, (p, n) in enumerate(PN):
        w = D[(D.farm == fm) & (D.policy == p)]; j = np.linspace(-.1, .1, len(w)); assert len(w) == 13
        ax.scatter(w.tickets_x, 3 - i + .17 + j, s=17, color=C[0], ec="white", lw=.4, zorder=3, label="Mean over the test period" if i == 0 else None); ax.scatter(w.worst3m_x, 3 - i - .17 + j, s=17, marker="D", color=C[1], ec="white", lw=.4, zorder=3, label="Worst three months" if i == 0 else None)
    ax.axvline(1, color=INK, lw=1); ax.set_xscale("log"); ax.set_xticks([.25, .5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"]); ax.minorticks_off(); ax.set_title(FN[fm]); ax.set_ylim(-.5, 3.5); ax.set_yticks(range(4), [n for _, n in PN][::-1]); ax.grid(axis="y", visible=False)
A[1].set_xlabel("False tickets (multiples of the budget)"); f.legend(*A[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.09)); save(f, "load")
for fm in FARMS:
    for i, (p, n) in enumerate(PN):
        w = D[(D.farm == fm) & (D.policy == p)]; R.append((FN[fm] if i == 0 else "") + f" & {n} & {w.tickets_x.min():.2f}--{w.tickets_x.max():.2f} & {w.worst3m_x.mean():.1f} ({w.worst3m_x.min():.1f}--{w.worst3m_x.max():.1f}) & {100*(w.detected/w.n).mean():.0f} & {100*w.chance.mean():.0f} & {w.p.min():.3f}" + r" \\" + (r"\midrule" if i == 3 and fm != "edp" else ""))
tab("load", R)

# Fig 4: recall against chance
f, A = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True, sharex=True, gridspec_kw=dict(wspace=.1))
for ax, fm in zip(A, FARMS):
    ax.plot([0, 100], [0, 100], color=INK, lw=1)
    for (p, n), col, mk in zip([PN[0], PN[1], PN[3]], [C[2], C[1], C[0]], "^so"): w = D[(D.farm == fm) & (D.policy == p)]; ax.scatter(100 * w.chance, 100 * w.detected / w.n, s=26, color=col, marker=mk, ec="white", lw=.5, zorder=3, label=n)
    ax.set_title(f"{FN[fm]} ({int(w.n.iloc[0])} faults)"); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xticks([0, 25, 50, 75]); ax.set_aspect("equal")
A[0].text(66, 58, "chance", color=MUTE, rotation=45, fontsize=7.5, ha="center", va="center"); A[0].set_ylabel("Faults caught (%)"); A[1].set_xlabel("Caught by chance at the same alarm load (%)"); f.legend(*A[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.07)); save(f, "chance")
w = D[(D.farm == "towie") & (D.det == "lgbm") & (D.seed == 0) & (D.policy == "static")].iloc[0]; M.update(LgbmRec=f"{100*w.detected/w.n:.0f}", LgbmCh=f"{100*w.chance:.0f}", LgbmLoad=f"{w.tickets_x:.1f}")
w = D[D.policy == "repaired"]; M.update(RepRuns=len(w), RepLo=f"{w.tickets_x.min():.2f}", RepHi=f"{w.tickets_x.max():.2f}", RepPmin=f"{w.p.min():.3f}", RepPlow=int((w.p <= .05).sum()))

# Seeds, 3.5-day latching
l = rd("seed_lock_*.csv"); l = l[(l.latch == "3.5 days") & (l.det != "pca")]; s = l[l.rule == "original"].groupby(["farm", "seed"]).locked.sum(); assert l[l.rule == "repaired"].locked.sum() == 0
M.update(SeedT=" / ".join(map(str, s["towie"])), SeedK=" / ".join(map(str, s["kelmarsh"])), SeedE=" / ".join(map(str, s["edp"])))

# Matched-load recall differences, whole-turbine bootstrap
from experiments.followup import boot
q = rd("seed_faults_*.csv"); w = q.pivot_table(index=["farm", "turbine", "fault", "det", "seed"], columns="policy", values="detected"); g = (w["repaired"] - w["rolling, matched load"]).groupby(level=[0, 1, 2, 3]).mean().groupby(level=[0, 1, 2]).mean().reset_index(name="x")
for n, m in (("DiffT", g.farm == "towie"), ("DiffK", g.farm == "kelmarsh"), ("DiffKE", g.farm != "towie")): v = [100 * float(t) for t in boot(g.x[m].to_numpy(), g.turbine[m].to_numpy(), g.farm[m].to_numpy())]; M[n] = f"${v[0]:+.1f}$ points (95\\,\\% interval ${v[1]:+.1f}$ to ${v[2]:+.1f}$)"

# Kelmarsh event log
p = pd.read_csv("results/alarmlog_pauses.csv"); p = p[(p.status == "Warning") & p.before.astype(bool)]; M.update(LogOpen=len(p), LogStill=int(p.after.astype(bool).sum()), LogMax=f"{p[p.after.astype(bool)].pause_days.max():.1f}")
# CARE transfer
t = pd.read_csv("results/care_transfer.csv"); print(t.policy.unique()); print(t[t.farm == "C"][["det", "policy", "tickets_x"]].to_string())
open("paper/numbers.tex", "w", newline="\n").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())); print(open("paper/numbers.tex").read())
for n in ("latching", "counter", "freeze", "map", "persist", "load"): print(n); print(open(f"paper/tab/{n}.tex").read())
