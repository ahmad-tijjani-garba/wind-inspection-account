"""Where do long unbroken alarms fall?  python -m experiments.longruns ROOT DETECTOR   (Hill of Towie, 24/36, eta 1, latch always)"""
import sys
from experiments.followup import *
root, det = sys.argv[1:3]; S, tr, fl = setup(root, "towie", det); t0 = np.nanquantile(S[:, E.W17 * WEEK:E.W18 * WEEK], .99); X = hold(S)
for rule in ("original", "repaired"):
    A = []
    for i in range(21):
        o = single(X, tr, fl, i); r = simulate(o, Proposed(t0, BETA, 1.) if rule == "original" else Tracker(Static(t0), BETA, 1., np.inf, np.inf), 24, 36, start=E.W18)
        on = r["on"][0]; e = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
        for a, z in zip(e[::2], e[1::2]):
            if z - a >= 13 * WEEK: A.append((i + 1, round((z - a) / WEEK, 1), round(float((o.truth[0, a:z] == -1).mean()), 2), round(float(np.isfinite(S[i, a:z]).mean()), 2), round(longest(on[a:z] & (o.truth[0, a:z] != -1)) / WEEK, 1)))
    print(det, rule, "runs >= 13 weeks:", len(A), "| longest stretch outside repair (weeks):", max([x[4] for x in A], default=0)); print("   (turbine, weeks, share in repair, share with a real score, longest stretch outside repair)", A[:14])
if det == "pca":
    d = pd.concat(pd.read_csv(f) for f in glob.glob("results/f2_*_*.csv")); d = d[d.farm != "towie"]
    for o in ("rolling, same budget", "rolling, matched load"):
        w = d.pivot_table(index=["farm", "turbine", "fault", "det"], columns="policy", values="detected"); z = (w["repaired"] - w[o]).groupby(level=[0, 1, 2]).mean().reset_index(name="x"); print("Kelmarsh + EDP vs", o, len(z), [round(float(v), 3) for v in boot(z.x.to_numpy(), z.turbine.to_numpy(), z.farm.to_numpy())])
