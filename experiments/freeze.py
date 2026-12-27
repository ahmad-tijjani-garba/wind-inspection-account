"""F5 of PROTOCOL_CONFIRM.md.  python -m experiments.freeze ROOT FARM DETECTOR[_sK]  |  python -m experiments.freeze sum"""
from experiments.counter import *

class Gated(Proposed):
    """Original rule with a weekly weight on the budget (prorated) or on the whole update (freeze)."""
    def __init__(s, tau, share, mode): super().__init__(tau, BETA, 1.); s.share, s.mode = share, mode
    def update(s, w, events, **k):
        a = s.share[w]
        if s.mode == "freeze" and a == 0: return
        s.tau *= np.exp(s.eta * (events - s.b * (a if s.mode == "prorated" else 1.)))

def main(root, farm, det):
    S, tr, fl = setup(root, farm, det); t0 = np.nanquantile(S[:, E.W17 * WEEK:E.W18 * WEEK], .99); L = (26 if farm == "edp" else 52) * WEEK; N = np.isfinite(S); base, _, sd = det.partition("_s"); out = []
    for v, (thr, cm) in {"A": (6, 12), "B": (72, 78), "C": (72, 1000)}.items():
        for mode in ("plain", "freeze", "prorated"):
            lk, ev, tk, sh = [], [], [], []
            for i in range(len(S)):
                o = single(S, tr, fl, i); W = o.weeks; share = (N[i] & (o.truth[0] == 0))[:W * WEEK].reshape(W, WEEK).mean(1)
                r = simulate(o, Gated(t0, share, mode), 0, 0, start=E.W18, counter=(thr, cm, N[i:i + 1].astype(np.uint8)))
                lk.append(r["on"][0, -L:][o.truth[0, -L:] == 0].mean() > .9); ev.append(r["events"].mean() / b); tk.append(r["tickets"].mean() / b); sh.append(share[E.W18:].mean())
            out.append(dict(farm=farm, det=base, seed=int(sd or 0), variant=v, mode=mode, turbines=len(S), locked=int(sum(lk)), events_x=np.mean(ev), tickets_x=np.mean(tk), tickets_max=max(tk), share=np.mean(sh)))
    d = pd.DataFrame(out); o = pd.read_csv(f"results/f4_{farm}_{base}_{int(sd or 0)}.csv"); o = o[(o.scope == "turbine") & (o.eta == 1) & (o.rule == "original")]; o = o.set_index(o.variant.str[0])
    for v in "ABC": assert o.loc[v, "locked"] == d[(d.variant == v) & (d["mode"] == "plain")].locked.iloc[0]          # reproduces F4
    d.to_csv(f"results/f5_{farm}_{base}_{int(sd or 0)}.csv", index=False); print("ALLDONE", farm, det)

def summary():
    d = pd.concat(pd.read_csv(f) for f in glob.glob("results/f5_*.csv")); assert len(d.groupby(["farm", "det", "seed"])) == 39
    print(d[d.det != "pca"].pivot_table(index=["farm", "variant"], columns=["mode", "seed"], values="locked", aggfunc="sum").to_string()); print(d[d.det == "pca"].pivot_table(index=["farm", "variant"], columns="mode", values="locked").to_string())
    print(d.groupby(["farm", "variant", "mode"]).agg(ev=("events_x", "mean"), tk_lo=("tickets_x", "min"), tk=("tickets_x", "mean"), tk_hi=("tickets_x", "max"), turb_max=("tickets_max", "max"), share=("share", "mean")).round(2).to_string())

if __name__ == "__main__": summary() if sys.argv[1] == "sum" else main(*sys.argv[1:4])
