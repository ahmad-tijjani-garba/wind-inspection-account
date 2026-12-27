"""One Penmanshiel zip -> parquet, same rules as Kelmarsh.  python -m experiments.prep_penmanshiel ROOT ZIPNAME"""
import sys, re, os, zipfile, pandas as pd
from experiments.prep_kelmarsh import signals, rd, DRV, TMP
WT = [w for w in range(1, 16) if w != 3]                       # turbine index 0..13

def turbine(n): return WT.index(int(re.search(r"Penmanshiel_(\d+)_", n.rsplit("/", 1)[-1]).group(1)))

if __name__ == "__main__":
    root, f = sys.argv[1:3]; tag = re.sub(r"\W+", "_", os.path.basename(f)[:-4].replace("Penmanshiel_SCADA_", "")); X, s = [], []
    with zipfile.ZipFile(f"{root}/data/raw/penmanshiel/{os.path.basename(f)}") as z:
        for n in z.namelist():
            if not re.search(r"(Turbine_Data|Status)_Penmanshiel_\d+_", n): print("skipped", n); continue
            if "Turbine_Data" in n: d, info = signals(z, n); print(n, info, flush=True); d["i"] = turbine(n); X.append(d.set_index(["i", "t"]))
            else: d = rd(z, n, "Timestamp start", None); d["i"] = turbine(n); s.append(d[["i", "Timestamp start", "Timestamp end", "Status", "Code", "Message", "IEC category"]].astype(str))
    x, s = pd.concat(X), pd.concat(s); x.to_parquet(f"{root}/data/proc/pen_{tag}.parquet"); s.to_parquet(f"{root}/data/proc/penstat_{tag}.parquet")
    print("OK", tag, x.shape, len(s), "turbines", sorted(x.index.get_level_values(0).unique()), x.index.get_level_values(1).min(), x.index.get_level_values(1).max(), "missing:", {c[:22]: round(float(v), 2) for c, v in x.isna().mean().items() if v > .05}, "absent:", [c for c in DRV + TMP if c not in x])
