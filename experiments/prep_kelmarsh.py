"""Kelmarsh year zip -> parquet of 10-min means + all status events.  python -m experiments.prep_kelmarsh ROOT YEAR"""
import sys, glob, re, zipfile, io, pandas as pd
from concurrent.futures import ProcessPoolExecutor
DRV = ["Nacelle ambient temperature (°C)", "Nacelle temperature (°C)", "Wind speed (m/s)", "Gearbox speed (RPM)", "Power (kW)", "Blade angle (pitch position) A (°)"]
TMP = ["Front bearing temperature (°C)", "Rear bearing temperature (°C)", "Stator temperature 1 (°C)", "Transformer temperature (°C)", "Gear oil inlet temperature (°C)",
       "Generator bearing rear temperature (°C)", "Generator bearing front temperature (°C)", "Gear oil temperature (°C)", "Rotor bearing temp (°C)", "Transformer cell temperature (°C)",
       "Temperature motor axis 1 (°C)", "Temperature motor axis 2 (°C)", "Temperature motor axis 3 (°C)", "Temp. top box (°C)", "Hub temperature (°C)"]

def rd(z, n, key, want):
    raw = z.read(n).decode("utf8", "replace"); pos = 0
    for l in raw.splitlines()[:40]:
        if key in l: break
        pos += len(l) + (2 if raw[pos + len(l):pos + len(l) + 2] == "\r\n" else 1)
    d = pd.read_csv(io.StringIO(raw[pos:]), low_memory=False); d.columns = [c.lstrip("# ").strip() for c in d.columns]; return d[[c for c in want if c in d.columns]] if want else d

def signals(z, n):
    """Stream one turbine file: needed columns only, rows on the 10-min grid. Returns frame and row counts."""
    with z.open(n) as f: k = next(i for i, l in enumerate(f) if b"Date and time" in l)
    want = set(["Date and time"] + DRV + TMP); C, tot, off, blank = [], 0, 0, 0
    with z.open(n) as f:
        for c in pd.read_csv(f, skiprows=k, usecols=lambda x: x.lstrip("# ").strip() in want, chunksize=50000, low_memory=False):
            c.columns = [x.lstrip("# ").strip() for x in c.columns]; t = pd.to_datetime(c.pop("Date and time"), errors="coerce"); c = c.apply(pd.to_numeric, errors="coerce").astype("float32")
            g = (t.notna() & (t == t.dt.floor("10min"))).to_numpy(); e = c.isna().all(axis=1).to_numpy(); tot += len(c); off += int((~g).sum()); blank += int((g & e).sum()); c["t"] = t; C.append(c[g & ~e])   # blank rows go first: they must never shadow a reading
    d = pd.concat(C); u = d.drop_duplicates(); conf = int(u.t.duplicated().sum())
    if conf: raise SystemExit(f"{n}: {conf} timestamps with two different readings")
    return d.drop_duplicates("t"), dict(rows=tot, off_grid=off, blank=blank, repeated=len(d) - len(u), conflicting=conf)

def one(a):
    f, n = a; i = int(re.search(r"Kelmarsh_(\d)_", n.rsplit("/", 1)[-1]).group(1)) - 1
    with zipfile.ZipFile(f) as z:
        if "Turbine_Data" in n:
            d, info = signals(z, n); print(n[:30], info, flush=True); d["i"] = i; return "x", d.set_index(["i", "t"])
        d = rd(z, n, "Timestamp start", None); d["i"] = i; return "s", d[["i", "Timestamp start", "Timestamp end", "Status", "Code", "Message", "IEC category"]].astype(str)

if __name__ == "__main__":
    root, y = sys.argv[1:3]; suf = "_chk" if sys.argv[3:] == ["check"] else ""; f = glob.glob(f"{root}/data/raw/kelmarsh/Kelmarsh_SCADA_{y}_*.zip")[0]
    with zipfile.ZipFile(f) as z: N = [n for n in z.namelist() if re.search(r"(Turbine_Data|Status)_Kelmarsh_\d_", n)]
    with ProcessPoolExecutor(3) as ex: r = list(ex.map(one, [(f, n) for n in N]))
    x = pd.concat([d for k, d in r if k == "x"]); s = pd.concat([d for k, d in r if k == "s"])
    x.to_parquet(f"{root}/data/proc/kel{suf}_{y}.parquet"); s.to_parquet(f"{root}/data/proc/kelstat{suf}_{y}.parquet")
    print("OK", y, x.shape, len(s), "missing:", {c[:22]: round(float(v), 2) for c, v in x.isna().mean().items() if v > .05}, "absent:", [c for c in DRV + TMP if c not in x])
    if suf:
        o = pd.read_parquet(f"{root}/data/proc/kel_{y}.parquet").dropna(how="all"); print("SAME AS BEFORE", o.sort_index().equals(x.sort_index()[o.columns]))
