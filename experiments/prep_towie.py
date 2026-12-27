"""Reduce one Hill of Towie year zip to the needed 10-min means.  python -m experiments.prep_towie ROOT YEAR"""
import sys, zipfile, pandas as pd
from concurrent.futures import ProcessPoolExecutor
TEMPS = "GenBeGTm GenBeRTm GeOilTmp HSGenTmp HSRotTmp IMSGenTm IMSRotTm MainBTmp HydOilTm Gen1U1Tm Gen1V1Tm Gen1W1Tm TraOilTF ConvWTmp ReacUTmp".split()
DRIVERS = "AmbieTmp NacelTmp PrWindSp GenRpm ActPower PitcPosA".split()
TABLES = {"tblSCTurTemp": TEMPS + DRIVERS[:2], "tblSCTurbine": ["PrWindSp", "GenRpm", "PitcPosA"], "tblSCTurGrid": ["ActPower"]}

def month(a):
    root, y, m = a; out = []
    with zipfile.ZipFile(f"{root}/data/raw/towie/{y}.zip") as z:
        names = {n.rsplit("/", 1)[-1]: n for n in z.namelist()}
        for t, cols in TABLES.items():
            f = f"{t}_{y}_{m:02d}.csv"
            if f not in names: return None
            want = {f"wtc_{c}_mean": c for c in cols}
            with z.open(names[f]) as h:
                d = pd.read_csv(h, usecols=lambda c: c in want or c in ("TimeStamp", "StationId"))
            d["t"] = pd.to_datetime(d.pop("TimeStamp"), format="ISO8601"); d["i"] = d.pop("StationId") - 2304510
            out.append(d.rename(columns=want).drop_duplicates(["i", "t"]).set_index(["i", "t"]).astype("float32"))
    return pd.concat(out, axis=1)

if __name__ == "__main__":
    root, y = sys.argv[1], int(sys.argv[2])
    with ProcessPoolExecutor(4) as ex: p = [x for x in ex.map(month, [(root, y, m) for m in range(1, 13)]) if x is not None]
    d = pd.concat(p); d = d[~d.index.duplicated()]; d.to_parquet(f"{root}/data/proc/towie_{y}.parquet")
    print("OK", y, d.shape, d.isna().mean().round(3).to_dict())
