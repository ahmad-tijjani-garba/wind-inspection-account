"""EDP farm for experiments.confirm: 4 turbines, failure logbook as the fault list (T09 has failures but no signals, so it is left out)."""
import numpy as np, pandas as pd
TURB = ["T01", "T06", "T07", "T11"]
DRV = ["Amb_Temp_Avg", "Nac_Temp_Avg", "Amb_WindSpeed_Avg", "Gen_RPM_Avg", "Grd_Prod_Pwr_Avg", "Blds_PitchAngle_Avg"]
TMP = ["Gen_Bear_Temp_Avg", "Gen_Bear2_Temp_Avg", "Gen_Phase1_Temp_Avg", "Gen_Phase2_Temp_Avg", "Gen_Phase3_Temp_Avg", "Hyd_Oil_Temp_Avg", "Gear_Oil_Temp_Avg", "Gear_Bear_Temp_Avg",
       "HVTrafo_Phase1_Temp_Avg", "HVTrafo_Phase2_Temp_Avg", "HVTrafo_Phase3_Temp_Avg", "Grd_InverterPhase1_Temp_Avg", "Gen_SlipRing_Temp_Avg", "Cont_Top_Temp_Avg", "Cont_Hub_Temp_Avg"]

def load(root):
    idx = pd.date_range("2016-01-01", "2017-12-31 23:50", freq="10min"); D = [pd.read_parquet(f"{root}/data/proc/edp_{t}.parquet").reindex(idx) for t in TURB]
    f = pd.read_parquet(f"{root}/data/proc/edp_failures.parquet"); out = []
    for t, a in zip(f.Turbine_ID, f.Timestamp):
        if t in TURB: u = int(np.searchsorted(idx, a.floor("10min"))); out.append((TURB.index(t), u, u + 1))
    # no stop status exists: a sample without production is simply not scored; no "other long stops" are declared
    return idx, D, DRV, TMP, "Grd_Prod_Pwr_Avg", "Amb_Temp_Avg", np.zeros((4, len(idx)), bool), out, [], ("2016-01-01", "2016-07-01", "2017-01-01")
