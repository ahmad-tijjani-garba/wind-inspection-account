"""Baseline day-to-day sd (deg C) of each sensor's gap to the fleet; EDP failures in the test period.  python -m experiments.sensor_noise ROOT"""
from experiments.sensors import *
root = sys.argv[1]; Q = pickle.load(open(f"{root}/data/proc/sensorgap_penmanshiel.pkl", "rb")); S, tr, sv, W0, *_ = frame(root, "penmanshiel", "pca"); sd = standard(Q["G"], W0, "sd")[1][:, :, 0]
print({c: float(np.median(sd[:, j]).round(2)) for j, c in enumerate(Q["ch"])}); print({f: len(pickle.load(open(f"{root}/data/proc/sensorgap_{f}.pkl", "rb"))["ch"]) for f in ("penmanshiel", "towie", "kelmarsh", "edp")})
f = pd.read_parquet(f"{root}/data/proc/edp_failures.parquet"); print(f.astype(str).to_string(max_colwidth=60)); print("ALLDONE")
