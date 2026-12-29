"""Commands behind every result, in order.  python reproduce.py ROOT [stage ...] [--run]
Without --run the commands are only printed, for example to submit them to a cluster. ROOT holds data/raw from download.py.
Stages: prep train tests sensors care messages persist quota causal stress failure scope regimes examples assets"""
import csv, os, subprocess, sys
a = [x for x in sys.argv[1:] if x != "--run"]; go = "--run" in sys.argv; root = a[0]; H = os.path.dirname(os.path.abspath(__file__))
DET = ["pca", "iforest", "lgbm", "convae", "maskedae"]; SEEDED = [f"{d}_s{k}" for d in DET[1:] for k in (1, 2)]; F3 = ["towie", "kelmarsh", "edp"]; F4 = ["penmanshiel"] + F3
pen = [r["file"].split("/")[1] for r in csv.DictReader(open(f"{H}/data/files.tsv"), delimiter="\t") if r["file"].startswith("penmanshiel")]
m = lambda x: f"python -m experiments.{x}"
S = dict(
    prep=[m(f"prep_towie {root} {y}") for y in range(2016, 2027)] + [m(f"prep_kelmarsh {root} {y}") for y in range(2016, 2025)] + [m(f"prep_penmanshiel {root} {z}") for z in pen] + [m(f"prep_edp {root} {t}") for t in ("T01", "T06", "T07", "T11")],
    train=[m(f"score_towie {root} {d}") for d in DET + SEEDED] + [m(f"confirm score {root} {f} {d}") for f in ("kelmarsh", "edp") for d in DET + SEEDED] + [m(f"confirm score {root} penmanshiel {d}") for d in DET],
    tests=[m(f"evidence {root}")] + [m(f"eval_towie {root} {d}") for d in DET]
        + [m(f"account_real real {root} {f} {d}") for f in F3 for d in DET + SEEDED] + [m(f"account_real real {root} penmanshiel {d}") for d in DET]
        + [m(f"{c} {root} {f} {d}") for c in ("account_real ablate", "robust boot", "robust shapes", "robust drift", "learn_fair") for f in F4 for d in DET] + [m(f"inject test {root} {f} {d} 3 True 1") for f in F4 for d in DET]
        + [m(f"robust {c} {root} towie {d}") for c in ("size", "settings") for d in DET] + [m(f"robust sensor {root} penmanshiel {d}") for d in DET]
        + [m(f"operations {root} {f} {d}") for f in ("kelmarsh", "penmanshiel") for d in DET] + [m(f"learn dev {root} towie {d}") for d in DET] + [m(f"learn test {root} {f} {d} ref-90") for f in F4 for d in DET] + [m("learn_fair sum")],
    sensors=[m(f"sensors cache {root} {f}") for f in F4] + [m(f"sensors dev {root}")] + [m(f"sensors {c} {root} {f} max7-sd") for c in ("test", "fair") for f in F4],
    care=[m(f"care score {root} {f} 4") for f in "ABC"] + [m(f"care eval {root}"), m(f"care_evidence dev {root}"), m(f"care_evidence test {root} 0.9 raw 7 iforest")]
        + [m(f"care_sensors cache {root} {f}") for f in "ABC"] + [m(f"care_sensors align {root}"), m(f"care_sensors dev {root}"), m(f"care_sensors test {root} both AB no"), m(f"care_sensors test {root} both C no"), m(f"care_sensors test {root} both C yes"), m(f"care_checks {root} C")],
    messages=[m(f"messages cache {root} {f}") for f in ("towie", "kelmarsh", "penmanshiel")] + [m(f"messages dev {root}"), m(f"messages dev2 {root}")] + [m(f"messages test {root} {f}") for f in ("towie", "kelmarsh", "penmanshiel")] + [m("messages sum")],
    persist=[m(f"persist det {root} {f} {d}") for f in ("towie", "kelmarsh", "penmanshiel", "edp") for d in DET] + [m(f"persist sensor {root} {f}") for f in ("towie", "kelmarsh", "penmanshiel", "edp")] + [m(f"persist message {root} {f}") for f in ("towie", "kelmarsh", "penmanshiel")] + [m("persist sum")],
    quota=[m(f"quota det {root} {f} {d}") for f in F4 for d in DET] + [m(f"quota sensor {root} {f}") for f in F4] + [m("quota sum")] + [m(f"quota phases {root} {f} {d}") for f in ("penmanshiel", "kelmarsh", "towie") for d in DET + ["sensor"]] + [m("quota days")],
    causal=[m(f"causal causal {root} {f} {d}") for f in F4 for d in DET + ["sensor"]] + [m(f"causal {c} {root} {f}") for c in ("parts", "named") for f in F4] + [m("causal sum")] + [m(f"channels {root} penmanshiel {d}") for d in ("lgbm", "maskedae")] + [m(f"channels_farms run {root} {f}") for f in F3] + [m("channels_farms sum")]
        + [m(f"fresh {c} {root}") for c in ("truth", "gap")] + [m(f"fresh score {root} {d}") for d in DET] + [m(f"fresh eval {root}"), m(f"fresh sum {root}")],
    stress=[m(f"stress {c} {root} {f}") for c in ("rules", "shapes", "power") for f in F4] + [m(f"stress later {root}"), m(f"stress stops {root}")]
        + [m(f"stress null {root} {f} {k} {c}") for c in range(5) for f in F4 for k in ("sensor", "causal", "message") if (f, k) != ("edp", "message")] + [m("stress sum")]
        + [m(f"seeds_sensor fit {root} {f} {s}") for f in F4 for s in range(3)] + [m(f"seeds_sensor credit {root}"), m(f"seeds_sensor blocks {root}"), m("seeds_sensor sum")]
        + [m(f"spread farm {root} {f}") for f in ("penmanshiel", "towie", "kelmarsh", "later")] + [m("spread sum")],
    failure=[m(f"confirm eval {root} {f} {d}") for f in ("kelmarsh", "edp", "penmanshiel") for d in DET] + [m(f"followup {c} {root} {f} {d}") for c in ("lock", "pair") for f in F3 for d in DET] + [m("followup sum")]
        + [m(f"latchlimit {root} {f} {d}") for f in F3 for d in DET] + [m(f"{c} {root} {f} {d}") for c in ("seeds eval", "counter", "freeze") for f in F3 for d in DET + SEEDED] + [m(f"trace {root} {f} iforest") for f in ("towie", "kelmarsh")] + [m(f"alarmlog {root}")],
    scope=[m(f"scope counts {root} {h} {f} {k}") for h in ("ideal", "causal") for f in F4 for k in DET] + [m(f"scope counts {root} {h} {f} sensor") for h in ("chrono", "ideal") for f in F4] + [m(f"scope counts {root} ideal {f} message") for f in F4[:3]]
        + [m(f"scope credit {root} {f}") for f in F4[:3]] + [m("scope care"), m("scope sum"), m(f"window channels {root}")] + [m(f"window counts {root} chrono {f} sensor") for f in F4] + [m(f"window counts {root} causal {f} {d}") for f in F4 for d in DET] + [m("window sum")] + [m(f"scope curve {root} {f} {d}") for f in F4[:3] for d in ("convae", "maskedae")] + [m(f"fresh score {root} {d}_e32") for d in ("convae", "maskedae")] + [m(f"scope longer {root}")],
    regimes=[m("regimes coverage"), m(f"regimes upgrades {root}")] + [m(f"regimes {c} {root} {f}") for f in F4 for c in ("budget", "phase", "audit", "merge")] + [m(f"regimes {c} {root} later") for c in ("budget", "phase")] + [m("regimes sum")]
        + [m(f"stress shapes {root} {f} two") for f in F4] + [m(f"stress later {root} two")] + [m(f"two_sided near {root} {f}") for f in F4] + [m(f"two_sided {c} {root}") for c in ("service", "naming", "blocks")] + [m("two_sided sum")],
    examples=[m(f"example_plan {root}"), m(f"example_sensor_plan {root}")] + [m(f"fault_msgs {root} {f}") for f in ("kelmarsh", "penmanshiel")],
    assets=["python paper/make_assets.py", "python paper/make_account_assets.py", "python paper/make_causal_assets.py"])
os.makedirs(f"{root}/data/proc", exist_ok=True) if go else None; env = dict(os.environ, PYTHONPATH=H)
for s in a[1:] or S:
    print(f"# {s}: {len(S[s])} commands")
    for c in S[s]:
        print(c, flush=True)
        if go: subprocess.run([sys.executable] + c.split()[1:], cwd=H, env=env, check=True)
