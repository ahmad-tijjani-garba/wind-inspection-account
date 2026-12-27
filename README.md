# Inspection account for wind-turbine condition monitoring

Code, protocol and result tables for the paper *Detector-Agnostic Wind Farm Inspection Planning with Deterministic Workload Bounds and Sensor-Level Evidence*.

The **inspection account** spends a fixed inspection budget on the turbines with the strongest evidence. In every period, the number of visits exceeds the credit earned by at most the size of the account, for any detector and without fault labels. **Evidence per sensor** compares each temperature sensor with the same sensor on the other turbines and names the one to look at.

**What it does not show:** on the public fault records used here, the visits found real faults no better than random visits. No crew has used the visit lists yet.

## Install

Python 3.12 was used; `requirements.txt` has the exact versions.

    pip install -r requirements.txt
    python -m pytest -q tests

## Use it on your own turbines

Write a CSV with the columns `time`, `turbine` and `score` (10-minute scores of any detector, larger is more unusual, no rows while a turbine is not producing). Without a detector, replace `score` with one column per temperature sensor; at least three turbines of the same type must be running.

    python examples/make_example.py
    python -m alarmbudget.plan examples/scores.csv --baseline 2023-01-01 2023-05-31 --budget 0.5 --weekdays --crew 2 --out plan.csv
    python -m alarmbudget.plan examples/temperatures.csv --baseline 2023-01-01 2023-05-31 --out plan_sensors.csv

Each row of the output is one proposed visit with its reason and the credit left. The example data are simulated. Alarms that demand immediate action should bypass the tool.

## Rebuild the tables and figures of the paper

This needs only `results/`, no download:

    python reproduce.py . assets --run

## Repeat the whole study

    python download.py ROOT            # about 21 GB, checksums verified
    python reproduce.py ROOT           # prints every command, by stage
    python reproduce.py ROOT prep --run

The study was run as separate jobs on a CPU cluster. Some steps need up to 30 GB of memory. Run the commands of a stage in parallel where you can, and the stages in the order printed. The command list was put together from the job scripts afterwards; it has not been run from start to finish in one go. Training results can differ slightly between machines.

Ten exploratory or helper scripts are not in the command list, because no table or figure needs them: `account_dev`, `lockin`, `longruns`, `sensor_noise`, `show_confirm`, `sim`, `temp_msgs`, `why_real`, `why_sensor` and the module `edp`. Their first lines give the usage.

## Contents

| Path | What |
| --- | --- |
| `alarmbudget/account.py` | The inspection account |
| `alarmbudget/plan.py` | Planning tool |
| `alarmbudget/detectors.py` | The five detectors |
| `alarmbudget/engine.py`, `policies.py` | Alarm rules and threshold controllers |
| `experiments/` | One script per experiment; the first line gives its usage |
| `tests/` | Unit tests |
| `PROTOCOL_CONFIRM.md` | Rules written before each test, with later results and amendments. Not publicly registered. |
| `results/before_correction/` | Results before the two corrections of the chronological replay (supplement, Sect. S11): service status, and aborted trips |
| `RESULTS.md` | Which file is behind which table and figure |
| `DATA.md` | Data sources and licences |

## Licence and citation

The code is under the MIT licence (`LICENSE`). The result files in `results/` are under CC BY 4.0, except those starting with `care_`, which are under CC BY-SA 4.0 like the CARE data they derive from. See `DATA.md` for the sources to credit and `CITATION.cff` for how to cite.
