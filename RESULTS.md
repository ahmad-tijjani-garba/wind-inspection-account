# From result files to the paper

`*` stands for farm, detector or seed. Numbers follow the submitted manuscript.

| Paper | Files in `results/` | Script |
| --- | --- | --- |
| Fig. 1 | `trace_towie_iforest.csv` | `trace` |
| Table 6 | `f4_*.csv` | `counter` |
| Fig. 3 | `f1_*.csv`, `f3_*.csv`, `seed_lock_*.csv` | `followup lock`, `latchlimit`, `seeds eval` |
| Table S1 | `f5_*.csv` | `freeze` |
| Fig. 4, Table S2 | `real_*.csv`, `realtrace_*.csv` | `account_real real` |
| Fig. S1 | `inj_test_*.csv` | `inject test` |
| Table S3 | `robhit_boot_*.csv`, `robhit_sensor_*.csv` | `robust boot`, `robust sensor` |
| Table S4 | `abl_*.csv` | `account_real ablate` |
| Fig. S2, Table S6 | `rob_drift_*.csv`, `rob_size_*.csv`, `rob_shapes_*.csv` | `robust` |
| Table S7 | `learn_test_*.csv`, `learn_real_*.csv` | `learn test` |
| Table S8 | `fair_summary.csv` | `learn_fair` |
| Fig. S3, Table S9 | `sensors_test_*.csv`, `sensors_fair_*.csv`, `sensors_real_*.csv`, `sensorshit_*.csv` | `sensors test`, `sensors fair` |
| Table S10 | `quota_*.csv`, `quotahit_*.csv.gz`, summaries `quotasum_table.csv` and `quotasum_diff.csv`; every release day: `quotaday_*` | `quota` |
| Table S11 | `ops_*.csv` | `operations` |
| Table S12 | `example_sensor_plan_penmanshiel.csv` | `example_sensor_plan` |
| Table S16 (typed by hand) | `care_checks_C.csv`, `care_sensors_test_*.csv` | `care_checks`, `care_sensors test` |
| Table S17 (typed by hand) | `messages_test.csv` | `messages test` |
| Table 9 (typed from the summary) | `persist_summary.csv` (draws in `persist_*.pkl`, not included) | `persist` |
| Table 7 | `partshit_*.csv.gz`, `channelhit_penmanshiel_*.csv.gz`, `causalhit_penmanshiel_lgbm.csv.gz`, `lgbmfarmhit_*.csv.gz` | `causal parts`, `channels`, `channels_farms` |
| Intervals, crew limits and recorded faults for LightGBM per sensor (text) | `lgbmfarmsum_*.csv` | `channels_farms sum` |
| Table 4 | `causal_*.csv`, `causalhit_*.csv.gz`, summaries `causalsum_*.csv`, `causalrealload.csv` | `causal causal` |
| Table 5 | `fresh_*.csv`, `fresh_hits.csv.gz` | `fresh` |
| Table 8 | `stress_shapes_*.csv`, `stress_shapeshit_*.csv.gz`, summary `stresssum_shapes.csv` | `stress shapes` |
| Last rows of Table 5 | `stress_later.csv`, `stresssum_later.csv` | `stress later` |
| Aborted trips, price, memory, half-life, fixed budget, missed visits (text) | `stress_rules_*.csv`, `stresssum_rules.csv`, `stresssum_rulesdiff.csv` | `stress rules` |
| Table S5 | `stresssum_rules.csv` | `stress rules` |
| Table S13 | `credit_runs.csv`, `credit_hits.csv.gz`, `credit_table.csv` | `seeds_sensor credit` |
| Table S14 | `seedsensor_*.csv`, `seedsensorhit_*.csv.gz`, summaries `seedsensorsum_*.csv` | `seeds_sensor fit`, `seeds_sensor sum` |
| Table S15 | `blocklength.csv` | `seeds_sensor blocks` |
| Table S19 (typed) | `before_correction/1_service_status/` against the current files | - |
| Table S20 | `spread_*.csv`, `spreadsum.csv` | `spread farm`, `spread sum` |
| Crew limits before and after the second correction (text) | `before_correction/2_aborted_trips/` against the current files | `causal causal`, `stress rules`, `channels_farms run` |
| Stops derived from power (text) | `stress_stops.csv` | `stress stops` |
| Fleet blocks, 5000 draws, horizons, false alarms and power of the check (text) | `stresssum_blocks.csv`, `stresssum_null.csv`, `stresssum_false.csv`, `stresssum_power.csv` (draws not included) | `stress null`, `stress power`, `stress sum` |
| Reference of the named sensor only (text) | `named_*.csv`, `namedsum.csv` | `causal named` |
| Visits proposed from detector scores (text) | `example_plan_penmanshiel.csv` | `example_plan` |
| Where the Penmanshiel visits went (text) | `logs/why-penmanshiel.out`, `logs/why-kelmarsh.out` | `why_real` |
| Spread of the daily sensor gaps (text) | `logs/sensor_noise.out` | `sensor_noise` |

Fig. 2 is a drawing. Tables 1 to 3 describe the method, the data and the order of development, and Table S18 lists the planned tests. `paper/tab` also holds tables that the manuscript now only summarises in the text (`map`, `persist`, `plan`, `latching`, `load`).

Also included, but not in a table: development runs (`*_dev*`, `evidence_dev.csv`), the first controller study (`confirm_*`, `lockin_*`, `towie_*`), simulations of the original design (`pilotA*`, `budget_*`, `curve.csv`), and exploratory checks (`why_sensor.csv`, `f2_*`). `abl_v1/` holds an earlier run of the ablation; the table script checks that the later run gives the same recall.
