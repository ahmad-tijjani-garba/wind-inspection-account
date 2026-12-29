# From result files to the paper

`*` stands for farm, detector or seed. Numbers follow the submitted manuscript.

| Paper | Files in `results/` | Script |
| --- | --- | --- |
| Fig. 6 | `trace_towie_iforest.csv` | `trace` |
| Table 8 | `f4_*.csv` | `counter` |
| Fig. 7 | `f1_*.csv`, `f3_*.csv`, `seed_lock_*.csv` | `followup lock`, `latchlimit`, `seeds eval` |
| Remedies for permanent alarm (text) | `f5_*.csv` | `freeze` |
| Fig. 2, Table S1 | `real_*.csv`, `realtrace_*.csv` | `account_real real` |
| Fig. 3 | `inj_test_*.csv` | `inject test` |
| Table S2 | `robhit_boot_*.csv`, `robhit_sensor_*.csv` | `robust boot`, `robust sensor` |
| Table S3 | `abl_*.csv` | `account_real ablate` |
| Fig. 4, warning shapes (text) | `rob_drift_*.csv`, `rob_size_*.csv`, `rob_shapes_*.csv` | `robust` |
| Table S5 | `learn_test_*.csv`, `learn_real_*.csv` | `learn test` |
| Other policies with the visit reference (result files only) | `fair_summary.csv` | `learn_fair` |
| Fig. 5 | `sensors_test_*.csv`, `sensors_fair_*.csv`, `sensors_real_*.csv`, `sensorshit_*.csv` | `sensors test`, `sensors fair` |
| Table S7 | `quota_*.csv`, `quotahit_*.csv.gz`, summaries `quotasum_table.csv` and `quotasum_diff.csv`; every release day: `quotaday_*` | `quota` |
| Practical limits (text) | `ops_*.csv` | `operations` |
| Table S9 | `example_sensor_plan_penmanshiel.csv` | `example_sensor_plan` |
| Table S14 (typed by hand) | `care_checks_C.csv`, `care_sensors_test_*.csv` | `care_checks`, `care_sensors test` |
| Table S15 (typed by hand) | `messages_test.csv` | `messages test` |
| Table 9 (typed from the summary) | `persist_summary.csv` (draws in `persist_*.pkl`, not included) | `persist` |
| Table 6 | `partshit_*.csv.gz`, `channelhit_penmanshiel_*.csv.gz`, `causalhit_penmanshiel_lgbm.csv.gz`, `lgbmfarmhit_*.csv.gz` | `causal parts`, `channels`, `channels_farms` |
| Intervals, crew limits and recorded faults for LightGBM per sensor (text) | `lgbmfarmsum_*.csv` | `channels_farms sum` |
| Table 4 | `causal_*.csv`, `causalhit_*.csv.gz`, summaries `causalsum_*.csv`, `causalrealload.csv`; mean of seven release days: `regimesum_phase.csv` | `causal causal`, `regimes phase` |
| Table 5 | `fresh_*.csv`, `fresh_hits.csv.gz`; rows with 32 epochs: `scope_longer.csv` | `fresh`, `scope longer` |
| Table 7 | `stress_shapes_*.csv`, `stress_shapeshit_*.csv.gz`, summary `stresssum_shapes.csv` | `stress shapes` |
| Last rows of Table 5 | `stress_later.csv`, `stresssum_later.csv` | `stress later` |
| Aborted trips, price, memory, half-life, missed visits (text) | `stress_rules_*.csv`, `stresssum_rules.csv`, `stresssum_rulesdiff.csv` | `stress rules` |
| Table S4, other budgets (text) | `regime_budget_*.csv`, summary `regimesum_budget.csv` | `regimes budget`, `regimes sum` |
| Table S6 | `regime_merge_*.csv.gz`, summaries `regimesum_merge.csv`, `regimesum_mergediff.csv` | `regimes merge`, `regimes sum` |
| Table S8 | `regime_phase_*.csv.gz`, summary `regimesum_phase.csv` | `regimes phase`, `regimes sum` |
| Farm modifications (text) | `regime_upgrades_*`, `regime_retrofit_hits.csv.gz`, summaries `regimesum_upgrades.csv`, `regimesum_retrofit.csv` | `regimes upgrades`, `regimes sum` |
| Table S13 | `regime_audit_*.csv`, `regime_outages_*.csv`, summary `regimesum_audit.csv` (its reference draws are not included) | `regimes audit`, `regimes sum` |
| Coverage of bootstrap intervals (text) | `regime_coverage.csv` | `regimes coverage` |
| Table S10 | `credit_runs.csv`, `credit_hits.csv.gz`, `credit_table.csv` | `seeds_sensor credit` |
| Table S11 | `seedsensor_*.csv`, `seedsensorhit_*.csv.gz`, summaries `seedsensorsum_*.csv` | `seeds_sensor fit`, `seeds_sensor sum` |
| Table S12 | `blocklength.csv` | `seeds_sensor blocks` |
| Table S18 (typed) | `before_correction/1_service_status/` against the current files | - |
| Table S19 | `spread_*.csv`, `spreadsum.csv` | `spread farm`, `spread sum` |
| Credit lost at the cap (text) | `scope_credit_*.csv`, `scope_credit.csv` | `scope credit`, `scope sum` |
| Two-sided evidence per sensor, merged score of upward residuals (Table S6 and text) | `two_shapes_*.csv`, `two_shapeshit_*.csv.gz`, `two_later.csv`, `two_laterhit.csv.gz`, summaries `twosum_shapes.csv`, `twosum_later.csv` | `stress shapes ... two`, `stress later ... two`, `two_sided sum` |
| Weekly quota over seven release days, sensors named and lead under other service rules, held-out period (Table 5 and text) | `two_service.csv`, `two_servicehit.csv.gz`, `twosum_service.csv` | `two_sided service`, `two_sided sum` |
| Sensors named in the random draws of Table S19 (text) | `two_naming.csv` | `two_sided naming` |
| Immediate spending for budgets near the nominal one (text) | `two_near_*.csv` | `two_sided near` |
| Table S12, further comparisons | `two_blocks.csv` | `two_sided blocks` |
| Inspections within the test period, selection of channels (text) | `window_counts.csv`, `window_channels.csv` (draws not included) | `window counts`, `window sum`, `window channels` |
| Visits in the randomised runs (text) | `scope_counts.csv`, `scope_counts_pooled.csv` (draws not included) | `scope counts`, `scope sum` |
| CARE references on common periods (Table S14, typed) | `scope_care.csv` | `scope care` |
| Length of autoencoder training (text) | `scope_curve_*.csv`, `scope_longer.csv`, `scope_longer_diff.csv` | `scope curve`, `fresh score`, `scope longer` |
| Crew limits before and after the second correction (text) | `before_correction/2_aborted_trips/` against the current files | `causal causal`, `stress rules`, `channels_farms run` |
| Stops derived from power (text) | `stress_stops.csv` | `stress stops` |
| Fleet blocks, 5000 draws, horizons, false alarms and power of the check (text) | `stresssum_blocks.csv`, `stresssum_null.csv`, `stresssum_false.csv`, `stresssum_power.csv` (draws not included) | `stress null`, `stress power`, `stress sum` |
| Reference of the named sensor only (text) | `named_*.csv`, `namedsum.csv` | `causal named` |
| Visits proposed from detector scores (text) | `example_plan_penmanshiel.csv` | `example_plan` |
| Where the Penmanshiel visits went (text) | `logs/why-penmanshiel.out`, `logs/why-kelmarsh.out` | `why_real` |
| Spread of the daily sensor gaps (text) | `logs/sensor_noise.out` | `sensor_noise` |

## Main results: command, settings, input and output

Commands start with `python -m experiments.`; `ROOT` is the folder with the data, `FARM` one of `penmanshiel towie kelmarsh edp`, `DET` one of `pca iforest lgbm convae maskedae`. `python reproduce.py ROOT` prints all of them in full and in order.

| Result | Command | Settings | Input | Output in `results/` |
| --- | --- | --- | --- | --- |
| Fig. 2, Table S1 | `account_real real ROOT FARM DET` | budget 0.5, half-life 90 days | all four farms | `real_*.csv`, `realtrace_*.csv` |
| Table 4 | `causal causal ...` (stage `causal`) | as above; decision at 06:00; warnings of 3, 6 and 10 degrees, two sets | all four farms | `causal_*.csv`, `causalsum_*.csv` |
| Table 5 | `fresh score ROOT DET`, `fresh eval ROOT`, `fresh sum ROOT`, `stress later ROOT` | as Table 4, frozen | Hill of Towie, September 2024 to April 2026 | `fresh_*.csv`, `stress_later.csv` |
| Table 6 | `channels ...`, `channels_farms run ...` (stage `causal`) | as Table 4 | all four farms | `partshit_*`, `lgbmfarmhit_*` |
| Table 7 | `stress shapes ROOT FARM` | eight shapes of disturbance | all four farms | `stress_shapes_*.csv` |
| Table 9 | `persist ...` (stage `persist`) | 500 draws, seed 7 | all four farms | `persist_summary.csv` |
| Table S14 | `care_sensors test ROOT both C ...`, `scope care` | reference `both`, frozen on Farms A and B | CARE | `care_*`, `scope_care.csv` |
| Credit lost at the cap (text) | `scope credit ROOT FARM` | at most two trips on weekdays; charge 0 or 1 | the three farms with wind data | `scope_credit*.csv` |

The versions of the datasets are in `DATA.md`, the size and source of every downloaded file in `data/files.tsv`, the package versions in `requirements.txt` and the checksum of every file here in `MANIFEST.sha256`. There are no separate configuration files: defaults are constants in the scripts, and the frozen choices are written in `PROTOCOL_CONFIRM.md`. Training uses seed 0, and seeds 1 and 2 where a detector name ends in `_s1` or `_s2`; an ending `_e32` means 32 epochs instead of 8. The alarm counter was written after EnergyFaultDetector, commit 479ac1b89e062e3b31a3c0110ba752f9089895ef; its counting is the same in release v0.8.1 (commit 43ee4a2b230815b832bf69f9656f7d421cb22466), whose alarm function lacks the default reset time. The package itself is not needed.

Fig. 1 is a drawing. Tables 1 and 2 describe the method and the data, Table 3 defines the controllers, Table S16 lists the planned tests, Table S17 the order of development, and Tables S20 and S21 the settings and input channels (see also `SETTINGS.md`). In `stress_rules_*.csv` and `stresssum_rules.csv`, the rows `fixed` / `weekly threshold` used a budget of 1.0 instead of 0.5 by mistake; they are kept as the record of that error (supplement, Sect. S7) and replaced by `regimesum_budget.csv`. `paper/tab` also holds tables that the manuscript now only summarises in the text (`map`, `persist`, `plan`, `latching`, `load`).

Lists of single events: `regime_outages_*.csv` holds every recorded outage of the final test with its turbine, dates, days with evidence and whether it was visited; `stress_days_*.csv` (day) with `causalhit_*_sensor.csv.gz` (turbine, size, visited, sensor named) the added warnings; `regime_upgrades_hits.csv.gz` those of the untouched period. Final outputs are in `results/`; outputs replaced by a correction are only in `results/before_correction/`, apart from the rows named above.

Also included, but not in a table: development runs (`*_dev*`, `evidence_dev.csv`), the first controller study (`confirm_*`, `lockin_*`, `towie_*`), simulations of the original design (`pilotA*`, `budget_*`, `curve.csv`), and exploratory checks (`why_sensor.csv`, `f2_*`). `abl_v1/` holds an earlier run of the ablation; the table script checks that the later run gives the same recall.
