# Settings of the final method

The same values are used on every farm. Table "Specification" in the supplement explains them in words.

| Setting | Value | Where in the code |
|---|---|---|
| Budget | 0.5 inspections per turbine and month of 30.4375 days | `BETA` in `experiments/followup.py`, argument `beta` of `alarmbudget/account.py: run` |
| Reserve C | one month of income of the full fleet, at least 2 inspections | `alarmbudget/account.py: capacity` |
| Balance at the start | C / 2 | `alarmbudget/account.py: run` |
| Shortest time between visits to a turbine | 7 days | argument `rest` |
| Record behind the price | finite adjusted evidence of all turbines, 180 days before the day | argument `memory` |
| Visit reference | max(0, evidence at the visit), half-life 90 days, all sensors | argument `learn=("max", 90, 0)` |
| Usable samples | power > 20 kW, not stopped, both for 18 steps; all channels finite | `experiments/confirm.py`, `experiments/score_towie.py` |
| Valid day | at least 18 usable samples; the latest calendar day must be valid | `experiments/sensors.py: daily_gap`, `experiments/evidence.py` |
| Evidence, detectors | daily 90 % quantile, logarithm, own baseline, minus fleet median, 3 days | `experiments/evidence.py`, `experiments/robust.py: evidence` |
| Evidence per sensor | daily median of the gap to the fleet, own baseline (sd + 0.05 °C), 7 days, maximum | `experiments/sensors.py: daily_gap, standard, smooth3` |
| Time of decision | 06:00 of day d, evidence up to the end of day d-1 | `experiments/causal.py: lag, mask, known, access` |
| Added warnings | two placements (seeds 0, 1), sensor drawn with seeds 100, 101; 3, 6, 10 °C | `experiments/inject.py: place`, `experiments/sensors.py: cache` |
| Ties | lower turbine number, then first sensor in the list | `alarmbudget/account.py` |
| Event controller | weekly target 0.125 (= beta / 4), as first proposed; all rates are reported relative to 0.115 | `alarmbudget/policies.py` |
| Ticket-budget controller (TBC), weekly-threshold controller (WTC), quotas | 0.115 per week (= 7 x 0.5 / 30.4375) | `alarmbudget/engine.py: B_PER_MONTH` |

Channels of each farm: `experiments/prep_towie.py` (Hill of Towie), `experiments/prep_kelmarsh.py` (Kelmarsh and Penmanshiel), `experiments/edp.py` (EDP).

`tests/test_regimes.py` holds a second, plain implementation of the account, written from the steps in the paper with exact fractions; it is compared with the main one on random cases.
