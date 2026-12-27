# Data sources and licences

No raw data are included. `download.py` fetches them from the original sources.

| Dataset | Source | Licence |
| --- | --- | --- |
| Hill of Towie, v2.2.0 | https://doi.org/10.5281/zenodo.25017004 | CC BY 4.0 |
| Kelmarsh | https://doi.org/10.5281/zenodo.16807551 | CC BY 4.0 |
| Penmanshiel | https://doi.org/10.5281/zenodo.16807304 | CC BY 4.0 |
| EDP, mirror by Kijanowski et al., version 2 | https://doi.org/10.17632/zjxjnjp3xs.2 | CC BY 4.0 |
| CARE to Compare, version 6 | https://doi.org/10.5281/zenodo.15846963 | CC BY-SA 4.0 |

The files in `results/` were computed from these datasets and are changed from the originals. They are shared under CC BY 4.0, with one exception: files whose names start with `care_` derive from CARE and are shared under CC BY-SA 4.0. `fault_msgs_*.csv` and `alarmlog_pauses.csv` contain entries from the Kelmarsh and Penmanshiel event logs.

Known limits: the public EDP copy lacks about half of the samples; Hill of Towie has no failure labels, so long downtimes stand in for faults.
