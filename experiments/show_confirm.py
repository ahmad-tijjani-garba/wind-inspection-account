"""Print the confirmatory tables.  python experiments/show_confirm.py FARM"""
import csv, glob, sys
F = sys.argv[1]
for f in sorted(glob.glob(f'results/confirm_{F}_*.csv')):
    for r in csv.DictReader(open(f)):
        if r['policy'] in ('static', 'rolling', 'repaired eta=1.0', 'proposed eta=0.3', 'proposed eta=1.0'): print(r['det'].ljust(9), r['policy'].ljust(17), *[f"{k}={float(r[k] or 'nan'):.3f}" for k in ('tickets_x', 'events_x', 'worst3m_x', 'detected', 'n', 'chance', 'p')])
for f in sorted(glob.glob(f'results/confirm_lock_{F}_*.csv')):
    for r in csv.DictReader(open(f)): print(r['det'].ljust(9), r['mode'].ljust(6), r['policy'].ljust(17), 'locked', r['locked'], 'of', r['of'], *[f"{k}={float(r[k]):.2f}" for k in ('max_alarm_time', 'events_x', 'tickets_x')])
