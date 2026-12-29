"""Recompute selected paper metrics from frozen trial records."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def trials(name, prefix):
    path = ROOT / 'robot/final/record' / (name + '.jsonl')
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row['id'].startswith(prefix):
                    yield row


def check(label, got, expected):
    print(label, got)
    if got != expected:
        raise ValueError(f'{label} differs from {expected}')


def main():
    f1 = [r['sim']['ordered'] for r in trials('bench_native', 'f1_') if r['tag'] == 'main']
    check('LIBERO', (sum(f1), len(f1)), (94, 100))
    rows = list(trials('bench_plus', 'official_'))
    for tag, count in [('raw', 143), ('misplaced', 143), ('main', 242)]:
        subset = [r for r in rows if r['tag'] == tag]
        keys = {(r['scene'], r['case'], r['index']) for r in subset}
        check('LIBERO-Plus ' + tag, (sum(r['sim']['ordered'] for r in subset),
              len(subset), len(keys)), (count, 313, 313))
    with (ROOT / 'lewm/model-results/Le_goals.csv').open(encoding='utf-8-sig', newline='') as f:
        goals = [r for r in csv.DictReader(f) if r['goal'] == 'full' and r['main'] == '1']
    check('Push-T', (len(goals), *(round(mean(float(r[k]) for r in goals), 2)
                                  for k in ['base', 'both'])), (533, 19.41, 6.89))


if __name__ == '__main__':
    main()
