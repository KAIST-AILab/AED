"""Collect validated three-run campaign summaries into one JSON and CSV table."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import statistics
import time

RELEASE = json.loads((Path(__file__).parent / 'release.json').read_text())
REFERENCES = {name: spec['paper_percent'] for name, spec in RELEASE['static_suites'].items()}
REFERENCES.update({'android-world': RELEASE['android_world_protocol']['paper_percent'], 'category': 53.3})


def checked_row(suite, summary):
    rates_key = 'run_success_percent' if suite == 'category' else 'run_percent'
    mean_key = 'mean_success_percent' if suite == 'category' else 'mean_percent'
    rates = summary[rates_key]
    if (summary['completed_runs'] != 3 or summary['standard_deviation_ddof'] != 1
            or len(rates) != 3 or any(not isinstance(v, (float, int)) or not math.isfinite(v)
                                     or not 0 <= v <= 100 for v in rates)):
        raise ValueError(f'{suite}: expected three complete finite run percentages')
    mean, sd = statistics.mean(rates), statistics.stdev(rates)
    if not math.isclose(mean, summary[mean_key], abs_tol=1e-9) or not math.isclose(
            sd, summary['sample_standard_deviation_percent'], abs_tol=1e-9):
        raise ValueError(f'{suite}: summary disagrees with its three run scores')
    contract = summary['contract']
    model_revision = (contract['model']['revision'] if suite in RELEASE['static_suites']
                      else contract['model_revision'])
    if model_revision != RELEASE['model']['revision']:
        raise ValueError(f'{suite}: checkpoint revision differs from the release')
    return dict(suite=suite, status='completed', completed_runs=3,
                run_1_percent=rates[0], run_2_percent=rates[1], run_3_percent=rates[2],
                mean_percent=mean, sample_sd_percent=sd, paper_reference_percent=REFERENCES[suite])


def collect(campaigns):
    rows, states = {}, []
    for directory in map(Path, campaigns):
        state = json.loads((directory / 'campaign.json').read_text())
        states.append({'directory': str(directory.resolve()), 'status': state['status'],
                       'error': state.get('error')})
        for suite in REFERENCES:
            path = directory / f'{suite}.json'
            if path.exists():
                if suite in rows:
                    raise ValueError(f'Multiple summaries for {suite}; choose one campaign')
                rows[suite] = checked_row(suite, json.loads(path.read_text()))
    for suite, reference in REFERENCES.items():
        if suite not in rows:
            rows[suite] = dict(suite=suite, status='pending', completed_runs=None,
                              run_1_percent=None, run_2_percent=None, run_3_percent=None,
                              mean_percent=None, sample_sd_percent=None,
                              paper_reference_percent=reference)
    return {'updated_at': datetime.now(timezone.utc).isoformat(),
            'all_benchmarks_complete': all(row['status'] == 'completed' for row in rows.values()),
            'note': 'Only completed three-run summaries receive averages; pending values are blank.',
            'campaigns': states, 'benchmarks': [rows[suite] for suite in REFERENCES]}


def write(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(report['benchmarks'][0]))
    writer.writeheader()
    writer.writerows(report['benchmarks'])
    for name, data in [('summary.json', json.dumps(report, indent=2) + '\n'),
                       ('summary.csv', buffer.getvalue())]:
        temporary = output / (name + '.tmp')
        temporary.write_text(data)
        temporary.replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaigns', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--watch', action='store_true', help='Refresh once per minute until campaigns stop')
    args = parser.parse_args()
    if args.watch and not os.environ.get('TMUX'):
        parser.error('Run --watch inside tmux so it survives disconnects')
    while True:
        report = collect(args.campaigns)
        write(report, args.output)
        failed = any(c['status'] == 'failed' for c in report['campaigns'])
        if failed:
            raise SystemExit('A campaign failed; see summary.json for its recorded error')
        if not args.watch or all(c['status'] == 'completed' for c in report['campaigns']):
            print(f'Wrote {args.output / "summary.csv"}', flush=True)
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
