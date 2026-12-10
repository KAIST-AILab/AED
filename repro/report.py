"""Aggregate complete category runs; infrastructure errors never become scores."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

from repro.action_errors import validate_completion


def summarize(paths):
    with (Path(__file__).resolve().parents[1] / 'data/aw_category_task_values.csv').open() as stream:
        expected = {row['task_class']: row['category'] for row in csv.DictReader(stream)}
    if len(paths) != 3 or len({Path(p).resolve() for p in paths}) != 3:
        raise ValueError('Provide exactly three distinct run directories')
    runs = []
    instances = None
    contract = None
    seeds = []
    action_errors = []
    for directory in map(Path, paths):
        rows, current_action_errors = validate_completion(directory, 50)
        action_errors.extend(dict(run_index=len(runs) + 1, **item) for item in current_action_errors)
        config = json.loads((directory / 'run_config.json').read_text())
        current_contract = {key: config[key] for key in (
            'model_repo', 'model_revision', 'script_sha256', 'adapter_sha256', 'suite',
            'decoding', 'dtype', 'max_new_tokens', 'max_pixels', 'history',
            'packages', 'asset_locks', 'provision_sha256', 'device_image',
        )}
        if current_contract['suite'] != 'category' or config['seed'] not in (30, 31, 32):
            raise ValueError('Expected category runs with seeds 30, 31, 32')
        seeds.append(config['seed'])
        if contract is not None and current_contract != contract:
            raise ValueError('Evaluation configuration differs across repeats')
        contract = current_contract
        current = json.loads((directory / 'task_instances.json').read_text())
        if set(current) != set(expected):
            raise ValueError('Task instance manifest must describe all 50 tasks')
        # The harness adds a repeat-specific RNG seed to params. Compare the
        # semantic task arguments while preserving the raw seeds in receipts.
        for group in current.values():
            if not isinstance(group, list) or len(group) != 1:
                raise ValueError('Expected exactly one parameterization per template')
            for task in group:
                if not isinstance(task.get('goal'), str) or not isinstance(task.get('params'), dict):
                    raise ValueError('Task instances must contain their goal and parameters')
                task.get('params', {}).pop('seed', None)
        if instances is not None and current != instances:
            raise ValueError('Task instances differ across repeats')
        instances = current
        names = [row['task_template'] for row in rows]
        if len(names) != 50 or set(names) != set(expected):
            raise ValueError('Each full category run must contain exactly the same 50 tasks')
        if any(row.get('is_successful') not in (True, False, 0, 1) for row in rows):
            raise ValueError('Every task needs a binary validator outcome')
        runs.append(rows)
    if sorted(seeds) != [30, 31, 32]:
        raise ValueError('Expected one run for each of seeds 30, 31, 32')
    rates = [100 * sum(bool(row['is_successful']) for row in rows) / 50 for rows in runs]
    categories = sorted(set(expected.values()))
    result = {
        'completed_runs': 3, 'tasks_per_run': 50,
        'run_task_seeds': seeds, 'fixed_task_reference_seed': 30,
        'contract': contract,
        'run_success_percent': rates,
        'mean_success_percent': statistics.mean(rates),
        'sample_standard_deviation_percent': statistics.stdev(rates),
        'standard_deviation_ddof': 1,
        'category_success_percent': {
            category: 100 * sum(bool(row['is_successful']) for rows in runs for row in rows
                               if expected[row['task_template']] == category) / 15
            for category in categories
        },
    }
    if action_errors:
        result['agent_action_errors'] = action_errors
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.runs), indent=2))


if __name__ == '__main__':
    main()
