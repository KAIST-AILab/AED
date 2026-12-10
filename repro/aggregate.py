"""Validate and average exactly three full runs of a benchmark."""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
from pathlib import Path
import re
import statistics

from repro.action_errors import validate_completion


def load(path):
    return json.loads(Path(path).read_text())


def distinct(paths):
    paths = [Path(path).resolve() for path in paths]
    if len(paths) != 3 or len(set(paths)) != 3:
        raise ValueError('Exactly three distinct full runs are required')
    return paths


def summary(rates, paths, contract):
    return dict(completed_runs=3, run_percent=rates,
                mean_percent=statistics.mean(rates),
                sample_standard_deviation_percent=statistics.stdev(rates),
                standard_deviation_ddof=1, runs=[str(p) for p in paths], contract=contract)


def static_run(path):
    path = Path(path)
    run = load(path / 'run.json')
    if run['status'] != 'completed' or not run['full_benchmark'] or run['limit'] is not None:
        raise ValueError('Only completed, full benchmark runs can be averaged')
    metrics = load(path / 'metrics.json')
    if metrics != run['metrics'] or metrics['total'] != run['dataset']['rows']:
        raise ValueError('Run receipt and metric denominator disagree')
    records = [json.loads(line) for line in (path / 'predictions.jsonl').read_text().splitlines()]
    if len(records) != metrics['total'] or sum(row['correct'] for row in records) != metrics['correct']:
        raise ValueError('Per-example predictions disagree with aggregate metrics')
    rate = 100 * metrics['correct'] / metrics['total']
    if not math.isclose(rate, metrics['accuracy'], abs_tol=1e-9):
        raise ValueError('Accuracy does not match correct / total')
    contract = {key: run[key] for key in ('suite', 'dataset', 'model', 'protocol',
                'evaluator_sha256', 'prediction_writer_sha256', 'packages', 'gpu')}
    return rate, contract, [row['sample_id'] for row in records]


def summarize_static(paths):
    paths = distinct(paths)
    checked = [static_run(path) for path in paths]
    if any(record[1:] != checked[0][1:] for record in checked[1:]):
        raise ValueError('Static repeats must use the same inputs and evaluation configuration')
    return summary([record[0] for record in checked], paths, checked[0][1])


def android_world_task_identity(instances):
    """Compare seeded fixtures while exposing the archived wall-clock parameter.

    MarkorCreateFolder.generate_random_params uses datetime.now(), not its RNG.
    Preserve the actual value in receipts and report it separately; never mask
    changes to other task arguments, seeds, or goal wording.
    """
    identity = copy.deepcopy(instances)
    clock_values = []
    if 'MarkorCreateFolder' in identity:
        group = identity['MarkorCreateFolder']
        if not isinstance(group, list) or len(group) != 1:
            raise ValueError('Expected one MarkorCreateFolder instance')
        task = group[0]
        params = task.get('params', {})
        name = params.get('folder_name')
        template = 'Create a new folder in Markor named {}.'
        if (set(params) != {'folder_name', 'seed'} or not isinstance(name, str)
                or not re.fullmatch(r'folder_[0-9]{8}_[0-9]{6}', name)
                or task.get('goal') != template.format(name)):
            raise ValueError('MarkorCreateFolder differs from its archived timestamp-generated task')
        datetime.datetime.strptime(name, 'folder_%Y%m%d_%H%M%S')
        clock_values.append(dict(task='MarkorCreateFolder', parameter='folder_name', value=name))
        params['folder_name'] = '<native-wallclock-folder>'
        task['goal'] = template.format(params['folder_name'])
    return identity, clock_values


def summarize_android_world(paths):
    paths = distinct(paths)
    rates, reference, instances, clock_values, action_errors = [], None, None, [], []
    for path in paths:
        rows, current_action_errors = validate_completion(path, 116)
        action_errors.extend(dict(run_index=len(rates) + 1, **item) for item in current_action_errors)
        config = load(path / 'run_config.json')
        contract = {key: config[key] for key in ('model_repo', 'model_revision',
                    'script_sha256', 'adapter_sha256', 'suite', 'seed', 'decoding',
                    'dtype', 'max_new_tokens', 'max_pixels', 'history',
                    'packages', 'asset_locks', 'provision_sha256', 'device_image')}
        current_instances = load(path / 'task_instances.json')
        if contract['suite'] != 'android_world' or len(current_instances) != 116:
            raise ValueError('Expected all 116 AndroidWorld templates')
        current_instances, run_clock_values = android_world_task_identity(current_instances)
        clock_values.extend(dict(run=str(path), **value) for value in run_clock_values)
        if reference is not None and (contract != reference or current_instances != instances):
            raise ValueError('AndroidWorld repeats must retain identical task instances and configuration')
        reference, instances = contract, current_instances
        if len(rows) != 116 or {row['task_template'] for row in rows} != set(instances):
            raise ValueError('Expected one result for each of the 116 templates')
        scores = [row['is_successful'] for row in rows]
        if any(not isinstance(score, (int, float)) or not math.isfinite(score)
               or not 0 <= score <= 1 for score in scores):
            raise ValueError('Every validator must return a finite score in [0, 1]')
        # Preserve fractional validator credit; do not silently convert to bool.
        rates.append(100 * sum(scores) / len(scores))
    result = summary(rates, paths, reference)
    result['task_instance_comparison'] = {
        'policy': 'All task arguments, seeds and goal wording must match except the archived MarkorCreateFolder wall-clock folder name.',
        'native_wallclock_parameters': clock_values,
        'source': 'repro/paper_runtime/android_world/task_evals/single/markor.py:164',
        'scores_or_task_goals_modified': False,
    }
    if action_errors:
        result['agent_action_errors'] = action_errors
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', choices=['static', 'android-world', 'category'])
    parser.add_argument('runs', nargs=3, type=Path)
    args = parser.parse_args()
    if args.benchmark == 'category':
        from repro.report import summarize
        result = summarize(args.runs)
    elif args.benchmark == 'static':
        result = summarize_static(args.runs)
    else:
        result = summarize_android_world(args.runs)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
