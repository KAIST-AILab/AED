"""Recompute published benchmark summaries from portable result receipts.

This check needs Python only; it does not download data or load the checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
from pathlib import Path

from repro.aggregate import summarize_android_world, summarize_static
from repro.report import summarize as summarize_category
from repro.results_table import REFERENCES, RELEASE, checked_row, write


def metric_content(summary):
    """Local directory names are provenance, not measurements."""
    result = copy.deepcopy(summary)
    result.pop('runs', None)
    for item in result.get('task_instance_comparison', {}).get('native_wallclock_parameters', []):
        item.pop('run', None)
    return result


def recompute(suite, paths):
    if suite == 'android-world':
        return summarize_android_world(paths)
    if suite == 'category':
        return summarize_category(paths)
    if suite not in REFERENCES:
        raise ValueError(f'Unknown benchmark: {suite}')
    return summarize_static(paths)


def verify(manifest_path, require_complete=False):
    manifest_path = Path(manifest_path).resolve()
    base = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    if manifest['format_version'] != 1:
        raise ValueError('Unsupported result receipt format')

    def local_path(relative):
        path = Path(relative)
        resolved = (base / path).resolve()
        if path.is_absolute() or not resolved.is_relative_to(base):
            raise ValueError('Receipt paths must stay inside the portable result bundle')
        return resolved

    invalidated = manifest.get('invalidated_benchmarks', {})
    if (not isinstance(invalidated, dict) or any(suite not in REFERENCES
            or not isinstance(reason, str) or not reason.strip()
            for suite, reason in invalidated.items())):
        raise ValueError('Invalid benchmark invalidation metadata')
    rows, superseded = {}, []
    for item in manifest['benchmarks']:
        suite = item['suite']
        if suite not in REFERENCES or suite in rows:
            raise ValueError(f'Unknown or duplicate benchmark: {suite}')
        paths = [local_path(value) for value in item['runs']]
        actual = recompute(suite, paths)
        contract = actual['contract']
        expected_suite = 'android_world' if suite == 'android-world' else suite
        if contract['suite'] != expected_suite:
            raise ValueError(f'{suite}: result receipts belong to a different benchmark')
        if suite in RELEASE['static_suites']:
            if (contract['model'] != RELEASE['model']
                    or contract['dataset'] != RELEASE['static_suites'][suite]):
                raise ValueError(f'{suite}: model or dataset differs from the release')
        elif contract['model_repo'] != RELEASE['model']['repo']:
            raise ValueError(f'{suite}: model repository differs from the release')
        expected = json.loads(local_path(item['summary']).read_text())
        if metric_content(actual) != metric_content(expected):
            raise ValueError(f'{suite}: bundled receipts disagree with the published summary')
        rows[suite] = checked_row(suite, actual)
        if suite in invalidated:
            superseded.append(dict(reason=invalidated[suite], original_measurement=rows[suite]))
            rows[suite] = dict(suite=suite, status='invalidated_pending_rerun', completed_runs=0,
                              run_1_percent=None, run_2_percent=None, run_3_percent=None,
                              mean_percent=None, sample_sd_percent=None,
                              paper_reference_percent=REFERENCES[suite])
    valid_suites = {suite for suite, row in rows.items() if row['status'] == 'completed'}
    complete = valid_suites == set(REFERENCES)
    if require_complete and not complete:
        raise ValueError('Missing full three-run receipts for: ' + ', '.join(sorted(set(REFERENCES) - valid_suites)))
    for suite, reference in REFERENCES.items():
        if suite not in rows:
            rows[suite] = dict(suite=suite, status='pending', completed_runs=None,
                              run_1_percent=None, run_2_percent=None, run_3_percent=None,
                              mean_percent=None, sample_sd_percent=None,
                              paper_reference_percent=reference)
    return dict(kind='recomputed_from_portable_result_receipts',
                updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                all_benchmarks_complete=complete,
                completed_benchmark_runs=sum(row['completed_runs'] or 0 for row in rows.values()),
                note='Averages require three complete valid runs. Missing or invalidated suites remain pending.',
                invalidated_results=superseded,
                benchmarks=[rows[suite] for suite in REFERENCES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = verify(args.manifest, args.require_complete)
    if args.output:
        write(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
