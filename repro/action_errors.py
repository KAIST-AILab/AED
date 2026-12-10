"""Separate evidenced agent action errors from device or evaluator failures.

The archived harness assigns zero to an episode whose model-selected, unmapped
app alias is rejected by Android. Preserve that score and the raw traceback.
Transport, setup and known-package failures still invalidate a run.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
POLICY = 'unmapped_app_alias_with_android_rejection_v1'


@lru_cache(maxsize=1)
def app_aliases():
    relative = 'paper_runtime/android_world/env/adb_utils.py'
    source = (ROOT / relative).read_bytes()
    locked = next(item['sha256'] for item in json.loads(
        (ROOT / 'category_source.lock.json').read_text()) if item['path'] == relative)
    if hashlib.sha256(source).hexdigest() != locked:
        raise ValueError('App-alias classification requires the unchanged archived launcher')
    values = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], 'id', None)
            if name == '_PATTERN_TO_ACTIVITY':
                values[name] = ast.literal_eval(node.value.args[0])
        elif isinstance(node, ast.AnnAssign) and getattr(node.target, 'id', None) == '_DEFAULT_URIS':
            values['_DEFAULT_URIS'] = ast.literal_eval(node.value)
    return values['_PATTERN_TO_ACTIVITY'], values['_DEFAULT_URIS']


def agent_action_error(row):
    error = row.get('exception_info')
    if not isinstance(error, str) or row.get('is_successful') != 0:
        return None
    required = (
        'self.env.execute_action(json_act)',
        'adb_utils.launch_app(app_name, env)',
        'No activities found to run, monkey aborted.',
        'returned non-zero exit status 252',
    )
    if not all(text in error for text in required):
        return None
    commands = re.findall(
        r'Error executing adb command: \[adb -P [0-9]+ -s emulator-[0-9]+ '
        r'shell monkey -p ([A-Za-z][A-Za-z0-9_ -]{0,79}) 1\]', error)
    if len(commands) != 1:
        return None
    name = commands[0]
    patterns, defaults = app_aliases()
    if name in defaults or any(re.match(pattern.lower(), name.lower()) for pattern in patterns):
        return None
    # Dot-containing package identifiers never match the command regex. A
    # missing or broken real app must remain an infrastructure investigation.
    return dict(task=row['task_template'], kind='unmapped_app_alias', app_name=name,
                score_retained=0,
                exception_sha256=hashlib.sha256(error.encode()).hexdigest())


def split_errors(rows):
    action_errors, infrastructure = [], []
    for row in rows:
        if row.get('exception_info') is not None:
            classification = agent_action_error(row)
            if classification is None:
                infrastructure.append(row)
            else:
                action_errors.append(classification)
    return action_errors, infrastructure


def validate_completion(path, expected_episodes):
    """Validate completion, including an explicit review of an old error gate."""
    path = Path(path)
    raw_results = (path / 'results.json').read_bytes()
    rows = json.loads(raw_results)
    actions, infrastructure = split_errors(rows)
    if len(rows) != expected_episodes:
        raise ValueError('Run does not contain the expected number of episodes')
    if infrastructure:
        raise ValueError('Infrastructure failures cannot be averaged')
    if (path / 'incomplete.json').exists():
        review_path = path / 'completion-review.json'
        if not review_path.exists():
            raise ValueError('Run is incomplete; an explicit error-classification review is required')
        raw_incomplete = (path / 'incomplete.json').read_bytes()
        incomplete = json.loads(raw_incomplete)
        review = json.loads(review_path.read_text())
        if (not actions or incomplete != dict(episodes=expected_episodes,
                expected=expected_episodes, infrastructure_errors=len(actions))
                or review.get('policy') != POLICY
                or review.get('results_sha256') != hashlib.sha256(raw_results).hexdigest()
                or review.get('incomplete_sha256') != hashlib.sha256(raw_incomplete).hexdigest()
                or review.get('agent_action_errors') != actions
                or review.get('scores_modified') is not False
                or review.get('tasks_rerun') != 0):
            raise ValueError('Completion review does not match the original run and action errors')
    elif not (path / 'completed.json').is_file():
        raise ValueError('Run is incomplete')
    return rows, actions
