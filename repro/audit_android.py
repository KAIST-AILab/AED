"""Exercise task setup, observations, native validators, and resets without a model.

Audit outcomes are infrastructure diagnostics, never benchmark scores. Two
passes exercise reuse of the same device and app baselines.
"""
from __future__ import annotations

import datetime
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

from PIL import Image


def audit_suite(suite, env, output, passes=2):
    output = Path(output)
    records = []
    for repeat in range(1, passes + 1):
        for name, instances in suite.items():
            for index, instance in enumerate(instances):
                # Constructors may consume parameters (for example the receipt
                # task pops its PIL image into self.img). Copy the prepared task
                # so those fixtures survive and each audit pass remains fresh.
                task = copy.deepcopy(instance)
                record = dict(task=name, instance=index, audit_pass=repeat,
                              status='running', stage='initialize', errors=[])
                started = time.monotonic()
                try:
                    task.initialize_task(env)
                    record['stage'] = 'observation'
                    env.reset(go_home=task.start_on_home_screen)
                    state = env.get_state(wait_to_stabilize=True)
                    if state.pixels.shape[:2] != (2400, 1080):
                        raise RuntimeError(f'Unexpected screenshot shape: {state.pixels.shape}')
                    if not state.ui_elements:
                        raise RuntimeError('Empty accessibility observation')
                    screen = output / 'audit-screenshots' / f'{repeat}-{name}-{index}.png'
                    screen.parent.mkdir(exist_ok=True)
                    Image.fromarray(state.pixels).save(screen)
                    record.update(screenshot=str(screen),
                                  screenshot_sha256=hashlib.sha256(screen.read_bytes()).hexdigest(),
                                  ui_elements=len(state.ui_elements))
                    record['stage'] = 'validator'
                    score = float(task.is_successful(env))
                    if not math.isfinite(score) or not 0 <= score <= 1:
                        raise RuntimeError(f'Invalid native validator output: {score}')
                    record['baseline_validator_value'] = score
                except Exception:
                    record['errors'].append(dict(stage=record['stage'], traceback=traceback.format_exc()))
                finally:
                    try:
                        if task.initialized:
                            task.tear_down(env)
                    except Exception:
                        record['errors'].append(dict(stage='tear_down', traceback=traceback.format_exc()))
                record.update(status='failed' if record['errors'] else 'passed',
                              elapsed_seconds=time.monotonic() - started)
                records.append(record)
                (output / 'audit-progress.json').write_text(json.dumps(records, indent=2))
                print(f'AUDIT {repeat}/{passes} {name}: {record["status"]}', flush=True)
                for error in record['errors']:
                    print(error['traceback'], flush=True)
    failed = [row for row in records if row['errors']]
    report = dict(kind='environment_audit_not_model_evaluation',
                  status='failed' if failed else 'passed', passes=passes,
                  task_templates=len(suite), checks=len(records), failures=len(failed),
                  nonzero_baseline_validators=[{k: row[k] for k in
                    ('task', 'audit_pass', 'baseline_validator_value')}
                    for row in records if row.get('baseline_validator_value', 0) > 0],
                  finished=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (output / 'audit.json').write_text(json.dumps(report, indent=2))
    if failed:
        raise RuntimeError(f'Environment audit failed for {len(failed)} task passes; see audit-progress.json')
    print('ENVIRONMENT_AUDIT_PASSED', flush=True)
    return report
