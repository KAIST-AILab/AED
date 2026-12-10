"""Startup retries must never rerun model evaluations or hide failed boots."""
import json
import fcntl
import os
import shutil
from pathlib import Path
import subprocess
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
FAKE_DOCKER = r'''#!/usr/bin/env python3
import json, os, pathlib, sys
root = pathlib.Path(os.environ['FAKE_DOCKER_ROOT'])
args = sys.argv[1:]
with (root / 'calls.jsonl').open('a') as stream:
    stream.write(json.dumps(args) + '\n')
state = root / 'attempt'
attempt = int(state.read_text()) if state.exists() else 0
if args[:2] == ['image', 'inspect']:
    print('sha256:test' if '--format' in args else '[]')
elif args[0] == 'run' and '-d' in args:
    state.write_text(str(attempt + 1))
    (root / 'job/results/emulator.log').write_text('boot log\n')
    if os.environ.get('FAKE_STALLED_BOOT') and attempt == 0:
        (root / 'job/results/emulator.log').write_text("ERROR | detected a hanging thread 'QEMU2 CPU3 thread'\n")
    print('test-device')
elif args[0] == 'inspect':
    successful = attempt >= int(os.environ['FAKE_SUCCESS_ATTEMPT'])
    if 'Health' in args[2]:
        polls = root / 'health_polls'
        count = int(polls.read_text()) if polls.exists() else 0
        polls.write_text(str(count + 1))
        if os.environ.get('FAKE_STALLED_BOOT') and count == 0:
            successful = False
        print('healthy' if successful else 'unhealthy')
    else:
        print('true' if successful or os.environ.get('FAKE_STALLED_BOOT') else 'false')
elif args[0] == 'logs':
    print('device startup log')
elif args[0] == 'cp':
    pathlib.Path(args[-1]).write_text('test-only-ephemeral-token')
elif args[0] == 'run':
    sys.exit(int(os.environ.get('FAKE_EVALUATION_EXIT', '0')))
'''


class AndroidStartupTests(unittest.TestCase):
    def test_job_launcher_is_frozen_before_workspace_edits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'repro').mkdir()
            (root / 'bin').mkdir()
            for name in ['run.sh', 'docker_android.sh']:
                shutil.copyfile(ROOT / name, root / 'repro' / name)
            tmux = root / 'bin/tmux'
            tmux.write_text('#!/bin/sh\nexit 0\n')
            tmux.chmod(0o755)
            result = subprocess.run(['bash', str(root / 'repro/run.sh'), 'category', '--audit_only'],
                                    env=dict(os.environ, PATH=f'{root}/bin:{os.environ["PATH"]}'),
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            job = next((root / '.repro/jobs').iterdir())
            snapshot = job / 'docker_android.sh'
            original = snapshot.read_bytes()
            (root / 'repro/docker_android.sh').write_text('different workspace revision\n')
            self.assertEqual(snapshot.read_bytes(), original)
            self.assertIn(str(snapshot), (job / 'run.sh').read_text())
            self.assertIn('APPGEN_REPRO_ROOT=', (job / 'run.sh').read_text())

    def launch(self, successful_attempt, evaluation_exit=0, stalled_boot=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / 'job/results').mkdir(parents=True)
        docker = root / 'docker'
        docker.write_text(FAKE_DOCKER)
        docker.chmod(0o755)
        sleep = root / 'sleep'
        sleep.write_text('#!/bin/sh\nexit 0\n')
        sleep.chmod(0o755)
        env = dict(os.environ, PATH=f'{root}:{os.environ["PATH"]}',
                   APPGEN_REPRO_ROOT=str(root),
                   FAKE_DOCKER_ROOT=str(root),
                   FAKE_SUCCESS_ATTEMPT=str(successful_attempt),
                   FAKE_EVALUATION_EXIT=str(evaluation_exit))
        if stalled_boot:
            env['FAKE_STALLED_BOOT'] = '1'
        result = subprocess.run(
            ['bash', str(ROOT / 'docker_android.sh'), 'eval-image', 'device-image',
             '2', str(root / 'job'), 'category'], env=env,
            capture_output=True, text=True, timeout=10)
        calls = [json.loads(line) for line in (root / 'calls.jsonl').read_text().splitlines()]
        boots = [call for call in calls if call[:2] == ['run', '-d']]
        evaluations = [call for call in calls if call[:2] == ['run', '--rm']]
        return root, result, boots, evaluations

    def test_failed_boot_retained_before_one_evaluation(self):
        root, result, boots, evaluations = self.launch(2)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(boots), 2)
        self.assertEqual(len(evaluations), 1)
        self.assertTrue((root / 'job/results/device-boot-1.log').is_file())
        self.assertTrue((root / 'job/results/emulator-boot-1.log').is_file())
        self.assertIn('device=2', evaluations[0])
        self.assertIn('--network', boots[0])
        calls = [json.loads(line) for line in (root / 'calls.jsonl').read_text().splitlines()]
        networks = [call for call in calls if call[:2] == ['network', 'create']]
        self.assertEqual(len(networks), 1)
        self.assertIn('--ipv6', networks[0])
        self.assertIn(['network', 'rm', 'job-network'], calls)
        self.assertFalse((root / 'job/runtime/emulator-console-token').exists())
        self.assertTrue(any('target=/root/.emulator_console_auth_token,readonly' in arg
                            for arg in evaluations[0]))

    def test_exhausted_boots_never_start_evaluation(self):
        root, result, boots, evaluations = self.launch(4)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(boots), 3)
        self.assertEqual(evaluations, [])
        self.assertTrue((root / 'job/results/emulator-boot-3.log').is_file())

    def test_recovered_watchdog_warning_uses_functional_health(self):
        root, result, boots, evaluations = self.launch(1, stalled_boot=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(boots), 1)
        self.assertEqual(len(evaluations), 1)
        self.assertIn('hanging thread', (root / 'job/results/emulator.log').read_text())

    def test_evaluation_failure_is_not_retried(self):
        _, result, boots, evaluations = self.launch(1, evaluation_exit=7)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(len(boots), 1)
        self.assertEqual(len(evaluations), 1)

    def test_another_cold_boot_must_release_the_workspace_slot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / '.repro').mkdir()
            (root / 'job/results').mkdir(parents=True)
            docker = root / 'docker'
            docker.write_text(FAKE_DOCKER)
            docker.chmod(0o755)
            with (root / '.repro/android-boot.lock').open('w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                env = dict(os.environ, PATH=f'{root}:{os.environ["PATH"]}',
                           APPGEN_REPRO_ROOT=str(root), FAKE_DOCKER_ROOT=str(root),
                           FAKE_SUCCESS_ATTEMPT='1')
                process = subprocess.Popen(
                    ['bash', str(ROOT / 'docker_android.sh'), 'eval-image', 'device-image',
                     '2', str(root / 'job'), 'category'], env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    deadline = time.monotonic() + 5
                    while not (root / 'job/network.json').exists():
                        if time.monotonic() > deadline:
                            self.fail('Launcher did not reach the boot lock')
                        time.sleep(0.02)
                    time.sleep(0.1)
                    self.assertIsNone(process.poll())
                    self.assertFalse((root / 'attempt').exists())
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    _, stderr = process.communicate(timeout=5)
                    self.assertEqual(process.returncode, 0, stderr)
                    self.assertEqual((root / 'attempt').read_text(), '1')
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
