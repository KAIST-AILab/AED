"""Device setup and result recording for the two archived Android benchmarks.

The shared checkpoint adapter and harness are preserved in paper_runtime and
loaded through repro.paper_agent. This module checks the device, selects tasks,
and records their complete configuration and validator outcomes.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

# The host's conda SQLite lacks FTS4, which several benchmark apps require.
try:
    import pysqlite3
    sys.modules['sqlite3'] = pysqlite3
except ImportError:
    pass

import numpy as np
from PIL import Image
from android_env import loader
from android_env.components import config_classes
from android_world import checkpointer, registry, suite_utils
from android_world.env import actuation, adb_utils, android_world_controller, env_launcher
from android_world.env import device_constants, interface, json_action
from android_world.env.setup_device import setup
from repro.serve import MODEL_ID, MODEL_REVISION, verified_prompt
from repro.fetch import sha256
from repro.task_manifest import parameter_json
from repro.action_errors import split_errors


RELEASE_SNAPSHOT_ROOT = '/data/local/tmp/android_world/snapshots'


class EnvironmentIntegrityError(Exception):
    """A broken device or baseline must not become a scored policy failure.

    This deliberately is not RuntimeError: the archived TaskEval catches that
    type when restoring snapshots and otherwise silently continues the task.
    """


def require_snapshot_restores():
    """Retain native restore behavior, but make a failed restore fatal to a run."""
    from android_world.utils import app_snapshot
    original = app_snapshot.restore_snapshot
    if getattr(original, '_release_checked', False):
        return

    def checked_restore(app_name, env):
        try:
            return original(app_name, env)
        except RuntimeError as error:
            raise EnvironmentIntegrityError(
                f'Required app baseline could not be restored: {app_name}') from error

    checked_restore._release_checked = True
    app_snapshot.restore_snapshot = checked_restore


def check_adb_response(request, response):
    adb_utils.check_ok(response, 'ADB transport failed')
    # `adb emu` can exit 0 on console rejection, yielding an OK protobuf.
    if request.HasField('generic') and list(request.generic.args[:1]) == ['emu']:
        output = response.generic.output.decode(errors='replace')
        if any(line.startswith('KO:') for line in output.splitlines()):
            raise RuntimeError(f'Emulator console rejected the command: {output.strip()}')
    return response


class ReleaseAndroidWorldController(android_world_controller.AndroidWorldController):
    """Check setup, reset, validator, and model ADB calls alike."""
    _baseline_directories = ()

    def execute_adb_call(self, request):
        return check_adb_response(request, self._env.execute_adb_call(request))

    def remember_baselines(self, directories):
        self._baseline_directories = tuple(directories)
        self._check_baselines()

    def _check_baselines(self):
        from android_world.utils import file_utils
        missing = [path for path in self._baseline_directories
                   if not file_utils.check_directory_exists(path, self)]
        if missing:
            raise EnvironmentIntegrityError('Required app baselines are inaccessible: ' + ', '.join(missing))

    def check_runtime_integrity(self):
        """Check device privilege and fixtures, never model-created outputs."""
        identity = adb_utils.issue_generic_request(['shell', 'id'], self).generic.output.decode()
        if not re.search(r'\buid=0\(root\)', identity):
            raise EnvironmentIntegrityError('ADB root is unavailable during evaluation')
        self._check_baselines()

    def refresh_env(self):
        # The archived reconnect factory creates a new raw AndroidEnv. Restore
        # root and verify baseline availability before returning any observation.
        # No baseline is regenerated here: that could change task fixtures.
        super().refresh_env()
        adb_utils.set_root_if_needed(self)
        adb_utils.issue_generic_request(['wait-for-device'], self, timeout_sec=30)
        self.check_runtime_integrity()


class CheckedAdbController:
    """Reject transport errors that upstream action helpers only log."""
    def __init__(self, controller):
        self.controller = controller

    def execute_adb_call(self, request):
        response = self.controller.execute_adb_call(request)
        return check_adb_response(request, response)

    def __getattr__(self, name):
        return getattr(self.controller, name)


def use_pinned_app_assets():
    """Make upstream setup use only the APKs/maps validated at image build."""
    # Android package reconciliation deletes unknown /data/data directories
    # after a framework restart. Keep native snapshot contents and operations,
    # but store their baseline outside package-managed application data.
    device_constants.SNAPSHOT_DATA = RELEASE_SNAPSHOT_ROOT
    records = json.loads((Path(__file__).parent / 'android-world-assets.lock.json').read_text())
    by_name = {record['filename']: record for record in records}
    def local_asset(name):
        if name not in by_name:
            raise ValueError(f'AndroidWorld requested an unpinned artifact: {name}')
        path = Path('/opt/android-world-assets') / name
        if not path.is_file() or sha256(path) != by_name[name]['sha256']:
            raise ValueError(f'Missing or modified AndroidWorld artifact: {name}')
        return str(path)
    setup.apps.download_app_data = local_asset


def connect(args):
    # The archived controller consults this variable when reconnecting. Keep it
    # consistent with the initial wrapper for the selected benchmark.
    os.environ['ANDROID_WORLD_A11Y_METHOD'] = (
        'uiautomator' if args.suite == 'category' else 'forwarder')
    config = config_classes.AndroidEnvConfig(
        task=config_classes.FilesystemTaskConfig(
            path=android_world_controller._write_default_task_proto()),
        simulator=config_classes.EmulatorConfig(
            emulator_launcher=config_classes.EmulatorLauncherConfig(
                emulator_console_port=args.console_port,
                adb_port=args.console_port + 1, grpc_port=args.grpc_port),
            adb_controller=config_classes.AdbControllerConfig(
                adb_path=args.adb_path, adb_server_port=args.adb_server_port)),
    )
    method = (android_world_controller.A11yMethod.UIAUTOMATOR if args.suite == 'category'
              else android_world_controller.A11yMethod.A11Y_FORWARDER_APP)
    return interface.AsyncAndroidEnv(
        ReleaseAndroidWorldController(loader.load(config), a11y_method=method))




def preflight(env, args):
    adb_utils.set_root_if_needed(env.controller)
    def shell(*command):
        return subprocess.check_output(
            [args.adb_path, '-P', str(args.adb_server_port), '-s', f'emulator-{args.console_port}',
             'shell', *command], text=True, timeout=30).strip()
    report = {'api': shell('getprop', 'ro.build.version.sdk'), 'root': shell('id'), 'apps': {},
              'build_fingerprint': shell('getprop', 'ro.build.fingerprint'),
              'cpu_online': shell('cat', '/sys/devices/system/cpu/online'),
              'display_density': shell('wm', 'density'),
              'locale': shell('getprop', 'persist.sys.locale'),
              'font_scale': shell('settings', 'get', 'system', 'font_scale'),
              'sdk_lock_sha256': sha256(Path(__file__).parent / 'sdk.lock.json'),
              'snapshot_root': device_constants.SNAPSHOT_DATA}
    if report['api'] != '33' or 'uid=0' not in report['root']:
        raise RuntimeError(f'API 33 and rooted adbd required: {report}')
    for key in ['window_animation_scale', 'transition_animation_scale', 'animator_duration_scale']:
        shell('settings', 'put', 'global', key, '0')
    shell('settings', 'put', 'global', 'stay_on_while_plugged_in', '7')
    shell('settings', 'put', 'system', 'accelerometer_rotation', '0')
    shell('settings', 'put', 'system', 'user_rotation', '0')
    shell('settings', 'put', 'system', 'screen_off_timeout', '2147483647')
    shell('settings', 'put', 'secure', 'show_ime_with_hard_keyboard', '1')
    for key in ['hidden_api_policy', 'hidden_api_policy_pre_p_apps', 'hidden_api_policy_p_apps']:
        shell('settings', 'put', 'global', key, '1')
    installed = setup.get_installed_packages(env)
    for app in (setup._APPS if args.suite == 'android_world' else []):
        package = app.package_name()
        snapshot_check = subprocess.run(
            [args.adb_path, '-P', str(args.adb_server_port), '-s', f'emulator-{args.console_port}',
             'shell', 'test', '-d', f'{device_constants.SNAPSHOT_DATA}/{package}'], capture_output=True)
        if args.setup_apps or package not in installed or snapshot_check.returncode:
            print(f'Setting up {app.app_name}', flush=True)
            if package not in installed:
                setup.maybe_install_app(app, env)
            setup.setup_app(app, env)
        dump = shell('dumpsys', 'package', package)
        permissions = re.findall(r'(android\.permission\.\w+): granted=false', dump)
        grants = {}
        for permission in dict.fromkeys(permissions):
            result = subprocess.run(
                [args.adb_path, '-P', str(args.adb_server_port), '-s', f'emulator-{args.console_port}',
                 'shell', 'pm', 'grant', package, permission], capture_output=True, text=True)
            grants[permission] = result.returncode == 0
        if 'android.permission.MANAGE_EXTERNAL_STORAGE' in dump:
            shell('appops', 'set', package, 'MANAGE_EXTERNAL_STORAGE', 'allow')
        version_code = re.search(r'\bversionCode=(\d+)', dump)
        version_name = re.search(r'\bversionName=([^\r\n]*)', dump)
        report['apps'][package] = {'installed': bool(shell('pm', 'path', package)),
                                   'version_code': int(version_code.group(1)) if version_code else None,
                                   'version_name': version_name.group(1).strip() if version_name else None,
                                   'new_permission_grants': grants}
        if not report['apps'][package]['installed']:
            raise RuntimeError(f'Required app was not installed: {package}')
    if args.suite == 'android_world' or 'com.example.androidworld' in installed:
        shell('appops', 'set', 'com.example.androidworld', 'SYSTEM_ALERT_WINDOW', 'allow')
    env_launcher.setup_env(env, emulator_setup=False, freeze_datetime=True)
    if args.suite == 'android_world':
        from android_world.task_evals.common_validators import sms_validators
        # Android 13 has no `cmd role get-role-holders` command.
        role_match = re.search(r'name=android\.app\.role\.SMS\s+holders=([^\s}]+)',
                               shell('dumpsys', 'role'))
        role = role_match.group(1) if role_match else None
        if role != 'com.simplemobiletools.smsmessenger':
            raise RuntimeError(f'Unexpected default SMS application: {role!r}')
        # Detect a disconnected emulator modem before any model actions. These
        # fixtures are removed before the suite constructs its task instances.
        sms_validators.clear_sms_and_threads(env.controller)
        marker = 'APPGEN_SMS_PREFLIGHT'
        response = adb_utils.text_emulator(env.controller, '15551234567', marker)
        adb_utils.check_ok(response, 'Failed to send preflight SMS')
        deadline = time.monotonic() + 30
        while marker not in shell('content', 'query', '--uri', 'content://sms/inbox'):
            if time.monotonic() >= deadline:
                raise RuntimeError('Emulator modem failed the incoming SMS delivery check')
            time.sleep(1)
        sms_validators.clear_sms_and_threads(env.controller)
        report['sms'] = {'default_package': role, 'incoming_delivery': True}
    env.hide_automation_ui()
    env.execute_action(json_action.JSONAction(action_type='navigate_home'))
    state = env.get_state(wait_to_stabilize=True)
    report['screen_shape'] = list(state.pixels.shape)
    report['ui_elements'] = len(state.ui_elements)
    report['accessibility_services'] = shell('settings', 'get', 'secure', 'enabled_accessibility_services')
    report['accessibility_enabled'] = shell('settings', 'get', 'secure', 'accessibility_enabled')
    report['auto_time'] = shell('settings', 'get', 'global', 'auto_time')
    report['timezone'] = shell('getprop', 'persist.sys.timezone')
    report['data_space'] = shell('df', '-h', '/data')
    if state.pixels.shape[:2] != (2400, 1080) or not state.ui_elements:
        raise RuntimeError(f'Invalid screenshot/accessibility observation: {report}')
    if args.suite == 'category':
        category_apps = json.loads((Path(__file__).parent / 'apks.lock.json').read_text())
        report['category_apps'] = {}
        for app in category_apps:
            dump = shell('dumpsys', 'package', app['package'])
            code = re.search(r'versionCode=(\d+)', dump)
            if code is None or int(code.group(1)) != app['version_code']:
                raise RuntimeError(f"Wrong installed version for {app['package']}")
            baseline = shell('find', '/data/local/tmp/android_world/category_snapshots/' + app['package'],
                             '-mindepth', '1', '-maxdepth', '1')
            if not baseline:
                raise RuntimeError(f"Missing baseline for {app['package']}")
            report['category_apps'][app['package']] = {
                'version_code': int(code.group(1)), 'apk_sha256': app['sha256']}
    baseline_directories = [f'{device_constants.SNAPSHOT_DATA}/{package}'
                            for package in report['apps']]
    baseline_directories.extend(
        f'/data/local/tmp/android_world/category_snapshots/{package}'
        for package in report.get('category_apps', {}))
    env.controller.remember_baselines(baseline_directories)
    require_snapshot_restores()
    report['required_baseline_directories'] = baseline_directories
    Image.fromarray(state.pixels).save(Path(args.output_dir) / 'preflight.png')
    (Path(args.output_dir) / 'preflight.json').write_text(json.dumps(report, indent=2))
    app_count = len(report['apps']) + len(report.get('category_apps', {}))
    print(f'PREFLIGHT_OK: {app_count} apps, {report["ui_elements"]} UI elements, API 33, root', flush=True)


def json_safe(value):
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--console_port', type=int, default=5554)
    parser.add_argument('--grpc_port', type=int, default=8554)
    parser.add_argument('--adb_server_port', type=int, default=5037)
    parser.add_argument('--adb_path', default='/opt/android/platform-tools/adb')
    parser.add_argument('--suite', choices=['android_world', 'category'], default='android_world')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=30)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--max_new_tokens', type=int)
    parser.add_argument('--max_pixels', type=int)
    parser.add_argument('--setup_apps', action='store_true')
    parser.add_argument('--preflight_only', action='store_true')
    parser.add_argument('--audit_only', action='store_true',
                        help='Audit all task fixtures, observations, native validators, and resets; no model scores')
    parser.add_argument('--save_screenshots', action='store_true')
    args = parser.parse_args()
    if args.max_new_tokens not in (None, 4096) or args.max_pixels not in (None, 2629536):
        parser.error('The archived checkpoint adapter fixes 4096 tokens and 2629536 max pixels')
    args.max_new_tokens, args.max_pixels = 4096, 2629536
    use_pinned_app_assets()
    args.model_path = None
    if not (args.preflight_only or args.audit_only):
        from huggingface_hub import snapshot_download
        args.model_path = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    if not (args.preflight_only or args.audit_only):
        verified_prompt(Path(args.model_path))
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError('Expose exactly one evaluation GPU')
    os.environ['ANDROID_ADB_SERVER_PORT'] = str(args.adb_server_port)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'run_config.json').exists():
        raise FileExistsError('Use a new output directory; automatic cross-run resume is disabled')
    config = vars(args) | {
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'decoding': 'greedy', 'dtype': 'bfloat16', 'task_instances_per_template': 1,
        'model_repo': MODEL_ID, 'model_revision': MODEL_REVISION,
        'packages': {name: version(name) for name in ('torch', 'transformers', 'Pillow', 'android-env')},
        'asset_locks': {name: sha256(Path(__file__).parent / name) for name in (
            'sdk.lock.json', 'apks.lock.json', 'android-world-assets.lock.json',
            'comaps-assets.lock.json')},
        'provision_sha256': sha256(Path(__file__).parent / 'provision_category.sh'),
        'device_image': os.environ.get('APPGEN_DEVICE_IMAGE'),
        'python_utf8_mode': sys.flags.utf8_mode,
        'accessibility_method': 'uiautomator' if args.suite == 'category' else 'forwarder',
    }
    config.update(
            adapter_sha256=hashlib.sha256(
                (Path(__file__).parent / 'category_source.lock.json').read_bytes()
                + (Path(__file__).parent / 'paper_agent.py').read_bytes()).hexdigest(),
            coordinate_space=[0, 999], history='archived_thought_and_executed_action',
            source_bundle='paper_runtime',
            start_on_home_screen=True if args.suite == 'category' else 'task-defined',
            transport_errors='raise',
        )
    if args.suite == 'category':
        config['fixed_task_reference_seed'] = 30
    (output / 'run_config.json').write_text(json.dumps(config, indent=2))
    env = connect(args)
    try:
        preflight(env, args)
        if args.preflight_only:
            return
        task_registry = registry.TaskRegistry().get_registry('android_world')
        category_names = {row['task_class'] for row in csv.DictReader(
            (Path(__file__).resolve().parents[1] / 'data/aw_category_task_values.csv').open())}
        task_registry = {name: task for name, task in task_registry.items()
                         if (name in category_names) == (args.suite == 'category')}
        if args.suite == 'category' and set(task_registry) != category_names:
            raise RuntimeError('The installed category registry does not match the 50-task CSV')
        if args.suite == 'android_world' and len(task_registry) != 116:
            raise RuntimeError('The standard AndroidWorld registry must contain 116 templates')
        if args.tasks and not set(args.tasks) <= set(task_registry):
            raise ValueError('Requested tasks are not in the selected benchmark')
        suite = suite_utils.create_suite(task_registry, n_task_combinations=1,
                                        seed=args.seed, tasks=args.tasks, env=env)
        if args.suite == 'category':
            reference = suite_utils.create_suite(task_registry, n_task_combinations=1,
                                                seed=30, tasks=args.tasks, env=env)
            actual_params = {name: [{k: v for k, v in task.params.items() if k != 'seed'}
                                   for task in tasks] for name, tasks in suite.items()}
            reference_params = {name: [{k: v for k, v in task.params.items() if k != 'seed'}
                                      for task in tasks] for name, tasks in reference.items()}
            if actual_params != reference_params:
                raise RuntimeError('Category repeat changed the fixed seed-30 task instances')
        suite.suite_family = 'android_world'
        (output / 'task_instances.json').write_text(json.dumps(
            {name: [{'goal': instance.goal, 'params': instance.params} for instance in instances]
             for name, instances in suite.items()}, indent=2, default=parameter_json))
        print(f'Suite: {len(suite)} task templates, seed {args.seed}', flush=True)
        if args.audit_only:
            from repro.audit_android import audit_suite
            audit_suite(suite, env, output)
            return
        from repro.paper_agent import make_agent
        agent = make_agent(env, args)
        def progress(episodes, print_summary=True):
            (output / 'results.json').write_text(json.dumps(json_safe(episodes), indent=2))
            frame = suite_utils.process_episodes(episodes, print_summary=print_summary)
            frame.to_csv(output / 'summary.csv')
            _, infrastructure = split_errors(episodes)
            try:
                env.controller.check_runtime_integrity()
            except Exception as error:
                (output / 'incomplete.json').write_text(json.dumps({
                    'episodes': len(episodes), 'expected': len(suite),
                    'infrastructure_errors': len(infrastructure) + 1,
                    'environment_integrity_error': f'{type(error).__name__}: {error}'}))
                raise EnvironmentIntegrityError(
                    'Post-episode device integrity check failed; original task records are retained') from error
            if infrastructure:
                (output / 'incomplete.json').write_text(json.dumps({
                    'episodes': len(episodes), 'expected': len(suite),
                    'infrastructure_errors': len(infrastructure)}))
                raise EnvironmentIntegrityError(
                    'Infrastructure failure stopped this run; original task records are retained')
        results = suite_utils.run(
            suite, agent, checkpointer=checkpointer.IncrementalCheckpointer(str(output / 'checkpoints')),
            process_episodes_fn=progress)
        progress(results)
        action_errors, errors = split_errors(results)
        if errors or len(results) != len(suite):
            (output / 'incomplete.json').write_text(json.dumps(
                {'episodes': len(results), 'expected': len(suite), 'infrastructure_errors': len(errors)}))
            raise RuntimeError('Incomplete benchmark: infrastructure failures require rerunning the same task instances')
        (output / 'completed.json').write_text(json.dumps({
            'episodes': len(results), 'finished': datetime.datetime.now().isoformat(),
            'agent_action_errors': action_errors}))
    finally:
        env.close()


if __name__ == '__main__':
    main()
