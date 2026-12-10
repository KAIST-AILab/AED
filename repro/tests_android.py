"""Transport checks requiring the container's AndroidWorld dependencies."""
from types import SimpleNamespace
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from android_env.proto import adb_pb2
from android_world.env import actuation, adb_utils, device_constants, json_action
from repro.android import (CheckedAdbController, EnvironmentIntegrityError,
                           RELEASE_SNAPSHOT_ROOT, ReleaseAndroidWorldController, connect,
                           require_snapshot_restores, use_pinned_app_assets)
from android_world.env import android_world_controller


class TransportTests(unittest.TestCase):
    def test_failed_tap_is_not_silently_scored_as_a_policy_failure(self):
        controller = CheckedAdbController(SimpleNamespace(execute_adb_call=lambda request:
            adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.ADB_ERROR)))
        with self.assertRaisesRegex(RuntimeError, 'ADB transport'):
            actuation.execute_adb_action(json_action.JSONAction(action_type='click', x=540, y=1200),
                                         [], (1080, 2400), controller)

    def test_failed_typing_propagates(self):
        controller = CheckedAdbController(SimpleNamespace(execute_adb_call=lambda request:
            adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.ADB_ERROR)))
        with self.assertRaisesRegex(RuntimeError, 'ADB transport'):
            adb_utils.type_text('hello', controller)

    def test_console_rejection_with_success_exit_status_propagates(self):
        controller = CheckedAdbController(SimpleNamespace(execute_adb_call=lambda request:
            adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK,
                               generic=adb_pb2.AdbResponse.GenericResponse(
                                   output=b"KO: unknown command, try 'help'\r\n"))))
        with self.assertRaisesRegex(RuntimeError, 'Emulator console rejected'):
            adb_utils.text_emulator(controller, '15551234567', 'fixture')


class RuntimeTests(unittest.TestCase):
    def test_native_snapshot_path_uses_release_root_without_changing_frozen_sources(self):
        from android_world.utils import app_snapshot
        from repro.paper_agent import verify_sources
        sources = [Path(app_snapshot.__file__), Path(device_constants.__file__)]
        before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]
        with mock.patch.object(device_constants, 'SNAPSHOT_DATA', '/data/data/android_world/snapshots'), \
             mock.patch('repro.android.setup.apps.download_app_data'):
            use_pinned_app_assets()
            self.assertEqual(device_constants.SNAPSHOT_DATA, RELEASE_SNAPSHOT_ROOT)
            self.assertEqual(app_snapshot._snapshot_path('tasks'), RELEASE_SNAPSHOT_ROOT + '/org.tasks')
        self.assertEqual(before, [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources])
        verify_sources()

    def test_refresh_restores_root_and_checks_existing_baselines(self):
        controller = object.__new__(ReleaseAndroidWorldController)
        controller._baseline_directories = (RELEASE_SNAPSHOT_ROOT + '/org.tasks',)
        commands = []
        def issue(command, env, **kwargs):
            commands.append(command)
            return adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK,
                generic=adb_pb2.AdbResponse.GenericResponse(output=b'uid=0(root) gid=0(root)'))
        with mock.patch.object(android_world_controller.AndroidWorldController, 'refresh_env') as refresh, \
             mock.patch('repro.android.adb_utils.set_root_if_needed') as root, \
             mock.patch('repro.android.adb_utils.issue_generic_request', side_effect=issue), \
             mock.patch('android_world.utils.file_utils.check_directory_exists', return_value=True) as exists:
            controller.refresh_env()
        refresh.assert_called_once()
        root.assert_called_once_with(controller)
        self.assertEqual(commands, [['wait-for-device'], ['shell', 'id']])
        exists.assert_called_once_with(controller._baseline_directories[0], controller)

    def test_refresh_fails_closed_if_a_baseline_disappears(self):
        controller = object.__new__(ReleaseAndroidWorldController)
        controller._baseline_directories = (RELEASE_SNAPSHOT_ROOT + '/org.tasks',)
        response = adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK,
            generic=adb_pb2.AdbResponse.GenericResponse(output=b'uid=0(root) gid=0(root)'))
        with mock.patch.object(android_world_controller.AndroidWorldController, 'refresh_env'), \
             mock.patch('repro.android.adb_utils.set_root_if_needed'), \
             mock.patch('repro.android.adb_utils.issue_generic_request', return_value=response), \
             mock.patch('android_world.utils.file_utils.check_directory_exists', return_value=False):
            with self.assertRaisesRegex(EnvironmentIntegrityError, 'baselines are inaccessible'):
                controller.refresh_env()

    def test_refresh_fails_closed_if_root_cannot_be_restored(self):
        controller = object.__new__(ReleaseAndroidWorldController)
        response = adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK,
            generic=adb_pb2.AdbResponse.GenericResponse(output=b'uid=2000(shell) gid=2000(shell)'))
        with mock.patch.object(android_world_controller.AndroidWorldController, 'refresh_env'), \
             mock.patch('repro.android.adb_utils.set_root_if_needed'), \
             mock.patch('repro.android.adb_utils.issue_generic_request', return_value=response):
            with self.assertRaisesRegex(EnvironmentIntegrityError, 'root is unavailable'):
                controller.refresh_env()

    def test_post_episode_integrity_checks_baselines_without_reconnecting(self):
        controller = object.__new__(ReleaseAndroidWorldController)
        controller._baseline_directories = (RELEASE_SNAPSHOT_ROOT + '/org.tasks',)
        response = adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK,
            generic=adb_pb2.AdbResponse.GenericResponse(output=b'uid=0(root) gid=0(root)'))
        with mock.patch('repro.android.adb_utils.issue_generic_request', return_value=response), \
             mock.patch('android_world.utils.file_utils.check_directory_exists', return_value=False):
            with self.assertRaisesRegex(EnvironmentIntegrityError, 'baselines are inaccessible'):
                controller.check_runtime_integrity()

    def test_native_runtimeerror_handler_cannot_swallow_failed_snapshot_restores(self):
        from android_world.utils import app_snapshot
        def broken_restore(app_name, env):
            raise RuntimeError('Snapshot missing')
        with mock.patch.object(app_snapshot, 'restore_snapshot', new=broken_restore):
            require_snapshot_restores()
            with self.assertRaises(EnvironmentIntegrityError) as raised:
                # This is the exception boundary used by archived TaskEval.
                try:
                    app_snapshot.restore_snapshot('tasks', object())
                except RuntimeError:
                    self.fail('Snapshot failure would have been silently swallowed')
            self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    def test_reconnect_keeps_the_initial_accessibility_method(self):
        # Exercise both factories: the initial connection and the archived
        # controller factory used by refresh_env after a transport interruption.
        for suite, method in [('android_world', 'forwarder'), ('category', 'uiautomator')]:
            args = SimpleNamespace(suite=suite, console_port=5554, grpc_port=8554,
                                   adb_server_port=5037, adb_path='/opt/android/platform-tools/adb')
            with self.subTest(suite=suite), mock.patch.dict(os.environ, {
                'ANDROID_WORLD_A11Y_METHOD': 'uiautomator' if method == 'forwarder' else 'forwarder'
            }), mock.patch('repro.android.loader.load'), mock.patch.object(
                android_world_controller.AndroidWorldController, '__init__', return_value=None
            ) as initialize, mock.patch('repro.android.interface.AsyncAndroidEnv'):
                connect(args)
                initial = initialize.call_args.kwargs['a11y_method']
                android_world_controller.get_controller(adb_path=args.adb_path)
                reconnected = initialize.call_args.kwargs.get(
                    'a11y_method', android_world_controller.A11yMethod.A11Y_FORWARDER_APP)
                self.assertEqual(initial, reconnected)
                self.assertEqual(os.environ['ANDROID_WORLD_A11Y_METHOD'], method)

    def test_task_text_stays_utf8_after_a_dependency_changes_locale(self):
        # The failing recipe setup uses open(..., 'w') without an encoding.
        # Python UTF-8 mode must survive an in-process change to the C locale.
        result = subprocess.run([sys.executable, '-c', """
import locale, tempfile
locale.setlocale(locale.LC_ALL, 'C')
with tempfile.TemporaryFile(mode='w+') as stream:
    stream.write('caf\u00e9')
    stream.seek(0)
    assert stream.read() == 'caf\u00e9'
"""], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
