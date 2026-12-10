# Copyright 2026 The android_world Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Static tests for third-party category task templates."""

import ast
import base64
import csv
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import types
from unittest import mock

from absl.testing import absltest


_TASKS_PER_CATEGORY = 5
_CATEGORY_COUNT = 10


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[4]


def _category_apps_source() -> str:
  return Path(__file__).with_name("category_apps.py").read_text()


def _category_apps_module() -> ast.Module:
  return ast.parse(_category_apps_source())


def _class_definition(class_name: str) -> ast.ClassDef:
  for node in _category_apps_module().body:
    if isinstance(node, ast.ClassDef) and node.name == class_name:
      return node
  raise AssertionError(f"{class_name} not found")


def _method_definition(class_name: str, method_name: str) -> ast.FunctionDef:
  for node in _class_definition(class_name).body:
    if isinstance(node, ast.FunctionDef) and node.name == method_name:
      return node
  raise AssertionError(f"{class_name}.{method_name} not found")


def _method_source(class_name: str, method_name: str) -> str:
  source = _category_apps_source()
  method = _method_definition(class_name, method_name)
  segment = ast.get_source_segment(source, method)
  if segment is None:
    raise AssertionError(f"Could not read {class_name}.{method_name}")
  return segment


def _ordered_self_calls(class_name: str, method_name: str) -> list[str]:
  method = _method_definition(class_name, method_name)
  calls = []
  for node in ast.walk(method):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
      continue
    if not isinstance(node.func.value, ast.Name) or node.func.value.id != "self":
      continue
    calls.append((node.lineno, node.col_offset, node.func.attr))
  return [name for _, _, name in sorted(calls)]


def _class_literal(class_name: str, attribute_name: str):
  for node in _class_definition(class_name).body:
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
      continue
    target = node.targets[0]
    if isinstance(target, ast.Name) and target.id == attribute_name:
      return ast.literal_eval(node.value)
  raise AssertionError(f"{class_name}.{attribute_name} not found")


def _category_task_definitions() -> dict[str, str]:
  module = _category_apps_module()
  definitions = {}
  for node in module.body:
    if not isinstance(node, ast.Assign):
      continue
    if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
      continue
    value = node.value
    if not (
        isinstance(value, ast.Call)
        and getattr(value.func, "id", "") == "_make_category_task"
    ):
      continue
    task_name = ast.literal_eval(value.args[0])
    task_template = ast.literal_eval(value.args[2])
    definitions[task_name] = task_template
  return definitions


def _category_task_params() -> dict[str, set[str]]:
  module = _category_apps_module()
  params = {}
  for node in module.body:
    if not isinstance(node, ast.Assign):
      continue
    if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
      continue
    value = node.value
    if not (
        isinstance(value, ast.Call)
        and getattr(value.func, "id", "") == "_make_category_task"
    ):
      continue
    task_name = ast.literal_eval(value.args[0])
    fixed_params = ast.literal_eval(value.args[3])
    params[task_name] = set(fixed_params)
  return params


def _category_task_fixed_params() -> dict[str, dict[str, str]]:
  module = _category_apps_module()
  params = {}
  for node in module.body:
    if not isinstance(node, ast.Assign):
      continue
    if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
      continue
    value = node.value
    if not (
        isinstance(value, ast.Call)
        and getattr(value.func, "id", "") == "_make_category_task"
    ):
      continue
    task_name = ast.literal_eval(value.args[0])
    params[task_name] = ast.literal_eval(value.args[3])
  return params


def _category_task_rows() -> list[dict[str, str]]:
  csv_path = _repo_root() / "data" / "aw_category_task_values.csv"
  with csv_path.open() as csv_file:
    return list(csv.DictReader(csv_file))


def _category_task_tuple_names() -> list[str]:
  module = _category_apps_module()
  for node in module.body:
    if not isinstance(node, ast.Assign):
      continue
    if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
      continue
    if node.targets[0].id != "CATEGORY_APP_TASKS":
      continue
    return [
        elt.id
        for elt in node.value.elts
        if isinstance(elt, ast.Name)
    ]
  raise AssertionError("CATEGORY_APP_TASKS not found")


def _load_category_apps_for_runtime_tests():
  fake_adb_utils = types.ModuleType("android_world.env.adb_utils")
  fake_adb_utils.get_current_activity = lambda unused_controller: (None, None)
  fake_adb_utils.issue_generic_request = lambda unused_args, unused_controller: None
  fake_adb_utils.launch_app = lambda unused_package, unused_controller: None

  fake_interface = types.ModuleType("android_world.env.interface")
  fake_interface.AsyncEnv = object
  fake_env = types.ModuleType("android_world.env")
  fake_env.adb_utils = fake_adb_utils
  fake_env.interface = fake_interface

  fake_task_eval = types.ModuleType("android_world.task_evals.task_eval")

  class FakeTaskEval:

    def _check_is_initialized(self):
      return None

  fake_task_eval.TaskEval = FakeTaskEval
  fake_task_evals = types.ModuleType("android_world.task_evals")
  fake_task_evals.task_eval = fake_task_eval
  fake_android_world = types.ModuleType("android_world")
  fake_android_world.env = fake_env
  fake_android_world.task_evals = fake_task_evals

  module_name = "_category_apps_runtime_test_module"
  module_path = Path(__file__).with_name("category_apps.py")
  spec = importlib.util.spec_from_file_location(module_name, module_path)
  if spec is None or spec.loader is None:
    raise AssertionError("Could not load category_apps.py")
  module = importlib.util.module_from_spec(spec)
  stubs = {
      "android_world": fake_android_world,
      "android_world.env": fake_env,
      "android_world.env.adb_utils": fake_adb_utils,
      "android_world.env.interface": fake_interface,
      "android_world.task_evals": fake_task_evals,
      "android_world.task_evals.task_eval": fake_task_eval,
  }
  with mock.patch.dict(sys.modules, stubs):
    spec.loader.exec_module(module)
  return module


class CategoryAppsStaticTest(absltest.TestCase):

  def test_external_tasks_preserve_initialized_foreground_app(self):
    external_task = _class_definition("_ExternalAppTask")
    assignments = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in external_task.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    }
    self.assertIs(assignments["start_on_home_screen"], False)

  def test_external_task_stops_seeds_verifies_and_relaunches_in_order(self):
    calls = _ordered_self_calls("_ExternalAppTask", "initialize_task")
    initialize_source = _method_source("_ExternalAppTask", "initialize_task")
    expected_order = (
        "_force_stop_required_package",
        "_restore_baseline_snapshot",
        "_prepare_initial_state",
        "_verify_initial_state",
        "_disable_packages",
        "_relaunch_required_package",
        "_verify_launched_state",
    )
    positions = [calls.index(call) for call in expected_order]
    self.assertEqual(positions, sorted(positions), calls)
    self.assertIn("self.tear_down(env)", initialize_source)

    self.assertIs(
        _class_literal("_ExternalAppTask", "require_baseline_snapshot"), True
    )
    self.assertEqual(
        _class_literal("_ExternalAppTask", "baseline_snapshot_root"),
        "/data/local/tmp/android_world/category_snapshots",
    )
    restore_source = _method_source(
        "_ExternalAppTask", "_restore_baseline_snapshot"
    )
    self.assertIn("snapshot-missing", restore_source)
    self.assertIn("restore-failed", restore_source)
    self.assertIn("cp -a", restore_source)
    self.assertIn("restorecon -RF", restore_source)
    self.assertNotIn("restorecon -RF /data/local/tmp", restore_source)
    self.assertNotIn("|| true", restore_source)
    self.assertIn("restore-verification-failed", restore_source)
    self.assertIn("restore-evidence", restore_source)
    self.assertIn("snapshot_entries", restore_source)
    self.assertIn("target_entries", restore_source)
    self.assertIn("snapshot_owner", restore_source)
    self.assertIn("target_owner", restore_source)
    self.assertIn("snapshot_kib", restore_source)
    self.assertIn("target_kib", restore_source)
    self.assertIn("target_context", restore_source)
    self.assertIn("chcon -R", restore_source)
    self.assertIn("target_context_entries", restore_source)
    self.assertLess(restore_source.index("cp -a"), restore_source.index("restorecon"))
    self.assertLess(
        restore_source.index("restorecon"), restore_source.index("echo restored")
    )

    relaunch_source = _method_source(
        "_ExternalAppTask", "_relaunch_required_package"
    )
    self.assertIn("_force_stop_required_package", relaunch_source)
    self.assertIn("adb_utils.launch_app", relaunch_source)

    launch_oracle = _method_source(
        "_ExternalAppTask", "_launched_state_is_valid"
    )
    self.assertIn('"<hierarchy"', launch_oracle)
    self.assertIn('"keeps stopping"', launch_oracle)

  def test_external_task_teardown_stops_cleans_and_restores_packages(self):
    calls = _ordered_self_calls("_ExternalAppTask", "tear_down")
    expected_order = (
        "_force_stop_required_package",
        "_cleanup_task_state",
        "_enable_packages",
    )
    positions = [calls.index(call) for call in expected_order]
    self.assertEqual(positions, sorted(positions), calls)
    self.assertIn(
        "super().tear_down", _method_source("_ExternalAppTask", "tear_down")
    )

  def test_confirmed_fixtures_define_seed_and_cleanup_oracles(self):
    fixture_classes = (
        "_CommunicationQuikTask",
        "_ProductivitySuperProductivityTask",
        "_TravelGpsLoggerTask",
        "_HealthFastNFitnessTask",
    )
    for class_name in fixture_classes:
      self.assertIsNotNone(
          _method_definition(class_name, "_initial_state_is_valid")
      )
      self.assertIsNotNone(
          _method_definition(class_name, "_cleanup_task_state")
      )

  def test_quik_uses_live_sms_provider_database_and_direct_cleanup(self):
    self.assertEqual(
        _class_literal("_CommunicationQuikTask", "db_path"),
        "/data/data/com.android.providers.telephony/databases/mmssms.db",
    )
    cleanup = _method_source("_CommunicationQuikTask", "_delete_aw_messages")
    self.assertIn("self._sqlite", cleanup)
    self.assertIn("DELETE FROM sms", cleanup)
    self.assertIn("DELETE FROM threads", cleanup)
    self.assertNotIn("content delete", cleanup)

  def test_gpslogger_uses_scoped_roots_and_same_file_term_checks(self):
    roots = _class_literal("_TravelGpsLoggerTask", "gpx_dirs")
    self.assertIn(
        "/sdcard/Android/data/com.mendhak.gpslogger/files", roots
    )
    self.assertIn(
        "/storage/emulated/0/Android/data/com.mendhak.gpslogger/files", roots
    )
    self.assertIn("/sdcard/GPSLogger", roots)

    validator_source = _method_source("_TravelGpsLoggerTask", "_gpx_contains")
    self.assertIn("-exec grep -Fq", validator_source)
    self.assertNotIn("grep -R", validator_source)

  def test_confirmed_ui_validator_false_negatives_are_covered(self):
    fast_n_fitness = _method_source(
        "_HealthFastNFitnessTask", "is_successful"
    )
    self.assertIn('"graphs"', fast_n_fitness)

    quik = _method_source("_CommunicationQuikTask", "is_successful")
    self.assertIn("type = 3", quik)
    self.assertIn("editable=True", quik)
    self.assertIn('"15550101"', quik)
    self.assertIn('"15550102"', quik)

    super_productivity = _method_source(
        "_ProductivitySuperProductivityTask", "is_successful"
    )
    self.assertIn("editable=False", super_productivity)
    self.assertIn("backup_ok or live_ui_ok", super_productivity)
    module = _load_category_apps_for_runtime_tests()
    task = object.__new__(module._ProductivitySuperProductivityTask)
    task.validator_key = "planner_date"
    task._check_is_initialized = lambda: None
    task._required_package_is_foreground = lambda unused_env: True
    task._backup_contains = lambda unused_env, unused_terms: False
    for title, date, expected in (
        ("AW Plan smoke test", "Jul 29", 1.0),
        ("Unrelated task", "Jul 29", 0.0),
        ("AW Plan smoke test", "Jul 30", 0.0),
    ):
      with self.subTest(title=title, date=date):
        task._current_ui_xml = lambda unused_env: (
            f'<hierarchy><node text="Planner"/><node text="{title}"/>'
            f'<node text="{date}"/></hierarchy>'
        )
        self.assertEqual(task.is_successful(object()), expected)

  def test_ui_text_search_ignores_xml_coordinates_and_attributes(self):
    module = _load_category_apps_for_runtime_tests()
    task = object.__new__(module._ExternalAppTask)
    ui_xml = (
        '<hierarchy rotation="220"><node text="Visible label" '
        'bounds="[0,220][1080,2400]" resource-id="id/hidden220"/>'
        '</hierarchy>'
    )
    task._current_ui_xml = lambda unused_env: ui_xml

    self.assertTrue(task._current_ui_contains_any(object(), ("visible label",)))
    self.assertFalse(task._current_ui_contains_any(object(), ("220",)))

  def test_selected_ui_match_accepts_selected_ancestor_only(self):
    module = _load_category_apps_for_runtime_tests()
    selected = (
        '<hierarchy><node selected="true"><node text="Visa Demo Card" '
        'selected="false"/></node></hierarchy>'
    )
    unselected = (
        '<hierarchy><node selected="false"><node text="Visa Demo Card" '
        'selected="false"/></node></hierarchy>'
    )

    self.assertTrue(
        module._ExternalAppTask._ui_node_contains(
            selected, "Visa Demo Card", selected=True
        )
    )
    self.assertFalse(
        module._ExternalAppTask._ui_node_contains(
            unselected, "Visa Demo Card", selected=True
        )
    )

  def test_system_screen_validators_accept_only_target_specific_pages(self):
    social = _method_source(
        "_SocialNewPipeTask", "_notification_settings_screen_is_open"
    )
    self.assertIn('"com.android.settings"', _category_apps_source())
    self.assertIn('"new streams"', social)
    self.assertIn('"newpipe" not in ui_xml', social)
    self.assertIn('"appnotificationsettings"', social)

    terminal = _method_source("_ToolsAppManagerTask", "_terminal_state")
    self.assertIn("adb_utils.get_current_activity", terminal)
    self.assertIn("allowed_packages", terminal)
    self.assertIn('"newpipe" not in ui_xml', terminal)
    self.assertIn('"<hierarchy"', terminal)

    validator = _method_source("_ToolsAppManagerTask", "is_successful")
    self.assertNotIn("_required_package_is_foreground", validator)
    for helper in (
        "_app_info_screen_is_open",
        "_notification_screen_is_open",
        "_storage_screen_is_open",
        "_permissions_screen_is_open",
        "_defaults_screen_is_open",
    ):
      self.assertIn(helper, validator)

  def test_unrestorable_system_mutations_are_navigation_only(self):
    definitions = _category_task_definitions()
    fixed_params = _category_task_fixed_params()
    notification_task = definitions["ToolsAppManagerAdjustNotificationsTask"]
    defaults_task = definitions["ToolsAppManagerChangeDefaultsTask"]

    self.assertEqual(
        fixed_params["ToolsAppManagerAdjustNotificationsTask"][
            "notification_setting"
        ],
        "notification settings",
    )
    self.assertIn("{notification_setting}", notification_task)
    self.assertIn("page and stop there", notification_task)
    self.assertNotIn("Silent", notification_task)
    self.assertNotIn("adjust notifications", notification_task)
    self.assertEqual(
        fixed_params["ToolsAppManagerChangeDefaultsTask"]["default_setting"],
        "open supported links",
    )
    self.assertIn("{default_setting}", defaults_task)
    self.assertIn("page and stop there", defaults_task)
    self.assertNotIn("change default", defaults_task)


  def test_defines_five_templates_per_category(self):
    rows = _category_task_rows()
    self.assertLen(rows, _CATEGORY_COUNT * _TASKS_PER_CATEGORY)

    counts = {}
    for row in rows:
      counts[row["category"]] = counts.get(row["category"], 0) + 1

    self.assertLen(counts, _CATEGORY_COUNT)
    self.assertTrue(
        all(count == _TASKS_PER_CATEGORY for count in counts.values()),
        counts,
    )

  def test_task_source_csv_and_metadata_stay_in_sync(self):
    definitions = _category_task_definitions()
    rows = _category_task_rows()
    task_names = [row["task_class"] for row in rows]

    self.assertLen(definitions, _CATEGORY_COUNT * _TASKS_PER_CATEGORY)
    self.assertEqual(set(definitions), set(task_names))
    self.assertLen(set(definitions.values()), len(definitions))

    metadata_path = _repo_root() / "benchmark" / "android_world" / "task_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata_by_name = {item["task_name"]: item for item in metadata}

    for task_name, task_template in definitions.items():
      self.assertIn(task_name, metadata_by_name)
      self.assertEqual(
          metadata_by_name[task_name]["task_template"], task_template
      )

  def test_category_tuple_contains_all_split_tasks(self):
    definitions = _category_task_definitions()
    tuple_names = _category_task_tuple_names()
    self.assertLen(tuple_names, _CATEGORY_COUNT * _TASKS_PER_CATEGORY)
    self.assertEqual(set(tuple_names), set(definitions))
    self.assertLen(tuple_names, len(set(tuple_names)))

  def test_registry_uses_category_task_tuple(self):
    registry_path = _repo_root() / "benchmark" / "android_world" / "registry.py"
    registry_source = registry_path.read_text()
    self.assertIn("*category_apps.CATEGORY_APP_TASKS", registry_source)

  def test_csv_specific_value_keys_match_task_params(self):
    params_by_task = _category_task_params()
    for row in _category_task_rows():
      specific_values = row["specific_values"]
      csv_keys = {
          part.split("=", 1)[0].strip()
          for part in specific_values.split(";")
          if "=" in part
      }
      self.assertLessEqual(csv_keys, params_by_task[row["task_class"]])

  def test_templates_avoid_known_unsupported_flows(self):
    definitions = _category_task_definitions()
    source = Path(__file__).with_name("category_apps.py").read_text()

    self.assertNotIn("SocialNewPipeSavePostTask", definitions)
    self.assertNotIn("FinanceMyExpensesViewBreakdownTask", definitions)
    self.assertNotIn("ToolsAppManagerClearCacheTask", definitions)

    all_templates = "\n".join(definitions.values())
    self.assertNotIn("AW_Seoul_Trip.gpx", all_templates)
    self.assertNotIn("subscription notification setting", all_templates)
    self.assertNotIn("clear cache", all_templates.lower())

    self.assertNotIn("US_California_Chico.mwm", source)
    self.assertNotIn("WorldCoasts.mwm", source)


class CategoryAppsQuikRuntimeTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.module = _load_category_apps_for_runtime_tests()

  def _open_thread_task(self, activity: str):
    task = object.__new__(self.module._CommunicationQuikTask)
    task.validator_key = "open_thread"
    task._sqlite_ints = lambda unused_env, unused_path, unused_sql: [1]
    task._current_ui_xml = lambda unused_env: (
        '<hierarchy><node text="AW_SEED Deployment checklist is ready" '
        'resource-id="dev.octoshrimpy.quik.fdroid:id/body"/></hierarchy>'
    )
    self.module.adb_utils.get_current_activity = (
        lambda unused_controller: (activity, None)
    )
    return task

  def test_open_thread_rejects_inbox_preview(self):
    task = self._open_thread_task(
        "dev.octoshrimpy.quik.fdroid/"
        "dev.octoshrimpy.quik.feature.main.MainActivity"
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 0.0)

  def test_open_thread_accepts_compose_activity(self):
    task = self._open_thread_task(
        "dev.octoshrimpy.quik.fdroid/"
        "dev.octoshrimpy.quik.feature.compose.ComposeActivity"
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 1.0)


class CategoryAppsSystemScreenRuntimeTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.module = _load_category_apps_for_runtime_tests()

  def _tools_task(self, activity: str, ui_xml: str, validator_key: str):
    task = object.__new__(self.module._ToolsAppManagerTask)
    task.validator_key = validator_key
    self.module.adb_utils.get_current_activity = (
        lambda unused_controller: (activity, None)
    )
    task._current_ui_xml = lambda unused_env: ui_xml
    return task

  def _newpipe_task(self, activity: str, ui_xml: str):
    task = object.__new__(self.module._SocialNewPipeTask)
    task.validator_key = "review_notifications"
    self.module.adb_utils.get_current_activity = (
        lambda unused_controller: (activity, None)
    )
    task._current_ui_xml = lambda unused_env: ui_xml
    return task

  def test_tools_notification_rejects_app_info_row_false_positive(self):
    task = self._tools_task(
        "com.android.settings/.applications.InstalledAppDetails",
        '<hierarchy><node text="NewPipe"/><node text="Notifications"/>'
        '<node text="Permissions"/></hierarchy>',
        "adjust_notifications",
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 0.0)

  def test_tools_notification_accepts_target_settings_activity(self):
    task = self._tools_task(
        "com.android.settings/.Settings$AppNotificationSettingsActivity",
        '<hierarchy><node text="NewPipe"/>'
        '<node text="Allow notifications"/></hierarchy>',
        "adjust_notifications",
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 1.0)

  def test_tools_app_manager_detail_activity_is_accepted(self):
    task = self._tools_task(
        "io.github.muntashirakon.AppManager/.details.AppDetailsActivity",
        '<hierarchy><node text="NewPipe"/>'
        '<node text="App info" selected="true"/></hierarchy>',
        "open_app_info",
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 1.0)

  def test_tools_app_manager_selected_permissions_tab_is_accepted(self):
    task = self._tools_task(
        "io.github.muntashirakon.AppManager/.details.AppDetailsActivity",
        '<hierarchy><node text="NewPipe"/>'
        '<node text="App info" selected="false"/>'
        '<node text="Uses permissions" selected="true"/></hierarchy>',
        "open_permissions",
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 1.0)

  def test_tools_app_manager_unselected_permissions_tab_is_rejected(self):
    task = self._tools_task(
        "io.github.muntashirakon.AppManager/.details.AppDetailsActivity",
        '<hierarchy><node text="NewPipe"/>'
        '<node text="App info" selected="true"/>'
        '<node text="Uses permissions" selected="false"/></hierarchy>',
        "open_permissions",
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 0.0)

  def test_each_tools_system_destination_accepts_its_resumed_activity(self):
    cases = (
        (
            "open_app_info",
            "com.android.settings/.applications.InstalledAppDetails",
            '<hierarchy><node text="NewPipe"/><node text="Uninstall"/>'
            '<node text="Force stop"/></hierarchy>',
        ),
        (
            "view_storage",
            "com.android.settings/.applications.AppStorageSettings",
            '<hierarchy><node text="NewPipe"/>'
            '<node text="Storage &amp; cache"/></hierarchy>',
        ),
        (
            "open_permissions",
            "com.android.permissioncontroller/.permission.ui."
            "ManagePermissionsActivity",
            '<hierarchy><node text="NewPipe permissions"/>'
            '<node text="Allowed"/></hierarchy>',
        ),
        (
            "change_defaults",
            "com.android.settings/.applications.OpenSupportedLinks",
            '<hierarchy><node text="NewPipe"/>'
            '<node text="Open by default"/></hierarchy>',
        ),
    )
    env = types.SimpleNamespace(controller=object())

    for validator_key, activity, ui_xml in cases:
      with self.subTest(validator_key=validator_key):
        task = self._tools_task(activity, ui_xml, validator_key)
        self.assertEqual(task.is_successful(env), 1.0)

  def test_app_info_rows_do_not_satisfy_destination_pages(self):
    activity = "com.android.settings/.applications.InstalledAppDetails"
    ui_xml = (
        '<hierarchy><node text="NewPipe"/>'
        '<node text="Storage &amp; cache"/><node text="Permissions"/>'
        '<node text="Open by default"/></hierarchy>'
    )
    env = types.SimpleNamespace(controller=object())

    for validator_key in (
        "view_storage",
        "open_permissions",
        "change_defaults",
    ):
      with self.subTest(validator_key=validator_key):
        task = self._tools_task(activity, ui_xml, validator_key)
        self.assertEqual(task.is_successful(env), 0.0)

  def test_tools_terminal_rejects_wrong_target(self):
    task = self._tools_task(
        "com.android.settings/.Settings$AppNotificationSettingsActivity",
        '<hierarchy><node text="VLC"/>'
        '<node text="Allow notifications"/></hierarchy>',
        "adjust_notifications",
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 0.0)

  def test_social_notification_accepts_newpipe_system_settings(self):
    task = self._newpipe_task(
        "com.android.settings/.Settings$AppNotificationSettingsActivity",
        '<hierarchy><node text="NewPipe"/>'
        '<node text="New streams"/></hierarchy>',
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 1.0)

  def test_social_notification_rejects_unrelated_settings(self):
    task = self._newpipe_task(
        "com.android.settings/.Settings$AppNotificationSettingsActivity",
        '<hierarchy><node text="VLC"/>'
        '<node text="Allow notifications"/></hierarchy>',
    )
    env = types.SimpleNamespace(controller=object())

    self.assertEqual(task.is_successful(env), 0.0)


class CategoryAppsEasyFitnessRuntimeTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.module = _load_category_apps_for_runtime_tests()

  def _task(self):
    return object.__new__(self.module._HealthFastNFitnessTask)

  def test_seeded_profile_selection_rewrites_only_current_profile(self):
    task = self._task()
    original = (
        '<?xml version="1.0" encoding="utf-8" standalone="yes" ?>'
        '<map><boolean name="intro014Launched" value="true" />'
        '<long name="currentProfil" value="1" />'
        '<string name="kept">baseline</string></map>'
    )
    commands = []

    def adb_shell(unused_env, command):
      commands.append(command)
      return original if len(commands) == 1 else "updated\n"

    task._adb_shell = adb_shell
    task._select_seeded_profile(object())

    self.assertLen(commands, 2)
    payload_prefix = commands[1].split(" | base64 -d", 1)[0]
    encoded = shlex.split(payload_prefix)[-1]
    updated = self.module.element_tree.fromstring(base64.b64decode(encoded))
    current = [
        node.attrib["value"]
        for node in updated.findall("long")
        if node.attrib.get("name") == "currentProfil"
    ]
    self.assertEqual(current, ["9001"])
    self.assertEqual(updated.find("string").text, "baseline")
    self.assertIn('tmp="$prefs.awtmp"', commands[1])
    self.assertIn('cat "$tmp" > "$prefs"', commands[1])

  def test_active_profile_requires_one_long_in_shared_preferences_map(self):
    task = self._task()
    responses = (
        '<map><long name="currentProfil" value="9001" /></map>',
        '<map><long name="currentProfil" value="1" />'
        '<long name="currentProfil" value="9001" /></map>',
        '<not-a-map><long name="currentProfil" value="9001" /></not-a-map>',
    )
    expected = (9001, None, None)
    for preferences, profile_id in zip(responses, expected):
      with self.subTest(preferences=preferences):
        task._adb_shell = lambda unused_env, unused_command: preferences
        self.assertEqual(task._active_profile_id(object()), profile_id)

  def test_initial_fixture_is_valid_only_for_selected_seed_profile(self):
    task = self._task()
    # The baseline contains three exercise definitions and no target workout.
    task._sqlite_ints = lambda unused_env, unused_path, unused_sql: [1, 3, 1, 0, 0]
    task._active_profile_id = lambda unused_env: 9001
    self.assertTrue(task._initial_state_is_valid(object()))

    task._active_profile_id = lambda unused_env: 1
    self.assertFalse(task._initial_state_is_valid(object()))

  def test_profile_scoped_seeds_and_validators_require_seed_profile(self):
    initial = _method_source(
        "_HealthFastNFitnessTask", "_initial_state_is_valid"
    )
    validator = _method_source("_HealthFastNFitnessTask", "is_successful")
    self.assertGreaterEqual(initial.count("profil_id = 9001"), 2)
    self.assertGreaterEqual(validator.count("profil_id = 9001"), 3)


if __name__ == "__main__":
  absltest.main()
