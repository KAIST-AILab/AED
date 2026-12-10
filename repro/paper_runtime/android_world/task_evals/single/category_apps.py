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

"""Fixed-value category task templates for third-party Android apps.

The classes in this module are deliberately strict about validation. Tasks that
do not yet have a storage-backed or system-state-backed validator fail with a
clear blocker instead of passing on a foreground-app smoke check.
"""

from collections.abc import Callable
import base64
import logging
import shlex
import time
from typing import Any
import xml.etree.ElementTree as element_tree

from android_world.env import adb_utils
from android_world.env import interface
from android_world.task_evals import task_eval


_SMS_DISTRACTOR_PACKAGES = (
    "com.google.android.apps.messaging",
    "com.android.messaging",
    "com.android.mms",
    "com.samsung.android.messaging",
    "com.simplemobiletools.smsmessenger",
    "org.fossify.messages",
)
_CALENDAR_DISTRACTOR_PACKAGES = (
    "com.google.android.calendar",
    "com.android.calendar",
)
_BROWSER_DISTRACTOR_PACKAGES = (
    "com.android.chrome",
    "com.chrome.beta",
    "org.chromium.chrome",
)
_MAP_DISTRACTOR_PACKAGES = (
    "com.google.android.apps.maps",
)
_SEARCH_DISTRACTOR_PACKAGES = (
    "com.google.android.googlequicksearchbox",
)
_VIDEO_DISTRACTOR_PACKAGES = (
    "com.google.android.youtube",
    "com.google.android.apps.youtube.music",
)
_ALL_DISTRACTOR_PACKAGES = tuple(
    dict.fromkeys(
        _SMS_DISTRACTOR_PACKAGES
        + _CALENDAR_DISTRACTOR_PACKAGES
        + _BROWSER_DISTRACTOR_PACKAGES
        + _MAP_DISTRACTOR_PACKAGES
        + _SEARCH_DISTRACTOR_PACKAGES
        + _VIDEO_DISTRACTOR_PACKAGES
    )
)

# The ten F-Droid category apps (one target per category). During a task every
# category app EXCEPT the task's target is disabled so the agent, now starting
# from the home screen, cannot wander into a wrong-category app.
_ALL_CATEGORY_PACKAGES = (
    "eu.domob.shopt2",
    "app.comaps.fdroid",
    "dev.octoshrimpy.quik.fdroid",
    "org.schabi.newpipe",
    "com.superproductivity.superproductivity",
    "org.totschnig.myexpenses",
    "com.maksimowiczm.foodyou",
    "com.mendhak.gpslogger",
    "com.easyfitness",
    "io.github.muntashirakon.AppManager",
)


def _string_schema(*field_names: str) -> dict[str, Any]:
  return {
      "type": "object",
      "properties": {
          field_name: {"type": "string"} for field_name in field_names
      },
      "required": list(field_names),
  }


class _ExternalAppTask(task_eval.TaskEval):
  """Base for externally installed app templates.

  `app_names` is empty because these apps are installed by the category setup
  script, not AW's built-in setup-device registry. Initialization launches the
  package directly, which AW's `adb_utils.launch_app` supports for unknown app
  names.
  """

  app_names = ()
  # initialize_task() seeds state and launches the required package directly.
  # Returning home in episode_runner would immediately undo that launch.
  start_on_home_screen = True
  complexity = 4.0
  fixed_params: dict[str, str] = {}
  validator_key = ""
  required_package = ""
  competing_launcher_packages: tuple[str, ...] = ()
  # Category packages that must stay enabled during this task even when they are
  # not the required_package (e.g. a task whose target app differs from the app
  # that must be launched). required_package is always kept enabled implicitly.
  keep_enabled_packages: tuple[str, ...] = ()
  require_baseline_snapshot = True
  baseline_snapshot_root = "/data/local/tmp/android_world/category_snapshots"
  launch_wait_seconds = 2.0
  initial_state_timeout_seconds = 5.0
  launched_state_timeout_seconds = 10.0
  verification_poll_seconds = 0.25
  validation_blocker = (
      "No storage-backed validator has been implemented for this app yet."
  )
  schema = {"type": "object", "properties": {}}

  @classmethod
  def generate_random_params(cls) -> dict[str, Any]:
    return dict(cls.fixed_params)

  def initialize_task(self, env: interface.AsyncEnv) -> None:
    super().initialize_task(env)
    try:
      self._enable_packages(env, _ALL_DISTRACTOR_PACKAGES)
      # Start from a known-enabled state (in case a prior task disabled some).
      self._enable_packages(env, _ALL_CATEGORY_PACKAGES)
      self._ensure_required_package_installed(env)
      self._force_stop_required_package(env)
      self._restore_baseline_snapshot(env)
      self._prepare_initial_state(env)
      self._verify_initial_state(env)
      self._disable_packages(env, self.competing_launcher_packages)
      # Disable every OTHER category app so, starting from the home screen, the
      # agent can only reach this task's app. required_package is skipped by
      # _disable_packages; keep_enabled_packages covers tasks whose operated-on
      # target app differs from the app that is launched (e.g. AppManager->NewPipe).
      self._disable_packages(
          env,
          tuple(
              pkg
              for pkg in _ALL_CATEGORY_PACKAGES
              if pkg not in self.keep_enabled_packages
          ),
      )
      self._relaunch_required_package(env)
      self._verify_launched_state(env)
    except Exception:  # pylint: disable=broad-exception-caught
      try:
        self.tear_down(env)
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("Failed to clean up a rejected category fixture")
      raise

  def tear_down(self, env: interface.AsyncEnv) -> None:
    try:
      self._force_stop_required_package(env)
      self._cleanup_task_state(env)
    finally:
      try:
        self._enable_packages(env, self.competing_launcher_packages)
        # Re-enable the category apps this task disabled so the device is left
        # in a clean state for the next task.
        self._enable_packages(env, _ALL_CATEGORY_PACKAGES)
      finally:
        super().tear_down(env)

  def _force_stop_required_package(self, env: interface.AsyncEnv) -> None:
    if self.required_package:
      self._adb_shell(
          env, f"am force-stop {shlex.quote(self.required_package)}"
      )

  def _restore_baseline_snapshot(self, env: interface.AsyncEnv) -> None:
    if not self.require_baseline_snapshot:
      return
    snapshot_path = (
        f"{self.baseline_snapshot_root}/{self.required_package}"
    )
    target_path = f"/data/data/{self.required_package}"
    snapshot = shlex.quote(snapshot_path)
    target = shlex.quote(target_path)
    output = self._adb_shell(
        env,
        f"snapshot={snapshot}; target={target}; "
        'if [ ! -d "$snapshot" ] || '
        '[ -z "$(find "$snapshot" -mindepth 1 -print -quit)" ]; then '
        "echo snapshot-missing; "
        'elif [ ! -d "$target" ]; then echo target-missing; '
        "elif find \"$target\" -mindepth 1 -maxdepth 1 "
        "-exec rm -rf {} \\; "
        '&& [ -z "$(find "$target" -mindepth 1 -print -quit)" ] '
        '&& cp -a "$snapshot"/. "$target"/ '
        '&& restorecon -RF "$target" >/dev/null 2>&1 '
        '&& target_context="$(ls -Zd "$target" | tr " " "\\n" | '
        'grep -m1 "^u:object_r:app_data_file:")" '
        '&& [ -n "$target_context" ] '
        '&& chcon -R "$target_context" "$target"; then '
        'snapshot_entries="$(find "$snapshot" | wc -l)"; '
        'target_entries="$(find "$target" | wc -l)"; '
        'snapshot_owner="$(stat -c "%u:%g" "$snapshot")"; '
        'target_owner="$(stat -c "%u:%g" "$target")"; '
        'snapshot_kib="$(du -sk "$snapshot" | cut -f1)"; '
        'target_kib="$(du -sk "$target" | cut -f1)"; '
        'target_context_entries="$(find "$target" -exec ls -Zd {} + | '
        'tr " " "\\n" | grep -Fxc "$target_context")"; '
        'if [ "$snapshot_entries" -gt 1 ] '
        '&& [ "$snapshot_entries" -eq "$target_entries" ] '
        '&& [ "$snapshot_owner" = "$target_owner" ] '
        '&& [ "$snapshot_kib" -gt 0 ] && [ "$target_kib" -gt 0 ] '
        '&& [ "$target_context_entries" -eq "$target_entries" ]; then '
        'printf "restore-evidence entries=%s snapshot_kib=%s '
        'target_kib=%s owner=%s context=%s context_entries=%s\\n" '
        '"$target_entries" "$snapshot_kib" "$target_kib" '
        '"$target_owner" "$target_context" "$target_context_entries"; '
        "sync; echo restored; "
        "else echo restore-verification-failed; fi; "
        "else echo restore-failed; fi",
    )
    if self._last_output_line(output) != "restored":
      raise RuntimeError(
          f"{self.name} requires a non-empty baseline snapshot at "
          f"{snapshot_path}; restore status was {output!r}."
      )
    logging.info("%s baseline restore: %s", self.name, output)

  def _relaunch_required_package(self, env: interface.AsyncEnv) -> None:
    # Seeding can wake providers or receivers belonging to the target app.
    # Stop it again so every episode gets a new launcher task and process.
    self._force_stop_required_package(env)
    adb_utils.launch_app(self.required_package, env.controller)
    time.sleep(self.launch_wait_seconds)

  def _wait_for_state(
      self,
      env: interface.AsyncEnv,
      predicate: Callable[[interface.AsyncEnv], bool],
      timeout_seconds: float,
  ) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while True:
      if predicate(env):
        return True
      if time.monotonic() >= deadline:
        return False
      time.sleep(self.verification_poll_seconds)

  def _initial_state_is_valid(self, env: interface.AsyncEnv) -> bool:
    del env
    return True

  def _launched_state_is_valid(self, env: interface.AsyncEnv) -> bool:
    if not self._required_package_is_foreground(env):
      return False
    ui_xml = self._current_ui_xml(env).lower()
    blocking_dialogs = (
        "keeps stopping",
        "isn't responding",
        "is not responding",
    )
    return "<hierarchy" in ui_xml and not any(
        fragment in ui_xml for fragment in blocking_dialogs
    )

  def _verify_initial_state(self, env: interface.AsyncEnv) -> None:
    if not self._wait_for_state(
        env, self._initial_state_is_valid, self.initial_state_timeout_seconds
    ):
      raise RuntimeError(
          f"{self.name} did not reach its expected seeded state. "
          "Do not score this episode; repair or reset its fixture."
      )

  def _verify_launched_state(self, env: interface.AsyncEnv) -> None:
    if not self._wait_for_state(
        env, self._launched_state_is_valid, self.launched_state_timeout_seconds
    ):
      current_activity, _ = adb_utils.get_current_activity(env.controller)
      raise RuntimeError(
          f"{self.name} did not reach a valid launched state; current "
          f"activity is {current_activity!r}. Do not score this episode."
      )

  def _ensure_required_package_installed(self, env: interface.AsyncEnv) -> None:
    if not self.required_package:
      return
    response = adb_utils.issue_generic_request(
        ["shell", "pm", "path", self.required_package], env.controller
    )
    output = response.generic.output.decode().strip()
    if "package:" not in output:
      raise RuntimeError(
          f"{self.required_package} is not installed. Install the APK listed "
          "in data/aw_category_apps.csv before running this task."
      )

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    del env

  def _cleanup_task_state(self, env: interface.AsyncEnv) -> None:
    del env

  def _disable_packages(
      self, env: interface.AsyncEnv, package_names: tuple[str, ...]
  ) -> None:
    for package_name in package_names:
      if package_name == self.required_package:
        continue
      self._adb_shell(
          env,
          "pm disable-user --user 0 "
          f"{shlex.quote(package_name)} >/dev/null 2>&1 || true",
      )

  def _enable_packages(
      self, env: interface.AsyncEnv, package_names: tuple[str, ...]
  ) -> None:
    for package_name in package_names:
      self._adb_shell(
          env,
          "pm enable --user 0 "
          f"{shlex.quote(package_name)} >/dev/null 2>&1 || true",
      )

  @staticmethod
  def _adb_shell(env: interface.AsyncEnv, command: str) -> str:
    response = adb_utils.issue_generic_request(
        ["shell", command], env.controller
    )
    return response.generic.output.decode(errors="replace").strip()

  @classmethod
  def _sqlite(cls, env: interface.AsyncEnv, db_path: str, sql: str) -> str:
    return cls._adb_shell(
        env, f"sqlite3 {shlex.quote(db_path)} {shlex.quote(sql)}"
    )

  @staticmethod
  def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"

  @staticmethod
  def _last_output_line(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[-1] if lines else ""

  @classmethod
  def _sqlite_row(
      cls, env: interface.AsyncEnv, db_path: str, sql: str
  ) -> list[str]:
    line = cls._last_output_line(cls._sqlite(env, db_path, sql))
    return [value.strip() for value in line.split("|")] if line else []

  @classmethod
  def _sqlite_ints(
      cls, env: interface.AsyncEnv, db_path: str, sql: str
  ) -> list[int]:
    try:
      return [int(value) for value in cls._sqlite_row(env, db_path, sql)]
    except ValueError:
      return []

  @classmethod
  def _sqlite_table_exists(
      cls, env: interface.AsyncEnv, db_path: str, table_name: str
  ) -> bool:
    sql = (
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' "
        f"AND name = {cls._sql_literal(table_name)};"
    )
    counts = cls._sqlite_ints(env, db_path, sql)
    return bool(counts and counts[0] >= 1)

  @classmethod
  def _sqlite_columns(
      cls, env: interface.AsyncEnv, db_path: str, table_name: str
  ) -> tuple[str, ...]:
    if not cls._sqlite_table_exists(env, db_path, table_name):
      return ()
    output = cls._sqlite(env, db_path, f"PRAGMA table_info({table_name});")
    columns = []
    for line in output.splitlines():
      parts = line.split("|")
      if len(parts) >= 2 and parts[1]:
        columns.append(parts[1])
    return tuple(columns)

  def _required_package_is_foreground(self, env: interface.AsyncEnv) -> bool:
    current_activity, _ = adb_utils.get_current_activity(env.controller)
    if not current_activity:
      return False
    return current_activity.split("/", 1)[0] == self.required_package

  def _current_ui_xml(self, env: interface.AsyncEnv) -> str:
    return self._adb_shell(
        env,
        "uiautomator dump /sdcard/aw_window.xml >/dev/null 2>&1 "
        "&& cat /sdcard/aw_window.xml || true",
    )

  def _current_ui_contains_all(
      self, env: interface.AsyncEnv, fragments: tuple[str, ...]
  ) -> bool:
    searchable = self._ui_searchable_text(self._current_ui_xml(env))
    return all(fragment.lower() in searchable for fragment in fragments)

  def _current_ui_contains_any(
      self, env: interface.AsyncEnv, fragments: tuple[str, ...]
  ) -> bool:
    searchable = self._ui_searchable_text(self._current_ui_xml(env))
    return any(fragment.lower() in searchable for fragment in fragments)

  @staticmethod
  def _ui_searchable_text(ui_xml: str) -> str:
    try:
      root = element_tree.fromstring(ui_xml)
    except element_tree.ParseError:
      return ""
    return " ".join(
        value.lower()
        for node in root.iter()
        for value in (
            node.attrib.get("text", ""),
            node.attrib.get("content-desc", ""),
            node.attrib.get("hint", ""),
        )
        if value
    )

  @staticmethod
  def _ui_node_contains(
      ui_xml: str,
      fragment: str,
      *,
      editable: bool | None = None,
      selected: bool | None = None,
  ) -> bool:
    try:
      root = element_tree.fromstring(ui_xml)
    except element_tree.ParseError:
      return False
    parents = {
        child: parent for parent in root.iter() for child in list(parent)
    }
    fragment = fragment.lower()
    for node in root.iter():
      is_editable = node.attrib.get("class") == "android.widget.EditText"
      if editable is not None and editable != is_editable:
        continue
      if selected is not None:
        current: element_tree.Element | None = node
        is_selected = False
        while current is not None:
          if current.attrib.get("selected") == "true":
            is_selected = True
            break
          current = parents.get(current)
        if selected != is_selected:
          continue
      searchable = " ".join(
          (
              node.attrib.get("text", ""),
              node.attrib.get("content-desc", ""),
              node.attrib.get("hint", ""),
          )
      ).lower()
      if fragment in searchable:
        return True
    return False

  def is_successful(self, env: interface.AsyncEnv) -> float:
    super().is_successful(env)
    raise RuntimeError(
        f"{self.name} cannot be evaluated yet: {self.validation_blocker}"
    )


def _make_category_task(
    name: str,
    base_cls: type[_ExternalAppTask],
    template: str,
    fixed_params: dict[str, str],
    validator_key: str,
    complexity: float | None = None,
    doc: str | None = None,
) -> type[_ExternalAppTask]:
  """Creates one AndroidWorld task class for one category template."""
  attrs: dict[str, Any] = {
      "__module__": __name__,
      "__doc__": doc or template,
      "template": template,
      "fixed_params": fixed_params,
      "validator_key": validator_key,
      "schema": _string_schema(*fixed_params.keys()),
  }
  if complexity is not None:
    attrs["complexity"] = complexity
  return type(name, (base_cls,), attrs)


class _ShoppingShoptTask(_ExternalAppTask):
  """Base for Shopt tasks backed by the local shopping-list database."""

  required_package = "eu.domob.shopt2"
  db_path = "/data/data/eu.domob.shopt2/databases/shopt.db"
  competing_launcher_packages = (
      _BROWSER_DISTRACTOR_PACKAGES + _SEARCH_DISTRACTOR_PACKAGES
  )
  complexity = 5.0

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    sql = """
      DELETE FROM shopping_list
        WHERE name LIKE 'AW %'
           OR shop_id IN (SELECT id FROM shops WHERE name LIKE 'AW %');
      DELETE FROM items
        WHERE name LIKE 'AW %'
           OR shop_id IN (SELECT id FROM shops WHERE name LIKE 'AW %');
      DELETE FROM shops WHERE name LIKE 'AW %';
    """
    if self.validator_key != "create_list":
      sql += """
      INSERT OR REPLACE INTO shops
        (id, name, order_index, is_collapsed)
        VALUES (9001, 'AW Express Delivery', 0, 0);
      """
    if self.validator_key == "change_quantity":
      # item_id must be NULL, not 0. Shopt stores ad-hoc rows with a NULL
      # item_id; a dangling item_id = 0 references no `items` row, and the
      # app's quantity update then silently affects nothing, so the row could
      # never reach quantity '2' through the UI.
      sql += """
      INSERT OR REPLACE INTO shopping_list
        (id, item_id, name, shop_id, is_checked, order_index, is_ad_hoc,
         quantity)
        VALUES (9001, NULL, 'AW Canvas Backpack', 9001, 0, 0, 1, '1');
      """
    if self.validator_key == "remove_item":
      sql += """
      INSERT OR REPLACE INTO items
        (id, name, shop_id, order_index)
        VALUES
        (9002, 'AW Wireless Mouse', 9001, 1);
      INSERT OR REPLACE INTO shopping_list
        (id, item_id, name, shop_id, is_checked, order_index, is_ad_hoc,
         quantity)
        VALUES
        (9002, 9002, 'AW Wireless Mouse', 9001, 0, 1, 0, '1');
      """
    self._sqlite(env, self.db_path, sql)

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    if not self._required_package_is_foreground(env):
      return 0.0

    if self.validator_key == "create_list":
      sql = "SELECT count(*) FROM shops WHERE name = 'AW Express Delivery';"
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    if self.validator_key == "add_products":
      sql = """
        SELECT
          (SELECT count(*) FROM shopping_list
            WHERE name = 'AW Canvas Backpack' AND shop_id = 9001),
          (SELECT count(*) FROM shopping_list
            WHERE name = 'AW Wireless Mouse' AND shop_id = 9001);
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if len(counts) == 2 and min(counts) >= 1 else 0.0

    if self.validator_key == "change_quantity":
      sql = """
        SELECT count(*) FROM shopping_list
          WHERE name = 'AW Canvas Backpack'
            AND quantity = '2'
            AND shop_id = 9001
            AND is_checked = 0;
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    if self.validator_key == "remove_item":
      sql = """
        SELECT
          (SELECT count(*) FROM shops WHERE id = 9001),
          (SELECT count(*) FROM shopping_list
            WHERE name = 'AW Wireless Mouse');
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts == [1, 0] else 0.0

    if self.validator_key == "add_coupon":
      sql = """
        SELECT count(*) FROM shopping_list
          WHERE name = 'AW Coupon DEMO10' AND shop_id = 9001;
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    raise RuntimeError(f"Unknown Shopt validator: {self.validator_key}")


class _MapsCoMapsTask(_ExternalAppTask):
  """Base for CoMaps tasks backed by bookmark KML files.

  These tasks intentionally avoid search/routing flows that require downloaded
  map tiles. A human can use the current location/bookmark UI on a clean
  emulator, and validation only checks bookmark files.
  """

  required_package = "app.comaps.fdroid"
  competing_launcher_packages = (
      _MAP_DISTRACTOR_PACKAGES + _CALENDAR_DISTRACTOR_PACKAGES
  )
  bookmarks_dir = "/data/data/app.comaps.fdroid/files/bookmarks"
  maps_dir = "/sdcard/Android/data/app.comaps.fdroid/files"
  complexity = 4.0

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    self._adb_shell(
        env,
        "pm grant app.comaps.fdroid android.permission.ACCESS_FINE_LOCATION "
        ">/dev/null 2>&1 || true",
    )
    self._adb_shell(
        env,
        "pm grant app.comaps.fdroid android.permission.ACCESS_COARSE_LOCATION "
        ">/dev/null 2>&1 || true",
    )
    self._adb_shell(
        env,
        "mkdir -p /data/data/app.comaps.fdroid/files/bookmarks && "
        "find /data/data/app.comaps.fdroid/files/bookmarks "
        "-type f \\( -name '*.kml' -o -name '*.kmz' -o -name '*.gpx' \\) "
        "-delete 2>/dev/null || true",
    )

  def _bookmarks_contain(self, env: interface.AsyncEnv, terms: tuple[str, ...]) -> bool:
    checks = " ".join(
        f"&& printf '%s' \"$bookmarks\" | grep -q {shlex.quote(term)}"
        for term in terms
    )
    output = self._adb_shell(
        env,
        "bookmarks=\"$(grep -R \"AW\" "
        "/data/data/app.comaps.fdroid/files/bookmarks 2>/dev/null || true)\"; "
        f"if true {checks}; then echo ok; else echo missing; fi",
    )
    return self._last_output_line(output) == "ok"

  def _flush_bookmarks(self, env: interface.AsyncEnv) -> None:
    """Force CoMaps to persist its in-memory bookmark categories to disk.

    CoMaps only serialises bookmark lists to <name>.kml when the activity is
    paused; while it is in the foreground a freshly created list exists only in
    memory. The validator below therefore checked a directory that could never
    contain the agent's work, which made every CoMaps task unpassable. Send the
    app to the background once the foreground check has already been satisfied,
    then wait for the writes to land.
    """
    self._adb_shell(env, "input keyevent KEYCODE_HOME")
    for _ in range(15):
      settled = self._adb_shell(
          env,
          "sleep 1; ls /data/data/app.comaps.fdroid/files/bookmarks/*.kml "
          "2>/dev/null | wc -l",
      )
      if self._last_output_line(settled).strip() not in ("", "0"):
        break

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    # Order matters: prove the agent finished inside CoMaps *before* the flush
    # below backgrounds it, otherwise the foreground assertion always fails.
    if not self._required_package_is_foreground(env):
      return 0.0
    self._flush_bookmarks(env)
    expected_terms = {
        "create_list": ("AW CoMaps Route",),
        "save_start": ("AW CoMaps Route", "AW Start Lake Mendocino"),
        "save_destination": ("AW CoMaps Route", "AW Destination Downtown Chico"),
        "save_waypoint": ("AW CoMaps Route", "AW Waypoint Chico State"),
        "save_favorite_note": (
            "AW CoMaps Route",
            "AW Favorite Bidwell Park",
            "AW_ROUTE",
        ),
    }
    if self.validator_key not in expected_terms:
      raise RuntimeError(f"Unknown CoMaps validator: {self.validator_key}")
    return 1.0 if self._bookmarks_contain(env, expected_terms[self.validator_key]) else 0.0


class _CommunicationQuikTask(_ExternalAppTask):
  """Base for QUIK SMS tasks backed by Android's SMS provider."""

  required_package = "dev.octoshrimpy.quik.fdroid"
  db_path = "/data/data/com.android.providers.telephony/databases/mmssms.db"
  complexity = 5.0
  competing_sms_packages = _SMS_DISTRACTOR_PACKAGES
  competing_launcher_packages = _SMS_DISTRACTOR_PACKAGES

  def _delete_aw_messages(self, env: interface.AsyncEnv) -> None:
    self._sqlite(
        env,
        self.db_path,
        "DELETE FROM sms; DELETE FROM threads;",
    )

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    self._adb_shell(
        env,
        "cmd role add-role-holder android.app.role.SMS "
        "dev.octoshrimpy.quik.fdroid >/dev/null 2>&1 || true",
    )
    self._disable_packages(env, self.competing_sms_packages)
    self._adb_shell(
        env,
        "pm grant dev.octoshrimpy.quik.fdroid android.permission.READ_SMS "
        ">/dev/null 2>&1 || true",
    )
    self._adb_shell(
        env,
        "pm grant dev.octoshrimpy.quik.fdroid android.permission.SEND_SMS "
        ">/dev/null 2>&1 || true",
    )
    self._delete_aw_messages(env)
    adb_utils.disable_headsup_notifications(env.controller)
    try:
      adb_utils.text_emulator(
          env.controller,
          "+15550101",
          "AW_SEED Deployment checklist is ready",
      )
    finally:
      adb_utils.enable_headsup_notifications(env.controller)

  def _initial_state_is_valid(self, env: interface.AsyncEnv) -> bool:
    sql = """
      SELECT
        (SELECT count(*) FROM sms
          WHERE body = 'AW_SEED Deployment checklist is ready' AND type = 1),
        (SELECT count(*) FROM sms
          WHERE body LIKE 'AW_%'
            AND body != 'AW_SEED Deployment checklist is ready');
    """
    return self._sqlite_ints(env, self.db_path, sql) == [1, 0]

  def _launched_state_is_valid(self, env: interface.AsyncEnv) -> bool:
    return (
        super()._launched_state_is_valid(env)
        and self._current_ui_contains_any(
            env, ("AW_SEED Deployment checklist is ready",)
        )
    )

  def _cleanup_task_state(self, env: interface.AsyncEnv) -> None:
    self._delete_aw_messages(env)

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    if not self._required_package_is_foreground(env):
      return 0.0

    if self.validator_key == "open_thread":
      sql = "SELECT count(*) FROM sms WHERE body = 'AW_SEED Deployment checklist is ready';"
      counts = self._sqlite_ints(env, self.db_path, sql)
      current_activity, _ = adb_utils.get_current_activity(env.controller)
      ui_xml = self._current_ui_xml(env)
      conversation_open = current_activity == (
          "dev.octoshrimpy.quik.fdroid/"
          "dev.octoshrimpy.quik.feature.compose.ComposeActivity"
      )
      ui_ok = self._ui_node_contains(
          ui_xml, "AW_SEED Deployment checklist is ready"
      )
      return 1.0 if counts == [1] and conversation_open and ui_ok else 0.0

    if self.validator_key == "delete_seed":
      sql = "SELECT count(*) FROM sms WHERE body = 'AW_SEED Deployment checklist is ready';"
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts == [0] else 0.0

    if self.validator_key == "group_draft":
      sql = """
        SELECT
          (SELECT count(*) FROM sms
            WHERE body = 'AW_GROUP Launch room draft' AND type = 3),
          (SELECT count(*) FROM sms
            WHERE body = 'AW_GROUP Launch room draft' AND type = 3
              AND address LIKE '%15550101%'),
          (SELECT count(*) FROM sms
            WHERE body = 'AW_GROUP Launch room draft' AND type = 3
              AND address LIKE '%15550102%');
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      ui_xml = self._current_ui_xml(env)
      ui_digits = "".join(character for character in ui_xml if character.isdigit())
      ui_draft_ok = (
          self._ui_node_contains(
              ui_xml, "AW_GROUP Launch room draft", editable=True
          )
          and "15550101" in ui_digits
          and "15550102" in ui_digits
      )
      provider_draft_ok = len(counts) == 3 and min(counts) >= 1
      return 1.0 if provider_draft_ok or ui_draft_ok else 0.0

    if self.validator_key == "write_edited":
      sql = """
        SELECT count(*) FROM sms
          WHERE body LIKE 'AW_EDITED Deployment checklist is ready for review%';
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    if self.validator_key == "open_notification_prefs":
      current_activity, _ = adb_utils.get_current_activity(env.controller)
      on_prefs_screen = current_activity == (
          "dev.octoshrimpy.quik.fdroid/"
          "dev.octoshrimpy.quik.feature.notificationprefs.NotificationPrefsActivity"
      )
      # "vibration" was required here before, but on Android 13 QUIK has no
      # Vibration row (channel settings own it), so the old pair could never be
      # satisfied. Both markers below are on the prefs screen's first viewport.
      ui_ok = self._current_ui_contains_all(
          env, ("notification previews", "wake screen")
      )
      return 1.0 if on_prefs_screen and ui_ok else 0.0

    raise RuntimeError(f"Unknown QUIK SMS validator: {self.validator_key}")


class _SocialNewPipeTask(_ExternalAppTask):
  """Base for NewPipe tasks backed by its local SQLite database."""

  required_package = "org.schabi.newpipe"
  db_path = "/data/data/org.schabi.newpipe/databases/newpipe.db"
  competing_launcher_packages = (
      _CALENDAR_DISTRACTOR_PACKAGES
      + _BROWSER_DISTRACTOR_PACKAGES
      + _SEARCH_DISTRACTOR_PACKAGES
      + _VIDEO_DISTRACTOR_PACKAGES
  )
  complexity = 4.0
  _settings_packages = (
      "com.android.settings",
      "com.android.permissioncontroller",
      "com.google.android.permissioncontroller",
  )

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    sql = """
      DELETE FROM search_history WHERE search LIKE 'AW %'
        OR search = 'Android Developers';
      DELETE FROM playlist_stream_join
        WHERE playlist_id IN (SELECT uid FROM playlists WHERE name LIKE 'AW %');
      DELETE FROM playlists WHERE name LIKE 'AW %';
      DELETE FROM stream_history WHERE stream_id = 9001;
      DELETE FROM streams WHERE title LIKE 'AW %';
      INSERT OR REPLACE INTO streams
        (uid, service_id, url, title, stream_type, duration, uploader,
         uploader_url, thumbnail_url, view_count, textual_upload_date,
         upload_date, is_upload_date_approximation)
        VALUES
        (9001, 0, 'https://example.com/aw-androidworld-benchmark',
         'AW AndroidWorld benchmark demo', 'VIDEO_STREAM', 120,
         'Android Developers', 'https://example.com/android-dev', '', 0,
         '2026-05-16', 1778889600000, 0);
      INSERT OR REPLACE INTO stream_history (stream_id, access_date, repeat_count)
        VALUES (9001, 1778889600000, 1);
    """
    self._sqlite(env, self.db_path, sql)

  def _notification_settings_screen_is_open(
      self, env: interface.AsyncEnv
  ) -> bool:
    current_activity, _ = adb_utils.get_current_activity(env.controller)
    if not current_activity:
      return False
    activity = current_activity.lower()
    package_name = activity.split("/", 1)[0]
    ui_xml = self._current_ui_xml(env).lower()

    if package_name == self.required_package:
      # NewPipe's own preference screen identifies the requested channel.
      return "notification" in ui_xml and "new streams" in ui_xml

    if package_name not in self._settings_packages:
      return False
    if "newpipe" not in ui_xml and "org.schabi.newpipe" not in ui_xml:
      return False

    notification_activity = any(
        marker in activity
        for marker in ("appnotificationsettings", "notificationsettings")
    )
    notification_page = any(
        marker in ui_xml
        for marker in (
            "allow notifications",
            "all newpipe notifications",
            "notification categories",
            "new streams",
        )
    )
    return notification_activity or notification_page

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    if self.validator_key == "review_notifications":
      return 1.0 if self._notification_settings_screen_is_open(env) else 0.0

    if not self._required_package_is_foreground(env):
      return 0.0

    if self.validator_key == "search_creator":
      sql = "SELECT count(*) FROM search_history WHERE search = 'Android Developers';"
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    if self.validator_key == "open_whats_new":
      return 1.0 if self._current_ui_contains_any(env, ("What's New", "What s New")) else 0.0

    if self.validator_key == "search_topic":
      sql = "SELECT count(*) FROM search_history WHERE search = 'AW android';"
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    if self.validator_key == "create_playlist":
      sql = "SELECT count(*) FROM playlists WHERE name = 'AW Saved Posts';"
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    raise RuntimeError(f"Unknown NewPipe validator: {self.validator_key}")


class _ProductivitySuperProductivityTask(_ExternalAppTask):
  """Base for Super Productivity tasks backed by SupKeyValStore."""

  required_package = "com.superproductivity.superproductivity"
  competing_launcher_packages = _CALENDAR_DISTRACTOR_PACKAGES
  db_path = (
      "/data/data/com.superproductivity.superproductivity/databases/"
      "SupKeyValStore"
  )
  complexity = 3.5
  benchmark_terms = (
      "AW Launch Plan",
      "AW Prepare emulator smoke test",
      "AW Search Smoke Test",
      "2026-05-20",
      "2026-05-21",
      "2026-07-29",
      "AW Plan smoke test",
  )

  def _remove_benchmark_state(self, env: interface.AsyncEnv) -> None:
    sql = """
      DELETE FROM supKeyValStore WHERE KEY LIKE 'AW_%';
      UPDATE supKeyValStore
        SET VALUE = replace(replace(replace(replace(replace(replace(replace(VALUE,
          'AW Launch Plan', ''),
          'AW Prepare emulator smoke test', ''),
          'AW Search Smoke Test', ''),
          '2026-05-20', ''),
          '2026-05-21', ''),
          '2026-07-29', ''),
          'AW Plan smoke test', '')
        WHERE KEY = 'backup';
    """
    self._sqlite(env, self.db_path, sql)

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    self._remove_benchmark_state(env)

  def _initial_state_is_valid(self, env: interface.AsyncEnv) -> bool:
    return self._sqlite_table_exists(
        env, self.db_path, "supKeyValStore"
    ) and not any(
        self._backup_contains(env, (term,)) for term in self.benchmark_terms
    )

  def _launched_state_is_valid(self, env: interface.AsyncEnv) -> bool:
    if not super()._launched_state_is_valid(env):
      return False
    ui_xml = self._current_ui_xml(env)
    return "<hierarchy" in ui_xml and not any(
        term.lower() in ui_xml.lower() for term in self.benchmark_terms[:3]
    )

  def _cleanup_task_state(self, env: interface.AsyncEnv) -> None:
    self._remove_benchmark_state(env)

  def _backup_contains(self, env: interface.AsyncEnv, terms: tuple[str, ...]) -> bool:
    clauses = " ".join(
        f"AND VALUE LIKE {self._sql_literal('%' + term + '%')}"
        for term in terms
    )
    sql = f"SELECT count(*) FROM supKeyValStore WHERE KEY = 'backup' {clauses};"
    counts = self._sqlite_ints(env, self.db_path, sql)
    return bool(counts and counts[0] >= 1)

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    if not self._required_package_is_foreground(env):
      return 0.0

    if self.validator_key == "create_project":
      backup_ok = self._backup_contains(env, ("AW Launch Plan",))
      ui_xml = self._current_ui_xml(env)
      title_visible = self._ui_node_contains(
          ui_xml, "AW Launch Plan", editable=False
      )
      title_editable = self._ui_node_contains(
          ui_xml, "AW Launch Plan", editable=True
      )
      live_ui_ok = title_visible and not title_editable
      return 1.0 if backup_ok or live_ui_ok else 0.0

    if self.validator_key == "add_due_task":
      terms = ("AW Prepare emulator smoke test", "2026-05-20")
      backup_ok = self._backup_contains(env, terms)
      ui_xml = self._current_ui_xml(env)
      title_visible = self._ui_node_contains(
          ui_xml, "AW Prepare emulator smoke test", editable=False
      )
      title_editable = self._ui_node_contains(
          ui_xml, "AW Prepare emulator smoke test", editable=True
      )
      date_visible = any(
          fragment.lower() in ui_xml.lower()
          for fragment in ("2026-05-20", "May 20", "20 May")
      )
      live_ui_ok = title_visible and date_visible and not title_editable
      return 1.0 if backup_ok or live_ui_ok else 0.0

    if self.validator_key == "search_task":
      backup_ok = self._backup_contains(env, ("AW Search Smoke Test",))
      ui_xml = self._current_ui_xml(env)
      result_visible = self._ui_node_contains(
          ui_xml, "AW Search Smoke Test", editable=False
      )
      search_visible = "search" in ui_xml.lower()
      state_ok = backup_ok or result_visible
      return 1.0 if state_ok and result_visible and search_visible else 0.0

    if self.validator_key == "filter_open":
      # Retargeted from the task-view customizer ("filter by"/"group by"), which
      # is unreachable in this Capacitor build: the toggle renders only for
      # non-special work contexts and could not be opened even manually, so the
      # old form of this task went 0-for-all across every model and seed. The
      # Schedule view exercises the same open-a-secondary-view skill and its
      # markers below are stable and unique to that screen (the nav drawer says
      # "schedule" but never "view week"/"view month").
      ui_xml = self._current_ui_xml(env).lower()
      schedule_open = (
          "schedule" in ui_xml
          and "view week" in ui_xml
          and "view month" in ui_xml
      )
      return 1.0 if schedule_open else 0.0

    if self.validator_key == "planner_date":
      terms = ("AW Plan smoke test", "2026-07-29")
      backup_ok = self._backup_contains(env, terms)
      ui_xml = self._current_ui_xml(env)
      planner_open = "planner" in ui_xml.lower()
      title_visible = self._ui_node_contains(
          ui_xml, "AW Plan smoke test", editable=False
      )
      date_visible = any(
          fragment.lower() in ui_xml.lower()
          for fragment in ("2026-07-29", "29 Jul", "Jul 29", "Wed, 29 Jul")
      )
      live_ui_ok = title_visible and date_visible
      return 1.0 if planner_open and (backup_ok or live_ui_ok) else 0.0

    raise RuntimeError(
        f"Unknown Super Productivity validator: {self.validator_key}"
    )


class _FinanceMyExpensesTask(_ExternalAppTask):
  """Base for My Expenses tasks backed by SQLite plus UI state."""

  required_package = "org.totschnig.myexpenses"
  competing_launcher_packages = _CALENDAR_DISTRACTOR_PACKAGES
  complexity = 4.5
  db_path = "/data/data/org.totschnig.myexpenses/databases/data"

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    sql = """
      INSERT OR REPLACE INTO categories
        (_id, label, label_normalized, parent_id, type)
        VALUES (9001, 'Food & Drink', 'food & drink', NULL, 0);
      INSERT OR REPLACE INTO accounts
        (_id, label, opening_balance, currency, type, flag, sort_key, uuid)
        VALUES
        (9001, 'Checking', 500000, 'USD', 2, 0, 9001, 'aw-checking'),
        (9002, 'Travel Savings', 0, 'USD', 2, 0, 9002, 'aw-travel-savings'),
        (9003, 'Visa Demo Card', 0, 'USD', 3, 0, 9003, 'aw-visa-demo-card');
      DELETE FROM transactions
        WHERE account_id IN (9001, 9002, 9003)
           OR transfer_account IN (9001, 9002, 9003)
           OR comment LIKE 'AW_CATEGORY_%';
    """
    self._sqlite(env, self.db_path, sql)

  def _seeded_state_ok(self, env: interface.AsyncEnv) -> bool:
    sql = """
      SELECT
        (SELECT count(*) FROM accounts
          WHERE label IN ('Checking', 'Travel Savings', 'Visa Demo Card')),
        (SELECT count(*) FROM categories WHERE label = 'Food & Drink');
    """
    counts = self._sqlite_ints(env, self.db_path, sql)
    return len(counts) == 2 and counts[0] == 3 and counts[1] >= 1

  def _no_transfer_saved(self, env: interface.AsyncEnv) -> bool:
    sql = """
      SELECT count(*) FROM transactions
        WHERE (account_id IN (9001, 9002) OR transfer_account IN (9001, 9002))
          AND abs(amount) = 12550;
    """
    counts = self._sqlite_ints(env, self.db_path, sql)
    return counts == [0]

  def _transfer_saved(self, env: interface.AsyncEnv) -> bool:
    sql = """
      SELECT count(*) FROM transactions
        WHERE (account_id IN (9001, 9002) OR transfer_account IN (9001, 9002))
          AND transfer_account IS NOT NULL
          AND abs(amount) = 12550;
    """
    counts = self._sqlite_ints(env, self.db_path, sql)
    return bool(counts) and counts[0] > 0

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    if not self._required_package_is_foreground(env) or not self._seeded_state_ok(env):
      return 0.0

    if self.validator_key == "view_history":
      ui_ok = self._ui_node_contains(
          self._current_ui_xml(env), "Visa Demo Card", selected=True
      )
      return 1.0 if ui_ok else 0.0

    if self.validator_key == "view_category":
      # Require the seeded category label itself to be rendered as a single
      # node on the Manage Categories screen. The old check also accepted the
      # generic substrings "category"/"categories", which the app's navigation
      # chrome (e.g. the "Categories" drawer entry) satisfies trivially without
      # ever opening the category list.
      ui_ok = self._ui_node_contains(self._current_ui_xml(env), "Food & Drink")
      return 1.0 if ui_ok else 0.0

    if self.validator_key == "review_settings":
      ui_ok = self._current_ui_contains_all(env, ("Settings", "User interface"))
      return 1.0 if ui_ok else 0.0

    if self.validator_key == "start_transfer":
      ui_ok = self._current_ui_contains_all(env, ("125", "50")) and (
          self._current_ui_contains_any(env, ("Checking", "Travel Savings"))
      )
      return 1.0 if ui_ok and self._no_transfer_saved(env) else 0.0

    if self.validator_key == "confirm_transfer":
      # The transfer editor is a single screen with no separate confirm/review
      # page. A fully set-up transfer shows BOTH endpoints (from + to) and the
      # amount on that form (strictly stronger than start_transfer, which needs
      # only one account); alternatively the agent may confirm/save, producing a
      # real transfer row. Either completion counts.
      form_ok = self._current_ui_contains_all(
          env, ("125", "50", "Checking", "Travel Savings")
      )
      return 1.0 if form_ok or self._transfer_saved(env) else 0.0

    raise RuntimeError(f"Unknown My Expenses validator: {self.validator_key}")


class _FoodYouTask(_ExternalAppTask):
  """Base for Food You tasks backed by its nutrition database."""

  required_package = "com.maksimowiczm.foodyou"
  db_path = (
      "/data/data/com.maksimowiczm.foodyou/databases/"
      "open_source_database.db"
  )
  competing_launcher_packages = (
      _BROWSER_DISTRACTOR_PACKAGES + _SEARCH_DISTRACTOR_PACKAGES
  )
  complexity = 4.0
  product_id = 9001
  product_name = "AW Sesame Noodles"
  product_brand = "AW Test Kitchen"

  def _first_existing_table(
      self, env: interface.AsyncEnv, table_names: tuple[str, ...]
  ) -> str | None:
    for table_name in table_names:
      if self._sqlite_table_exists(env, self.db_path, table_name):
        return table_name
    return None

  def _product_table(self, env: interface.AsyncEnv) -> str | None:
    return self._first_existing_table(env, ("Product", "ProductEntity"))

  def _measurement_table(self, env: interface.AsyncEnv) -> str | None:
    return self._first_existing_table(
        env, ("Measurement", "ProductMeasurementEntity", "MeasurementEntity")
    )

  def _product_insert_sql(
      self, table_name: str, columns: tuple[str, ...]
  ) -> str | None:
    values_by_column = {
        "id": str(self.product_id),
        "name": self._sql_literal(self.product_name),
        "brand": self._sql_literal(self.product_brand),
        "barcode": "NULL",
        "packageWeight": "100",
        "servingWeight": "100",
        "note": self._sql_literal("AW_ORDER_PAGE"),
        "sourceType": "0",
        "sourceUrl": "NULL",
        "isLiquid": "0",
        "energy": "220",
        "calories": "220",
        "proteins": "8",
        "fats": "6",
        "carbohydrates": "34",
        "sugars": "0",
        "saturatedFats": "0",
        "salt": "0",
        "sodiumMilli": "0",
        "fiber": "0",
        "productSource": "0",
        "isDeleted": "0",
        "createdAt": "strftime('%s','now')",
        "updatedAt": "strftime('%s','now')",
    }
    insert_columns = [
        column for column in columns if column in values_by_column
    ]
    if "id" not in insert_columns or "name" not in insert_columns:
      return None
    column_sql = ", ".join(insert_columns)
    value_sql = ", ".join(values_by_column[column] for column in insert_columns)
    return (
        f"INSERT OR REPLACE INTO {table_name} ({column_sql}) "
        f"VALUES ({value_sql});"
    )

  def _manual_diary_count(self, env: interface.AsyncEnv) -> int:
    table_name = self._first_existing_table(
        env, ("ManualDiaryEntry", "ManualDiaryEntryEntity")
    )
    if table_name is None:
      return 0
    columns = self._sqlite_columns(env, self.db_path, table_name)
    name_column = ""
    for candidate in ("name", "title"):
      if candidate in columns:
        name_column = candidate
        break
    if not name_column:
      return 0
    clauses = [
        f"{name_column} = {self._sql_literal(self.product_name)}",
    ]
    if "isDeleted" in columns:
      clauses.append("(isDeleted = 0 OR isDeleted IS NULL)")
    sql = f"SELECT count(*) FROM {table_name} WHERE {' AND '.join(clauses)};"
    counts = self._sqlite_ints(env, self.db_path, sql)
    return counts[0] if counts else 0

  def _meal_clause(
      self, env: interface.AsyncEnv, measurement_columns: tuple[str, ...]
  ) -> str:
    if "mealId" not in measurement_columns:
      return ""
    for table_name in ("Meal", "MealEntity"):
      if not self._sqlite_table_exists(env, self.db_path, table_name):
        continue
      meal_columns = self._sqlite_columns(env, self.db_path, table_name)
      if "id" not in meal_columns:
        continue
      for name_column in ("name", "title"):
        if name_column in meal_columns:
          dinner = self._sql_literal("Dinner")
          return (
              "(mealId = 3 OR mealId IN "
              f"(SELECT id FROM {table_name} "
              f"WHERE lower({name_column}) = lower({dinner})))"
          )
    return "mealId = 3"

  def _diary_product_ids(self, env: interface.AsyncEnv) -> tuple[int, ...]:
    """Ids that a diary row may legitimately use to reference the seeded product.

    Adding a product to the diary does not reference Product.id. Food You copies
    the catalogue row into DiaryProduct under a fresh autoincrement id and the
    Measurement row points at *that* id, so matching on the seeded id alone
    (9001) never fires no matter how correctly the task is performed.
    """
    ids = [self.product_id]
    if self._sqlite_table_exists(env, self.db_path, "DiaryProduct"):
      columns = self._sqlite_columns(env, self.db_path, "DiaryProduct")
      if "id" in columns and "name" in columns:
        ids.extend(
            self._sqlite_ints(
                env,
                self.db_path,
                "SELECT id FROM DiaryProduct WHERE name = "
                f"{self._sql_literal(self.product_name)} OR name LIKE "
                f"{self._sql_literal(self.product_name + ' (%')};",
            )
        )
    return tuple(dict.fromkeys(ids))

  def _measurement_count(self, env: interface.AsyncEnv, extra_clause=None) -> int:
    table_name = self._measurement_table(env)
    if table_name is None:
      return 0
    columns = self._sqlite_columns(env, self.db_path, table_name)
    if "productId" not in columns:
      return 0
    id_list = ", ".join(str(value) for value in self._diary_product_ids(env))
    clauses = [f"productId IN ({id_list})"]
    if "isDeleted" in columns:
      clauses.append("(isDeleted = 0 OR isDeleted IS NULL)")
    if extra_clause is not None:
      extra = extra_clause(columns)
      if not extra:
        return 0
      clauses.append(extra)
    sql = f"SELECT count(*) FROM {table_name} WHERE {' AND '.join(clauses)};"
    counts = self._sqlite_ints(env, self.db_path, sql)
    return counts[0] if counts else 0

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    statements = []
    measurement_table = self._measurement_table(env)
    if measurement_table is not None:
      measurement_columns = self._sqlite_columns(
          env, self.db_path, measurement_table
      )
      if "productId" in measurement_columns:
        statements.append(
            f"DELETE FROM {measurement_table} "
            f"WHERE productId = {self.product_id};"
        )

    manual_table = self._first_existing_table(
        env, ("ManualDiaryEntry", "ManualDiaryEntryEntity")
    )
    if manual_table is not None:
      manual_columns = self._sqlite_columns(env, self.db_path, manual_table)
      if "name" in manual_columns:
        statements.append(f"DELETE FROM {manual_table} WHERE name LIKE 'AW %';")

    product_table = self._product_table(env)
    if product_table is not None:
      product_columns = self._sqlite_columns(env, self.db_path, product_table)
      if "name" in product_columns:
        statements.append(f"DELETE FROM {product_table} WHERE name LIKE 'AW %';")
      elif "id" in product_columns:
        statements.append(
            f"DELETE FROM {product_table} WHERE id = {self.product_id};"
        )
      insert_sql = self._product_insert_sql(product_table, product_columns)
      if insert_sql:
        statements.append(insert_sql)

    if statements:
      self._sqlite(env, self.db_path, "\n".join(statements))

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    if not self._required_package_is_foreground(env):
      return 0.0

    if self.validator_key == "view_nutrition":
      return 1.0 if self._current_ui_contains_all(
          env, ("AW Sesame Noodles", "220", "proteins")
      ) else 0.0

    if self.validator_key == "add_diary_item":
      return 1.0 if (
          self._measurement_count(env) >= 1 or self._manual_diary_count(env) >= 1
      ) else 0.0

    if self.validator_key == "set_quantity":
      return 1.0 if self._measurement_count(
          env,
          lambda columns: (
              "ABS(quantity - 2) < 0.001" if "quantity" in columns else ""
          ),
      ) >= 1 else 0.0

    if self.validator_key == "choose_meal":
      return 1.0 if self._measurement_count(
          env, lambda columns: self._meal_clause(env, columns)
      ) >= 1 else 0.0

    if self.validator_key == "stop_visible":
      ui_ok = self._current_ui_contains_any(env, ("AW Sesame Noodles", "Dinner"))
      return 1.0 if self._measurement_count(env) >= 1 and ui_ok else 0.0

    raise RuntimeError(f"Unknown Food You validator: {self.validator_key}")


class _TravelGpsLoggerTask(_ExternalAppTask):
  """Base for GPSLogger tasks backed by GPX files.

  The app chooses timestamped filenames by default, so validators search the
  GPSLogger directory instead of requiring one exact file name.
  """

  required_package = "com.mendhak.gpslogger"
  competing_launcher_packages = (
      _CALENDAR_DISTRACTOR_PACKAGES + _MAP_DISTRACTOR_PACKAGES
  )
  gpx_dirs = (
      "/sdcard/Android/data/com.mendhak.gpslogger/files",
      "/storage/emulated/0/Android/data/com.mendhak.gpslogger/files",
      "/sdcard/GPSLogger",
  )
  complexity = 5.0

  def _clear_log_files(self, env: interface.AsyncEnv) -> None:
    roots = " ".join(shlex.quote(path) for path in self.gpx_dirs)
    self._adb_shell(
        env,
        f"find {roots} -type f "
        "\\( -iname '*.gpx' -o -iname '*.kml' -o -iname '*.csv' \\) "
        "-delete 2>/dev/null || true",
    )

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    self._adb_shell(
        env,
        "pm grant com.mendhak.gpslogger android.permission.ACCESS_FINE_LOCATION "
        ">/dev/null 2>&1 || true",
    )
    self._adb_shell(
        env,
        "pm grant com.mendhak.gpslogger android.permission.ACCESS_COARSE_LOCATION "
        ">/dev/null 2>&1 || true",
    )
    self._adb_shell(
        env,
        "pm grant com.mendhak.gpslogger "
        "android.permission.ACCESS_BACKGROUND_LOCATION "
        ">/dev/null 2>&1 || true",
    )
    self._adb_shell(
        env,
        "pm grant com.mendhak.gpslogger android.permission.POST_NOTIFICATIONS "
        ">/dev/null 2>&1 || true",
    )
    self._adb_shell(
        env,
        "mkdir -p "
        "/sdcard/Android/data/com.mendhak.gpslogger/files "
        ">/dev/null 2>&1 || true",
    )
    self._clear_log_files(env)

  def _initial_state_is_valid(self, env: interface.AsyncEnv) -> bool:
    return not self._gpx_contains(env, ())

  def _cleanup_task_state(self, env: interface.AsyncEnv) -> None:
    self._clear_log_files(env)

  def _gpx_contains(self, env: interface.AsyncEnv, terms: tuple[str, ...]) -> bool:
    roots = " ".join(shlex.quote(path) for path in self.gpx_dirs)
    content_checks = " ".join(
        f"-exec grep -Fq {shlex.quote(term)} {{}} \\;"
        for term in terms
    )
    find_command = (
        f"find {roots} -type f -iname '*.gpx' {content_checks} -print -quit"
    )
    output = self._adb_shell(
        env,
        f'match="$({find_command} 2>/dev/null)"; '
        'if [ -n "$match" ]; then echo ok; else echo missing; fi',
    )
    return self._last_output_line(output) == "ok"

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    if not self._required_package_is_foreground(env):
      return 0.0
    expected_terms = {
        "create_log": (),
        "add_destination": ("Seoul",),
        "add_dates": ("2026-06-12", "2026-06-14"),
        "add_waypoint": ("AW L7 Hongdae",),
        "add_review_sort": ("AW_REVIEW", "rating then price"),
    }
    if self.validator_key not in expected_terms:
      raise RuntimeError(f"Unknown GPSLogger validator: {self.validator_key}")
    return 1.0 if self._gpx_contains(env, expected_terms[self.validator_key]) else 0.0


class _HealthFastNFitnessTask(_ExternalAppTask):
  """Base for Fast N Fitness tasks backed by easyfitness.db."""

  required_package = "com.easyfitness"
  complexity = 4.0
  db_path = "/data/data/com.easyfitness/databases/easyfitness.db"
  preferences_path = "/data/data/com.easyfitness/shared_prefs/prefsfile.xml"
  seeded_profile_id = 9001

  def _active_profile_id(self, env: interface.AsyncEnv) -> int | None:
    preferences = self._adb_shell(
        env, f"cat {shlex.quote(self.preferences_path)} 2>/dev/null || true"
    )
    try:
      root = element_tree.fromstring(preferences)
    except element_tree.ParseError:
      return None
    if root.tag != "map":
      return None
    entries = [
        node
        for node in root.findall("long")
        if node.attrib.get("name") == "currentProfil"
    ]
    if len(entries) != 1:
      return None
    try:
      return int(entries[0].attrib["value"])
    except (KeyError, ValueError):
      return None

  def _select_seeded_profile(self, env: interface.AsyncEnv) -> None:
    preferences = self._adb_shell(
        env, f"cat {shlex.quote(self.preferences_path)} 2>/dev/null || true"
    )
    try:
      root = element_tree.fromstring(preferences)
    except element_tree.ParseError as error:
      raise RuntimeError(
          "Fast N Fitness baseline has no parseable prefsfile.xml; "
          "the seeded task profile cannot be selected safely."
      ) from error
    if root.tag != "map":
      raise RuntimeError(
          "Fast N Fitness prefsfile.xml does not contain a SharedPreferences "
          "map; the seeded task profile cannot be selected safely."
      )

    entries = [
        node
        for node in root.findall("long")
        if node.attrib.get("name") == "currentProfil"
    ]
    if len(entries) > 1:
      raise RuntimeError(
          "Fast N Fitness prefsfile.xml has duplicate currentProfil entries."
      )
    if entries:
      entry = entries[0]
    else:
      entry = element_tree.SubElement(
          root, "long", {"name": "currentProfil"}
      )
    entry.set("value", str(self.seeded_profile_id))

    payload = element_tree.tostring(
        root, encoding="utf-8", xml_declaration=True
    )
    encoded = base64.b64encode(payload).decode("ascii")
    status = self._adb_shell(
        env,
        f"prefs={shlex.quote(self.preferences_path)}; "
        'tmp="$prefs.awtmp"; '
        f"if printf %s {shlex.quote(encoded)} | base64 -d > \"$tmp\" "
        '&& [ -s "$tmp" ] && cat "$tmp" > "$prefs" '
        '&& restorecon "$prefs" >/dev/null 2>&1; then '
        'rm -f "$tmp"; sync; echo updated; '
        'else rm -f "$tmp"; echo update-failed; fi',
    )
    if self._last_output_line(status) != "updated":
      raise RuntimeError(
          "Could not persistently select Fast N Fitness profile 9001 in "
          "prefsfile.xml."
      )

  def _prepare_initial_state(self, env: interface.AsyncEnv) -> None:
    sql = """
      INSERT OR REPLACE INTO EFprofil
        (_id, creationdate, name, size, birthday, gender)
        VALUES (9001, '2026-05-16', 'AW Profile', 170, '1990-01-01', 0);
      INSERT OR REPLACE INTO EFmachines
        (_id, name, description, type, bodyparts, favorites)
        VALUES
        (9001, 'Treadmill Run', 'AW validator cardio exercise', 1, '', 1),
        (9002, 'Evening Walk', 'AW validator record to delete', 0, '', 0),
        (9003, 'AW Morning Cardio', 'AW validator create-workout exercise', 0, '', 1);
      DELETE FROM EFfontes WHERE notes LIKE 'AW_CATEGORY_%'
        OR notes LIKE 'AW Morning Cardio%';
      DELETE FROM EFfontes
        WHERE machine IN ('Treadmill Run', 'Evening Walk', 'AW Morning Cardio');
      INSERT INTO EFfontes
        (profil_id, machine_id, date, time, machine, serie, repetition, poids,
         unit, notes, distance, duration, type, seconds, distance_unit,
         RECORD_TYPE, TEMPLATE_KEY, TEMPLATE_RECORD_KEY, TEMPLATE_SESSION_KEY,
         TEMPLATE_ORDER, TEMPLATE_SECONDS, TEMPLATE_RECORD_STATUS,
         TEMPLATE_SETS, TEMPLATE_REPS, TEMPLATE_WEIGHT, TEMPLATE_WEIGHT_UNIT,
         TEMPLATE_DISTANCE, TEMPLATE_DISTANCE_UNIT, TEMPLATE_DURATION,
         TEMPLATE_STATIC_SECONDS)
        VALUES
        (9001, 9002, '2026-05-15', '19:00:00', 'Evening Walk', 1, 1, 0,
         0, 'AW_CATEGORY_DELETE_ME', 1.0, 1200000, 0, 1200, 0,
         0, -1, -1, -1, 0, 0, 3, 0, 0, 0.0, 0, 0.0, 0, 0, 0);
    """
    # Row shape must match what the app itself writes: the history view drops
    # rows whose TEMPLATE_* columns are NULL (the app writes -1/0 defaults with
    # TEMPLATE_RECORD_STATUS=3), whose time is not HH:MM:SS, or whose duration
    # is not integer milliseconds. The old seed violated all three, so the
    # record the agent had to delete never appeared anywhere in the UI.
    self._sqlite(env, self.db_path, sql)
    self._select_seeded_profile(env)

  def _initial_state_is_valid(self, env: interface.AsyncEnv) -> bool:
    sql = """
      SELECT
        (SELECT count(*) FROM EFprofil WHERE _id = 9001),
        (SELECT count(*) FROM EFmachines WHERE _id IN (9001, 9002, 9003)),
        (SELECT count(*) FROM EFfontes
          WHERE profil_id = 9001
            AND machine = 'Evening Walk'
            AND notes = 'AW_CATEGORY_DELETE_ME'),
        (SELECT count(*) FROM EFfontes
          WHERE profil_id = 9001 AND machine = 'Treadmill Run'),
        (SELECT count(*) FROM EFfontes
          WHERE profil_id = 9001 AND machine = 'AW Morning Cardio');
    """
    return (
        self._sqlite_ints(env, self.db_path, sql) == [1, 3, 1, 0, 0]
        and self._active_profile_id(env) == self.seeded_profile_id
    )

  def _launched_state_is_valid(self, env: interface.AsyncEnv) -> bool:
    return (
        super()._launched_state_is_valid(env)
        and self._active_profile_id(env) == self.seeded_profile_id
    )

  def _cleanup_task_state(self, env: interface.AsyncEnv) -> None:
    sql = """
      DELETE FROM EFfontes
        WHERE profil_id = 9001
           OR machine_id IN (9001, 9002, 9003)
           OR machine IN ('Treadmill Run', 'Evening Walk', 'AW Morning Cardio')
           OR notes LIKE 'AW_CATEGORY_%'
           OR notes LIKE 'AW Morning Cardio%';
      DELETE FROM EFmachines WHERE _id IN (9001, 9002, 9003);
      DELETE FROM EFprofil WHERE _id = 9001;
    """
    self._sqlite(env, self.db_path, sql)

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    if not self._required_package_is_foreground(env):
      return 0.0

    if self.validator_key == "view_stats":
      return 1.0 if self._ui_node_contains(
          self._current_ui_xml(env), "graphs", selected=True
      ) else 0.0

    if self.validator_key == "create_workout":
      sql = """
        SELECT count(*) FROM EFfontes
          WHERE profil_id = 9001 AND machine = 'AW Morning Cardio';
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    if self.validator_key == "select_exercise":
      sql = """
        SELECT count(*) FROM EFfontes
          WHERE profil_id = 9001 AND machine = 'Treadmill Run';
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    if self.validator_key == "enter_duration":
      sql = """
        SELECT count(*) FROM EFfontes
          WHERE profil_id = 9001
            AND machine = 'Treadmill Run'
            AND CAST(duration AS INTEGER) = 1500000;
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts and counts[0] >= 1 else 0.0

    if self.validator_key == "delete_old":
      sql = """
        SELECT count(*) FROM EFfontes
          WHERE machine = 'Evening Walk'
             OR notes = 'AW_CATEGORY_DELETE_ME';
      """
      counts = self._sqlite_ints(env, self.db_path, sql)
      return 1.0 if counts == [0] else 0.0

    raise RuntimeError(f"Unknown Fast N Fitness validator: {self.validator_key}")


class _ToolsAppManagerTask(_ExternalAppTask):
  """Base for App Manager tasks using system state and UI checks."""

  required_package = "io.github.muntashirakon.AppManager"
  competing_launcher_packages = (
      _CALENDAR_DISTRACTOR_PACKAGES
      + _BROWSER_DISTRACTOR_PACKAGES
      + _SEARCH_DISTRACTOR_PACKAGES
  )
  complexity = 4.0
  target_package = "org.schabi.newpipe"
  # AppManager tasks inspect NewPipe's system screens, so NewPipe (a category
  # app that is not this task's required_package) must stay enabled.
  keep_enabled_packages = ("org.schabi.newpipe",)
  _settings_packages = (
      "com.android.settings",
      "com.android.permissioncontroller",
      "com.google.android.permissioncontroller",
  )

  @staticmethod
  def _contains_any(value: str, fragments: tuple[str, ...]) -> bool:
    return any(fragment in value for fragment in fragments)

  @classmethod
  def _contains_at_least(
      cls, value: str, fragments: tuple[str, ...], count: int
  ) -> bool:
    return sum(fragment in value for fragment in fragments) >= count

  @staticmethod
  def _selected_ui_node_contains(
      ui_xml: str, fragments: tuple[str, ...]
  ) -> bool:
    try:
      root = element_tree.fromstring(ui_xml)
    except element_tree.ParseError:
      return False
    for node in root.iter():
      if node.attrib.get("selected") != "true":
        continue
      searchable = " ".join(
          (
              node.attrib.get("text", ""),
              node.attrib.get("content-desc", ""),
          )
      )
      if any(fragment in searchable for fragment in fragments):
        return True
    return False

  def _terminal_state(
      self, env: interface.AsyncEnv
  ) -> tuple[str, str, str] | None:
    """Returns the resumed component, package, and accessibility hierarchy."""
    current_activity, _ = adb_utils.get_current_activity(env.controller)
    if not current_activity:
      return None
    activity = current_activity.lower()
    package_name = activity.split("/", 1)[0]
    allowed_packages = tuple(
        package_name.lower()
        for package_name in (self.required_package,) + self._settings_packages
    )
    if package_name not in allowed_packages:
      return None
    ui_xml = self._current_ui_xml(env).lower()
    if "<hierarchy" not in ui_xml:
      return None
    if "newpipe" not in ui_xml and self.target_package not in ui_xml:
      return None
    return activity, package_name, ui_xml

  def _app_info_screen_is_open(
      self, activity: str, package_name: str, ui_xml: str
  ) -> bool:
    activity_ok = self._contains_any(
        activity, ("installedappdetails", "appinfodashboard", "appdetails")
    )
    page_ok = self._contains_at_least(
        ui_xml,
        ("app info", "open", "uninstall", "force stop", "version", "uid"),
        2,
    )
    if package_name == self.required_package.lower():
      return self._selected_ui_node_contains(ui_xml, ("app info",)) or (
          page_ok
          and self._contains_any(
              ui_xml,
              ("package name", self.target_package, "version", "uid"),
          )
      )
    return activity_ok or page_ok

  def _notification_screen_is_open(
      self, activity: str, package_name: str, ui_xml: str
  ) -> bool:
    activity_ok = self._contains_any(
        activity, ("appnotificationsettings", "notificationsettings")
    )
    page_ok = self._contains_any(
        ui_xml,
        (
            "allow notifications",
            "all newpipe notifications",
            "notification categories",
            "notification channels",
        ),
    )
    if package_name == self.required_package.lower():
      page_ok = page_ok and self._contains_any(
          ui_xml, ("importance", "sound", "vibration", "channel")
      )
    return activity_ok or page_ok

  def _storage_screen_is_open(
      self, activity: str, package_name: str, ui_xml: str
  ) -> bool:
    del package_name
    activity_ok = self._contains_any(
        activity, ("appstoragesettings", "storageuse", "storagedetails")
    )
    page_name_ok = self._contains_any(
        ui_xml,
        (
            "storage &amp; cache",
            "storage and cache",
            "storage usage",
        ),
    )
    page_detail_ok = self._contains_any(
        ui_xml,
        (
            "app size",
            "user data",
            "total",
            "clear storage",
            "clear cache",
        ),
    )
    return activity_ok or (page_name_ok and page_detail_ok)

  def _permissions_screen_is_open(
      self, activity: str, package_name: str, ui_xml: str
  ) -> bool:
    activity_ok = "permission" in activity or "appops" in activity
    if package_name == self.required_package.lower():
      return activity_ok or self._selected_ui_node_contains(
          ui_xml,
          ("permissions", "uses permissions", "app ops", "app-ops"),
      )
    page_name_ok = self._contains_any(
        ui_xml, ("app permissions", "permissions", "app ops", "app-ops")
    )
    page_detail_ok = self._contains_any(
        ui_xml,
        ("allowed", "not allowed", "denied", "no permissions requested"),
    )
    return activity_ok or (page_name_ok and page_detail_ok)

  def _defaults_screen_is_open(
      self, activity: str, package_name: str, ui_xml: str
  ) -> bool:
    del package_name
    activity_ok = self._contains_any(
        activity, ("opensupportedlinks", "openbydefault", "appopenbydefault")
    )
    page_ok = self._contains_at_least(
        ui_xml,
        (
            "open by default",
            "open supported links",
            "supported web addresses",
            "open links",
        ),
        2,
    )
    return activity_ok or page_ok

  def is_successful(self, env: interface.AsyncEnv) -> float:
    self._check_is_initialized()
    terminal_state = self._terminal_state(env)
    if terminal_state is None:
      return 0.0
    activity, package_name, ui_xml = terminal_state

    if self.validator_key == "open_app_info":
      return 1.0 if self._app_info_screen_is_open(
          activity, package_name, ui_xml
      ) else 0.0

    if self.validator_key == "adjust_notifications":
      return 1.0 if self._notification_screen_is_open(
          activity, package_name, ui_xml
      ) else 0.0

    if self.validator_key == "view_storage":
      return 1.0 if self._storage_screen_is_open(
          activity, package_name, ui_xml
      ) else 0.0

    if self.validator_key == "open_permissions":
      return 1.0 if self._permissions_screen_is_open(
          activity, package_name, ui_xml
      ) else 0.0

    if self.validator_key == "change_defaults":
      return 1.0 if self._defaults_screen_is_open(
          activity, package_name, ui_xml
      ) else 0.0

    raise RuntimeError(f"Unknown App Manager validator: {self.validator_key}")


ShoppingShoptCreateListTask = _make_category_task(
    "ShoppingShoptCreateListTask",
    _ShoppingShoptTask,
    "In {app}, create a shopping list or shop named {shipping_option} and stop "
    "with that list open.",
    {"app": "Shopt", "shipping_option": "AW Express Delivery"},
    "create_list",
)

ShoppingShoptAddProductsTask = _make_category_task(
    "ShoppingShoptAddProductsTask",
    _ShoppingShoptTask,
    "In {app}, open {shipping_option} and add {primary_product} and "
    "{secondary_product} to the shopping list.",
    {
        "app": "Shopt",
        "shipping_option": "AW Express Delivery",
        "primary_product": "AW Canvas Backpack",
        "secondary_product": "AW Wireless Mouse",
    },
    "add_products",
)

ShoppingShoptChangeQuantityTask = _make_category_task(
    "ShoppingShoptChangeQuantityTask",
    _ShoppingShoptTask,
    "In {app}, open {shipping_option} and change {primary_product} quantity to "
    "{final_quantity}.",
    {
        "app": "Shopt",
        "shipping_option": "AW Express Delivery",
        "primary_product": "AW Canvas Backpack",
        "final_quantity": "2",
    },
    "change_quantity",
)

ShoppingShoptRemoveItemTask = _make_category_task(
    "ShoppingShoptRemoveItemTask",
    _ShoppingShoptTask,
    "In {app}, open {shipping_option} and remove {secondary_product} from the "
    "shopping list.",
    {
        "app": "Shopt",
        "shipping_option": "AW Express Delivery",
        "secondary_product": "AW Wireless Mouse",
    },
    "remove_item",
)

ShoppingShoptAddCouponTask = _make_category_task(
    "ShoppingShoptAddCouponTask",
    _ShoppingShoptTask,
    "In {app}, open {shipping_option}, add coupon item {coupon_code}, and stop "
    "before checking off the list.",
    {
        "app": "Shopt",
        "shipping_option": "AW Express Delivery",
        "coupon_code": "AW Coupon DEMO10",
    },
    "add_coupon",
)

MapsCoMapsCreateBookmarkListTask = _make_category_task(
    "MapsCoMapsCreateBookmarkListTask",
    _MapsCoMapsTask,
    "In {app}, open bookmarks and create a bookmark list named "
    "{bookmark_list}.",
    {"app": "CoMaps", "bookmark_list": "AW CoMaps Route"},
    "create_list",
)

MapsCoMapsSaveStartBookmarkTask = _make_category_task(
    "MapsCoMapsSaveStartBookmarkTask",
    _MapsCoMapsTask,
    "In {app}, save the current map location as bookmark {start} in bookmark "
    "list {bookmark_list}.",
    {
        "app": "CoMaps",
        "start": "AW Start Lake Mendocino",
        "bookmark_list": "AW CoMaps Route",
    },
    "save_start",
)

MapsCoMapsSaveDestinationBookmarkTask = _make_category_task(
    "MapsCoMapsSaveDestinationBookmarkTask",
    _MapsCoMapsTask,
    "In {app}, save the current map location as bookmark {destination} in "
    "bookmark list {bookmark_list}.",
    {
        "app": "CoMaps",
        "destination": "AW Destination Downtown Chico",
        "bookmark_list": "AW CoMaps Route",
    },
    "save_destination",
)

MapsCoMapsSaveWaypointBookmarkTask = _make_category_task(
    "MapsCoMapsSaveWaypointBookmarkTask",
    _MapsCoMapsTask,
    "In {app}, save the current map location as waypoint bookmark {waypoint} "
    "in bookmark list {bookmark_list}.",
    {
        "app": "CoMaps",
        "waypoint": "AW Waypoint Chico State",
        "bookmark_list": "AW CoMaps Route",
    },
    "save_waypoint",
)

MapsCoMapsSaveFavoriteNoteTask = _make_category_task(
    "MapsCoMapsSaveFavoriteNoteTask",
    _MapsCoMapsTask,
    "In {app}, save the current map location as {bookmark_location} in "
    "bookmark list {bookmark_list} with note AW_ROUTE.",
    {
        "app": "CoMaps",
        "bookmark_location": "AW Favorite Bidwell Park",
        "bookmark_list": "AW CoMaps Route",
    },
    "save_favorite_note",
)

CommunicationQuikOpenThreadTask = _make_category_task(
    "CommunicationQuikOpenThreadTask",
    _CommunicationQuikTask,
    "In {app}, open the seeded SMS thread {room_name} and leave "
    '"{seed_message}" visible.',
    {
        "app": "QUIK SMS",
        "room_name": "+15550101",
        "seed_message": "AW_SEED Deployment checklist is ready",
    },
    "open_thread",
)

CommunicationQuikDeleteSeedMessageTask = _make_category_task(
    "CommunicationQuikDeleteSeedMessageTask",
    _CommunicationQuikTask,
    'In {app}, delete the seeded message "{seed_message}" from thread '
    "{room_name}.",
    {
        "app": "QUIK SMS",
        "room_name": "+15550101",
        "seed_message": "AW_SEED Deployment checklist is ready",
    },
    "delete_seed",
)

CommunicationQuikCreateGroupDraftTask = _make_category_task(
    "CommunicationQuikCreateGroupDraftTask",
    _CommunicationQuikTask,
    'In {app}, create a group SMS draft to {invitee} with text "{draft_text}" '
    "and stop before sending.",
    {
        "app": "QUIK SMS",
        "invitee": "+15550101 and +15550102",
        "draft_text": "AW_GROUP Launch room draft",
    },
    "group_draft",
)

CommunicationQuikWriteEditedMessageTask = _make_category_task(
    "CommunicationQuikWriteEditedMessageTask",
    _CommunicationQuikTask,
    'In {app}, write "{edited_message} {reaction}" in thread {room_name}.',
    {
        "app": "QUIK SMS",
        "room_name": "+15550101",
        "edited_message": "AW_EDITED Deployment checklist is ready for review",
        "reaction": "thumbs up",
    },
    "write_edited",
)

CommunicationQuikReviewMuteSettingTask = _make_category_task(
    "CommunicationQuikReviewMuteSettingTask",
    _CommunicationQuikTask,
    "In {app}, open thread {room_name} and open its notification settings.",
    {
        "app": "QUIK SMS",
        "room_name": "+15550101",
    },
    "open_notification_prefs",
)

SocialNewPipeSearchCreatorTask = _make_category_task(
    "SocialNewPipeSearchCreatorTask",
    _SocialNewPipeTask,
    "In {app}, search for creator {user_handle}.",
    {"app": "NewPipe", "user_handle": "Android Developers"},
    "search_creator",
)

SocialNewPipeOpenWhatsNewTask = _make_category_task(
    "SocialNewPipeOpenWhatsNewTask",
    _SocialNewPipeTask,
    "In {app}, open the {explore_tab} tab and stop there.",
    {"app": "NewPipe", "explore_tab": "What's New"},
    "open_whats_new",
)

SocialNewPipeSearchTopicTask = _make_category_task(
    "SocialNewPipeSearchTopicTask",
    _SocialNewPipeTask,
    "In {app}, search for {search_query}.",
    {"app": "NewPipe", "search_query": "AW android"},
    "search_topic",
)

SocialNewPipeCreatePlaylistTask = _make_category_task(
    "SocialNewPipeCreatePlaylistTask",
    _SocialNewPipeTask,
    "In {app}, open your watch history and add a video to a new local "
    "playlist named {playlist_name}.",
    {"app": "NewPipe", "playlist_name": "AW Saved Posts"},
    "create_playlist",
)

SocialNewPipeReviewNotificationsTask = _make_category_task(
    "SocialNewPipeReviewNotificationsTask",
    _SocialNewPipeTask,
    "In {app}, open the app notification settings page for {notification_area} "
    "and stop there.",
    {"app": "NewPipe", "notification_area": "new streams"},
    "review_notifications",
)

ProductivitySuperProductivityCreateProjectTask = _make_category_task(
    "ProductivitySuperProductivityCreateProjectTask",
    _ProductivitySuperProductivityTask,
    "In {app}, create a new project named {project_name}.",
    {"app": "Super Productivity", "project_name": "AW Launch Plan"},
    "create_project",
)

ProductivitySuperProductivityAddDueItemTask = _make_category_task(
    "ProductivitySuperProductivityAddDueItemTask",
    _ProductivitySuperProductivityTask,
    "In {app}, add task {task_title} due on {due_date}.",
    {
        "app": "Super Productivity",
        "task_title": "AW Prepare emulator smoke test",
        "due_date": "2026-05-20",
    },
    "add_due_task",
)

ProductivitySuperProductivitySearchItemTask = _make_category_task(
    "ProductivitySuperProductivitySearchItemTask",
    _ProductivitySuperProductivityTask,
    "In {app}, create or locate task {task_title}, search for it, and stop with "
    "the search result visible.",
    {
        "app": "Super Productivity",
        "task_title": "AW Search Smoke Test",
    },
    "search_task",
)

ProductivitySuperProductivityFilterOpenItemsTask = _make_category_task(
    "ProductivitySuperProductivityFilterOpenItemsTask",
    _ProductivitySuperProductivityTask,
    "In {app}, open the {target_view} view from the navigation menu and stop "
    "on its weekly time grid.",
    {
        "app": "Super Productivity",
        "target_view": "Schedule",
    },
    "filter_open",
)

ProductivitySuperProductivityPlannerDateTask = _make_category_task(
    "ProductivitySuperProductivityPlannerDateTask",
    _ProductivitySuperProductivityTask,
    "In {app}, open the {calendar_view} and add task {task_title} to the plan "
    "for {due_date} so it appears under that day.",
    {
        "app": "Super Productivity",
        "calendar_view": "Planner week view",
        "task_title": "AW Plan smoke test",
        "due_date": "2026-07-29",
    },
    "planner_date",
)

FinanceMyExpensesViewHistoryTask = _make_category_task(
    "FinanceMyExpensesViewHistoryTask",
    _FinanceMyExpensesTask,
    "In {app}, view usage history for {card_account}.",
    {"app": "My Expenses", "card_account": "Visa Demo Card"},
    "view_history",
)

FinanceMyExpensesViewCategoryTask = _make_category_task(
    "FinanceMyExpensesViewCategoryTask",
    _FinanceMyExpensesTask,
    "In {app}, open the category list and show category {category}.",
    {"app": "My Expenses", "category": "Food & Drink"},
    "view_category",
)

FinanceMyExpensesReviewReminderTask = _make_category_task(
    "FinanceMyExpensesReviewReminderTask",
    _FinanceMyExpensesTask,
    "In {app}, open the app settings and stop on the settings screen that "
    "lists the {settings_section} preferences.",
    {"app": "My Expenses", "settings_section": "User interface"},
    "review_settings",
)

FinanceMyExpensesStartTransferTask = _make_category_task(
    "FinanceMyExpensesStartTransferTask",
    _FinanceMyExpensesTask,
    "In {app}, start a transfer from {from_account} to {to_account} for "
    "{transfer_amount} and stop before saving.",
    {
        "app": "My Expenses",
        "from_account": "Checking",
        "to_account": "Travel Savings",
        "transfer_amount": "125.50 USD",
    },
    "start_transfer",
)

FinanceMyExpensesConfirmTransferTask = _make_category_task(
    "FinanceMyExpensesConfirmTransferTask",
    _FinanceMyExpensesTask,
    "In {app}, set up a transfer from {from_account} to {to_account} for "
    "{transfer_amount} with both accounts selected on the transfer form, then "
    "confirm the transfer.",
    {
        "app": "My Expenses",
        "from_account": "Checking",
        "to_account": "Travel Savings",
        "transfer_amount": "125.50 USD",
    },
    "confirm_transfer",
)

FoodYouViewNutritionTask = _make_category_task(
    "FoodYouViewNutritionTask",
    _FoodYouTask,
    "In {app}, view nutrition details for {review_target}.",
    {"app": "Food You", "review_target": "AW Sesame Noodles"},
    "view_nutrition",
)

FoodYouAddDiaryItemTask = _make_category_task(
    "FoodYouAddDiaryItemTask",
    _FoodYouTask,
    "In {app}, add {item} to the local diary.",
    {"app": "Food You", "item": "AW Sesame Noodles"},
    "add_diary_item",
)

FoodYouSetQuantityTask = _make_category_task(
    "FoodYouSetQuantityTask",
    _FoodYouTask,
    "In {app}, add {item} to the local diary and set its quantity to "
    "{quantity}.",
    {"app": "Food You", "item": "AW Sesame Noodles", "quantity": "2"},
    "set_quantity",
)

FoodYouChooseMealTask = _make_category_task(
    "FoodYouChooseMealTask",
    _FoodYouTask,
    "In {app}, add {item} to the local diary and choose the {fulfillment} "
    "meal slot.",
    {
        "app": "Food You",
        "item": "AW Sesame Noodles",
        "fulfillment": "Dinner",
        "pickup_location": "Dinner",
    },
    "choose_meal",
)

FoodYouStopEntryVisibleTask = _make_category_task(
    "FoodYouStopEntryVisibleTask",
    _FoodYouTask,
    "In {app}, add {item} to the local diary and stop with it visible without "
    "deleting it.",
    {"app": "Food You", "item": "AW Sesame Noodles"},
    "stop_visible",
)

TravelGpsLoggerCreateLogTask = _make_category_task(
    "TravelGpsLoggerCreateLogTask",
    _TravelGpsLoggerTask,
    "In {app}, enable GPX logging, start a new GPS log, and stop after a GPX "
    "file is created.",
    {"app": "GPSLogger"},
    "create_log",
)

TravelGpsLoggerAddDestinationTask = _make_category_task(
    "TravelGpsLoggerAddDestinationTask",
    _TravelGpsLoggerTask,
    "In {app}, enable GPX logging, start a GPS log, add annotation "
    "{destination}, and stop.",
    {"app": "GPSLogger", "destination": "Seoul"},
    "add_destination",
)

TravelGpsLoggerAddDatesTask = _make_category_task(
    "TravelGpsLoggerAddDatesTask",
    _TravelGpsLoggerTask,
    "In {app}, enable GPX logging, start a GPS log, add annotation "
    "{check_in} to {check_out}, and stop.",
    {
        "app": "GPSLogger",
        "check_in": "2026-06-12",
        "check_out": "2026-06-14",
    },
    "add_dates",
)

TravelGpsLoggerAddWaypointTask = _make_category_task(
    "TravelGpsLoggerAddWaypointTask",
    _TravelGpsLoggerTask,
    "In {app}, enable GPX logging, start a GPS log, add annotation {listing}, "
    "and stop.",
    {"app": "GPSLogger", "listing": "AW L7 Hongdae"},
    "add_waypoint",
)

TravelGpsLoggerAddReviewSortTask = _make_category_task(
    "TravelGpsLoggerAddReviewSortTask",
    _TravelGpsLoggerTask,
    "In {app}, enable GPX logging, start a GPS log, add annotation "
    "AW_REVIEW {sort_order}, and stop.",
    {"app": "GPSLogger", "sort_order": "rating then price"},
    "add_review_sort",
)

HealthFastNFitnessViewStatsTask = _make_category_task(
    "HealthFastNFitnessViewStatsTask",
    _HealthFastNFitnessTask,
    "In {app}, view statistics or charts and stop there.",
    {"app": "Fast N Fitness"},
    "view_stats",
)

HealthFastNFitnessCreateWorkoutTask = _make_category_task(
    "HealthFastNFitnessCreateWorkoutTask",
    _HealthFastNFitnessTask,
    "In {app}, create a workout record for exercise {workout_name}.",
    {"app": "Fast N Fitness", "workout_name": "AW Morning Cardio"},
    "create_workout",
)

HealthFastNFitnessSelectExerciseTask = _make_category_task(
    "HealthFastNFitnessSelectExerciseTask",
    _HealthFastNFitnessTask,
    "In {app}, create a record with exercise type {exercise_type}.",
    {"app": "Fast N Fitness", "exercise_type": "Treadmill Run"},
    "select_exercise",
)

HealthFastNFitnessEnterDurationTask = _make_category_task(
    "HealthFastNFitnessEnterDurationTask",
    _HealthFastNFitnessTask,
    "In {app}, create a {exercise_type} record with duration {duration}.",
    {
        "app": "Fast N Fitness",
        "exercise_type": "Treadmill Run",
        "duration": "25 minutes",
    },
    "enter_duration",
)

HealthFastNFitnessDeleteOldRecordTask = _make_category_task(
    "HealthFastNFitnessDeleteOldRecordTask",
    _HealthFastNFitnessTask,
    "In {app}, delete the old record {record_to_delete}.",
    {"app": "Fast N Fitness", "record_to_delete": "Evening Walk"},
    "delete_old",
)

ToolsAppManagerOpenAppInfoTask = _make_category_task(
    "ToolsAppManagerOpenAppInfoTask",
    _ToolsAppManagerTask,
    "In {app}, open {target_app}'s app information page.",
    {"app": "App Manager", "target_app": "NewPipe"},
    "open_app_info",
)

ToolsAppManagerAdjustNotificationsTask = _make_category_task(
    "ToolsAppManagerAdjustNotificationsTask",
    _ToolsAppManagerTask,
    "In {app}, open {target_app}'s {notification_setting} page and stop "
    "there.",
    {
        "app": "App Manager",
        "target_app": "NewPipe",
        "notification_setting": "notification settings",
    },
    "adjust_notifications",
)

ToolsAppManagerViewStorageTask = _make_category_task(
    "ToolsAppManagerViewStorageTask",
    _ToolsAppManagerTask,
    "In {app}, view storage usage for {storage_target}.",
    {"app": "App Manager", "storage_target": "NewPipe cache"},
    "view_storage",
)

ToolsAppManagerOpenPermissionsTask = _make_category_task(
    "ToolsAppManagerOpenPermissionsTask",
    _ToolsAppManagerTask,
    "In {app}, open {target_app}'s permissions or app-ops page.",
    {
        "app": "App Manager",
        "target_app": "NewPipe",
    },
    "open_permissions",
)

ToolsAppManagerChangeDefaultsTask = _make_category_task(
    "ToolsAppManagerChangeDefaultsTask",
    _ToolsAppManagerTask,
    "In {app}, open {target_app}'s {default_setting} page and stop there.",
    {
        "app": "App Manager",
        "target_app": "NewPipe",
        "default_setting": "open supported links",
    },
    "change_defaults",
)


CATEGORY_APP_TASKS = (
    ShoppingShoptCreateListTask,
    ShoppingShoptAddProductsTask,
    ShoppingShoptChangeQuantityTask,
    ShoppingShoptRemoveItemTask,
    ShoppingShoptAddCouponTask,
    MapsCoMapsCreateBookmarkListTask,
    MapsCoMapsSaveStartBookmarkTask,
    MapsCoMapsSaveDestinationBookmarkTask,
    MapsCoMapsSaveWaypointBookmarkTask,
    MapsCoMapsSaveFavoriteNoteTask,
    CommunicationQuikOpenThreadTask,
    CommunicationQuikDeleteSeedMessageTask,
    CommunicationQuikCreateGroupDraftTask,
    CommunicationQuikWriteEditedMessageTask,
    CommunicationQuikReviewMuteSettingTask,
    SocialNewPipeSearchCreatorTask,
    SocialNewPipeOpenWhatsNewTask,
    SocialNewPipeSearchTopicTask,
    SocialNewPipeCreatePlaylistTask,
    SocialNewPipeReviewNotificationsTask,
    ProductivitySuperProductivityCreateProjectTask,
    ProductivitySuperProductivityAddDueItemTask,
    ProductivitySuperProductivitySearchItemTask,
    ProductivitySuperProductivityFilterOpenItemsTask,
    ProductivitySuperProductivityPlannerDateTask,
    FinanceMyExpensesViewHistoryTask,
    FinanceMyExpensesViewCategoryTask,
    FinanceMyExpensesReviewReminderTask,
    FinanceMyExpensesStartTransferTask,
    FinanceMyExpensesConfirmTransferTask,
    FoodYouViewNutritionTask,
    FoodYouAddDiaryItemTask,
    FoodYouSetQuantityTask,
    FoodYouChooseMealTask,
    FoodYouStopEntryVisibleTask,
    TravelGpsLoggerCreateLogTask,
    TravelGpsLoggerAddDestinationTask,
    TravelGpsLoggerAddDatesTask,
    TravelGpsLoggerAddWaypointTask,
    TravelGpsLoggerAddReviewSortTask,
    HealthFastNFitnessViewStatsTask,
    HealthFastNFitnessCreateWorkoutTask,
    HealthFastNFitnessSelectExerciseTask,
    HealthFastNFitnessEnterDurationTask,
    HealthFastNFitnessDeleteOldRecordTask,
    ToolsAppManagerOpenAppInfoTask,
    ToolsAppManagerAdjustNotificationsTask,
    ToolsAppManagerViewStorageTask,
    ToolsAppManagerOpenPermissionsTask,
    ToolsAppManagerChangeDefaultsTask,
)
