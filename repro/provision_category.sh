#!/usr/bin/env bash
# Device provisioning for the Qwen3-VL-8B-Instruct baseline run on loki1.
#
# The function bodies below this header are ported VERBATIM from
# reports/qwen3_recovery_loki3_retry9_20260724/setup/run_qwen3_recovery_worker.sh
# (dependency closure of disable_accessibility_forwarder, prewarm_category_apps
# and create_category_baseline_snapshots). They are what make results comparable
# to the published runs:
#
#   * disable_accessibility_forwarder - removes the a11y forwarder whose crash
#     dialogs polluted initial frames in the invalidated 2026-07-15 comparison.
#   * prewarm_category_apps - grants permissions/roles, seeds emulator location,
#     drives per-app first-run onboarding (including the CoMaps world-map
#     download) and verifies the six task databases exist.
#   * create_category_baseline_snapshots - copies each app's data dir to
#     /data/local/tmp/android_world/category_snapshots/<pkg>, which
#     category_apps.py restores before every task so state cannot leak between
#     tasks (audit finding #2 of the 2026-07-15 run).
#
# Required environment: AW_SHARD_ROOT, AW_WORKER_ID, AW_ADB_SERVER_PORT, plus
# the AW_PODMAN_ADB_* contract consumed by scripts/podman_androidworld_adb.sh.

set -Eeuo pipefail
umask 022

readonly PROJECT_ROOT=/app
readonly PYTHON=/usr/local/bin/python
readonly ONBOARDING_HELPER="$PROJECT_ROOT/repro/paper_runtime/onboarding.py"
readonly APPS_CSV="$PROJECT_ROOT/data/aw_category_apps.csv"

readonly ADB=/opt/android/platform-tools/adb
readonly ADB_SERVER_PORT="${AW_ADB_SERVER_PORT:?Set AW_ADB_SERVER_PORT}"
readonly SERIAL=emulator-5554
readonly ANDROID_WORLD_A11Y_METHOD=uiautomator
readonly EASYFITNESS_PREFLIGHT_PROFILE=AWProfile
readonly COMAPS_DOWNLOAD_TIMEOUT="${AW_COMAPS_DOWNLOAD_TIMEOUT:-900}"

readonly BASE="${AW_SHARD_ROOT:?Set AW_SHARD_ROOT}"
readonly WORKER_ID="${AW_WORKER_ID:?Set AW_WORKER_ID}"
readonly RUNTIME_ROOT="$BASE/runtime/$WORKER_ID"
mkdir -p "$RUNTIME_ROOT/preflight"

mapfile -t required_packages < <(
  awk -F, 'NR > 1 { gsub(/\r/, "", $3); if ($3 != "") print $3 }' "$APPS_CSV"
)
if (( ${#required_packages[@]} != 10 )); then
  printf 'Expected 10 category packages, found %s.\n' "${#required_packages[@]}" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Ported worker functions begin here.
# ---------------------------------------------------------------------------
adb_cmd() {
  env -u ADB_SERVER_SOCKET ANDROID_ADB_SERVER_PORT="$ADB_SERVER_PORT" \
    "$ADB" "$@"
}

adb_timeout() {
  local duration="$1"
  shift
  timeout "$duration" env \
    -u ADB_SERVER_SOCKET \
    ANDROID_ADB_SERVER_PORT="$ADB_SERVER_PORT" \
    "$ADB" "$@"
}

capture_ui_hierarchy() {
  local destination="$1"
  local remote_path=/sdcard/android_world_preflight.xml
  local attempt

  for attempt in 1 2 3; do
    rm -f "$destination"
    if adb_timeout 15 -s "$SERIAL" shell rm -f "$remote_path" \
        >/dev/null 2>&1 &&
       adb_timeout 45 -s "$SERIAL" shell uiautomator dump "$remote_path" \
        >/dev/null 2>&1 &&
       adb_timeout 15 -s "$SERIAL" exec-out cat "$remote_path" \
        >"$destination" 2>/dev/null &&
       grep -Fq '<hierarchy' "$destination" &&
       grep -Fq '<node' "$destination" &&
       grep -Fq '</hierarchy>' "$destination" &&
       adb_timeout 15 -s "$SERIAL" shell rm -f "$remote_path" \
        >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  printf 'UIAutomator could not capture a nonempty accessibility hierarchy.\n' >&2
  return 1
}

assert_no_blocking_crash() {
  local window_state="$1"
  local ui_hierarchy="$2"
  local process_state
  local crash_pattern

  crash_pattern="Application Error|Application Not Responding|App (isn't|is not|isn&apos;t) responding|has stopped|keeps stopping|aerr_|anr_"
  process_state="$(adb_cmd -s "$SERIAL" shell dumpsys activity processes)"
  if grep -Eiq "$crash_pattern" <<<"$window_state" ||
     grep -Eiq "$crash_pattern|close app" "$ui_hierarchy" ||
     grep -Eiq 'm?Crashing=true|m?NotResponding=true' <<<"$process_state"; then
    printf 'Blocking crash or ANR state detected before evaluation.\n' >&2
    return 1
  fi
}

comaps_world_map_state() {
  # LOKI1 DEVIATION: on this emulator image CoMaps keeps its maps in internal
  # storage (/data/data/app.comaps.fdroid/files/<version>/) rather than the
  # external path the upstream probe scans, so a complete fixture reads as
  # "missing" forever. Consult the external path first (unchanged), then fall
  # back to the internal one via root. Readiness semantics are identical.
  local state
  state="$(_comaps_world_map_state_external)"
  if [[ "$state" == missing ]]; then
    if adb_cmd -s "$SERIAL" shell '
su 0 sh -c '"'"'
state=missing
for version_dir in /data/data/app.comaps.fdroid/files/*; do
  [ -d "$version_dir" ] || continue
  if find "$version_dir" -type f -name "*.downloading" -print -quit | grep -q .; then
    state=downloading
    break
  fi
  if [ -s "$version_dir/World.mwm" ] && [ -s "$version_dir/WorldCoasts.mwm" ]; then
    state=ready
  fi
done
echo "$state"
'"'"'
' 2>/dev/null | tr -d '\r' | tail -n 1 | grep -qx ready; then
      state=ready
    fi
  fi
  printf '%s\n' "$state"
}

_comaps_world_map_state_external() {
  adb_cmd -s "$SERIAL" shell '
state=missing
for version_dir in /sdcard/Android/data/app.comaps.fdroid/files/*; do
  [ -d "$version_dir" ] || continue
  if find "$version_dir" -type f -name "*.downloading" -print -quit |
      grep -q .; then
    state=downloading
    break
  fi
  if [ -s "$version_dir/World.mwm" ] &&
     [ -s "$version_dir/WorldCoasts.mwm" ]; then
    state=ready
  fi
done
echo "$state"
' | tr -d '\r' | tail -n 1
}

comaps_download_action() {
  local hierarchy="$1"
  "$PYTHON" - "$hierarchy" <<'PY'
from __future__ import annotations

from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

root = ET.parse(Path(sys.argv[1])).getroot()
parents = {child: parent for parent in root.iter() for child in list(parent)}

def label(node: ET.Element) -> str:
    value = node.attrib.get("text") or node.attrib.get("content-desc") or ""
    return " ".join(value.casefold().split())

labels = [label(node) for node in root.iter("node") if label(node)]
joined = " ".join(labels)
if "world overview map" not in joined:
    raise SystemExit(0)
for node in root.iter("node"):
    if label(node) != "download":
        continue
    target = node
    while target is not None:
        match = re.fullmatch(
            r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]",
            target.attrib.get("bounds", ""),
        )
        if (
            target.attrib.get("enabled") == "true"
            and target.attrib.get("clickable") == "true"
            and match is not None
        ):
            left, top, right, bottom = map(int, match.groups())
            if right > left and bottom > top:
                print((left + right) // 2, (top + bottom) // 2, sep="\t")
                raise SystemExit(0)
        target = parents.get(target)
raise RuntimeError("CoMaps world overview prompt has no enabled Download control")
PY
}

food_you_release_sheet_visible() {
  # Food You shows a "What's new" release-notes bottom sheet on the first launch
  # of each version. This predicate was called three times below but never
  # defined, so bash returned 127, every `if` took the false branch, and the
  # sheet was silently baked into the Food You baseline snapshot -- every Food
  # You episode then began behind a modal.
  local hierarchy="$1"
  local lowered

  [[ -s "$hierarchy" ]] || return 1
  lowered="$(tr '[:upper:]' '[:lower:]' <"$hierarchy")"
  grep -Fq "what's new" <<<"$lowered" ||
    grep -Fq 'close sheet' <<<"$lowered"
}

assert_no_comaps_download_ui() {
  local hierarchy="$1"
  local state
  local lowered

  state="$(comaps_world_map_state)"
  lowered="$(tr '[:upper:]' '[:lower:]' <"$hierarchy")"
  if [[ "$state" != "ready" ]] ||
     { grep -Fq 'world overview map' <<<"$lowered" &&
       grep -Eq 'download|progress' <<<"$lowered"; } ||
     grep -Eq 'text="[^"]*(downloading|download in progress)' <<<"$lowered"; then
    printf 'CoMaps is not benchmark-ready: map_state=%s and download/progress UI is still present.\n' \
      "$state" >&2
    return 1
  fi
}

finish_comaps_world_map_download() {
  local hierarchy="$RUNTIME_ROOT/preflight/onboarding_app.comaps.fdroid.xml"
  local action
  local state
  local tap_x
  local tap_y
  local started=0
  local ready_streak=0
  local -r ready_observations_required=5
  local deadline=$((SECONDS + COMAPS_DOWNLOAD_TIMEOUT))
  local window_state

  while ((SECONDS < deadline)); do
    capture_ui_hierarchy "$hierarchy"
    window_state="$(adb_cmd -s "$SERIAL" shell dumpsys window windows)"
    assert_no_blocking_crash "$window_state" "$hierarchy"
    state="$(comaps_world_map_state)"
    if [[ "$state" == "ready" ]]; then
      if assert_no_comaps_download_ui "$hierarchy"; then
        ((ready_streak += 1))
        if ((ready_streak >= ready_observations_required)); then
          printf '[%s] CoMaps world overview map is stable and no download UI remains (%s/%s).\n' \
            "$(date -Is)" "$ready_streak" "$ready_observations_required"
          return 0
        fi
        printf '[%s] Waiting for CoMaps readiness to stabilize (%s/%s clean observations).\n' \
          "$(date -Is)" "$ready_streak" "$ready_observations_required"
        sleep 5
        continue
      fi
    fi
    ready_streak=0

    # CoMaps replaces Download with Pause while the transfer is active. Do not
    # ask the missing-map action parser for another Download button during that
    # transition, including the short interval before its files become visible.
    if [[ "$state" == "downloading" || "$state" == "ready" || \
          "$started" == "1" ]]; then
      printf '[%s] Waiting for CoMaps world overview download to finish (state=%s).\n' \
        "$(date -Is)" "$state"
      sleep 5
      continue
    fi

    action="$(comaps_download_action "$hierarchy")"
    if [[ -n "$action" && "$started" == "0" ]]; then
      IFS=$'\t' read -r tap_x tap_y <<<"$action"
      printf '[%s] CoMaps onboarding: starting required world overview download at %s,%s.\n' \
        "$(date -Is)" "$tap_x" "$tap_y"
      adb_cmd -s "$SERIAL" shell input tap "$tap_x" "$tap_y" >/dev/null
      started=1
      sleep 5
      continue
    fi
    printf '%s\n' \
      'CoMaps world overview files are missing, but its required Download control was not found.' >&2
    return 1
  done

  capture_ui_hierarchy "$hierarchy" || true
  state="$(comaps_world_map_state)"
  printf 'CoMaps world overview download did not converge within %ss (state=%s).\n' \
    "$COMAPS_DOWNLOAD_TIMEOUT" "$state" >&2
  return 1
}

disable_accessibility_forwarder() {
  local forwarder_package=com.google.androidenv.accessibilityforwarder
  local accessibility_enabled
  local all_packages
  local disabled_packages
  local enabled_services
  local enabled_packages
  local package_state=absent
  local process_names
  local record="$RUNTIME_ROOT/preflight/accessibility_transport.txt"

  adb_cmd -s "$SERIAL" shell settings delete secure \
    enabled_accessibility_services >/dev/null
  adb_cmd -s "$SERIAL" shell settings put secure accessibility_enabled 0 \
    >/dev/null
  if ! all_packages="$(
    adb_cmd -s "$SERIAL" shell pm list packages | tr -d '\r'
  )"; then
    printf 'Could not query accessibility forwarder installation state.\n' >&2
    return 1
  fi
  if grep -Fxq "package:$forwarder_package" <<<"$all_packages"; then
    adb_cmd -s "$SERIAL" shell am force-stop "$forwarder_package" \
      >/dev/null
    adb_cmd -s "$SERIAL" shell pm disable-user --user 0 "$forwarder_package" \
      >/dev/null
    package_state=disabled-user
  fi
  if ! disabled_packages="$(
    adb_cmd -s "$SERIAL" shell pm list packages -d | tr -d '\r'
  )" || ! enabled_packages="$(
    adb_cmd -s "$SERIAL" shell pm list packages -e | tr -d '\r'
  )"; then
    printf 'Could not query enabled and disabled Android packages.\n' >&2
    return 1
  fi
  if [[ "$package_state" == disabled-user ]]; then
    if ! grep -Fxq "package:$forwarder_package" <<<"$disabled_packages"; then
      printf 'Accessibility forwarder is not in the disabled package set.\n' >&2
      return 1
    fi
  fi
  if grep -Fxq "package:$forwarder_package" <<<"$enabled_packages"; then
    printf 'Accessibility forwarder remained enabled after disable-user.\n' >&2
    return 1
  fi
  if ! accessibility_enabled="$(
    adb_cmd -s "$SERIAL" shell settings get secure accessibility_enabled |
      tr -d '\r'
  )" || ! enabled_services="$(
    adb_cmd -s "$SERIAL" shell settings get secure \
      enabled_accessibility_services | tr -d '\r'
  )" || ! process_names="$(
    adb_cmd -s "$SERIAL" shell ps -A -o NAME | tr -d '\r'
  )"; then
    printf 'Could not read back accessibility transport state.\n' >&2
    return 1
  fi
  if [[ "$accessibility_enabled" != "0" ]] ||
     grep -Fq "$forwarder_package" <<<"$enabled_services" ||
     grep -Eq "^${forwarder_package//./\\.}(:|$)" <<<"$process_names"; then
    printf 'Accessibility forwarder remained in enabled service settings.\n' >&2
    return 1
  fi
  {
    printf 'a11y_method=%s\n' "$ANDROID_WORLD_A11Y_METHOD"
    printf 'forwarder_package=%s\n' "$forwarder_package"
    printf 'forwarder_package_state=%s\n' "$package_state"
    printf 'accessibility_enabled=%s\n' "$accessibility_enabled"
    printf 'enabled_accessibility_services=%s\n' "$enabled_services"
    printf 'status=passed\n'
  } >"$record"
  printf 'accessibility_transport_sha256=%s\n' \
    "$(sha256sum "$record" | awk '{print $1}')" \
    >>"$BASE/manifest_${WORKER_ID}.txt"
}

easyfitness_profile_ready() {
  local db_path=/data/data/com.easyfitness/databases/easyfitness.db
  local preferences_path=/data/data/com.easyfitness/shared_prefs/prefsfile.xml
  local current_profile_id
  local intro_launched
  local preferences_state
  local profile_count
  local profile_id
  local profile_row
  local table_count

  if ! adb_cmd -s "$SERIAL" shell test -e "$db_path"; then
    return 1
  fi
  table_count="$(
    adb_cmd -s "$SERIAL" shell \
      "sqlite3 $db_path \"SELECT count(*) FROM sqlite_master WHERE type='table' AND name='EFprofil';\"" \
      2>/dev/null | tr -d '\r' | tail -n 1
  )"
  [[ "$table_count" == "1" ]] || return 1
  profile_row="$(
    adb_cmd -s "$SERIAL" shell \
      "sqlite3 $db_path \"SELECT count(*), COALESCE(min(_id), -1) FROM EFprofil WHERE name='$EASYFITNESS_PREFLIGHT_PROFILE';\"" \
      2>/dev/null | tr -d '\r' | tail -n 1
  )"
  IFS='|' read -r profile_count profile_id <<<"$profile_row"
  [[ "$profile_count" == "1" && "$profile_id" =~ ^[0-9]+$ ]] || return 1

  preferences_state="$(
    adb_cmd -s "$SERIAL" shell \
      "cat $preferences_path 2>/dev/null" |
      "$PYTHON" -c '
import sys
import xml.etree.ElementTree as ET

try:
    root = ET.fromstring(sys.stdin.read())
    current = [
        node.attrib.get("value", "")
        for node in root.findall("long")
        if node.attrib.get("name") == "currentProfil"
    ]
    launched = [
        node.attrib.get("value", "")
        for node in root.findall("boolean")
        if node.attrib.get("name") == "intro014Launched"
    ]
    if root.tag == "map" and len(current) == len(launched) == 1:
        print(f"{current[0]}|{launched[0].casefold()}")
except (ET.ParseError, AttributeError):
    pass
' 2>/dev/null || true
  )"
  IFS='|' read -r current_profile_id intro_launched <<<"$preferences_state"
  [[ "$current_profile_id" == "$profile_id" && "$intro_launched" == "true" ]]
}

location_permission_granted() {
  local package_name="$1"
  adb_cmd -s "$SERIAL" shell dumpsys package "$package_name" 2>/dev/null |
    tr -d '\r' |
    grep -qE 'android\.permission\.ACCESS_(FINE|COARSE)_LOCATION: granted=true'
}

drive_category_onboarding() {
  local package_name="$1"
  local hierarchy="$RUNTIME_ROOT/preflight/onboarding_${package_name}.xml"
  local action
  local tap_x
  local tap_y
  local tap_label
  local window_state
  local focused
  local completed=0
  local attempt
  local action_fingerprint
  local hierarchy_sha
  local previous_fingerprint=
  local stagnant_attempts=0

  if [[ "$package_name" == "app.comaps.fdroid" ]]; then
    finish_comaps_world_map_download
  fi

  for attempt in $(seq 1 12); do
    capture_ui_hierarchy "$hierarchy"
    window_state="$(adb_cmd -s "$SERIAL" shell dumpsys window windows)"
    assert_no_blocking_crash "$window_state" "$hierarchy"
    action="$("$PYTHON" "$ONBOARDING_HELPER" "$hierarchy")"
    if [[ -z "$action" ]]; then
      # Super Productivity's first-run mode chooser is rendered by its WebView
      # 15-20s AFTER the main UI is already dumpable, so an early empty action
      # here does not mean onboarding is finished -- it means the dialog has not
      # appeared yet. Keep polling for it until enough settle time has passed;
      # a benchmark episode that starts behind that modal loses the task.
      if [[ "$package_name" == "com.superproductivity.superproductivity" ]] &&
         (( attempt < 8 )); then
        sleep 6
        continue
      fi
      if [[ "$package_name" == "com.maksimowiczm.foodyou" ]] &&
         grep -Fqi "what's new" "$hierarchy"; then
        printf '[%s] %s onboarding: dismissing release notes.\n' \
          "$(date -Is)" "$package_name"
        adb_cmd -s "$SERIAL" shell input keyevent KEYCODE_BACK >/dev/null
        sleep 2
        continue
      fi
      if [[ "$package_name" == "app.comaps.fdroid" ]]; then
        assert_no_comaps_download_ui "$hierarchy"
      fi
      if [[ "$package_name" == "com.easyfitness" ]] &&
         { ! easyfitness_profile_ready ||
           grep -Fq 'com.easyfitness:id/mi_pager' "$hierarchy"; }; then
        printf '%s\n' \
          'EasyFitness onboarding has no safe next action, but its AWProfile/main-screen terminal state is not verified.' >&2
        return 1
      fi
      completed=1
      break
    fi
    IFS=$'\t' read -r tap_x tap_y tap_label <<<"$action"

    # LOKI1 DEVIATION: prewarm_category_apps pre-grants location to CoMaps and
    # GPSLogger with `pm grant`. On this image their in-app location prompt then
    # lands on the system permission-settings screen with the desired option
    # ALREADY selected, so tapping it is a no-op and the stagnation guard aborts
    # provisioning. The permission is granted, which is the state onboarding is
    # trying to reach, so leave the settings screen instead of re-tapping.
    if [[ "$window_state" == *com.google.android.permissioncontroller* ]] &&
       location_permission_granted "$package_name"; then
      printf '[%s] %s onboarding: location already granted; leaving permission screen.\n' \
        "$(date -Is)" "$package_name"
      adb_cmd -s "$SERIAL" shell input keyevent KEYCODE_BACK >/dev/null
      sleep 2
      previous_fingerprint=
      stagnant_attempts=0
      continue
    fi

    hierarchy_sha="$(sha256sum "$hierarchy" | awk '{print $1}')"
    action_fingerprint="$hierarchy_sha:$action"
    if [[ "$action_fingerprint" == "$previous_fingerprint" ]]; then
      stagnant_attempts=$((stagnant_attempts + 1))
    else
      stagnant_attempts=0
      previous_fingerprint="$action_fingerprint"
    fi
    if ((stagnant_attempts >= 2)); then
      printf 'Onboarding state did not change after repeated action for package %s: %s.\n' \
        "$package_name" "$tap_label" >&2
      return 1
    fi

    if [[ "$tap_label" == "enter-profile-name" ||
          "$tap_label" == "replace-profile-name" ]]; then
      printf '[%s] %s onboarding: entering required profile name at %s,%s.\n' \
        "$(date -Is)" "$package_name" "$tap_x" "$tap_y"
      adb_cmd -s "$SERIAL" shell input tap "$tap_x" "$tap_y" >/dev/null
      sleep 1
      adb_cmd -s "$SERIAL" shell \
        'input keyevent KEYCODE_MOVE_END; i=0; while [ "$i" -lt 64 ]; do input keyevent KEYCODE_DEL; i=$((i + 1)); done' \
        >/dev/null
      adb_cmd -s "$SERIAL" shell input text "$EASYFITNESS_PREFLIGHT_PROFILE" >/dev/null
      sleep 1
      adb_cmd -s "$SERIAL" shell input keyevent KEYCODE_BACK >/dev/null
    else
      printf '[%s] %s onboarding: tapping %s at %s,%s.\n' \
        "$(date -Is)" "$package_name" "$tap_label" "$tap_x" "$tap_y"
      adb_cmd -s "$SERIAL" shell input tap "$tap_x" "$tap_y" >/dev/null
    fi
    sleep 2
  done
  if [[ "$completed" != "1" ]]; then
    printf 'Onboarding did not converge for package %s.\n' "$package_name" >&2
    return 1
  fi

  focused="$(
    adb_cmd -s "$SERIAL" shell dumpsys activity activities |
      grep -E 'mResumedActivity|topResumedActivity' | tail -n 1 || true
  )"
  if [[ "$focused" != *"$package_name"* ]]; then
    printf 'Package %s did not remain foreground after onboarding: %s\n' \
      "$package_name" "$focused" >&2
    return 1
  fi
  if [[ "$package_name" == "com.easyfitness" ]]; then
    if [[ "$focused" != *'com.easyfitness/.MainActivity'* &&
          "$focused" != *'com.easyfitness/com.easyfitness.MainActivity'* ]]; then
      printf 'EasyFitness onboarding ended outside MainActivity: %s\n' "$focused" >&2
      return 1
    fi
    if ! easyfitness_profile_ready; then
      printf 'EasyFitness onboarding ended without exactly one %s profile.\n' \
        "$EASYFITNESS_PREFLIGHT_PROFILE" >&2
      return 1
    fi
  fi
  printf '%s focus=%s\n' "$package_name" "$focused" \
    >>"$RUNTIME_ROOT/preflight/onboarding.txt"
}

stabilize_food_you_release_notes() {
  local package_name=com.maksimowiczm.foodyou
  local hierarchy="$RUNTIME_ROOT/preflight/food_you_release_notes.xml"
  local action
  local tap_x
  local tap_y
  local tap_label
  local window_state

  adb_cmd -s "$SERIAL" shell am force-stop "$package_name" >/dev/null
  adb_cmd -s "$SERIAL" shell monkey -p "$package_name" \
    -c android.intent.category.LAUNCHER 1 >/dev/null
  sleep 4
  capture_ui_hierarchy "$hierarchy"
  window_state="$(adb_cmd -s "$SERIAL" shell dumpsys window windows)"
  assert_no_blocking_crash "$window_state" "$hierarchy"
  if food_you_release_sheet_visible "$hierarchy"; then
    action="$("$PYTHON" "$ONBOARDING_HELPER" "$hierarchy")"
    IFS=$'\t' read -r tap_x tap_y tap_label <<<"$action"
    if [[ "$tap_label" != "close sheet" || ! "$tap_x" =~ ^[0-9]+$ ||
          ! "$tap_y" =~ ^[0-9]+$ ]]; then
      printf 'Food You release notes are visible without a safe Close sheet action.\n' >&2
      return 1
    fi
    adb_cmd -s "$SERIAL" shell input tap "$tap_x" "$tap_y" >/dev/null
    sleep 2
    capture_ui_hierarchy "$hierarchy"
    if food_you_release_sheet_visible "$hierarchy"; then
      printf 'Food You release notes remained visible after Close sheet.\n' >&2
      return 1
    fi
  fi

  # A second fresh launch proves the persisted terminal state used in snapshots.
  adb_cmd -s "$SERIAL" shell am force-stop "$package_name" >/dev/null
  adb_cmd -s "$SERIAL" shell monkey -p "$package_name" \
    -c android.intent.category.LAUNCHER 1 >/dev/null
  sleep 4
  capture_ui_hierarchy "$hierarchy"
  window_state="$(adb_cmd -s "$SERIAL" shell dumpsys window windows)"
  assert_no_blocking_crash "$window_state" "$hierarchy"
  if food_you_release_sheet_visible "$hierarchy"; then
    printf 'Food You release notes returned after a verified fresh launch.\n' >&2
    return 1
  fi
  if ! adb_cmd -s "$SERIAL" shell dumpsys activity activities |
      grep -E 'mResumedActivity|topResumedActivity' |
      tail -n 1 | grep -Fq "$package_name"; then
    printf 'Food You did not remain foreground after release-note stabilization.\n' >&2
    return 1
  fi
  printf '%s release_notes=absent_after_second_launch\n' "$package_name" \
    >>"$RUNTIME_ROOT/preflight/onboarding.txt"
}

grant_notification_permission() {
  local package_name="$1"
  adb_cmd -s "$SERIAL" shell cmd appops set "$package_name" POST_NOTIFICATION allow >/dev/null 2>&1 || true
  adb_cmd -s "$SERIAL" shell pm grant "$package_name" android.permission.POST_NOTIFICATIONS >/dev/null 2>&1 || true
}

food_you_database_ready() {
  local db_path=/data/data/com.maksimowiczm.foodyou/databases/open_source_database.db
  local readiness_sql
  local table_count

  if ! adb_cmd -s "$SERIAL" shell test -e "$db_path"; then
    return 1
  fi
  readiness_sql="SELECT (SELECT count(*) > 0 FROM sqlite_master WHERE type='table' AND name IN ('Product', 'ProductEntity')) AND (SELECT count(*) > 0 FROM sqlite_master WHERE type='table' AND name IN ('Measurement', 'ProductMeasurementEntity', 'MeasurementEntity'));"
  table_count="$(
    adb_cmd -s "$SERIAL" shell "sqlite3 $db_path \"$readiness_sql\"" \
      2>/dev/null | tr -d '\r' | tail -n 1
  )"
  [[ "$table_count" == "1" ]]
}

prewarm_category_apps() {
  local package_name
  local permission
  local permission_spec
  local db_path
  local missing_db=0
  local db_paths=(
    /data/data/eu.domob.shopt2/databases/shopt.db
    /data/data/org.schabi.newpipe/databases/newpipe.db
    /data/data/com.superproductivity.superproductivity/databases/SupKeyValStore
    /data/data/org.totschnig.myexpenses/databases/data
    /data/data/com.maksimowiczm.foodyou/databases/open_source_database.db
    /data/data/com.easyfitness/databases/easyfitness.db
  )

  printf '[%s] Prewarming all category apps and clearing first-run onboarding.\n' \
    "$(date -Is)"
  adb_cmd -s "$SERIAL" shell cmd role add-role-holder --user 0 \
    android.app.role.SMS dev.octoshrimpy.quik.fdroid >/dev/null 2>&1 || true
  for permission_spec in \
    'app.comaps.fdroid|android.permission.ACCESS_COARSE_LOCATION' \
    'app.comaps.fdroid|android.permission.ACCESS_FINE_LOCATION' \
    'dev.octoshrimpy.quik.fdroid|android.permission.READ_SMS' \
    'dev.octoshrimpy.quik.fdroid|android.permission.SEND_SMS' \
    'dev.octoshrimpy.quik.fdroid|android.permission.RECEIVE_SMS' \
    'com.mendhak.gpslogger|android.permission.ACCESS_COARSE_LOCATION' \
    'com.mendhak.gpslogger|android.permission.ACCESS_FINE_LOCATION'; do
    IFS='|' read -r package_name permission <<<"$permission_spec"
    adb_cmd -s "$SERIAL" shell pm grant "$package_name" "$permission" \
      >/dev/null 2>&1 || true
  done
  if ! adb_cmd -s "$SERIAL" emu geo fix -121.8375 39.7285 \
      >/dev/null 2>&1; then
    printf 'Failed to seed the emulator location through the audited ADB route.\n' >&2
    return 1
  fi

  : >"$RUNTIME_ROOT/preflight/onboarding.txt"
  for package_name in "${required_packages[@]}"; do
    grant_notification_permission "$package_name"
    printf '[%s] Launching %s for first-run initialization.\n' "$(date -Is)" "$package_name"
    adb_cmd -s "$SERIAL" shell monkey -p "$package_name" -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1 || true
    sleep 4
    drive_category_onboarding "$package_name"
    sleep 2
    adb_cmd -s "$SERIAL" shell am force-stop "$package_name" >/dev/null 2>&1 || true
  done

  if ! food_you_database_ready; then
    adb_cmd -s "$SERIAL" shell am start -n com.maksimowiczm.foodyou/.app.infrastructure.android.MainActivity >/dev/null
    sleep 3
    adb_cmd -s "$SERIAL" shell input tap 540 2180 >/dev/null 2>&1 || true
    sleep 3
    adb_cmd -s "$SERIAL" shell input tap 540 2240 >/dev/null 2>&1 || true
    sleep 12
    adb_cmd -s "$SERIAL" shell am force-stop com.maksimowiczm.foodyou >/dev/null 2>&1 || true
  fi

  stabilize_food_you_release_notes

  for db_path in "${db_paths[@]}"; do
    if [[ "$db_path" == "/data/data/com.maksimowiczm.foodyou/databases/open_source_database.db" ]]; then
      if ! food_you_database_ready; then
        printf 'Food You database schema is not initialized: %s\n' "$db_path" >&2
        missing_db=1
      fi
    elif ! adb_cmd -s "$SERIAL" shell test -e "$db_path"; then
      printf 'Missing expected app database after prewarm: %s\n' "$db_path" >&2
      missing_db=1
    fi
  done
  if [[ "$missing_db" != "0" ]]; then
    printf 'Database prewarm verification failed; refusing to start evaluator.\n' >&2
    return 1
  fi
  printf '[%s] Verified all six required app databases.\n' "$(date -Is)"
}

create_category_baseline_snapshots() {
  local package_list="${required_packages[*]}"
  local snapshot_command
  local snapshot_manifest="$RUNTIME_ROOT/preflight/category_snapshots.txt"
  local snapshot_count

  snapshot_command='
set -eu
staging_root=/data/local/tmp/android_world
snapshot_root="$staging_root/category_snapshots"
manifest=/data/local/tmp/android_world_category_snapshots.txt
rm -rf "$staging_root"
mkdir -p "$snapshot_root"
chown 0:0 "$staging_root" "$snapshot_root"
chmod 0700 "$staging_root" "$snapshot_root"
: >"$manifest"
for package_name in __PACKAGE_LIST__; do
  source_dir="/data/data/$package_name"
  destination="$snapshot_root/$package_name"
  am force-stop "$package_name" >/dev/null 2>&1 || true
  sync
  if [ ! -d "$source_dir" ]; then
    echo "Missing package data directory: $source_dir" >&2
    exit 1
  fi
  cp -a "$source_dir" "$destination"
  source_entries=$(find "$source_dir" | wc -l)
  destination_entries=$(find "$destination" | wc -l)
  source_owner=$(stat -c "%u:%g" "$source_dir")
  destination_owner=$(stat -c "%u:%g" "$destination")
  package_uid=$(pm list packages -U "$package_name" |
    awk -F"uid:" "NF > 1 { gsub(/[^0-9].*/, \"\", \$2); print \$2; exit }")
  source_uid=${source_owner%%:*}
  snapshot_kib=$(du -sk "$destination" | awk "{print \$1}")
  if [ "$destination_entries" -le 1 ]; then
    echo "Empty category snapshot: $destination" >&2
    exit 1
  fi
  if [ "$source_entries" -ne "$destination_entries" ]; then
    echo "Snapshot entry-count mismatch for $package_name" >&2
    exit 1
  fi
  if [ "$source_owner" != "$destination_owner" ]; then
    echo "Snapshot owner mismatch for $package_name" >&2
    exit 1
  fi
  if [ -z "$package_uid" ] || [ "$source_uid" != "$package_uid" ]; then
    echo "Package UID mismatch for $package_name: package=$package_uid data=$source_uid" >&2
    exit 1
  fi
  if [ "$snapshot_kib" -le 0 ]; then
    echo "Zero-size category snapshot: $destination" >&2
    exit 1
  fi
  printf "%s\tentries=%s\tsize_kib=%s\tuid=%s\towner=%s\n" \
    "$package_name" "$destination_entries" "$snapshot_kib" \
    "$package_uid" "$destination_owner" >>"$manifest"
done
sync
'
  snapshot_command="${snapshot_command/__PACKAGE_LIST__/$package_list}"
  if ! adb_timeout 300 -s "$SERIAL" shell "$snapshot_command"; then
    printf 'Failed to create verified category baseline snapshots.\n' >&2
    return 1
  fi
  if ! adb_timeout 30 -s "$SERIAL" exec-out cat \
      /data/local/tmp/android_world_category_snapshots.txt \
      >"$snapshot_manifest"; then
    printf 'Could not retrieve category snapshot manifest.\n' >&2
    return 1
  fi
  snapshot_count="$(wc -l <"$snapshot_manifest")"
  if [[ "$snapshot_count" != "${#required_packages[@]}" ]]; then
    printf 'Category snapshot count mismatch: expected %s, observed %s.\n' \
      "${#required_packages[@]}" "$snapshot_count" >&2
    return 1
  fi
  printf 'category_snapshot_manifest_sha256=%s\n' \
    "$(sha256sum "$snapshot_manifest" | awk '{print $1}')" \
    >>"$BASE/manifest_${WORKER_ID}.txt"
  printf '[%s] Created %s fresh category baseline snapshots.\n' \
    "$(date -Is)" "$snapshot_count"
}

# ---------------------------------------------------------------------------
# Provisioning sequence, in the same order as the retry9 worker.
# ---------------------------------------------------------------------------
printf '[%s] Provisioning device for %s\n' "$(date -Is)" "$WORKER_ID"
disable_accessibility_forwarder
printf '[%s] Accessibility forwarder disabled.\n' "$(date -Is)"
# Supply the exact maps named in this APK's countries.txt before onboarding;
# the archived readiness checks below still verify the final UI and files.
"$PYTHON" -m repro.seed_maps
prewarm_category_apps
printf '[%s] Category apps prewarmed.\n' "$(date -Is)"
create_category_baseline_snapshots
printf '[%s] Provisioning complete.\n' "$(date -Is)"
