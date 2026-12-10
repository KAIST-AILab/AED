#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DEFAULT_INSTANCE_ID="${AW_INSTANCE_ID:-${USER:-$(id -un 2>/dev/null || echo user)}}"
DEFAULT_INSTANCE_ID="${DEFAULT_INSTANCE_ID//[^[:alnum:]_]/_}"
AVD_NAME="${AVD_NAME:-AndroidWorldAvd_${DEFAULT_INSTANCE_ID}}"
SYSTEM_IMAGE="${SYSTEM_IMAGE:-system-images;android-33;google_apis;x86_64}"
DEVICE_PROFILE="${DEVICE_PROFILE:-pixel_6}"
CONSOLE_PORT="${CONSOLE_PORT:-auto}"
GRPC_PORT="${GRPC_PORT:-auto}"
APK_DIR="${APK_DIR:-$PROJECT_ROOT/third_party_apks}"
CSV_PATH="${CSV_PATH:-$PROJECT_ROOT/data/aw_category_apps.csv}"
INSTALL_APKS="${INSTALL_APKS:-0}"
LAUNCH_EMULATOR="${LAUNCH_EMULATOR:-1}"
VERIFY_PACKAGES="${VERIFY_PACKAGES:-0}"
PREWARM_APPS="${PREWARM_APPS:-0}"
STAGE_BASELINES="${STAGE_BASELINES:-0}"
SKIP_SDK_UPDATE="${SKIP_SDK_UPDATE:-0}"
HEADLESS="${HEADLESS:-1}"
RUNTIME_ENV_PATH="${RUNTIME_ENV_PATH:-$PROJECT_ROOT/.aw_category_runtime.env}"
GPU_MODE="${GPU_MODE:-swiftshader_indirect}"
PORT_LOCK_PATH="${PORT_LOCK_PATH:-/tmp/aw_category_emulator_port_alloc.lock}"
BOOT_TIMEOUT_SECONDS="${BOOT_TIMEOUT_SECONDS:-180}"
NO_ACCEL="${NO_ACCEL:-0}"
MEMORY_MB="${MEMORY_MB:-}"
CPU_CORES="${CPU_CORES:-}"
SKIN="${SKIN:-}"

usage() {
  printf '%s\n' "Usage: $0 [--no-launch] [--launch-only] [--skip-sdk-update] [--install-apks] [--verify-packages] [--prewarm-apps] [--skip-prewarm-apps] [--stage-baselines] [--skip-stage-baselines] [--avd-name NAME] [--console-port PORT|auto] [--grpc-port PORT|auto] [--apk-dir DIR] [--csv PATH]"
  printf '%s\n' "Environment: AW_INSTANCE_ID, AVD_NAME, SYSTEM_IMAGE, DEVICE_PROFILE, CONSOLE_PORT, GRPC_PORT, NO_ACCEL, MEMORY_MB, CPU_CORES, SKIN, STAGE_BASELINES, ANDROID_HOME/ANDROID_SDK_ROOT"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-launch)
      LAUNCH_EMULATOR=0
      shift
      ;;
    --launch-only)
      SKIP_SDK_UPDATE=1
      LAUNCH_EMULATOR=1
      shift
      ;;
    --skip-sdk-update)
      SKIP_SDK_UPDATE=1
      shift
      ;;
    --avd-name)
      AVD_NAME="$2"
      shift 2
      ;;
    --console-port)
      CONSOLE_PORT="$2"
      shift 2
      ;;
    --grpc-port)
      GRPC_PORT="$2"
      shift 2
      ;;
    --install-apks)
      INSTALL_APKS=1
      VERIFY_PACKAGES=1
      PREWARM_APPS=1
      STAGE_BASELINES=1
      shift
      ;;
    --verify-packages)
      VERIFY_PACKAGES=1
      shift
      ;;
    --prewarm-apps)
      PREWARM_APPS=1
      shift
      ;;
    --stage-baselines)
      STAGE_BASELINES=1
      VERIFY_PACKAGES=1
      PREWARM_APPS=1
      shift
      ;;
    --skip-stage-baselines)
      STAGE_BASELINES=0
      shift
      ;;
    --skip-prewarm-apps)
      PREWARM_APPS=0
      shift
      ;;
    --apk-dir)
      APK_DIR="$2"
      shift 2
      ;;
    --csv)
      CSV_PATH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SDK_ROOT="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
SDKMANAGER="$SDK_ROOT/cmdline-tools/latest/bin/sdkmanager"
AVDMANAGER="$SDK_ROOT/cmdline-tools/latest/bin/avdmanager"
EMULATOR="${EMULATOR_PATH:-$SDK_ROOT/emulator/emulator}"
ADB="$SDK_ROOT/platform-tools/adb"

port_is_free() {
  python3 - "$1" <<'PY'
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
  sock.bind(("127.0.0.1", port))
except OSError:
  sys.exit(1)
finally:
  sock.close()
PY
}

find_free_port() {
  local start="$1"
  local end="$2"
  local step="${3:-1}"
  local port
  for ((port = start; port <= end; port += step)); do
    if port_is_free "$port"; then
      printf '%s\n' "$port"
      return 0
    fi
  done
  return 1
}

find_free_emulator_console_port() {
  local port
  for ((port = 5554; port <= 5682; port += 2)); do
    if port_is_free "$port" && port_is_free "$((port + 1))"; then
      printf '%s\n' "$port"
      return 0
    fi
  done
  return 1
}

required_tools=("$EMULATOR" "$ADB")
if [[ "$SKIP_SDK_UPDATE" != "1" ]]; then
  required_tools+=("$SDKMANAGER" "$AVDMANAGER")
fi

for tool in "${required_tools[@]}"; do
  if [[ ! -x "$tool" ]]; then
    printf 'Required Android SDK tool not found or not executable: %s\n' "$tool" >&2
    exit 1
  fi
done

if [[ "$SKIP_SDK_UPDATE" != "1" && -z "${SKIP_JDK_VERSION_CHECK:-}" ]]; then
  if ! command -v java >/dev/null 2>&1; then
    printf 'Java was not found. Android SDK tools require JDK 17 or later.\n' >&2
    exit 1
  fi
  java_version="$(java -version 2>&1 | awk -F '"' '/version/ {print $2; exit}')"
  java_major="${java_version%%.*}"
  if [[ "$java_major" == "1" ]]; then
    java_major="$(printf '%s\n' "$java_version" | awk -F. '{print $2}')"
  fi
  if [[ "$java_major" =~ ^[0-9]+$ ]] && [[ "$java_major" -lt 17 ]]; then
    printf 'JDK 17 or later is required by Android SDK tools; found Java %s.\n' "$java_version" >&2
    exit 1
  fi
fi

printf 'Using Android SDK: %s\n' "$SDK_ROOT"
if command -v flock >/dev/null 2>&1; then
  exec 9>"$PORT_LOCK_PATH"
  flock 9
fi
if [[ "$CONSOLE_PORT" == "auto" ]]; then
  CONSOLE_PORT="$(find_free_emulator_console_port)"
fi
if [[ "$GRPC_PORT" == "auto" ]]; then
  GRPC_PORT="$(find_free_port 8554 8654)"
fi
ADB_SERIAL="${ADB_SERIAL:-emulator-${CONSOLE_PORT}}"
LOG_PATH="${LOG_PATH:-/tmp/aw_category_emulator_${DEFAULT_INSTANCE_ID}_${CONSOLE_PORT}.log}"
printf 'Using AVD: %s\n' "$AVD_NAME"
printf 'Using adb serial: %s\n' "$ADB_SERIAL"
printf 'Using emulator console port: %s\n' "$CONSOLE_PORT"
printf 'Using AndroidWorld gRPC port: %s\n' "$GRPC_PORT"

if [[ "$SKIP_SDK_UPDATE" != "1" ]]; then
  yes | "$SDKMANAGER" --licenses >/dev/null || true
  "$SDKMANAGER" "platform-tools" "emulator" "platforms;android-33" "$SYSTEM_IMAGE"
fi

if ! "$EMULATOR" -list-avds | grep -qx "$AVD_NAME"; then
  if [[ "$SKIP_SDK_UPDATE" == "1" ]]; then
    printf 'AVD does not exist and --launch-only/skip SDK update was requested: %s\n' "$AVD_NAME" >&2
    exit 1
  fi
  printf 'Creating AVD %s with %s\n' "$AVD_NAME" "$SYSTEM_IMAGE"
  printf 'no\n' | "$AVDMANAGER" create avd \
    --force \
    --name "$AVD_NAME" \
    --package "$SYSTEM_IMAGE" \
    --device "$DEVICE_PROFILE"
else
  printf 'AVD already exists: %s\n' "$AVD_NAME"
fi

if [[ "$LAUNCH_EMULATOR" == "1" ]]; then
  if "$ADB" devices | grep -q "^${ADB_SERIAL}[[:space:]]"; then
    printf 'Target emulator is already visible to adb: %s\n' "$ADB_SERIAL"
  else
    printf 'Launching %s on %s with AndroidWorld gRPC port %s\n' "$AVD_NAME" "$ADB_SERIAL" "$GRPC_PORT"
    emulator_args=(-avd "$AVD_NAME" -port "$CONSOLE_PORT" -no-snapshot -grpc "$GRPC_PORT" -no-audio -no-boot-anim -no-metrics)
    if [[ "$NO_ACCEL" == "1" ]]; then
      emulator_args+=(-no-accel)
    fi
    if [[ -n "$MEMORY_MB" ]]; then
      emulator_args+=(-memory "$MEMORY_MB")
    fi
    if [[ -n "$CPU_CORES" ]]; then
      emulator_args+=(-cores "$CPU_CORES")
    fi
    if [[ -n "$SKIN" ]]; then
      emulator_args+=(-skin "$SKIN")
    fi
    if [[ "$HEADLESS" == "1" ]]; then
      emulator_args+=(-no-window -gpu "$GPU_MODE")
    fi
    nohup "$EMULATOR" "${emulator_args[@]}" >"$LOG_PATH" 2>&1 &
  fi

  if ! timeout "$BOOT_TIMEOUT_SECONDS" "$ADB" -s "$ADB_SERIAL" wait-for-device; then
    printf 'Timed out waiting for %s to appear in adb. See log: %s\n' "$ADB_SERIAL" "$LOG_PATH" >&2
    exit 1
  fi
  boot_completed=""
  boot_deadline=$((SECONDS + BOOT_TIMEOUT_SECONDS))
  until [[ "$boot_completed" == "1" ]]; do
    boot_completed="$("$ADB" -s "$ADB_SERIAL" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')"
    if [[ "$SECONDS" -ge "$boot_deadline" ]]; then
      printf 'Timed out waiting for Android boot completion on %s. See log: %s\n' "$ADB_SERIAL" "$LOG_PATH" >&2
      exit 1
    fi
    sleep 2
  done
  "$ADB" -s "$ADB_SERIAL" shell input keyevent 82 || true
  printf 'Emulator booted.\n'
fi

if [[ "$INSTALL_APKS" == "1" ]]; then
  if [[ ! -d "$APK_DIR" ]]; then
    printf 'APK directory does not exist: %s\n' "$APK_DIR" >&2
    printf 'Download the APK files listed in %s into that directory, then rerun with --install-apks.\n' "$CSV_PATH" >&2
    exit 1
  fi

  shopt -s nullglob
  apk_files=("$APK_DIR"/*.apk)
  if [[ ${#apk_files[@]} -eq 0 ]]; then
    printf 'No .apk files found in %s\n' "$APK_DIR" >&2
    printf 'XAPK/APKM/APKS bundles must be converted or installed with a bundle-aware installer first.\n' >&2
    exit 1
  fi

  for apk in "${apk_files[@]}"; do
    printf 'Installing %s\n' "$apk"
    "$ADB" -s "$ADB_SERIAL" install -r "$apk"
  done
fi

grant_notification_permission() {
  local package_name="$1"
  "$ADB" -s "$ADB_SERIAL" shell cmd appops set "$package_name" POST_NOTIFICATION allow >/dev/null 2>&1 || true
  "$ADB" -s "$ADB_SERIAL" shell pm grant "$package_name" android.permission.POST_NOTIFICATIONS >/dev/null 2>&1 || true
}

food_you_database_ready() {
  local db_path="/data/data/com.maksimowiczm.foodyou/databases/open_source_database.db"
  local readiness_sql
  local table_count

  if ! "$ADB" -s "$ADB_SERIAL" shell test -e "$db_path"; then
    return 1
  fi

  readiness_sql="SELECT (SELECT count(*) > 0 FROM sqlite_master WHERE type='table' AND name IN ('Product', 'ProductEntity')) AND (SELECT count(*) > 0 FROM sqlite_master WHERE type='table' AND name IN ('Measurement', 'ProductMeasurementEntity', 'MeasurementEntity'));"
  table_count="$(
    "$ADB" -s "$ADB_SERIAL" shell \
      "sqlite3 $db_path \"$readiness_sql\"" \
      2>/dev/null | tr -d '\r' | tail -n 1
  )"
  [[ "$table_count" == "1" ]]
}

prewarm_category_apps() {
  local prewarm_packages=(
    eu.domob.shopt2
    app.comaps.fdroid
    dev.octoshrimpy.quik.fdroid
    org.schabi.newpipe
    com.superproductivity.superproductivity
    org.totschnig.myexpenses
    com.maksimowiczm.foodyou
    com.mendhak.gpslogger
    com.easyfitness
    io.github.muntashirakon.AppManager
  )
  local package_name

  printf 'Prewarming all category apps so baseline data directories exist.\n'
  for package_name in "${prewarm_packages[@]}"; do
    grant_notification_permission "$package_name"
    printf 'Launching %s for first-run initialization\n' "$package_name"
    "$ADB" -s "$ADB_SERIAL" shell monkey -p "$package_name" -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1 || true
    sleep 6
    "$ADB" -s "$ADB_SERIAL" shell am force-stop "$package_name" >/dev/null 2>&1 || true
  done

  # Food You creates its Room database only after two local onboarding screens.
  if ! food_you_database_ready; then
    "$ADB" -s "$ADB_SERIAL" shell am start -n com.maksimowiczm.foodyou/.app.infrastructure.android.MainActivity >/dev/null
    sleep 3
    "$ADB" -s "$ADB_SERIAL" shell input tap 540 2180 >/dev/null 2>&1 || true
    sleep 3
    "$ADB" -s "$ADB_SERIAL" shell input tap 540 2240 >/dev/null 2>&1 || true
    sleep 12
    "$ADB" -s "$ADB_SERIAL" shell am force-stop com.maksimowiczm.foodyou >/dev/null 2>&1 || true
  fi

  local missing_db=0
  local db_path
  local db_paths=(
    /data/data/eu.domob.shopt2/databases/shopt.db
    /data/data/org.schabi.newpipe/databases/newpipe.db
    /data/data/com.superproductivity.superproductivity/databases/SupKeyValStore
    /data/data/org.totschnig.myexpenses/databases/data
    /data/data/com.maksimowiczm.foodyou/databases/open_source_database.db
    /data/data/com.easyfitness/databases/easyfitness.db
  )
  for db_path in "${db_paths[@]}"; do
    if [[ "$db_path" == "/data/data/com.maksimowiczm.foodyou/databases/open_source_database.db" ]]; then
      if food_you_database_ready; then
        printf 'Verified app database: %s\n' "$db_path"
      else
        printf 'Food You database exists but schema is not initialized: %s\n' "$db_path" >&2
        missing_db=1
      fi
    elif "$ADB" -s "$ADB_SERIAL" shell test -e "$db_path"; then
      printf 'Verified app database: %s\n' "$db_path"
    else
      printf 'Missing expected app database after prewarm: %s\n' "$db_path" >&2
      missing_db=1
    fi
  done

  if [[ "$missing_db" != "0" ]]; then
    printf 'One or more category apps did not complete first-run database initialization.\n' >&2
    exit 1
  fi
}

if [[ "$VERIFY_PACKAGES" == "1" ]]; then
  if [[ ! -f "$CSV_PATH" ]]; then
    printf 'Package inventory CSV does not exist: %s\n' "$CSV_PATH" >&2
    exit 1
  fi

  missing=0
  while IFS= read -r package_name; do
    if [[ -z "$package_name" ]]; then
      continue
    fi
    if "$ADB" -s "$ADB_SERIAL" shell pm path "$package_name" </dev/null 2>/dev/null | grep -q '^package:'; then
      printf 'Verified installed package: %s\n' "$package_name"
    else
      printf 'Missing required package: %s\n' "$package_name" >&2
      missing=1
    fi
  done < <(awk -F',' 'NR > 1 {gsub(/\r/, "", $3); print $3}' "$CSV_PATH")

  if [[ "$missing" != "0" ]]; then
    printf 'One or more required category apps are missing from the emulator.\n' >&2
    exit 1
  fi
fi

if [[ "$PREWARM_APPS" == "1" ]]; then
  prewarm_category_apps
fi
if [[ "$STAGE_BASELINES" == "1" ]]; then
  ADB_PATH="$ADB" ADB_SERIAL="$ADB_SERIAL" CSV_PATH="$CSV_PATH" \
    "$SCRIPT_DIR/stage_aw_category_snapshots.sh"
fi

cat >"$RUNTIME_ENV_PATH" <<EOF
AW_AVD_NAME=$AVD_NAME
AW_ADB_SERIAL=$ADB_SERIAL
AW_CONSOLE_PORT=$CONSOLE_PORT
AW_GRPC_PORT=$GRPC_PORT
AW_EMULATOR_LOG=$LOG_PATH
EOF

printf 'Wrote runtime env: %s\n' "$RUNTIME_ENV_PATH"
printf 'Done. Run AndroidWorld with --console_port=%s and emulator gRPC port %s.\n' "$CONSOLE_PORT" "$GRPC_PORT"
