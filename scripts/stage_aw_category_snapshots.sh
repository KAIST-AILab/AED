#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  printf 'Usage: %s [--help]\n' "$0"
  printf 'Environment: ADB_PATH, ADB_SERIAL, CSV_PATH, REMOTE_SNAPSHOT_ROOT, LOCAL_MANIFEST.\n'
}
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if [[ "$#" -ne 0 ]]; then
  printf 'Unexpected argument: %s\n' "$1" >&2
  usage >&2
  exit 2
fi
RUNTIME_ENV_PATH="${RUNTIME_ENV_PATH:-$PROJECT_ROOT/.aw_category_runtime.env}"
CSV_PATH="${CSV_PATH:-$PROJECT_ROOT/data/aw_category_apps.csv}"
ADB_PATH="${ADB_PATH:-adb}"
ADB_SERIAL="${ADB_SERIAL:-${AW_ADB_SERIAL:-}}"
REMOTE_SNAPSHOT_ROOT="${REMOTE_SNAPSHOT_ROOT:-/data/local/tmp/android_world/category_snapshots}"
LOCAL_MANIFEST="${LOCAL_MANIFEST:-$PROJECT_ROOT/runs/aw_category_snapshots.tsv}"

if [[ -f "$RUNTIME_ENV_PATH" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$RUNTIME_ENV_PATH"
  set +a
  ADB_SERIAL="${ADB_SERIAL:-${AW_ADB_SERIAL:-}}"
fi
if [[ ! -f "$CSV_PATH" ]]; then
  printf 'Category app inventory is missing: %s\n' "$CSV_PATH" >&2
  exit 1
fi
if ! command -v "$ADB_PATH" >/dev/null 2>&1 && [[ ! -x "$ADB_PATH" ]]; then
  printf 'ADB executable is unavailable: %s\n' "$ADB_PATH" >&2
  exit 1
fi
if [[ ! "$REMOTE_SNAPSHOT_ROOT" =~ ^/data/local/tmp/android_world/[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$ ]] ||
    [[ "$REMOTE_SNAPSHOT_ROOT" == *"/../"* ]] ||
    [[ "$REMOTE_SNAPSHOT_ROOT" == */.. ]] ||
    [[ "$REMOTE_SNAPSHOT_ROOT" == *"/./"* ]] ||
    [[ "$REMOTE_SNAPSHOT_ROOT" == */. ]]; then
  printf 'Unsafe remote category snapshot root: %s\n' "$REMOTE_SNAPSHOT_ROOT" >&2
  exit 1
fi

adb_args=("$ADB_PATH")
if [[ -n "$ADB_SERIAL" ]]; then
  adb_args+=(-s "$ADB_SERIAL")
fi
adb_cmd() {
  "${adb_args[@]}" "$@"
}

mapfile -t packages < <(
  awk -F, 'NR > 1 {gsub(/\r/, "", $3); if ($3 != "") print $3}' "$CSV_PATH"
)
if [[ "${#packages[@]}" -ne 10 ]]; then
  printf 'Expected 10 category packages, found %s in %s.\n' \
    "${#packages[@]}" "$CSV_PATH" >&2
  exit 1
fi
for package_name in "${packages[@]}"; do
  if [[ ! "$package_name" =~ ^[A-Za-z0-9._]+$ ]]; then
    printf 'Unsafe package name in inventory: %s\n' "$package_name" >&2
    exit 1
  fi
done

adb_cmd root >/dev/null
adb_cmd wait-for-device
if [[ "$(adb_cmd shell id -u | tr -d '\r')" != "0" ]]; then
  printf 'Baseline staging requires a root-capable AndroidWorld emulator.\n' >&2
  exit 1
fi

package_list="${packages[*]}"
remote_staging_root="${REMOTE_SNAPSHOT_ROOT}.staging"
remote_manifest="${REMOTE_SNAPSHOT_ROOT}.tsv"
snapshot_command='
set -eu
snapshot_root=__SNAPSHOT_ROOT__
staging_root=__STAGING_ROOT__
manifest=__REMOTE_MANIFEST__
rm -rf "$staging_root"
mkdir -p "$(dirname "$snapshot_root")" "$staging_root"
chown 0:0 "$staging_root"
chmod 0700 "$staging_root"
: >"$manifest"
for package_name in __PACKAGE_LIST__; do
  source_dir="/data/data/$package_name"
  destination="$staging_root/$package_name"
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
rm -rf "$snapshot_root"
mv "$staging_root" "$snapshot_root"
sync
'
snapshot_command="${snapshot_command/__SNAPSHOT_ROOT__/$REMOTE_SNAPSHOT_ROOT}"
snapshot_command="${snapshot_command/__STAGING_ROOT__/$remote_staging_root}"
snapshot_command="${snapshot_command/__REMOTE_MANIFEST__/$remote_manifest}"
snapshot_command="${snapshot_command/__PACKAGE_LIST__/$package_list}"

adb_cmd shell "$snapshot_command"
mkdir -p "$(dirname "$LOCAL_MANIFEST")"
adb_cmd exec-out cat "$remote_manifest" >"$LOCAL_MANIFEST"
if [[ "$(wc -l <"$LOCAL_MANIFEST")" -ne "${#packages[@]}" ]]; then
  printf 'Category snapshot manifest count mismatch: %s\n' "$LOCAL_MANIFEST" >&2
  exit 1
fi
manifest_sha256="$(sha256sum "$LOCAL_MANIFEST" | awk '{print $1}')"
printf '%s  %s\n' "$manifest_sha256" "$(basename "$LOCAL_MANIFEST")" >"${LOCAL_MANIFEST}.sha256"
printf 'Created and verified %s category snapshots.\n' "${#packages[@]}"
printf 'Manifest: %s\n' "$LOCAL_MANIFEST"
