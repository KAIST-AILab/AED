#!/usr/bin/env bash
set -euo pipefail
umask 022
cd /app
emulator_pid=
cleanup() {
  status=$?
  trap - EXIT
  if [[ -n "$emulator_pid" ]]; then
    kill "$emulator_pid" 2>/dev/null || true
    wait "$emulator_pid" 2>/dev/null || true
  fi
  if [[ "${APPGEN_OUTPUT_UID:-}" =~ ^[0-9]+$ && "${APPGEN_OUTPUT_GID:-}" =~ ^[0-9]+$ ]]; then
    for directory in /results /cache/huggingface; do
      if [[ -d "$directory" ]]; then
        chown -hR "$APPGEN_OUTPUT_UID:$APPGEN_OUTPUT_GID" "$directory" || true
      fi
    done
  fi
  exit "$status"
}
trap cleanup EXIT
mode="${1:-help}"
shift || true
case "$mode" in
  static) python -m repro.static "$@"; exit ;;
  serve) exec python -m repro.serve "$@" ;;
  shell) exec bash "$@" ;;
  help)
    printf '%s\n' 'Commands: static, android-world, category, serve, shell' \
      'Use repro/run.sh on the host for tmux jobs and GPU selection.'
    exit 0 ;;
  android-world|category) ;;
  *) printf 'Unknown command: %s\n' "$mode" >&2; exit 2 ;;
esac

[[ "${APPGEN_EXTERNAL_EMULATOR:-}" == 1 ]] || {
  echo 'Use repro/run.sh to start the isolated emulator service.' >&2; exit 1;
}
[[ "$(adb -s emulator-5554 shell getprop sys.boot_completed | tr -d '\r')" == 1 ]]
if [[ "$mode" == category ]]; then
  python -m repro.install_category
  AW_SHARD_ROOT=/results/setup AW_WORKER_ID=category AW_ADB_SERVER_PORT=5037 \
    bash repro/provision_category.sh
  for argument in "$@"; do
    if [[ "$argument" == --audit_only ]]; then
      python -m repro.paper_agent --suite category "$@"
      exit
    fi
  done
  repeats=3
  for argument in "$@"; do
    if [[ "$argument" == --tasks || "$argument" == --tasks=* ]]; then repeats=1; fi
  done
  for ((repeat=1; repeat<=repeats; repeat++)); do
    python -m repro.paper_agent --suite category "$@" --seed "$((29+repeat))" \
      --output_dir "/results/repeat-$repeat"
  done
  if [[ "$repeats" == 3 ]]; then
    python -m repro.report /results/repeat-{1,2,3} > /results/category-summary.json
  fi
else
  python -m repro.paper_agent --preflight_only --output_dir /results/setup
  python -m repro.paper_agent --suite android_world "$@"
fi
