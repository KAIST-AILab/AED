#!/usr/bin/env bash
# All long-running release jobs run in tmux; no host SDK/Conda is mounted.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mode="${1:-help}"
shift || true
case "$mode" in
  help|-h|--help)
    printf '%s\n' 'Usage: bash repro/run.sh build|serve|static|android-world|category|campaign [arguments]' \
      'Set APPGEN_GPU to a single host GPU index (default 2 on this server).' \
      'Static example: bash repro/run.sh static --suite vwb_ag --limit 3' \
      'Android example: bash repro/run.sh android-world --tasks ContactsAddContact' \
      'Jobs and logs are retained in tmux and .repro/logs/.'
    exit 0 ;;
  build|serve|static|android-world|category|campaign) ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
gpu="${APPGEN_GPU:-2}"
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo 'APPGEN_GPU must select exactly one GPU.' >&2; exit 2; }
image="${APPGEN_IMAGE:-appgen-aaai27:local}"
job="appgen-aaai27-${mode}-$(date +%Y%m%d-%H%M%S)"
job_dir="$root/.repro/jobs/$job"
mkdir -p "$job_dir" "$root/.repro/logs" "$root/.repro/huggingface" "$job_dir/results"
# Long-running shells read scripts incrementally. Freeze the Android launcher
# before tmux starts so later workspace edits cannot alter an active job.
if [[ "$mode" == android-world || "$mode" == category ]]; then
  cp "$root/repro/docker_android.sh" "$job_dir/docker_android.sh"
fi
sha256sum "$root/repro/run.sh" > "$job_dir/run-launcher-sha256.txt"
command_file="$job_dir/run.sh"
{
  printf '#!/usr/bin/env bash\nset -euo pipefail\ncd %q\n' "$root"
  if [[ "$mode" == campaign ]]; then
    printf '%q ' env "APPGEN_GPU=$gpu" python -m repro.campaign --output "$job_dir/results" --image "$image" \
      --emulator-image "${APPGEN_EMULATOR_IMAGE:-appgen-aaai27-emulator:local}" "$@"
    printf '\n'
  elif [[ "$mode" == build ]]; then
    printf 'python -m repro.fetch repro/sdk.lock.json .repro/downloads\n'
    printf 'python -m repro.fetch repro/apks.lock.json .repro/assets/apks\n'
    printf 'python -m repro.fetch repro/android-world-assets.lock.json .repro/assets/android-world\n'
    printf 'python -m repro.fetch repro/comaps-assets.lock.json .repro/assets/comaps\n'
    printf 'docker build -f Dockerfile.repro -t %q .\n' "$image"
    printf 'docker image inspect %q > %q\n' "$image" "$job_dir/image.json"
    printf 'docker build -f Dockerfile.emulator.repro --build-arg %q -t %q .\n' \
      "APPGEN_EVAL_IMAGE=$image" "${APPGEN_EMULATOR_IMAGE:-appgen-aaai27-emulator:local}"
  elif [[ "$mode" == android-world || "$mode" == category ]]; then
    printf 'docker image inspect %q > %q\n' "$image" "$job_dir/image.json"
    printf 'nvidia-smi --id=%q --query-gpu=name,uuid,driver_version --format=csv > %q\n' "$gpu" "$job_dir/gpu.csv"
    printf '%q ' env "APPGEN_REPRO_ROOT=$root" bash "$job_dir/docker_android.sh" "$image" \
      "${APPGEN_EMULATOR_IMAGE:-appgen-aaai27-emulator:local}" "$gpu" "$job_dir" "$mode" "$@"
    printf '\n'
  else
    printf 'docker image inspect %q > %q\n' "$image" "$job_dir/image.json"
    printf 'nvidia-smi --id=%q --query-gpu=name,uuid,driver_version --format=csv > %q\n' "$gpu" "$job_dir/gpu.csv"
    printf 'docker run --rm --name %q --gpus %q --shm-size=2g ' "$job" "device=$gpu"
    printf '%q ' --env "APPGEN_OUTPUT_UID=$(id -u)" --env "APPGEN_OUTPUT_GID=$(id -g)"
    printf '%q ' --mount "type=bind,source=$root/.repro/huggingface,target=/cache/huggingface" \
      --mount "type=bind,source=$job_dir/results,target=/results"
    if [[ "$mode" == serve ]]; then
      port="${APPGEN_SERVE_PORT:-8027}"
      [[ "$port" =~ ^[0-9]+$ ]] && (( port > 1023 && port <= 65535 )) || exit 2
      printf '%q ' --publish "127.0.0.1:$port:8027"
    fi
    printf '%q ' "$image" "$mode"
    if [[ "$mode" == static ]]; then
      printf '%q ' --output /results/evaluation
    elif [[ "$mode" == serve ]]; then
      printf '%q ' --host 0.0.0.0
    fi
    if (( $# )); then printf '%q ' "$@"; fi
    printf '\n'
  fi
} > "$command_file"
printf -v tmux_command 'bash %q 2>&1 | tee %q; exit "${PIPESTATUS[0]}"' \
  "$command_file" "$root/.repro/logs/$job.log"
tmux new-session -d -s "$job" -c "$root"
tmux set-option -t "$job" remain-on-exit on
tmux respawn-pane -k -t "$job" "$tmux_command"
printf 'Session: %s\nAttach: tmux attach -t %s\nResults: %s/results\n' "$job" "$job" "$job_dir"
