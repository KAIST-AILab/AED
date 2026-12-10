#!/usr/bin/env bash
# Both services share a private network namespace; nothing is published on the host.
set -euo pipefail
image=$1 emulator_image=$2 gpu=$3 job_dir=$4 mode=$5
shift 5
root="${APPGEN_REPRO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
job="$(basename "$job_dir")"
device="${job}-device"
network="${job}-network"
sha256sum "${BASH_SOURCE[0]}" > "$job_dir/launcher-sha256.txt"
cleanup() {
  status=$?
  trap - EXIT
  docker logs "$device" > "$job_dir/results/device-service.log" 2>&1 || true
  docker stop --time 15 "$device" >/dev/null 2>&1 || true
  docker rm "$device" >/dev/null 2>&1 || true
  docker network rm "$network" >/dev/null 2>&1 || true
  rm -f "$job_dir/runtime/emulator-console-token"
  exit "$status"
}
trap cleanup EXIT
emulator_image="$(docker image inspect --format '{{.Id}}' "$emulator_image")"
docker image inspect "$emulator_image" > "$job_dir/emulator-image.json"
# The pinned modem connects to ::1 using AI_ADDRCONFIG. An IPv6 loopback alone
# is insufficient: give this private bridge an IPv6 interface as well.
network_id="$(printf '%s' "$job" | sha256sum | cut -c1-8)"
docker network create --ipv6 --subnet "fd42:aa27:${network_id:0:4}:${network_id:4:4}::/64" \
  "$network" > "$job_dir/network-id.txt"
docker network inspect "$network" > "$job_dir/network.json"
# Avoid concurrent cold-boot initialization from independent jobs in this
# workspace. Running devices may coexist after their readiness checks pass.
mkdir -p "$root/.repro"
exec {boot_lock}> "$root/.repro/android-boot.lock"
printf 'Waiting for the workspace Android cold-boot slot...\n'
flock "$boot_lock"
ready=false
# Retry only fresh device startup, before any task or model action has run.
# Keep every failed boot's logs; never retry a task to improve its score.
for attempt in 1 2 3; do
  printf 'Starting Android device (attempt %s/3)...\n' "$attempt"
  docker run -d --name "$device" --device /dev/kvm --security-opt label=disable \
    --network "$network" \
    --ulimit nofile=65536:65536 --shm-size=2g \
    --mount type=tmpfs,destination=/root/.android,tmpfs-size=8589934592 \
    --mount "type=bind,source=$job_dir/results,target=/results" \
    --env "APPGEN_OUTPUT_UID=$(id -u)" --env "APPGEN_OUTPUT_GID=$(id -g)" \
    "$emulator_image" >/dev/null
  deadline=$((SECONDS + 930))
  while [[ "$(docker inspect -f '{{.State.Health.Status}}' "$device")" != healthy ]]; do
    # Cold boots can recover after a watchdog warning. Judge readiness using
    # the device's functional checks and deadline, retaining the complete log.
    if [[ "$(docker inspect -f '{{.State.Running}}' "$device")" != true ]] || (( SECONDS > deadline )); then
      break
    fi
    sleep 5
  done
  if [[ "$(docker inspect -f '{{.State.Health.Status}}' "$device")" == healthy ]]; then
    ready=true
    break
  fi
  printf 'Android boot attempt %s failed; preserving logs.\n' "$attempt" >&2
  docker logs "$device" > "$job_dir/results/device-boot-$attempt.log" 2>&1 || true
  docker stop --time 15 "$device" >/dev/null 2>&1 || true
  docker rm "$device" >/dev/null
  if [[ -f "$job_dir/results/emulator.log" ]]; then
    mv "$job_dir/results/emulator.log" "$job_dir/results/emulator-boot-$attempt.log"
  fi
done
[[ "$ready" == true ]] || { echo 'Android failed all three startup attempts.' >&2; exit 1; }
flock -u "$boot_lock"
exec {boot_lock}>&-
printf 'Android device is ready; starting %s evaluation.\n' "$mode"
# Console operations (SMS, calls, sensors) authenticate on the client side.
# Share only this device's ephemeral token, outside retained result artifacts.
mkdir -p "$job_dir/runtime"
chmod 700 "$job_dir/runtime"
docker cp "$device:/root/.emulator_console_auth_token" "$job_dir/runtime/emulator-console-token"
chmod 600 "$job_dir/runtime/emulator-console-token"
image="$(docker image inspect --format '{{.Id}}' "$image")"
docker image inspect "$image" > "$job_dir/image.json"
docker run --rm --name "$job" --gpus "device=$gpu" --shm-size=2g \
  --network "container:$device" --env APPGEN_EXTERNAL_EMULATOR=1 \
  --env "APPGEN_DEVICE_IMAGE=$emulator_image" \
  --env "APPGEN_OUTPUT_UID=$(id -u)" --env "APPGEN_OUTPUT_GID=$(id -g)" \
  --mount "type=bind,source=$root/.repro/huggingface,target=/cache/huggingface" \
  --mount "type=bind,source=$job_dir/results,target=/results" \
  --mount "type=bind,source=$job_dir/runtime/emulator-console-token,target=/root/.emulator_console_auth_token,readonly" \
  "$image" "$mode" --output_dir /results/evaluation --seed 30 --save_screenshots "$@"
