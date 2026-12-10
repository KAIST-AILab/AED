#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
# Emulator subprocess setup iterates up to RLIMIT_NOFILE. Some Docker daemons
# inherit limits above a billion, stalling boot until the watchdog aborts.
ulimit -n 65536
test -r /dev/kvm
# The modem's ::1 connection requires a non-loopback IPv6 interface for
# getaddrinfo(AI_ADDRCONFIG). The host launcher provides a private IPv6 bridge.
awk '$6 != "lo" {found=1} END {exit !found}' /proc/net/if_inet6 || {
  echo 'Android modem requires the private IPv6 network from repro/run.sh.' >&2
  exit 1
}
mkdir -p /results /root/.android/avd
cp -a /opt/avd-template/. /root/.android/avd/
# Read the immutable images sequentially before guest startup. Random first-boot
# reads on a busy HDD can otherwise exceed the emulator's watchdog deadline.
printf 'Preloading Android system images...\n'
cat /opt/android/system-images/android-33/google_apis/x86_64/{system,vendor}.img > /dev/null
printf 'Starting a fresh Android device...\n'
adb start-server
emulator -avd AAAI27 -port 5554 -grpc 8554 -no-window -no-snapshot \
  -no-audio -no-boot-anim -no-metrics -gpu lavapipe -accel on \
  -memory 2048 -cores 4 -skin 1080x2400 > /results/emulator.log 2>&1 &
emulator_pid=$!
cleanup() {
  status=$?
  trap - EXIT
  kill "$emulator_pid" 2>/dev/null || true
  wait "$emulator_pid" 2>/dev/null || true
  if [[ "${APPGEN_OUTPUT_UID:-}" =~ ^[0-9]+$ && "${APPGEN_OUTPUT_GID:-}" =~ ^[0-9]+$ ]]; then
    chown -hR "$APPGEN_OUTPUT_UID:$APPGEN_OUTPUT_GID" /results
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
deadline=$((SECONDS + 900))
while [[ "$(timeout 10 adb -s emulator-5554 shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" != 1 ]]; do
  if ! kill -0 "$emulator_pid" 2>/dev/null || (( SECONDS > deadline )); then
    tail -n 40 /results/emulator.log >&2
    exit 1
  fi
  sleep 2
done
timeout 30 adb -s emulator-5554 root
timeout 30 adb -s emulator-5554 wait-for-device
if grep -q 'Unable to connect character device modem' /results/emulator.log; then
  echo 'Android modem did not connect; refusing an invalid benchmark device.' >&2
  exit 1
fi
# Boot-completed alone does not establish that framework services and graphics
# work. Require repeated responsive observations before exposing a ready device.
for sample in 1 2 3; do
  timeout 15 adb -s emulator-5554 shell id | grep -q 'uid=0'
  timeout 15 adb -s emulator-5554 shell pm path android | grep -q '^package:'
  timeout 15 adb -s emulator-5554 shell wm size | grep -q 'Physical size: 1080x2400'
  timeout 15 adb -s emulator-5554 exec-out screencap -p > /results/boot-screen.png
  [[ "$(od -An -tx1 -N8 /results/boot-screen.png | tr -d ' \n')" == 89504e470d0a1a0a ]]
  printf 'READINESS_CHECK %s/3 passed\n' "$sample"
  if (( sample < 3 )); then sleep 5; fi
done
touch /tmp/emulator-ready
printf 'EMULATOR_READY\n'
wait "$emulator_pid"
