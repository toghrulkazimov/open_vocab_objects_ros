#!/usr/bin/env bash
# Play one bag through vS-Graphs and record the keyframes.
# Usage: run_visit.sh --bag DIR --out DIR --rgb TOPIC --depth TOPIC --info TOPIC
#                     [--rate 0.5] [--settle 8] -- [extra vS-Graphs launch arguments]
set -euo pipefail
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID="${OV_DOMAIN_ID:-77}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RATE=0.5; SETTLE=8; BAG=; OUT=; RGB=; DEPTH=; INFO=
while [ $# -gt 0 ]; do
  case "$1" in
    --bag) BAG=$2; shift 2;; --out) OUT=$2; shift 2;;
    --rgb) RGB=$2; shift 2;; --depth) DEPTH=$2; shift 2;; --info) INFO=$2; shift 2;;
    --rate) RATE=$2; shift 2;; --settle) SETTLE=$2; shift 2;;
    --) shift; break;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
for v in BAG OUT RGB DEPTH INFO; do [ -n "${!v}" ] || { echo "missing --${v,,}" >&2; exit 2; }; done
mkdir -p "$OUT"

PIDS=()
stop_group() {  # interrupt only a process group started here
  local pid=$1
  kill -INT -- "-$pid" 2>/dev/null || return 0
  for _ in $(seq 40); do kill -0 -- "-$pid" 2>/dev/null || return 0; sleep 0.25; done
  kill -TERM -- "-$pid" 2>/dev/null || true; sleep 2
  kill -KILL -- "-$pid" 2>/dev/null || true
}
cleanup() { for p in "${PIDS[@]}"; do stop_group "$p"; done; }
trap cleanup EXIT

setsid ros2 launch vs_graphs rgbd.launch.py launch_rviz:=false \
  rgb_image_topic:="$RGB" depth_image_topic:="$DEPTH" rgb_camera_info_topic:="$INFO" \
  "$@" > "$OUT/vs_graphs.log" 2>&1 &
PIDS+=($!); LAUNCH=$!

setsid python3 "$HERE/record_keyframes.py" --out "$OUT" \
  --wait-for "$RGB=2" /vs_graphs/keyframe_image=1 /camera/depth/points=1 \
  > "$OUT/recorder.log" 2>&1 &
RECORDER=$!; PIDS+=("$RECORDER")

echo "waiting for vS-Graphs and the segmenter"
for i in $(seq 240); do
  [ -f "$OUT/READY" ] && break
  kill -0 "$LAUNCH" 2>/dev/null || { echo "vS-Graphs launch ended early" >&2; tail -20 "$OUT/vs_graphs.log" >&2; exit 1; }
  sleep 0.5
done
[ -f "$OUT/READY" ] || { echo "not ready after 120 s" >&2; exit 1; }

echo "playing $BAG at rate $RATE"
ros2 bag play "$BAG" --clock 100 --rate "$RATE" > "$OUT/bag.log" 2>&1
sleep "$SETTLE"
kill -INT "$RECORDER"; wait "$RECORDER" || true
grep -aiE "died|segmentation fault|Unhandled exception|exit code" "$OUT/vs_graphs.log" || echo "no crash in the log"
echo "rate $RATE" > "$OUT/playback.txt"
cat "$OUT/recorder.json"
