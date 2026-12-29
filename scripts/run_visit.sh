#!/usr/bin/env bash
# Play one bag through vS-Graphs, record its keyframes and, if asked, map the objects live.
#
# run_visit.sh --bag DIR --out DIR --rgb TOPIC --depth TOPIC --info TOPIC [options] [-- vS-Graphs arguments]
#   --rate R           playback speed (default 0.5)
#   --objects SOURCE   run the object mapper too: yoloe or truth
#   --object-args "..." more launch arguments for the object mapper
#   --true-poses       do not run vS-Graphs, use TRUE poses from the bag (flat dataset only)
#   --play-args "..."  more arguments for ros2 bag play
set -euo pipefail
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID="${OV_DOMAIN_ID:-77}" YOLO_AUTOINSTALL=false
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
RATE=0.5; SETTLE=6; BAG=; OUT=; RGB=; DEPTH=; INFO=; OBJECTS=; OBJECT_ARGS=; TRUE=; PLAY_ARGS=
while [ $# -gt 0 ]; do
  case "$1" in
    --bag) BAG=$2; shift 2;; --out) OUT=$2; shift 2;;
    --rgb) RGB=$2; shift 2;; --depth) DEPTH=$2; shift 2;; --info) INFO=$2; shift 2;;
    --rate) RATE=$2; shift 2;; --settle) SETTLE=$2; shift 2;;
    --objects) OBJECTS=$2; shift 2;; --object-args) OBJECT_ARGS=$2; shift 2;;
    --play-args) PLAY_ARGS=$2; shift 2;; --true-poses) TRUE=1; shift;;
    --) shift; break;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
for v in BAG OUT RGB DEPTH INFO; do [ -n "${!v}" ] || { echo "missing --${v,,}" >&2; exit 2; }; done
[ -z "$TRUE" ] || [ -n "$OBJECTS" ] || { echo "--true-poses needs --objects" >&2; exit 2; }
mkdir -p "$OUT"; rm -f "$OUT/READY"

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

LIST=/vs_graphs/keyframe_list; READERS=0; WAIT=()
if [ -n "$TRUE" ]; then
  LIST=/ov_objects/gt_keyframe_list
else
  setsid ros2 launch vs_graphs rgbd.launch.py launch_rviz:=false \
    rgb_image_topic:="$RGB" depth_image_topic:="$DEPTH" rgb_camera_info_topic:="$INFO" \
    "$@" > "$OUT/vs_graphs.log" 2>&1 &
  PIDS+=($!); READERS=2; WAIT+=(/vs_graphs/keyframe_image=1 /camera/depth/points=1)
fi
if [ -n "$OBJECTS" ]; then
  # shellcheck disable=SC2086
  setsid ros2 launch open_vocab_objects_ros objects.launch.py source:="$OBJECTS" keyframe_topic:="$LIST" \
    rgb_topic:="$RGB" depth_topic:="$DEPTH" camera_info_topic:="$INFO" output_folder:="$OUT" \
    ${TRUE:+true_poses:=true} $OBJECT_ARGS > "$OUT/objects.log" 2>&1 &
  PIDS+=($!); READERS=$((READERS + 1)); WAIT+=("$LIST=2")
fi
setsid python3 "$HERE/record_keyframes.py" --out "$OUT" --topic "$LIST" \
  --wait-for "$RGB=$READERS" "${WAIT[@]}" > "$OUT/recorder.log" 2>&1 &
RECORDER=$!; PIDS+=("$RECORDER")

echo "waiting for all nodes"
for _ in $(seq 240); do
  [ -f "$OUT/READY" ] && break
  for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null || { echo "a node ended early, see $OUT/*.log" >&2; exit 1; }; done
  sleep 0.5
done
[ -f "$OUT/READY" ] || { echo "not ready after 120 s" >&2; exit 1; }

echo "playing $BAG at rate $RATE"
# shellcheck disable=SC2086
ros2 bag play "$BAG" --clock 100 --rate "$RATE" $PLAY_ARGS > "$OUT/bag.log" 2>&1
sleep "$SETTLE"
if [ -n "$OBJECTS" ]; then
  timeout 120 ros2 service call /ov_objects/save_map open_vocab_objects_ros/srv/SaveObjectMap "{folder: '$OUT'}" \
    > "$OUT/save.log" 2>&1 || true
  grep -q "success=True" "$OUT/save.log" || { echo "the object map was NOT saved, see $OUT/objects.log" >&2; exit 1; }
  cat "$OUT/recording.json"; echo
fi
kill -INT "$RECORDER"; wait "$RECORDER" || true
grep -aiE "died|segmentation fault|DROPPED|mapping stopped" "$OUT"/*.log || echo "no crash and no dropped keyframe in the logs"
echo "rate $RATE" > "$OUT/playback.txt"
cat "$OUT/recorder.json"; echo
