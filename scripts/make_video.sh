#!/usr/bin/env bash
# Render the whole video from the recorded runs: make_video.sh DATA [--render-only]
# Needs ffmpeg and the Inter font (apt: ffmpeg fonts-inter). Writes DATA/results/video/.
set -euo pipefail
DATA="$(realpath "$1")"; HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WORK="$DATA/runs/video"; OUT="$DATA/results/video"; mkdir -p "$WORK" "$OUT"
export YOLO_AUTOINSTALL=false OMP_NUM_THREADS=2
wait_all() { local p; for p in "$@"; do wait "$p" || { echo "a step failed" >&2; exit 1; }; done; }

if [ "${2:-}" != "--render-only" ]; then
  P=()  # detection images of every keyframe
  for v in 1 2; do
    python3 "$HERE/process_visit.py" "$DATA/flat/bags/run$v" "$WORK/visit$v" --source yoloe --true-poses \
      --object-ids "$DATA/flat/bags/object_ids.json" --images 1 > "$WORK/visit$v.log" 2>&1 & P+=($!)
  done
  python3 "$HERE/process_visit.py" "$DATA/tum/fr3_office" "$WORK/tum" --preset tum --source yoloe \
    --keyframes "$DATA/runs/live_tum/keyframes_final.txt" --images 1 > "$WORK/tum.log" 2>&1 & P+=($!)
  wait_all "${P[@]}"
  python3 "$HERE/make_video.py" "$DATA" prepare
fi
PARTS=(problem visit1 search visit2 results tum credits); P=()
for s in "${PARTS[@]}"; do python3 "$HERE/make_video.py" "$DATA" render "$s" & P+=($!); done
wait_all "${P[@]}"
printf "file '$WORK/part_%s.mp4'\n" "${PARTS[@]}" > "$WORK/parts.txt"
ffmpeg -y -loglevel error -f concat -safe 0 -i "$WORK/parts.txt" -c copy -movflags +faststart "$OUT/open_vocab_objects_ros.mp4"
# Short GIF for the README: the changes between the visits.
ffmpeg -y -loglevel error -ss 7.5 -t 7 -i "$WORK/part_visit2.mp4" -vf \
  "fps=8,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=80[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" "$OUT/changes.gif"
ffprobe -v error -show_entries stream=codec_name,width,height,pix_fmt,r_frame_rate:format=duration,size -of default=nw=1 "$OUT/open_vocab_objects_ros.mp4"
ls -la "$OUT"
