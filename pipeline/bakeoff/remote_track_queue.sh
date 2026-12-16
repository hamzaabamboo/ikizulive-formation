#!/usr/bin/env bash
set -uo pipefail
cd /content/work
until grep -q "TRACK_DONE\|TRACK_FAIL" track_full.log 2>/dev/null; do sleep 20; done
echo "PV9lbj7hH5k $(grep -o 'TRACK_DONE\|TRACK_FAIL' track_full.log | tail -1)"
for v in "$@"; do
  echo "[$(date +%H:%M:%S)] start $v"
  if /content/bk/venv-mhmr2/bin/python colab_mhmr2_track.py --video "$v.mp4" --output "$v.raw_tracks.json" \
      --checkpoint /content/bk/weights/multihmr2.pt --bone-labels anny_bone_labels.json --body-vertices anny_body_vertices.json \
      > "track_$v.log" 2>&1 && gzip -kf "$v.raw_tracks.json"; then
    echo "[$(date +%H:%M:%S)] TRACK_DONE $v"
  else
    echo "[$(date +%H:%M:%S)] TRACK_FAIL $v"; tail -n 20 "track_$v.log"
  fi
done
echo "[$(date +%H:%M:%S)] QUEUE_DONE"
