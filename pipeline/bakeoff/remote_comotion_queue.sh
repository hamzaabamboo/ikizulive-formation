#!/usr/bin/env bash
set -uo pipefail
cd /content/work
until grep -q "COMOTION_DONE\|COMOTION_FAIL" comotion_PV9.log 2>/dev/null; do sleep 20; done
echo "PV9lbj7hH5k $(grep -o 'COMOTION_DONE\|COMOTION_FAIL' comotion_PV9.log | tail -1)"
for v in "$@"; do
  echo "[$(date +%H:%M:%S)] start $v"
  if (cd /content/bk/comotion && /content/bk/venv-comotion/bin/python /content/work/colab_comotion_track.py --repo /content/bk/comotion \
        --video "/content/work/$v.mp4" --output "/content/work/$v.comotion.raw_tracks.json") > "comotion_$v.log" 2>&1; then
    echo "[$(date +%H:%M:%S)] TRACK_DONE $v"
  else
    echo "[$(date +%H:%M:%S)] TRACK_FAIL $v"; tail -n 20 "comotion_$v.log"
  fi
done
echo "[$(date +%H:%M:%S)] QUEUE_DONE"
