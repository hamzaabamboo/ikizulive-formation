#!/usr/bin/env bash
set -uo pipefail

ROOT=/content/bk
DATA_ROOT=/content/data
SEQS=$DATA_ROOT/DanceTrack/test
OUT=$ROOT/results
export DO_NOT_TRACK=1
mkdir -p "$OUT"
rm -rf "$SEQS/hard"
log() { echo "[$(date +%H:%M:%S)] $*"; }

run_baseline() {
  "$ROOT/venv-baseline/bin/python" "$ROOT/run_baseline.py" --data "$SEQS" --out "$OUT/baseline"
}

run_mhmr2() {
  (cd "$ROOT/multi-hmr2" && "$ROOT/venv-mhmr2/bin/python" "$ROOT/run_mhmr2.py" --data "$SEQS" --out "$OUT/mhmr2" --checkpoint "$ROOT/weights/multihmr2.pt")
}

run_motip() {
  (cd "$ROOT/motip" && "$ROOT/venv-motip/bin/accelerate" launch --num_processes=1 --mixed_precision=no submit_and_evaluate.py \
    --data-root "$DATA_ROOT/" --inference-mode submit --config-path ./configs/r50_deformable_detr_motip_dancetrack.yaml \
    --inference-model "$ROOT/weights/motip_dancetrack.pth" --outputs-dir "$OUT/motip_raw/" \
    --inference-dataset DanceTrack --inference-split test)
  mkdir -p "$OUT/motip"
  find "$OUT/motip_raw" -name "*.txt" -path "*tracker*" -exec cp {} "$OUT/motip/" \;
}

run_sambamotr() {
  local dir=$OUT/sambamotr_raw
  mkdir -p "$dir/train"
  cp "$ROOT/sambamotr/configs/sambamotr/dancetrack/def_detr/train_residual_masking_sync_longer.yaml" "$dir/train/config.yaml"
  cp "$ROOT/weights/sambamotr_dancetrack.pth" "$dir/"
  (cd "$ROOT/sambamotr" && "$ROOT/venv-sambamotr/bin/python" main.py --mode submit \
    --config-path ./configs/sambamotr/dancetrack/def_detr/train_residual_masking_sync_longer.yaml \
    --data-root "$DATA_ROOT" --submit-dir "$dir" --submit-model sambamotr_dancetrack.pth --submit-data-split test)
  mkdir -p "$OUT/sambamotr"
  find "$dir" -name "*.txt" -path "*tracker*" -exec cp {} "$OUT/sambamotr/" \;
}

for model in ${MODELS:-baseline mhmr2 motip sambamotr}; do
  log "start $model"
  start=$(date +%s)
  if "run_$model" > "$OUT/$model.log" 2>&1; then
    log "done $model $(( $(date +%s) - start ))s files=$(ls "$OUT/$model" 2>/dev/null | grep -c '\.txt$')"
  else
    log "FAIL $model, tail:"; tail -n 15 "$OUT/$model.log"
  fi
done
log "all done"
