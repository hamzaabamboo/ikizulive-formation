#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/bk
DATA=/content/data/DanceTrack
export UV_LINK_MODE=copy DO_NOT_TRACK=1 TORCH_CUDA_ARCH_LIST="7.5"
mkdir -p "$ROOT" "$DATA/test"
pip install -q uv
log() { echo "[$(date +%H:%M:%S)] $*"; }

prepare_sequences() {
  echo "name" > "$DATA/test_seqmap.txt"
  for clip in /content/clips/*_*.mp4; do
    seq=$(basename "$clip" .mp4 | cut -d_ -f1)
    mkdir -p "$DATA/test/$seq/img1"
    ffmpeg -v error -y -i "$clip" -qscale:v 2 -start_number 1 "$DATA/test/$seq/img1/%08d.jpg"
    n=$(ls "$DATA/test/$seq/img1" | wc -l)
    printf '[Sequence]\nname=%s\nimDir=img1\nframeRate=30\nseqLength=%s\nimWidth=1920\nimHeight=1080\nimExt=.jpg\n' "$seq" "$n" > "$DATA/test/$seq/seqinfo.ini"
    echo "$seq" >> "$DATA/test_seqmap.txt"
    log "sequence $seq frames=$n"
  done
}

setup_baseline() {
  uv venv -q -p 3.11 "$ROOT/venv-baseline"
  uv pip install -q -p "$ROOT/venv-baseline" ultralytics lap
  log "baseline ready"
}

setup_mhmr2() {
  git clone -q https://github.com/naver/multi-hmr2 "$ROOT/multi-hmr2"
  uv venv -q -p 3.10 "$ROOT/venv-mhmr2"
  uv pip install -q -p "$ROOT/venv-mhmr2" -e "$ROOT/multi-hmr2"
  log "mhmr2 ready"
}

setup_deformable() {
  local name=$1 repo=$2 py=$3 torch_spec=$4 extra=$5
  git clone -q "$repo" "$ROOT/$name"
  uv venv -q -p "$py" "$ROOT/venv-$name"
  uv pip install -q -p "$ROOT/venv-$name" $torch_spec --index-url https://download.pytorch.org/whl/cu121
  uv pip install -q -p "$ROOT/venv-$name" $extra setuptools wheel
  (cd "$ROOT/$name/models/ops" && "$ROOT/venv-$name/bin/python" setup.py build install > "$ROOT/$name-ops-build.log" 2>&1)
  log "$name ready"
}

prepare_sequences
setup_baseline
setup_mhmr2
setup_deformable motip https://github.com/MCG-NJU/MOTIP 3.12 "torch==2.4.0 torchvision==0.19.0" "pyyaml tqdm matplotlib scipy pandas accelerate einops opencv-python-headless"
setup_deformable sambamotr https://github.com/mattiasegu/sambamotr 3.11 "torch==2.5.1 torchvision==0.20.1" "matplotlib pyyaml scipy tqdm tensorboard einops opencv-python-headless"

mkdir -p "$ROOT/weights"
wget -q -O "$ROOT/weights/motip_dancetrack.pth" https://github.com/MCG-NJU/MOTIP/releases/download/v0.1/r50_deformable_detr_motip_dancetrack.pth
wget -q -O "$ROOT/weights/sambamotr_dancetrack.pth" https://huggingface.co/mattiasegu/sambamotr/resolve/main/sambamotr_pretrained/dancetrack/def_detr/sambamotr_dancetrack.pth
ls -la "$ROOT/weights"
log "setup done"
