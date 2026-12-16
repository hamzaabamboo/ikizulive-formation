#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[$(date +%H:%M:%S)] SETUP_FAIL line $LINENO"' ERR

ROOT=/content/bk
export UV_LINK_MODE=copy DO_NOT_TRACK=1 TORCH_CUDA_ARCH_LIST="7.5"
log() { echo "[$(date +%H:%M:%S)] $*"; }

build_ops() {
  local name=$1
  if "$ROOT/venv-$name/bin/python" -c "import torch, MultiScaleDeformableAttention" 2>/dev/null; then echo "$name ops already built"; return; fi
  sed -i 's/\.type(), "ms_deform_attn/.scalar_type(), "ms_deform_attn/' "$ROOT/$name/models/ops/src/cuda/ms_deform_attn_cuda.cu"
  (cd "$ROOT/$name/models/ops" && rm -rf build && "$ROOT/venv-$name/bin/python" setup.py build install > "$ROOT/$name-ops-build.log" 2>&1)
  "$ROOT/venv-$name/bin/python" -c "import torch, MultiScaleDeformableAttention; print('$name ops ok', torch.__version__)"
}

setup_samba() {
  [ -d "$ROOT/sambamotr" ] || git clone -q https://github.com/mattiasegu/sambamotr "$ROOT/sambamotr"
  [ -d "$ROOT/venv-sambamotr" ] || uv venv -q -p 3.11 "$ROOT/venv-sambamotr"
  uv pip install -q -p "$ROOT/venv-sambamotr" torch torchvision matplotlib pyyaml scipy tqdm tensorboard einops opencv-python-headless setuptools wheel
}

build_ops motip
log "motip ready"
setup_samba
build_ops sambamotr
log "sambamotr ready"

mkdir -p "$ROOT/weights"
wget -q -O "$ROOT/weights/motip_dancetrack.pth" https://github.com/MCG-NJU/MOTIP/releases/download/v0.1/r50_deformable_detr_motip_dancetrack.pth
wget -q -O "$ROOT/weights/sambamotr_dancetrack.pth" https://huggingface.co/mattiasegu/sambamotr/resolve/main/sambamotr_pretrained/dancetrack/def_detr/sambamotr_dancetrack.pth
ls -la "$ROOT/weights"
log "setup done"
