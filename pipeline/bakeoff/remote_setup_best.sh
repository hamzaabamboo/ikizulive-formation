#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[$(date +%H:%M:%S)] SETUP_FAIL line $LINENO"' ERR

ROOT=/content/bk
export UV_LINK_MODE=copy DO_NOT_TRACK=1 TORCH_CUDA_ARCH_LIST="7.5" FORCE_CUDA=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
SMPL=$ROOT/weights/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl

fetch_smpl() {
  wget -q -O "$SMPL" https://github.com/githubcrj/simplify/raw/master/code/models/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl
  python3 "$ROOT/scan_pickle.py" "$SMPL"
  log "smpl fetched and scanned"
}

patch_chumpy() {
  local site
  site=$("$1/bin/python" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
  sed -i 's/^from numpy import bool, int, float, complex, object, unicode, str, nan, inf$/from numpy import nan, inf/' "$site/chumpy/__init__.py"
}

setup_comotion() {
  git clone -q https://github.com/apple/ml-comotion "$ROOT/comotion"
  uv venv -q -p 3.10 "$ROOT/venv-comotion"
  uv pip install -q -p "$ROOT/venv-comotion" setuptools wheel pip
  (cd "$ROOT/comotion" && uv pip install -q -p "$ROOT/venv-comotion" --no-build-isolation -e . "scenedetect<0.7")
  patch_chumpy "$ROOT/venv-comotion"
  (cd "$ROOT/comotion" && bash get_pretrained_models.sh)
  mkdir -p "$ROOT/comotion/src/comotion_demo/data/smpl"
  cp "$SMPL" "$ROOT/comotion/src/comotion_demo/data/smpl/SMPL_NEUTRAL.pkl"
  (cd "$ROOT/comotion" && "$ROOT/venv-comotion/bin/python" -c "from comotion_demo.utils.smpl_kinematics import SMPLKinematics; SMPLKinematics(); print('comotion smpl ok')")
  log "comotion ready"
}

setup_4dhumans() {
  git clone -q https://github.com/shubham-goel/4D-Humans "$ROOT/4dhumans"
  uv venv -q -p 3.10 "$ROOT/venv-4dh"
  uv pip install -q -p "$ROOT/venv-4dh" torch torchvision setuptools wheel pip ninja
  (cd "$ROOT/4dhumans" && uv pip install -q -p "$ROOT/venv-4dh" --no-build-isolation -e ".[all]")
  uv pip install -q -p "$ROOT/venv-4dh" --no-build-isolation "git+https://github.com/brjathu/PHALP.git"
  patch_chumpy "$ROOT/venv-4dh"
  mkdir -p "$ROOT/4dhumans/data"
  cp "$SMPL" "$ROOT/4dhumans/data/"
  "$ROOT/venv-4dh/bin/python" -c "import detectron2, phalp, hmr2; print('4dh imports ok')"
  log "4dhumans ready"
}

fetch_smpl
setup_comotion
setup_4dhumans
log "best setup done"
