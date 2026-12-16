#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[$(date +%H:%M:%S)] SETUP_FAIL line $LINENO"' ERR
ROOT=/content/bk
export UV_LINK_MODE=copy DO_NOT_TRACK=1 TORCH_CUDA_ARCH_LIST="7.5" FORCE_CUDA=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
rm -rf "$ROOT/nmr"
git clone -q https://github.com/shubham-goel/NMR.git "$ROOT/nmr"
grep -rl "\.type()" "$ROOT/nmr/neural_renderer/cuda" | xargs sed -i -E 's/AT_DISPATCH_FLOATING_TYPES\(([a-z_]+)\.type\(\)/AT_DISPATCH_FLOATING_TYPES(\1.scalar_type()/g'
uv pip install -q -p "$ROOT/venv-4dh" --no-build-isolation "$ROOT/nmr"
uv pip install -q -p "$ROOT/venv-4dh" --no-build-isolation "git+https://github.com/brjathu/PHALP.git"
site=$("$ROOT/venv-4dh/bin/python" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
sed -i 's/^from numpy import bool, int, float, complex, object, unicode, str, nan, inf$/from numpy import nan, inf/' "$site/chumpy/__init__.py"
mkdir -p "$ROOT/4dhumans/data"
cp "$ROOT/weights/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl" "$ROOT/4dhumans/data/"
"$ROOT/venv-4dh/bin/python" -c "import detectron2, phalp, hmr2, neural_renderer; print('4dh imports ok')"
log "4dh setup done"
