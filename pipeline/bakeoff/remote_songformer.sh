#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[$(date +%H:%M:%S)] SONGFORMER_FAIL line $LINENO"' ERR
ROOT=/content/bk
WORK=/content/work/songformer
export UV_LINK_MODE=copy DO_NOT_TRACK=1 HF_HOME=/content/hf HF_HUB_DISABLE_TELEMETRY=1 MPLBACKEND=Agg
mkdir -p "$WORK/audio" "$WORK/out"
[ -d "$ROOT/SongFormer" ] || git clone -q --recursive https://github.com/ASLP-lab/SongFormer "$ROOT/SongFormer"
git -C "$ROOT/SongFormer" submodule update --init --recursive -q
[ -d "$ROOT/venv-songformer" ] || uv venv -q -p 3.10 "$ROOT/venv-songformer"
uv pip install -q -p "$ROOT/venv-songformer" -r "$ROOT/SongFormer/requirements.txt" "setuptools<81"
cd "$ROOT/SongFormer/src/SongFormer" && "$ROOT/venv-songformer/bin/python" utils/fetch_pretrained.py
sed -i 's/S = torch.load(model_path)\["state_dict"\]/S = torch.load(model_path, weights_only=False)["state_dict"]/' "$ROOT/SongFormer/src/third_party/musicfm/model/musicfm_25hz.py"
grep -n "weights_only" "$ROOT/SongFormer/src/third_party/musicfm/model/musicfm_25hz.py"
: > "$WORK/songs.scp"
for v in "$@"; do
  ffmpeg -v error -y -i "/content/work/$v.mp4" -vn -ac 1 -ar 44100 "$WORK/audio/$v.wav"
  echo "$WORK/audio/$v.wav" >> "$WORK/songs.scp"
done
cd "$ROOT/SongFormer/src/SongFormer"
PYTHONPATH=.:../third_party:${PYTHONPATH:-} CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 "$ROOT/venv-songformer/bin/python" infer/infer.py \
  -i "$WORK/songs.scp" -o "$WORK/out" --model SongFormer --checkpoint SongFormer.safetensors --config_path SongFormer.yaml -gn 1 -tn 1
ls "$WORK/out"
echo "[$(date +%H:%M:%S)] SONGFORMER_DONE"
