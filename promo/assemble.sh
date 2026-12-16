#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
EDIT="$HERE/edit.json"
OUT="$HERE/out"
SEG="$OUT/segments"

SONG=$(python3 -c "import json;print(json.load(open('$EDIT'))['song'])")
T0=$(python3 -c "import json;print(json.load(open('$EDIT'))['song_t0'])")
DUR=$(python3 -c "import json;e=json.load(open('$EDIT'));print(e['duration_frames']/e['fps'])")
FADE_OUT_START=$(python3 -c "print($DUR - 0.8)")

python3 -c "import json;[print(f\"file '$SEG/{s['id']}.mp4'\") for s in json.load(open('$EDIT'))['segments']]" > "$OUT/concat.txt"

ffmpeg -v error -y -f concat -safe 0 -i "$OUT/concat.txt" \
  -ss "$T0" -t "$DUR" -i "$REPO/data/output/$SONG/$SONG.mp4" \
  -map 0:v -map 1:a \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv" \
  -c:v libx264 -crf 16 -preset slow -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -af "volume=-6.7dB,afade=t=in:st=0:d=0.1,afade=t=out:st=$FADE_OUT_START:d=0.8" -c:a aac -b:a 192k \
  -t "$DUR" -movflags +faststart "$OUT/promo_30s.mp4"

ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,pix_fmt,color_range,color_space -of compact "$OUT/promo_30s.mp4"
