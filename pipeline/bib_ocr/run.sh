#!/bin/zsh
set -e
cd "${0:A:h}/../.."
out=data/output/bib_ocr
step=${STEP:-3}
tag=${TAG:+.$TAG}
songs=(${@:-$(bun -e 'for (const s of await Bun.file("web/public/songs/index.json").json()) console.log(s.id)')})
mkdir -p $out
swiftc -O -o $out/bib_ocr pipeline/bib_ocr/main.swift 2>/dev/null
for s in $songs; do bun pipeline/bib_ocr_jobs.ts $s $step $out/jobs-$s$tag.jsonl; done
for s in $songs; do
  video=data/output/$s/$s.mp4
  [[ -f $out/$s.h264.mp4 ]] && video=$out/$s.h264.mp4
  $out/bib_ocr $video $out/jobs-$s$tag.jsonl $out/ocr-$s$tag.jsonl
done
