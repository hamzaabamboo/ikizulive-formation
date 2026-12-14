from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

doc_path, video, frame, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
doc = json.loads(Path(doc_path).read_text())
fps = doc["video"]["fps"]
tmp = Path(out).with_suffix(".raw.png")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(frame / fps), "-i", video, "-frames:v", "1", str(tmp)], check=True)
img = Image.open(tmp).convert("RGB")
draw = ImageDraw.Draw(img)
colors = {m["id"]: m["color"] for m in doc["roster"]}
for d in doc["frames"][frame]["dancers"]:
    if not d.get("visible"):
        continue
    color = colors.get(d["member_id"], "#ffffff")
    draw.rectangle(d["bbox"], outline=color, width=4)
    draw.text((d["bbox"][0] + 4, d["bbox"][1] - 14), f'{d["track_id"]} {d["member_id"]}', fill=color)
x0 = min(d["bbox"][0] for d in doc["frames"][frame]["dancers"] if d.get("visible")) - 40
x1 = max(d["bbox"][2] for d in doc["frames"][frame]["dancers"] if d.get("visible")) + 40
img.crop((max(0, int(x0)), 300, min(img.width, int(x1)), 850)).save(out)
tmp.unlink()
