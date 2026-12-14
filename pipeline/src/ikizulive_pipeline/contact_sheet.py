from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shared.schema.formation import FormationDocument

FONT_CANDIDATES = (
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)
SHEET_FRAMES = 6
CROP_MARGIN_PX = 60


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise RuntimeError(f"No CJK-capable font found in {FONT_CANDIDATES}")


def pick_sheet_frames(doc: FormationDocument, count: int = SHEET_FRAMES) -> list[int]:
    active = [f.frame_idx for f in doc.frames if any(d.visible and not d.occluded for d in f.dancers)]
    if not active:
        return []
    edges = np.linspace(active[0], active[-1] + 1, count + 1)
    picks = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        best, best_score = None, (-1, -1.0)
        for f in doc.frames[int(lo + 0.1 * (hi - lo)): int(hi - 0.1 * (hi - lo))]:
            obs = [d for d in f.dancers if d.visible and not d.occluded]
            xs = sorted(d.foot_uv[0] for d in obs)
            score = (len(obs), min((b - a for a, b in zip(xs, xs[1:])), default=0.0))
            if score > best_score:
                best, best_score = f.frame_idx, score
        if best is not None:
            picks.append(best)
    return picks


def render_contact_sheet(doc: FormationDocument, video_path: Path, frame_idx: int, out_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {frame_idx} from {video_path}")
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    font = _font(26)
    roster = {m.id: m for m in doc.roster}
    frame = doc.frames[frame_idx]
    drawn = [d for d in frame.dancers if d.visible and not d.occluded]
    for order, d in enumerate(sorted(drawn, key=lambda item: item.bbox[0])):
        member = roster.get(d.member_id)
        color = member.color if member else "#ffffff"
        x1, y1, x2, y2 = d.bbox
        draw.rectangle((x1, y1, x2, y2), outline="#000000", width=7)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=4)
        label = f"{member.short_name} {d.member_id}" if member else str(d.member_id)
        tx, ty = x1 + 4, max(0, y1 - 34 - (order % 2) * 34)
        box = draw.textbbox((tx, ty), label, font=font)
        draw.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 3), fill="#000000")
        draw.text((tx, ty), label, fill="#ffffff", font=font)
    x0 = max(0, int(min(d.bbox[0] for d in drawn)) - CROP_MARGIN_PX)
    x1 = min(img.width, int(max(d.bbox[2] for d in drawn)) + CROP_MARGIN_PX)
    y0 = max(0, int(min(d.bbox[1] for d in drawn)) - CROP_MARGIN_PX)
    y1 = min(img.height, int(max(d.bbox[3] for d in drawn)) + CROP_MARGIN_PX)
    img.crop((x0, y0, x1, y1)).save(out_path, quality=92)
    return {"frame": frame_idx, "t": round(frame.t, 2), "boxes_drawn": len(drawn), "occluded_not_drawn": len([d for d in frame.dancers if d.visible and d.occluded])}


def render_contact_sheets(doc: FormationDocument, video_path: Path, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for i, frame_idx in enumerate(pick_sheet_frames(doc), start=1):
        info = render_contact_sheet(doc, video_path, frame_idx, out_dir / f"contact_{i}.jpg")
        results.append({"file": f"contact_{i}.jpg", **info})
    return results
