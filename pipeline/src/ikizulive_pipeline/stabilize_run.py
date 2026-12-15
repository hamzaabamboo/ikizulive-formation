from __future__ import annotations

import json
from pathlib import Path

from .stability_metrics import measure
from .occlusion_fix import fix_document
from .stabilize import stabilize_document


def stabilize_file(source: Path, target: Path, report_path: Path, raw_tracks: Path | None = None, homography: Path | None = None) -> dict:
    if source.resolve() == target.resolve():
        raise ValueError("stabilize output must differ from its input")
    doc = json.loads(source.read_text())
    before = measure(doc)
    report = stabilize_document(doc)
    if raw_tracks is not None and homography is not None and raw_tracks.exists() and homography.exists():
        raw = json.loads(raw_tracks.read_text())["frames"]
        report["occlusion_fix"] = fix_document(doc, raw, json.loads(homography.read_text()))
    after = measure(doc)
    target.write_text(json.dumps(doc, separators=(",", ":")))
    report_path.write_text(json.dumps({"before": before, "after": after, **report}, indent=1))
    return {"before": before, "after": after}
