from __future__ import annotations

import json
from pathlib import Path

from .stability_metrics import measure
from .stabilize import stabilize_document


def stabilize_file(source: Path, target: Path, report_path: Path) -> dict:
    if source.resolve() == target.resolve():
        raise ValueError("stabilize output must differ from its input")
    doc = json.loads(source.read_text())
    before = measure(doc)
    report = stabilize_document(doc)
    after = measure(doc)
    target.write_text(json.dumps(doc, separators=(",", ":")))
    report_path.write_text(json.dumps({"before": before, "after": after, **report}, indent=1))
    return {"before": before, "after": after}
