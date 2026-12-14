from __future__ import annotations

import json
import time
from pathlib import Path

STAGES = (
    "download",
    "track",
    "music",
    "homography",
    "identity",
    "pass_a",
    "lift",
    "pass_b",
    "stabilize",
    "verify",
)


class StageState:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}

    def done(self, stage: str, outputs: list[Path]) -> bool:
        return stage in self.data and all(p.exists() for p in outputs)

    def mark(self, stage: str, **info: object) -> None:
        self.data[stage] = {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **info}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1))

    def invalidate(self, stage: str) -> None:
        if stage in self.data:
            del self.data[stage]
            self.path.write_text(json.dumps(self.data, indent=1))

    def invalidate_from(self, stage: str) -> None:
        for s in STAGES[STAGES.index(stage):]:
            self.invalidate(s)
