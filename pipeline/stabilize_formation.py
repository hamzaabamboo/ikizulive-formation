from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ikizulive_pipeline.stability_metrics import measure
from ikizulive_pipeline.stabilize import stabilize_document


def print_table(before: dict, after: dict | None) -> None:
    for name, (count, total) in before.items():
        if name.startswith("_"):
            continue
        row = f"{name:42s} {count:>7d}/{total:<7d}"
        if after is not None:
            c2, t2 = after[name]
            row += f"  ->  {c2:>7d}/{t2:<7d}"
        print(row)
    print(f"mean/max bone CV (x1e-4): {before['_bone_cv_mean'][0]}/{before['_bone_cv_max'][0]}", end="")
    if after is not None:
        print(f"  ->  {after['_bone_cv_mean'][0]}/{after['_bone_cv_max'][0]}", end="")
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()

    doc = json.loads(args.input.read_text())
    before = measure(doc)
    if args.measure_only:
        print_table(before, None)
        return
    report = stabilize_document(doc)
    after = measure(doc)
    print_table(before, after)
    output = args.output or args.input
    output.write_text(json.dumps(doc, separators=(",", ":")))
    report_path = output.with_suffix(".stabilize_report.json")
    report_path.write_text(json.dumps({"before": before, "after": after, **report}, indent=1))


if __name__ == "__main__":
    main()
