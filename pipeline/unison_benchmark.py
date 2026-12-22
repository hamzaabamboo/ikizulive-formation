import argparse
import json
from pathlib import Path

import numpy as np

from src.ikizulive_pipeline.reconstruct import member_tracks
from src.ikizulive_pipeline.occlusion_estimators import pose_unison
from src.ikizulive_pipeline.unison_pose import assemble, bone_directions, fill_hidden_directions, filled
from src.ikizulive_pipeline.pose_kinematics import BONES

HOLES = 250


def main() -> None:
    parser = argparse.ArgumentParser(description="Hide dancers whose pose is known and measure how well it is recovered")
    parser.add_argument("source", type=Path)
    parser.add_argument("songs", nargs="+")
    args = parser.parse_args()
    for song in args.songs:
        doc = json.loads((args.source / song / f"{song}.formation.json").read_bytes())
        tracks = member_tracks(doc)
        active = [i for i in range(len(doc["frames"])) if all(t[i]["visible"] and t[i].get("pose_3d") for t in tracks.values())]
        low, high = active[0], active[-1] + 1
        poses = {m: np.array([d.get("pose_3d") or np.zeros((17, 3)) for d in t[low:high]], float) for m, t in tracks.items()}
        seen = {m: np.array([bool(d["visible"] and not d["occluded"] and d.get("pose_3d")) for d in t[low:high]]) for m, t in tracks.items()}
        lengths = []
        for mask in seen.values():
            edges = np.flatnonzero(np.diff(np.r_[False, ~mask, False].astype(int)))
            lengths += [b - a for a, b in zip(edges[::2], edges[1::2]) if b - a >= 5]
        rng = np.random.default_rng(0)
        members = sorted(poses)
        directions = {m: bone_directions(p) for m, p in poses.items()}
        errors = {k: [] for k in ("interpolated", "previous", "matched")}
        sizes = []
        while len(sizes) < HOLES:
            member, size = members[rng.integers(10)], int(rng.choice(lengths))
            start = int(rng.integers(50, high - low - size - 50))
            stop = start + size
            if not seen[member][start - 10:stop + 10].all():
                continue
            mask = {**seen, member: seen[member].copy()}
            mask[member][start:stop] = False
            result, _ = fill_hidden_directions(directions, mask, [(member, start, stop)])
            bones = np.median([np.linalg.norm(poses[member][seen[member], c] - poses[member][seen[member], p], axis=1) for p, c in BONES], axis=1)
            truth = poses[member][start:stop]
            centered = lambda p: p - p[:, :1]
            window = slice(max(0, start - 60), stop + 60)
            hidden = ~mask[member][window]
            hidden[: start - window.start] = False
            hidden[stop - window.start:] = False
            others = np.stack([np.where(seen[m][window][:, None, None], poses[m][window], np.nan) for m in members if m != member])
            estimates = {
                "interpolated": assemble(filled(directions[member], mask[member])[start:stop], bones),
                "previous": pose_unison(poses[member][window], hidden, None, None, others),
                "matched": assemble(result[member][start:stop], bones),
            }
            for name, estimate in estimates.items():
                errors[name].append(float(np.linalg.norm(centered(estimate) - centered(truth), axis=2).mean()))
            sizes.append(size)
        sizes = np.array(sizes)
        report = {name: {"all": round(float(np.mean(v)) * 100, 1)} | {
            label: round(float(np.array(v)[(sizes >= a) & (sizes < b)].mean()) * 100, 1)
            for label, a, b in (("<0.5s", 0, 15), ("0.5-2s", 15, 60), (">2s", 60, 10**6)) if ((sizes >= a) & (sizes < b)).any()
        } for name, v in errors.items()}
        print(song, "holes", len(sizes), "median frames", int(np.median(sizes)), "joint error cm", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
