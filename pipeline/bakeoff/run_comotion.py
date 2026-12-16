from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    import demo
    from comotion_demo.utils import dataloading, helper
    from comotion_demo.utils.smpl_kinematics import SMPLKinematics

    args.out.mkdir(parents=True, exist_ok=True)
    decoder = SMPLKinematics().eval()
    for seq in sorted(p for p in args.data.iterdir() if p.is_dir()):
        frames = seq / "img1"
        cache = args.out / f"{seq.name}.pt"
        started = time.time()
        demo.track_poses(frames, cache, 0, 1_000_000_000)
        _, K = next(dataloading.yield_image_and_K(frames, 0, 1, 1))
        preds = torch.load(cache, weights_only=False, map_location="cpu")
        with torch.no_grad():
            joints = decoder(betas=preds["betas"], pose=preds["pose"], trans=preds["trans"], output_format="joints_coco")
            j2d = helper.project_to_2d(K.cpu(), joints)
        kpts: dict[int, list] = {}
        for tid, frame, pts in zip(preds["id"].tolist(), preds["frame_idx"].tolist(), j2d.tolist()):
            kpts.setdefault(int(frame) + 1, []).append({"id": int(tid), "kp": [[round(x, 1), round(y, 1), 1.0] for x, y in pts]})
        (args.out / f"{seq.name}.kpts.json").write_text(json.dumps(kpts))
        print(f"{seq.name} {time.time() - started:.1f}s tracks={int(preds['id'].max()) + 1 if len(preds['id']) else 0}", flush=True)


if __name__ == "__main__":
    main()
