from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from pose_lift import build_dstformer, coco2h36m, crop_scale_window, flip_h36m


def run_motionbert_lift(
    input_npz: Path,
    checkpoint_path: Path,
    output_npz: Path,
    clip_len: int = 243,
    stride: int = 81,
    batch_size: int = 16,
) -> None:
    data = np.load(input_npz)
    kpts_coco = data["keypoints_coco"].astype(np.float32)
    present_mask = data["present_mask"].astype(bool)
    track_ids = data["track_ids"]

    n_members, n_frames, _, _ = kpts_coco.shape
    h36_all = coco2h36m(kpts_coco)

    starts = list(range(0, max(1, n_frames - clip_len + 1), stride))
    if starts[-1] + clip_len < n_frames:
        starts.append(n_frames - clip_len)

    windows_in: list[np.ndarray] = []
    window_meta: list[tuple[int, int, float]] = []
    for mi in range(n_members):
        for st in starts:
            win = h36_all[mi, st : st + clip_len]
            norm_win, scale = crop_scale_window(win)
            windows_in.append(norm_win)
            window_meta.append((mi, st, scale))

    inp_arr = np.stack(windows_in, axis=0).astype(np.float32)
    inp_flip_arr = flip_h36m(inp_arr)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_dstformer().to(device)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    sd = ckpt.get("model_pos", ckpt)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()

    preds: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(inp_arr), batch_size):
            xb = torch.from_numpy(inp_arr[i : i + batch_size]).to(device)
            xf = torch.from_numpy(inp_flip_arr[i : i + batch_size]).to(device)
            p1 = model(xb).cpu().numpy()
            p2 = flip_h36m(model(xf).cpu().numpy())
            preds.append(0.5 * (p1 + p2))
    pred_all = np.concatenate(preds, axis=0)

    accum = np.zeros((n_members, n_frames, 17, 3), dtype=np.float64)
    weights = np.zeros((n_members, n_frames, 1, 1), dtype=np.float64)

    base_w = np.hanning(clip_len).astype(np.float64) + 1e-3
    for idx, (mi, st, scale) in enumerate(window_meta):
        p = pred_all[idx].astype(np.float64)
        p = (p - p[:, 0:1, :]) * scale
        w = base_w.copy()
        if st == 0:
            w[: clip_len // 2] = 1.0
        if st + clip_len == n_frames:
            w[clip_len // 2 :] = 1.0
        w4 = w[:, None, None]
        accum[mi, st : st + clip_len] += p * w4
        weights[mi, st : st + clip_len] += w4

    raw_mb_3d = (accum / np.maximum(weights, 1e-8)).astype(np.float32)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        raw_mb_3d=raw_mb_3d,
        present_mask=present_mask,
        track_ids=track_ids,
        keypoints_coco=kpts_coco,
    )
    print(f"Wrote {output_npz} shape={raw_mb_3d.shape} bytes={output_npz.stat().st_size}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("/content/kpts_2d_full.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("/content/best_epoch.bin"))
    parser.add_argument("--output", type=Path, default=Path("/content/pose3d_full.npz"))
    args = parser.parse_args()
    run_motionbert_lift(args.input, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
