from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

H36M_LEFT_JOINTS = [4, 5, 6, 11, 12, 13]
H36M_RIGHT_JOINTS = [1, 2, 3, 14, 15, 16]
TARGET_STANDING_HEIGHT_M = 1.62
FLOOR_ANKLE_Y_M = 0.04


def coco2h36m(kpts: np.ndarray) -> np.ndarray:
    shape = kpts.shape[:-2]
    out = np.zeros((*shape, 17, 3), dtype=np.float32)
    out[..., 0, :] = 0.5 * (kpts[..., 11, :] + kpts[..., 12, :])
    out[..., 1, :] = kpts[..., 12, :]
    out[..., 2, :] = kpts[..., 14, :]
    out[..., 3, :] = kpts[..., 16, :]
    out[..., 4, :] = kpts[..., 11, :]
    out[..., 5, :] = kpts[..., 13, :]
    out[..., 6, :] = kpts[..., 15, :]
    out[..., 8, :] = 0.5 * (kpts[..., 5, :] + kpts[..., 6, :])
    out[..., 7, :] = 0.5 * (out[..., 0, :] + out[..., 8, :])
    out[..., 9, :] = kpts[..., 0, :]
    dir_xy = kpts[..., 0, :2] - out[..., 8, :2]
    out[..., 10, :2] = kpts[..., 0, :2] + 0.65 * dir_xy
    out[..., 10, 2] = np.minimum(kpts[..., 0, 2], out[..., 8, 2])
    out[..., 11, :] = kpts[..., 5, :]
    out[..., 12, :] = kpts[..., 7, :]
    out[..., 13, :] = kpts[..., 9, :]
    out[..., 14, :] = kpts[..., 6, :]
    out[..., 15, :] = kpts[..., 8, :]
    out[..., 16, :] = kpts[..., 10, :]
    return out


def flip_h36m(data: np.ndarray) -> np.ndarray:
    flipped = data.copy()
    flipped[..., 0] *= -1.0
    flipped[..., H36M_LEFT_JOINTS + H36M_RIGHT_JOINTS, :] = flipped[
        ..., H36M_RIGHT_JOINTS + H36M_LEFT_JOINTS, :
    ]
    return flipped


def crop_scale_window(motion: np.ndarray) -> tuple[np.ndarray, float]:
    res = motion.copy()
    valid = motion[motion[..., 2] > 0.05][..., :2]
    if len(valid) < 4:
        return np.zeros_like(motion), 1.0
    xmin, ymin = float(valid[:, 0].min()), float(valid[:, 1].min())
    xmax, ymax = float(valid[:, 0].max()), float(valid[:, 1].max())
    scale = max(xmax - xmin, ymax - ymin)
    if scale <= 1e-6:
        return np.zeros_like(motion), 1.0
    xs = (xmin + xmax - scale) * 0.5
    ys = (ymin + ymax - scale) * 0.5
    res[..., 0] = ((motion[..., 0] - xs) / scale - 0.5) * 2.0
    res[..., 1] = ((motion[..., 1] - ys) / scale - 0.5) * 2.0
    res = np.clip(res, -1.0, 1.0)
    return res, scale


def build_member_keypoints_tensor(
    frames: list[dict],
    num_members: int = 10,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    n_frames = len(frames)
    track_ids = list(range(1, num_members + 1))
    tid_to_idx = {tid: idx for idx, tid in enumerate(track_ids)}
    kpts = np.zeros((num_members, n_frames, 17, 3), dtype=np.float32)
    present = np.zeros((num_members, n_frames), dtype=bool)

    for fr in frames:
        fidx = int(fr["frame_idx"])
        for d in fr["dancers"]:
            if not d.get("visible", True):
                continue
            mi = tid_to_idx.get(int(d["track_id"]))
            if mi is None:
                continue
            kpts[mi, fidx] = np.array(d["keypoints"], dtype=np.float32)
            present[mi, fidx] = True

    all_t = np.arange(n_frames, dtype=np.float64)
    for mi in range(num_members):
        for j in range(17):
            valid_idx = np.flatnonzero(present[mi] & (kpts[mi, :, j, 2] >= 0.25))
            if len(valid_idx) == 0:
                continue
            kpts[mi, :, j, 0] = np.interp(all_t, valid_idx, kpts[mi, valid_idx, j, 0]).astype(np.float32)
            kpts[mi, :, j, 1] = np.interp(all_t, valid_idx, kpts[mi, valid_idx, j, 1]).astype(np.float32)
            kpts[mi, ~present[mi], j, 2] = 0.0

    return kpts, present, track_ids


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        runs.append((i, j + 1))
        i = j + 1
    return runs


def normalize_and_smooth_pose3d(
    raw_mb_3d: np.ndarray,
    present_mask: np.ndarray,
    keypoints_coco: np.ndarray | None = None,
    target_height_m: float = TARGET_STANDING_HEIGHT_M,
) -> np.ndarray:
    stage = raw_mb_3d.copy().astype(np.float64)
    stage[..., 1] = -raw_mb_3d[..., 1]
    stage[..., 2] = -raw_mb_3d[..., 2]

    n_members, n_frames, _, _ = stage.shape
    for mi in range(n_members):
        valid = present_mask[mi]
        if not np.any(valid):
            continue

        p = stage[mi]
        torso = np.linalg.norm(p[:, 8] - p[:, 0], axis=-1)
        femur = 0.5 * (
            np.linalg.norm(p[:, 2] - p[:, 1], axis=-1)
            + np.linalg.norm(p[:, 5] - p[:, 4], axis=-1)
        )
        tibia = 0.5 * (
            np.linalg.norm(p[:, 3] - p[:, 2], axis=-1)
            + np.linalg.norm(p[:, 6] - p[:, 5], axis=-1)
        )
        skel_len = np.maximum(1e-4, torso + femur + tibia)
        med_skel = float(np.median(skel_len[valid]))
        p *= (med_skel / skel_len)[:, None, None]

        heights = p[:, 10, 1] - np.minimum(p[:, 3, 1], p[:, 6, 1])
        standing_mask = valid & (heights > 0.0)
        if keypoints_coco is not None:
            la = keypoints_coco[mi, :, 15]
            ra = keypoints_coco[mi, :, 16]
            level = (la[:, 2] >= 0.35) & (ra[:, 2] >= 0.35) & (np.abs(la[:, 1] - ra[:, 1]) <= 24.0)
            if np.sum(standing_mask & level) >= 30:
                standing_mask = standing_mask & level

        med_h = float(np.median(heights[standing_mask])) if np.any(standing_mask) else 1.0
        scale = target_height_m / max(1e-4, med_h)
        p *= scale

        p[:, :, 0] -= p[:, 0:1, 0]
        p[:, :, 2] -= p[:, 0:1, 2]

        for start, end in _contiguous_true_runs(valid):
            seg_len = end - start
            win = min(7, seg_len if seg_len % 2 == 1 else seg_len - 1)
            if win >= 5:
                p[start:end] = savgol_filter(
                    p[start:end], window_length=win, polyorder=2, axis=0
                )

        lower_pairs = (
            (0, (11, 12)),
            (1, (12,)),
            (2, (14,)),
            (3, (16,)),
            (4, (11,)),
            (5, (13,)),
            (6, (15,)),
        )
        min_ank_y = np.minimum(p[:, 3, 1], p[:, 6, 1])
        if keypoints_coco is not None:
            kc = keypoints_coco[mi]
            min_vis_lower_y = np.empty(n_frames, dtype=np.float64)
            for fi in range(n_frames):
                ys = [
                    p[fi, hi, 1]
                    for hi, cis in lower_pairs
                    if any(kc[fi, ci, 2] >= 0.25 for ci in cis)
                ]
                min_vis_lower_y[fi] = min(ys) if ys else min_ank_y[fi]
            min_ground_y = np.minimum(min_ank_y, min_vis_lower_y)
        else:
            min_ground_y = min_ank_y
        p[:, :, 1] += FLOOR_ANKLE_Y_M - min_ground_y[:, None]

    return stage


def verify_pose3d_axes(
    pose3d: np.ndarray,
    present_mask: np.ndarray,
    check_frames: list[int] | None = None,
) -> dict:
    if check_frames is None:
        all_present = np.flatnonzero(np.all(present_mask, axis=0))
        if len(all_present) >= 3:
            check_frames = [
                int(all_present[len(all_present) // 5]),
                int(all_present[len(all_present) // 2]),
                int(all_present[(4 * len(all_present)) // 5]),
            ]
        elif len(all_present) > 0:
            check_frames = [int(all_present[0])]
        else:
            n_f = pose3d.shape[1]
            check_frames = [n_f // 5, n_f // 2, (4 * n_f) // 5] if n_f >= 5 else list(range(n_f))

    checks: list[dict] = []
    all_ok = True
    for fidx in check_frames:
        if fidx >= pose3d.shape[1]:
            continue
        frame_stats = {"frame_idx": fidx, "dancers_checked": 0, "front_facing_ok": 0, "height_ok": 0, "ground_ok": 0, "samples": []}
        for mi in range(pose3d.shape[0]):
            if not present_mask[mi, fidx]:
                continue
            p = pose3d[mi, fidx]
            head_y = float(p[10, 1])
            ank_min_y = float(min(p[3, 1], p[6, 1]))
            lower_min_y = float(np.min(p[[0, 1, 2, 3, 4, 5, 6], 1]))
            l_sh_x, r_sh_x = float(p[11, 0]), float(p[14, 0])
            nose_z, thorax_z = float(p[9, 2]), float(p[8, 2])
            h_ok = head_y > 1.45
            g_ok = lower_min_y >= FLOOR_ANKLE_Y_M - 0.005 and abs(ank_min_y - FLOOR_ANKLE_Y_M) <= 0.05
            facing_camera = l_sh_x > r_sh_x + 0.08
            z_ok = (not facing_camera) or (nose_z > thorax_z)
            frame_stats["dancers_checked"] += 1
            if h_ok:
                frame_stats["height_ok"] += 1
            if g_ok:
                frame_stats["ground_ok"] += 1
            if facing_camera and z_ok:
                frame_stats["front_facing_ok"] += 1
            if not (h_ok and g_ok and z_ok):
                all_ok = False
            if mi < 3:
                frame_stats["samples"].append(
                    {
                        "track_id": mi + 1,
                        "head_y": round(head_y, 3),
                        "ank_min_y": round(ank_min_y, 3),
                        "L_sh_x": round(l_sh_x, 3),
                        "R_sh_x": round(r_sh_x, 3),
                        "nose_z": round(nose_z, 3),
                        "thorax_z": round(thorax_z, 3),
                    }
                )
        checks.append(frame_stats)
    return {"all_passed": all_ok, "checks": checks}


def load_pose3d_npz(
    npz_path: Path,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    data = np.load(npz_path)
    raw_mb_3d = data["raw_mb_3d"]
    present = data["present_mask"].astype(bool)
    track_ids = [int(t) for t in data["track_ids"].tolist()]
    kpts = data["keypoints_coco"] if "keypoints_coco" in data else None
    stage = normalize_and_smooth_pose3d(raw_mb_3d, present, keypoints_coco=kpts)
    poses_by_tid = {tid: stage[i] for i, tid in enumerate(track_ids)}
    masks_by_tid = {tid: present[i] for i, tid in enumerate(track_ids)}
    kpts_by_tid = {tid: kpts[i] for i, tid in enumerate(track_ids)} if kpts is not None else {}
    return poses_by_tid, masks_by_tid, kpts_by_tid


def build_dstformer():
    import torch
    import torch.nn as nn

    def _no_grad_trunc_normal_(tensor, mean, std, a, b):
        def norm_cdf(x):
            return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

        with torch.no_grad():
            lo = norm_cdf((a - mean) / std)
            hi = norm_cdf((b - mean) / std)
            tensor.uniform_(2 * lo - 1, 2 * hi - 1)
            tensor.erfinv_()
            tensor.mul_(std * math.sqrt(2.0))
            tensor.add_(mean)
            tensor.clamp_(min=a, max=b)
            return tensor

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            if self.drop_prob == 0.0 or not self.training:
                return x
            keep_prob = 1.0 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
            random_tensor.floor_()
            return x.div(keep_prob) * random_tensor

    class MLP(nn.Module):
        def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
            super().__init__()
            out_features = out_features or in_features
            hidden_features = hidden_features or in_features
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = act_layer()
            self.fc2 = nn.Linear(hidden_features, out_features)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            x = self.drop(self.act(self.fc1(x)))
            x = self.drop(self.fc2(x))
            return x

    class Attention(nn.Module):
        def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0, st_mode="vanilla"):
            super().__init__()
            self.num_heads = num_heads
            head_dim = dim // num_heads
            self.scale = qk_scale or head_dim**-0.5
            self.attn_drop = nn.Dropout(attn_drop)
            self.proj = nn.Linear(dim, dim)
            self.mode = st_mode
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.proj_drop = nn.Dropout(proj_drop)

        def forward(self, x, seqlen=1):
            b, n, c = x.shape
            qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if self.mode == "temporal":
                qt = q.reshape(-1, seqlen, self.num_heads, n, c // self.num_heads).permute(0, 2, 3, 1, 4)
                kt = k.reshape(-1, seqlen, self.num_heads, n, c // self.num_heads).permute(0, 2, 3, 1, 4)
                vt = v.reshape(-1, seqlen, self.num_heads, n, c // self.num_heads).permute(0, 2, 3, 1, 4)
                attn = self.attn_drop((qt @ kt.transpose(-2, -1) * self.scale).softmax(dim=-1))
                x = (attn @ vt).permute(0, 3, 2, 1, 4).reshape(b, n, c)
            else:
                attn = self.attn_drop((q @ k.transpose(-2, -1) * self.scale).softmax(dim=-1))
                x = (attn @ v).transpose(1, 2).reshape(b, n, c)
            return self.proj_drop(self.proj(x))

    class Block(nn.Module):
        def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, qk_scale=None, drop=0.0, attn_drop=0.0, drop_path=0.0, st_mode="stage_st"):
            super().__init__()
            self.st_mode = st_mode
            self.norm1_s = nn.LayerNorm(dim)
            self.norm1_t = nn.LayerNorm(dim)
            self.attn_s = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, st_mode="spatial")
            self.attn_t = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, st_mode="temporal")
            self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
            self.norm2_s = nn.LayerNorm(dim)
            self.norm2_t = nn.LayerNorm(dim)
            mlp_hidden = int(dim * mlp_ratio)
            self.mlp_s = MLP(dim, hidden_features=mlp_hidden, out_features=dim, drop=drop)
            self.mlp_t = MLP(dim, hidden_features=mlp_hidden, out_features=dim, drop=drop)

        def forward(self, x, seqlen=1):
            if self.st_mode == "stage_st":
                x = x + self.drop_path(self.attn_s(self.norm1_s(x), seqlen))
                x = x + self.drop_path(self.mlp_s(self.norm2_s(x)))
                x = x + self.drop_path(self.attn_t(self.norm1_t(x), seqlen))
                x = x + self.drop_path(self.mlp_t(self.norm2_t(x)))
            else:
                x = x + self.drop_path(self.attn_t(self.norm1_t(x), seqlen))
                x = x + self.drop_path(self.mlp_t(self.norm2_t(x)))
                x = x + self.drop_path(self.attn_s(self.norm1_s(x), seqlen))
                x = x + self.drop_path(self.mlp_s(self.norm2_s(x)))
            return x

    class DSTformer(nn.Module):
        def __init__(self, dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, mlp_ratio=4, num_joints=17, maxlen=243):
            super().__init__()
            self.joints_embed = nn.Linear(dim_in, dim_feat)
            self.pos_drop = nn.Dropout(0.0)
            self.blocks_st = nn.ModuleList([Block(dim_feat, num_heads, mlp_ratio, st_mode="stage_st") for _ in range(depth)])
            self.blocks_ts = nn.ModuleList([Block(dim_feat, num_heads, mlp_ratio, st_mode="stage_ts") for _ in range(depth)])
            self.norm = nn.LayerNorm(dim_feat)
            self.pre_logits = nn.Sequential(OrderedDict([("fc", nn.Linear(dim_feat, dim_rep)), ("act", nn.Tanh())]))
            self.head = nn.Linear(dim_rep, dim_out)
            self.temp_embed = nn.Parameter(torch.zeros(1, maxlen, 1, dim_feat))
            self.pos_embed = nn.Parameter(torch.zeros(1, num_joints, dim_feat))
            _no_grad_trunc_normal_(self.temp_embed, 0.0, 0.02, -2.0, 2.0)
            _no_grad_trunc_normal_(self.pos_embed, 0.0, 0.02, -2.0, 2.0)
            self.ts_attn = nn.ModuleList([nn.Linear(dim_feat * 2, 2) for _ in range(depth)])

        def forward(self, x):
            b, f, j, c = x.shape
            x = self.joints_embed(x.reshape(-1, j, c)) + self.pos_embed
            x = (x.reshape(-1, f, j, x.shape[-1]) + self.temp_embed[:, :f, :, :]).reshape(b * f, j, -1)
            x = self.pos_drop(x)
            for idx, (blk_st, blk_ts) in enumerate(zip(self.blocks_st, self.blocks_ts)):
                x_st = blk_st(x, f)
                x_ts = blk_ts(x, f)
                alpha = self.ts_attn[idx](torch.cat([x_st, x_ts], dim=-1)).softmax(dim=-1)
                x = x_st * alpha[:, :, 0:1] + x_ts * alpha[:, :, 1:2]
            x = self.pre_logits(self.norm(x).reshape(b, f, j, -1))
            return self.head(x)

    return DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, mlp_ratio=4, num_joints=17, maxlen=243)
