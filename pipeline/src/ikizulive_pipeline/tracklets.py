from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .appearance import TorsoFeatures, MemberPrototype, appearance_distance, bbox_front_overlaps
from .calibration import project_uv_batch
from .gap_recovery import MAX_SPEED_MPS
from .height_guard import HeightModel, sanitize_and_guard_detection


def precompute_frame_data(
    raw_frames: list[dict],
    features: TorsoFeatures,
    height_model: HeightModel,
    matrix: np.ndarray,
    frame_h: float = 1080.0,
) -> list[dict]:
    cache: list[dict] = []
    for fidx, frame in enumerate(raw_frames):
        raw_dets = frame["detections"]
        f_bib, f_bval, f_pants, f_pval, f_tw = features.slice_frame(fidx)
        kept_dets: list[dict] = []
        guarded = []
        kept_idx: list[int] = []
        for di, det in enumerate(raw_dets):
            g = sanitize_and_guard_detection(det, height_model, frame_h=frame_h)
            if g is None:
                continue
            kept_dets.append(det)
            guarded.append(g)
            kept_idx.append(di)

        if not kept_dets:
            cache.append(
                {
                    "dets": [],
                    "guarded": [],
                    "xy": np.zeros((0, 2)),
                    "overlaps": [],
                    "bib_lab": np.zeros((0, 3)),
                    "bib_valid": np.zeros(0, dtype=bool),
                    "pants_lab": np.zeros((0, 3)),
                    "pants_valid": np.zeros(0, dtype=bool),
                    "torso_width": np.zeros(0),
                    "seg_tids": [],
                    "lift_px": np.zeros(0),
                }
            )
            continue

        uv_arr = np.array([[g.foot_u, g.foot_v] for g in guarded], dtype=np.float64)
        xy_arr = project_uv_batch(uv_arr, matrix)
        overlaps = bbox_front_overlaps(kept_dets)
        idx_arr = np.array(kept_idx, dtype=np.int32)
        cache.append(
            {
                "dets": kept_dets,
                "guarded": guarded,
                "xy": xy_arr,
                "overlaps": overlaps,
                "bib_lab": f_bib[idx_arr],
                "bib_valid": f_bval[idx_arr],
                "pants_lab": f_pants[idx_arr],
                "pants_valid": f_pval[idx_arr],
                "torso_width": f_tw[idx_arr],
                "seg_tids": [int(d["track_id"]) for d in kept_dets],
                "lift_px": np.zeros(len(kept_dets)),
            }
        )
    return cache


def split_suspect_tracklets(
    cache: list[dict],
    prototypes: list[MemberPrototype],
    frame_times: list[float],
) -> int:
    protos = sorted(prototypes, key=lambda p: p.track_id)
    by_raw_tid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for fidx, fdata in enumerate(cache):
        for di, det in enumerate(fdata["dets"]):
            by_raw_tid[int(det["track_id"])].append((fidx, di))

    next_seg_tid = 1
    splits = 0
    for rt in sorted(by_raw_tid.keys()):
        occ = by_raw_tid[rt]
        if not occ:
            continue

        # 1) Spatial/temporal discontinuity split points
        split_indices: set[int] = set()
        for k in range(1, len(occ)):
            f_prev, d_prev = occ[k - 1]
            f_cur, d_cur = occ[k]
            dt = max(1e-4, frame_times[f_cur] - frame_times[f_prev])
            x0, y0 = float(cache[f_prev]["xy"][d_prev, 0]), float(cache[f_prev]["xy"][d_prev, 1])
            x1, y1 = float(cache[f_cur]["xy"][d_cur, 0]), float(cache[f_cur]["xy"][d_cur, 1])
            dist = math.hypot(x1 - x0, y1 - y0)
            limit = max(MAX_SPEED_MPS * dt, 0.35) if (f_cur - f_prev) == 1 else MAX_SPEED_MPS * dt
            if dist > limit:
                split_indices.add(k)

        # 2) Persistent high-confidence appearance change split points
        strong_obs: list[tuple[int, int]] = []
        for k, (fidx, di) in enumerate(occ):
            fdata = cache[fidx]
            if not bool(fdata["bib_valid"][di]) or fdata["overlaps"][di] >= 0.25:
                continue
            exp_h = float(fdata["guarded"][di].exp_h)
            tw = float(fdata["torso_width"][di])
            if tw < 0.09 * exp_h:
                continue
            costs = []
            for mi, pr in enumerate(protos):
                db, dp, _ = appearance_distance(
                    fdata["bib_lab"][di],
                    True,
                    fdata["pants_lab"][di],
                    bool(fdata["pants_valid"][di]),
                    pr,
                    torso_width=tw,
                    exp_h=exp_h,
                )
                costs.append((0.25 * db + 0.22 * dp, mi))
            costs.sort()
            if costs[0][0] < 5.5 and (len(costs) == 1 or costs[1][0] - costs[0][0] > 1.0):
                strong_obs.append((k, costs[0][1]))

        win = 6
        if len(strong_obs) >= 2 * win:
            last_split_k = -win
            for si in range(win, len(strong_obs) - win + 1):
                k_mid = strong_obs[si][0]
                if k_mid - last_split_k < win:
                    continue
                left_mids = [strong_obs[j][1] for j in range(si - win, si)]
                right_mids = [strong_obs[j][1] for j in range(si, si + win)]
                l_best = max(set(left_mids), key=left_mids.count)
                r_best = max(set(right_mids), key=right_mids.count)
                if l_best != r_best and left_mids.count(l_best) >= 5 and right_mids.count(r_best) >= 5:
                    mid_k = (strong_obs[si - 1][0] + strong_obs[si][0] + 1) // 2
                    split_indices.add(mid_k)
                    last_split_k = mid_k

        seg_id = next_seg_tid
        next_seg_tid += 1
        for k, (fidx, di) in enumerate(occ):
            if k in split_indices:
                seg_id = next_seg_tid
                next_seg_tid += 1
                splits += 1
            cache[fidx]["seg_tids"][di] = seg_id

    return splits


def build_tracklet_appearance(
    cache: list[dict],
) -> dict[int, tuple[np.ndarray, bool, np.ndarray, bool]]:
    bib_by_seg: dict[int, list[np.ndarray]] = defaultdict(list)
    pants_by_seg: dict[int, list[np.ndarray]] = defaultdict(list)
    for fdata in cache:
        f_bib = fdata["bib_lab"]
        f_bval = fdata["bib_valid"]
        f_pants = fdata["pants_lab"]
        f_pval = fdata["pants_valid"]
        f_tw = fdata["torso_width"]
        seg_tids = fdata["seg_tids"]
        overlaps = fdata["overlaps"]
        for di, seg_tid in enumerate(seg_tids):
            if f_bval[di] and f_tw[di] >= 12.0 and overlaps[di] < 0.30:
                bib_by_seg[seg_tid].append(f_bib[di])
            if f_pval[di] and overlaps[di] < 0.35:
                pants_by_seg[seg_tid].append(f_pants[di])

    out: dict[int, tuple[np.ndarray, bool, np.ndarray, bool]] = {}
    all_tids = set(bib_by_seg.keys()) | set(pants_by_seg.keys())
    for stid in all_tids:
        b_list = bib_by_seg.get(stid, [])
        p_list = pants_by_seg.get(stid, [])
        b_arr = np.median(np.stack(b_list, axis=0), axis=0) if b_list else np.array([50.0, 0.0, 0.0], dtype=np.float32)
        p_arr = np.median(np.stack(p_list, axis=0), axis=0) if p_list else np.array([25.0, 0.0, 0.0], dtype=np.float32)
        out[stid] = (b_arr, len(b_list) > 0, p_arr, len(p_list) > 0)
    return out


def map_seed_indices(
    raw_frames: list[dict],
    cache: list[dict],
    seed_frame: int,
    seed_assign_raw: dict[int, int],
) -> dict[int, int]:
    raw_dets = raw_frames[seed_frame]["detections"]
    kept_dets = cache[seed_frame]["dets"]
    raw_tid_to_kept = {int(d["track_id"]): i for i, d in enumerate(kept_dets)}
    mapped: dict[int, int] = {}
    for tid, raw_di in seed_assign_raw.items():
        raw_tid = int(raw_dets[raw_di]["track_id"])
        if raw_tid in raw_tid_to_kept:
            mapped[tid] = raw_tid_to_kept[raw_tid]
    return mapped
