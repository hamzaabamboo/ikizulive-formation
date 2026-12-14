from __future__ import annotations

from collections import defaultdict

import numpy as np

from .appearance import MemberPrototype, TorsoFeatures, discover_clean_anchors, load_prototypes
from .free_detection_claim import claim_free_detections
from .floor_recovery import recover_floor_and_lift
from .gap_recovery import enforce_frame_exclusivity, recover_missing_gaps
from .height_guard import HeightModel
from .identity_window import resolve_identity_windows
from .seed_tracking import merge_interval_bidirectional, track_from_seed, discover_partial_anchors_in_interval
from .smoothing import make_invisible_obs
from .tracklets import (
    build_tracklet_appearance,
    map_seed_indices,
    precompute_frame_data,
    split_suspect_tracklets,
)

__all__ = ["MemberPrototype", "load_prototypes", "stitch_member_trajectories"]


def stitch_member_trajectories(
    raw_frames: list[dict],
    features: TorsoFeatures,
    prototypes: list[MemberPrototype],
    matrix: np.ndarray,
    height_model: HeightModel,
    fps: float,
    max_gap_sec: float = 2.0,
    keyframe_gt: dict[int, dict[int, str]] | None = None,
) -> tuple[dict[int, list[dict]], dict[str, int]]:
    del max_gap_sec
    frame_times = [float(fr.get("t", fr["frame_idx"] / fps)) for fr in raw_frames]
    cache = precompute_frame_data(raw_frames, features, height_model, matrix)
    floor_stats = recover_floor_and_lift(cache, matrix)
    tracklet_splits = split_suspect_tracklets(cache, prototypes, frame_times)
    tracklet_app = build_tracklet_appearance(cache)
    anchors = discover_clean_anchors(
        raw_frames, features, prototypes, height_model, matrix, fps,
        min_spacing_frames=90, keyframe_gt=keyframe_gt,
    )
    if not anchors:
        raise RuntimeError("No clean 10/10 anchor frames discovered")

    n = len(raw_frames)
    per_member: dict[int, dict[int, dict]] = {p.track_id: {} for p in prototypes}
    gated_rejects = 0
    partial_anchors_used = 0

    first_f, first_assign_raw = anchors[0]
    first_assign = map_seed_indices(raw_frames, cache, first_f, first_assign_raw)
    bwd_start, rej = track_from_seed(
        cache, tracklet_app, list(range(first_f, -1, -1)), prototypes, frame_times, first_f, first_assign
    )
    gated_rejects += rej
    for tid, m_obs in bwd_start.items():
        per_member[tid].update(m_obs)

    for (fa, assign_a_raw), (fb, assign_b_raw) in zip(anchors[:-1], anchors[1:]):
        assign_a = map_seed_indices(raw_frames, cache, fa, assign_a_raw)
        assign_b = map_seed_indices(raw_frames, cache, fb, assign_b_raw)
        p_anc_by_frame: dict[int, dict[int, int]] = defaultdict(dict)
        if fb - fa > 45:
            p_anc_by_tid = discover_partial_anchors_in_interval(
                cache, prototypes, frame_times, fa, fb, assign_a, assign_b
            )
            for tid, entries in p_anc_by_tid.items():
                for f_anc, di_anc in entries:
                    p_anc_by_frame[f_anc][tid] = di_anc
                    partial_anchors_used += 1

        fwd_seg, rej1 = track_from_seed(
            cache, tracklet_app, list(range(fa, fb + 1)), prototypes, frame_times, fa, assign_a, p_anc_by_frame
        )
        bwd_seg, rej2 = track_from_seed(
            cache, tracklet_app, list(range(fb, fa - 1, -1)), prototypes, frame_times, fb, assign_b, p_anc_by_frame
        )
        gated_rejects += rej1 + rej2
        for tid in per_member:
            merged = merge_interval_bidirectional(fa, fb, fwd_seg[tid], bwd_seg[tid], frame_times)
            per_member[tid].update(merged)

    last_f, last_assign_raw = anchors[-1]
    last_assign = map_seed_indices(raw_frames, cache, last_f, last_assign_raw)
    fwd_end, rej = track_from_seed(
        cache, tracklet_app, list(range(last_f, n)), prototypes, frame_times, last_f, last_assign
    )
    gated_rejects += rej
    for tid, m_obs in fwd_end.items():
        per_member[tid].update(m_obs)

    enforce_frame_exclusivity(per_member)
    pre_identity = resolve_identity_windows(cache, per_member, prototypes, frame_times)
    raw_active_fs = [int(fr["frame_idx"]) for fr in raw_frames if fr["detections"]]
    raw_active_range = (min(raw_active_fs), max(raw_active_fs)) if raw_active_fs else None
    before_gap = {(tid, f) for tid, obs_map in per_member.items() for f in obs_map}
    gap_recovered = recover_missing_gaps(
        cache, tracklet_app, per_member, prototypes, frame_times, active_range=raw_active_range
    )
    for tid, obs_map in per_member.items():
        for f, obs in obs_map.items():
            if (tid, f) not in before_gap:
                obs["_gap_filled"] = True
    post_identity = resolve_identity_windows(cache, per_member, prototypes, frame_times)
    free_claimed = claim_free_detections(cache, per_member, prototypes, frame_times, raw_active_range)

    for obs_map in per_member.values():
        for fidx, obs in obs_map.items():
            obs["lift_px"] = float(cache[fidx]["lift_px"][obs["_det_idx"]])

    proto_by_tid = {p.track_id: p.member_id for p in prototypes}
    trajectories: dict[int, list[dict]] = {}
    partial_count = 0
    visible_count = 0
    for tid in sorted(per_member.keys()):
        mid = proto_by_tid[tid]
        obs_map = per_member[tid]
        frames_list: list[dict] = []
        for fidx in range(n):
            if fidx in obs_map:
                obs = obs_map[fidx]
                visible_count += 1
                if obs["partial"]:
                    partial_count += 1
                frames_list.append(obs)
            else:
                frames_list.append(make_invisible_obs(fidx, tid, mid))
        trajectories[tid] = frames_list

    partial_det_count = sum(1 for item in cache for g in item["guarded"] if g.partial)
    stats = {
        "anchors_used": len(anchors),
        "partial_anchors_used": partial_anchors_used,
        "tracklet_splits": tracklet_splits,
        "floor": floor_stats,
        "partial_detections": partial_det_count,
        "visible_observations": visible_count,
        "partial_observations": partial_count,
        "invisible_observations": len(prototypes) * n - visible_count,
        "gated_rejects": gated_rejects,
        "identity_pre": pre_identity,
        "identity_post": post_identity,
        "gap_recovered": gap_recovered,
        "free_detections_claimed": free_claimed,
    }
    return trajectories, stats
