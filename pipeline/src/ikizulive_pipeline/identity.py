from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .appearance import (
    MemberPrototype,
    TorsoFeatures,
    appearance_distance,
    load_prototypes,
    seed_prototypes_from_keyframes,
)
from .height_guard import HeightModel, guard_detection_foot

SEED_FRAME_COUNT = 8
MIN_TORSO_WIDTH_PX = 14.0
MAX_PRIOR_MEAN_COST = 16.0
MIN_PRIOR_MARGIN = 14.0
MIN_PRIOR_FRAMES = 3
CONSISTENT_MEAN_COST = 9.0


@dataclass
class SeedResult:
    keyframe_gt: dict[int, dict[int, str]]
    report: dict = field(default_factory=dict)


def _bib_cost(features: TorsoFeatures, fidx: int, protos: list[MemberPrototype], dets: list[dict], use_pants: bool) -> np.ndarray:
    bib, bval, pants, pval, tw = features.slice_frame(fidx)
    cost = np.zeros((len(protos), len(dets)))
    for mi, pr in enumerate(protos):
        for di in range(len(dets)):
            db, dp, _ = appearance_distance(
                bib[di], bool(bval[di]), pants[di], bool(pval[di] and use_pants), pr, torso_width=float(tw[di])
            )
            cost[mi, di] = db + (0.5 * dp if use_pants else 0.0)
    return cost


def _assign(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    ri, ci = linear_sum_assignment(cost)
    chosen = cost[ri, ci]
    margin = min(
        cost[ri[a], ci[b]] + cost[ri[b], ci[a]] - cost[ri[a], ci[a]] - cost[ri[b], ci[b]]
        for a in range(len(ri))
        for b in range(a + 1, len(ri))
    )
    return ri, ci, float(chosen.mean()), float(chosen.max()), float(margin)


def _candidate_frames(raw_frames: list[dict], features: TorsoFeatures, height_model: HeightModel, expected: int) -> list[int]:
    out = []
    for fr in raw_frames:
        dets = fr["detections"]
        if len(dets) != expected:
            continue
        fidx = int(fr["frame_idx"])
        _, bval, _, _, tw = features.slice_frame(fidx)
        if not (bval.all() and (tw >= MIN_TORSO_WIDTH_PX).all()):
            continue
        if any(guard_detection_foot(d, height_model) is None for d in dets):
            continue
        out.append(fidx)
    return out


def _spread_pick(scored: list[tuple[int, float]], count: int, first: int, last: int) -> list[int]:
    edges = np.linspace(first, last + 1, count + 1)
    picks = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = [(f, s) for f, s in scored if lo <= f < hi]
        if in_bin:
            picks.append(max(in_bin, key=lambda item: item[1])[0])
    return picks


def seed_identity(
    raw_frames: list[dict],
    features: TorsoFeatures,
    roster_path: Path,
    prior_path: Path,
    height_model: HeightModel,
    out_path: Path,
    prior_name: str,
) -> SeedResult:
    prior, _, _ = load_prototypes(prior_path)
    prior = sorted(prior, key=lambda p: p.track_id)
    expected = len(prior)
    candidates = _candidate_frames(raw_frames, features, height_model, expected)
    scored = []
    for fidx in candidates:
        ri, ci, mean_c, max_c, margin = _assign(_bib_cost(features, fidx, prior, raw_frames[fidx]["detections"], False))
        if mean_c <= MAX_PRIOR_MEAN_COST and margin >= MIN_PRIOR_MARGIN:
            scored.append((fidx, margin - mean_c))
    active = [int(fr["frame_idx"]) for fr in raw_frames if fr["detections"]]
    picks = _spread_pick(scored, SEED_FRAME_COUNT, min(active), max(active))
    report: dict = {
        "prior": prior_name,
        "candidate_frames": len(candidates),
        "prior_matched_frames": len(scored),
        "seed_frames": picks,
    }
    if len(picks) < MIN_PRIOR_FRAMES:
        raise RuntimeError(
            f"Bib colours do not match prior {prior_name}: {len(picks)} usable seed frames of {len(candidates)} "
            f"ten-person frames (need {MIN_PRIOR_FRAMES}); seed identities manually"
        )

    def build_gt(frames: list[int], protos: list[MemberPrototype], use_pants: bool) -> dict[int, dict[int, str]]:
        gt = {}
        for fidx in frames:
            dets = raw_frames[fidx]["detections"]
            ri, ci, *_ = _assign(_bib_cost(features, fidx, protos, dets, use_pants))
            gt[fidx] = {int(dets[di]["track_id"]): protos[mi].member_id for mi, di in zip(ri, ci)}
        return gt

    first_gt = build_gt(picks, prior, False)
    estimated = seed_prototypes_from_keyframes(raw_frames, features, roster_path, first_gt)
    estimated = sorted(estimated, key=lambda p: p.track_id)
    refined_gt: dict[int, dict[int, str]] = {}
    consistency = {}
    for fidx in picks:
        dets = raw_frames[fidx]["detections"]
        ri, ci, mean_c, max_c, margin = _assign(_bib_cost(features, fidx, estimated, dets, True))
        assignment = {int(dets[di]["track_id"]): estimated[mi].member_id for mi, di in zip(ri, ci)}
        consistency[fidx] = {"mean_cost": round(mean_c, 2), "margin": round(margin, 2), "same_as_prior_assignment": assignment == first_gt[fidx]}
        if assignment == first_gt[fidx] and mean_c <= CONSISTENT_MEAN_COST:
            refined_gt[fidx] = assignment
    if len(refined_gt) < MIN_PRIOR_FRAMES:
        raise RuntimeError(f"Only {len(refined_gt)} seed frames stay consistent after per-video prototype re-estimation")
    seed_prototypes_from_keyframes(raw_frames, features, roster_path, refined_gt, prototypes_out_path=out_path)
    report["consistency"] = {str(k): v for k, v in consistency.items()}
    report["final_seed_frames"] = sorted(refined_gt)
    return SeedResult(keyframe_gt=refined_gt, report=report)
