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
SEED_MIN_GAP_FRAMES = 60
MIN_TORSO_WIDTH_PX = 14.0
MAX_PRIOR_MEAN_COST = 16.0
MIN_SEED_FRAMES = 3
MIN_TRACK_VOTES = 8
MIN_VOTE_SHARE = 0.8
TWO_UNLABELLED_MIN_MARGIN = 6.0
CONSISTENT_MEAN_COST = 9.0


@dataclass
class SeedResult:
    keyframe_gt: dict[int, dict[int, str]]
    track_labels: dict[int, str]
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


def _spread_pick(scored: list[tuple[int, float]], count: int, min_gap: int) -> list[int]:
    picks: list[int] = []
    for fidx, _ in sorted(scored, key=lambda item: -item[1]):
        if all(abs(fidx - other) >= min_gap for other in picks):
            picks.append(fidx)
        if len(picks) == count:
            break
    return sorted(picks)


def _vote_labels(
    raw_frames: list[dict], features: TorsoFeatures, prior: list[MemberPrototype], candidates: list[int]
) -> tuple[dict[int, dict[str, int]], dict[int, dict[int, str]], dict[int, tuple[float, float]]]:
    votes: dict[int, dict[str, int]] = {}
    assignments: dict[int, dict[int, str]] = {}
    quality: dict[int, tuple[float, float]] = {}
    for fidx in candidates:
        dets = raw_frames[fidx]["detections"]
        ri, ci, mean_c, _, margin = _assign(_bib_cost(features, fidx, prior, dets, False))
        if mean_c > MAX_PRIOR_MEAN_COST:
            continue
        assignments[fidx] = {int(dets[di]["track_id"]): prior[mi].member_id for mi, di in zip(ri, ci)}
        quality[fidx] = (mean_c, margin)
        for tid, mid in assignments[fidx].items():
            votes.setdefault(tid, {}).setdefault(mid, 0)
            votes[tid][mid] += 1
    return votes, assignments, quality


def _majority(votes: dict[int, dict[str, int]]) -> dict[int, str]:
    labels = {}
    for tid, tally in votes.items():
        total = sum(tally.values())
        mid, count = max(tally.items(), key=lambda item: item[1])
        if total >= MIN_TRACK_VOTES and count / total >= MIN_VOTE_SHARE:
            labels[tid] = mid
    return labels


def _confirmed_by_votes(assignment: dict[int, str], labels: dict[int, str], expected: int, margin: float) -> bool:
    if len(set(assignment.values())) != expected:
        return False
    if any(tid in labels and labels[tid] != mid for tid, mid in assignment.items()):
        return False
    agreeing = sum(1 for tid, mid in assignment.items() if labels.get(tid) == mid)
    return agreeing >= expected - 1 or (agreeing >= expected - 2 and margin >= TWO_UNLABELLED_MIN_MARGIN)


def load_manual_keyframes(path: Path) -> dict[int, dict[int, str]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {int(f): {int(t): str(m) for t, m in tm.items()} for f, tm in data.items()}


def seed_identity(
    raw_frames: list[dict],
    features: TorsoFeatures,
    roster_path: Path,
    prior_path: Path,
    height_model: HeightModel,
    out_path: Path,
    prior_name: str,
    manual_keyframes: dict[int, dict[int, str]] | None = None,
) -> SeedResult:
    prior, _, _ = load_prototypes(prior_path)
    prior = sorted(prior, key=lambda p: p.track_id)
    candidates = _candidate_frames(raw_frames, features, height_model, len(prior))
    votes, assignments, quality = _vote_labels(raw_frames, features, prior, candidates)
    labels = _majority(votes)
    confirmed = [
        (fidx, 1.0 / (1.0 + mean_c))
        for fidx, (mean_c, margin) in quality.items()
        if _confirmed_by_votes(assignments[fidx], labels, len(prior), margin)
    ]
    picks = _spread_pick(confirmed, SEED_FRAME_COUNT, SEED_MIN_GAP_FRAMES)
    report: dict = {
        "prior": prior_name,
        "candidate_frames": len(candidates),
        "prior_assigned_frames": len(quality),
        "vote_confirmed_frames": len(confirmed),
        "labelled_track_ids": len(labels),
        "seed_frames": picks,
    }
    if len(picks) < MIN_SEED_FRAMES:
        raise RuntimeError(
            f"Bib colours do not match prior {prior_name}: {len(picks)} vote-confirmed seed frames of "
            f"{len(candidates)} ten-person frames (need {MIN_SEED_FRAMES}); seed identities manually"
        )

    first_gt = {fidx: assignments[fidx] for fidx in picks}
    estimated = sorted(seed_prototypes_from_keyframes(raw_frames, features, roster_path, first_gt), key=lambda p: p.track_id)
    refined_gt: dict[int, dict[int, str]] = {}
    consistency = {}
    for fidx in picks:
        dets = raw_frames[fidx]["detections"]
        ri, ci, mean_c, _, margin = _assign(_bib_cost(features, fidx, estimated, dets, True))
        assignment = {int(dets[di]["track_id"]): estimated[mi].member_id for mi, di in zip(ri, ci)}
        consistency[fidx] = {"mean_cost": round(mean_c, 2), "margin": round(margin, 2), "same_as_prior_assignment": assignment == first_gt[fidx]}
        if assignment == first_gt[fidx] and mean_c <= CONSISTENT_MEAN_COST:
            refined_gt[fidx] = assignment
    if len(refined_gt) < MIN_SEED_FRAMES:
        raise RuntimeError(f"Only {len(refined_gt)} seed frames stay consistent after per-video prototype re-estimation")
    manual = manual_keyframes or {}
    refined_gt = {**refined_gt, **manual}
    seed_prototypes_from_keyframes(raw_frames, features, roster_path, refined_gt, prototypes_out_path=out_path)
    report["manual_keyframes"] = sorted(manual)
    report["consistency"] = {str(k): v for k, v in consistency.items()}
    report["final_seed_frames"] = sorted(refined_gt)
    return SeedResult(keyframe_gt=refined_gt, track_labels=labels, report=report)
