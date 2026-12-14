from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict

from .appearance import MemberPrototype
from .gap_recovery import enforce_frame_exclusivity, make_visible_obs
from .identity_scoring import (
    INF,
    Anchor,
    Piece,
    Scorer,
    run_appearance_cost,
    solve_assignment,
)

WINDOW_PAD = 10
MERGE_GAP = 8
MAX_VARIABLE_PIECES = 120
MAX_INVOLVED = 5
STACK_DIST_M = 0.35
NEIGHBOR_DIST_M = 1.5
FREE_DET_DIST_M = 2.0
ANCHOR_REACH_FRAMES = 150
MIN_ACCEPT_GAIN = 1.0
PROBE_STEP = 6
PROBE_REACH = 30
FREE_REACH = 45


def _owner_map(cache: list[dict], per_member: dict[int, dict[int, dict]]) -> dict[int, dict[int, int]]:
    owners: dict[int, dict[int, int]] = defaultdict(dict)
    for tid, obs_map in per_member.items():
        for f, obs in obs_map.items():
            di = obs.get("_det_idx", -1)
            if di >= 0:
                owners[int(cache[f]["seg_tids"][di])][f] = tid
    return owners


def _appearance_suspect(
    cache: list[dict],
    per_member: dict[int, dict[int, dict]],
    frames_by_owner: dict[int, list[int]],
    protos: list[MemberPrototype],
) -> bool:
    proto_by_tid = {p.track_id: p for p in protos}
    for tid, fs in frames_by_owner.items():
        if len(fs) < 4:
            continue
        pairs = tuple((f, per_member[tid][f]["_det_idx"]) for f in sorted(fs))
        own_c, n_clear = run_appearance_cost(cache, pairs, proto_by_tid[tid])
        if n_clear < 3:
            continue
        best_other = min(run_appearance_cost(cache, pairs, p)[0] for p in protos if p.track_id != tid)
        if (own_c > 4.2 and own_c - best_other > 1.3) or (own_c - best_other > 1.4):
            return True
    return False


def _frames_by_owner(frame_owner: dict[int, int], lo: int, hi: int) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for f, tid in frame_owner.items():
        if lo <= f <= hi:
            out[tid].append(f)
    return out


def _stacked_frames(per_member: dict[int, dict[int, dict]]) -> dict[int, set[int]]:
    by_frame: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for tid, obs_map in per_member.items():
        for f, obs in obs_map.items():
            by_frame[f].append((tid, float(obs["x"]), float(obs["y"])))
    stacked: dict[int, set[int]] = {}
    for f, entries in by_frame.items():
        close: set[int] = set()
        for a in range(len(entries)):
            for b in range(a + 1, len(entries)):
                if math.hypot(entries[a][1] - entries[b][1], entries[a][2] - entries[b][2]) < STACK_DIST_M:
                    close.update((entries[a][0], entries[b][0]))
        if close:
            stacked[f] = close
    return stacked


def _flag_segments(
    cache: list[dict],
    per_member: dict[int, dict[int, dict]],
    owners: dict[int, dict[int, int]],
    protos: list[MemberPrototype],
) -> dict[int, tuple[int, int]]:
    spans: dict[int, tuple[int, int]] = {}
    for seg, frame_owner in owners.items():
        fs = sorted(frame_owner)
        changes = [i for i in range(1, len(fs)) if frame_owner[fs[i]] != frame_owner[fs[i - 1]]]
        if changes:
            spans[seg] = (fs[changes[0] - 1], fs[changes[-1]])
            continue
        if _appearance_suspect(cache, per_member, _frames_by_owner(frame_owner, fs[0], fs[-1]), protos):
            spans[seg] = (fs[0], fs[-1])
    stacked = _stacked_frames(per_member)
    for seg, frame_owner in owners.items():
        hits = [f for f, tid in frame_owner.items() if tid in stacked.get(f, ())]
        if hits:
            lo, hi = min(hits), max(hits)
            cur = spans.get(seg)
            spans[seg] = (min(lo, cur[0]), max(hi, cur[1])) if cur else (lo, hi)
    return spans


def _merge_windows(spans: list[tuple[int, int]], n_frames: int) -> list[tuple[int, int]]:
    padded = sorted((max(0, a - WINDOW_PAD), min(n_frames - 1, b + WINDOW_PAD)) for a, b in spans)
    merged: list[list[int]] = []
    for a, b in padded:
        if merged and a <= merged[-1][1] + MERGE_GAP:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _nearest_xy(frames: list[int], obs_map: dict[int, dict], f: int, reach: int) -> tuple[float, float] | None:
    i = bisect_left(frames, f)
    cands = [frames[j] for j in (i - 1, i) if 0 <= j < len(frames) and abs(frames[j] - f) <= reach]
    if not cands:
        return None
    best = min(cands, key=lambda c: abs(c - f))
    return float(obs_map[best]["x"]), float(obs_map[best]["y"])


def _involved_members(
    per_member: dict[int, dict[int, dict]],
    owners: dict[int, dict[int, int]],
    flagged: set[int],
    ws: int,
    we: int,
) -> list[int]:
    core = {tid for seg in flagged for f, tid in owners[seg].items() if ws <= f <= we}
    if not core:
        return []
    probes = range(ws, we + 1, PROBE_STEP)
    sorted_frames = {tid: sorted(om) for tid, om in per_member.items()}
    core_xy = [
        xy
        for tid in core
        for f in probes
        if (xy := _nearest_xy(sorted_frames[tid], per_member[tid], f, PROBE_REACH)) is not None
    ]
    scored: list[tuple[float, int]] = []
    for tid, obs_map in per_member.items():
        if tid in core:
            continue
        best = INF
        for f in probes:
            xy = _nearest_xy(sorted_frames[tid], obs_map, f, PROBE_REACH)
            if xy is None:
                continue
            for cx, cy in core_xy:
                best = min(best, math.hypot(xy[0] - cx, xy[1] - cy))
        if best <= NEIGHBOR_DIST_M:
            scored.append((best, tid))
    scored.sort()
    return sorted(core) + [tid for _, tid in scored[: max(0, MAX_INVOLVED - len(core))]]


def _side_owners(frame_owner: dict[int, int], ws: int, we: int) -> tuple[int | None, int | None]:
    left = [f for f in frame_owner if f < ws]
    right = [f for f in frame_owner if f > we]
    return (frame_owner[max(left)] if left else None, frame_owner[min(right)] if right else None)


def _stay_owner(frame_owner: dict[int, int], pairs: list[tuple[int, int]]) -> int | None:
    counts: dict[int, int] = defaultdict(int)
    for f, _ in pairs:
        if f in frame_owner:
            counts[frame_owner[f]] += 1
    return max(counts, key=counts.get) if counts else None


def _collect_pieces(
    cache: list[dict],
    per_member: dict[int, dict[int, dict]],
    owners: dict[int, dict[int, int]],
    flagged: set[int],
    ws: int,
    we: int,
) -> tuple[list[Piece], dict[int, list[Piece]]]:
    claimed: dict[int, set[int]] = defaultdict(set)
    for obs_map in per_member.values():
        for f, obs in obs_map.items():
            if ws <= f <= we and obs.get("_det_idx", -1) >= 0:
                claimed[f].add(obs["_det_idx"])

    seg_pairs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for f in range(ws, we + 1):
        fdata = cache[f]
        for di in range(len(fdata["dets"])):
            seg = int(fdata["seg_tids"][di])
            if seg in owners and f in owners[seg] or di not in claimed.get(f, ()):
                seg_pairs[seg].append((f, di))

    variable: list[Piece] = []
    fixed: dict[int, list[Piece]] = defaultdict(list)
    for seg, pairs in seg_pairs.items():
        pairs.sort()
        frame_owner = owners.get(seg, {})
        left, right = _side_owners(frame_owner, ws, we)
        variable.append(Piece(seg, tuple(pairs), left, right, _stay_owner(frame_owner, pairs)))
    variable.sort(key=lambda p: (p.first, p.seg))
    return variable, fixed


def _anchor(obs_map: dict[int, dict], frame: int | None) -> Anchor | None:
    if frame is None:
        return None
    obs = obs_map[frame]
    return Anchor(frame, float(obs["x"]), float(obs["y"]), bool(obs.get("_gap_filled")))


def _anchors(per_member: dict[int, dict[int, dict]], members: list[int], ws: int, we: int):
    left: dict[int, Anchor | None] = {}
    right: dict[int, Anchor | None] = {}
    for tid in members:
        obs_map = per_member[tid]
        before = [f for f in obs_map if f < ws and ws - f <= ANCHOR_REACH_FRAMES]
        after = [f for f in obs_map if f > we and f - we <= ANCHOR_REACH_FRAMES]
        left[tid] = _anchor(obs_map, max(before) if before else None)
        right[tid] = _anchor(obs_map, min(after) if after else None)
    return left, right


def _release_claims(per_member: dict[int, dict[int, dict]], variable: list[Piece]) -> None:
    wanted = {pair for p in variable for pair in p.pairs}
    for obs_map in per_member.values():
        for f in [f for f, obs in obs_map.items() if (f, obs.get("_det_idx", -1)) in wanted]:
            obs_map.pop(f)


def _write_assignment(
    cache: list[dict],
    per_member: dict[int, dict[int, dict]],
    protos: dict[int, MemberPrototype],
    variable: list[Piece],
    chosen: dict[int, tuple[int, Piece]],
) -> int:
    _release_claims(per_member, variable)
    written = 0
    for tid, piece in chosen.values():
        member_id = protos[tid].member_id
        for f, di in piece.pairs:
            fdata = cache[f]
            dx, dy = float(fdata["xy"][di, 0]), float(fdata["xy"][di, 1])
            obs = make_visible_obs(f, tid, member_id, fdata["dets"][di], fdata["guarded"][di], dx, dy, di)
            obs["_recovered"] = True
            per_member[tid][f] = obs
            written += 1
    return written


def resolve_identity_windows(
    cache: list[dict],
    per_member: dict[int, dict[int, dict]],
    prototypes: list[MemberPrototype],
    frame_times: list[float],
) -> dict[str, int]:
    protos_list = sorted(prototypes, key=lambda p: p.track_id)
    protos = {p.track_id: p for p in protos_list}
    members = sorted(protos)
    owners = _owner_map(cache, per_member)
    spans = _flag_segments(cache, per_member, owners, protos_list)
    windows = _merge_windows(list(spans.values()), len(cache))
    stats = {"windows": len(windows), "applied": 0, "skipped_large": 0, "unchanged": 0, "solver_failed": 0, "rewritten_frames": 0}

    for ws, we in windows:
        owners = _owner_map(cache, per_member)
        flagged = {seg for seg, (lo, hi) in spans.items() if hi >= ws and lo <= we and seg in owners}
        variable, fixed = _collect_pieces(cache, per_member, owners, flagged, ws, we)
        if not variable:
            continue
        left, right = _anchors(per_member, members, ws, we)
        scorer = Scorer(cache, frame_times, protos, left, right)
        variable = [p for p in variable if p.stay_owner is not None or scorer.evidence_strength(p) >= 0.5]
        if len(variable) > MAX_VARIABLE_PIECES:
            stats["skipped_large"] += 1
            continue
        chosen = solve_assignment(scorer, variable, fixed, members)
        if chosen is None:
            stats["solver_failed"] += 1
            continue
        if _same_as_current(variable, chosen, owners):
            stats["unchanged"] += 1
            continue
        stats["rewritten_frames"] += _write_assignment(cache, per_member, protos, variable, chosen)
        stats["applied"] += 1

    enforce_frame_exclusivity(per_member)
    return stats


def _same_as_current(
    variable: list[Piece], chosen: dict[int, tuple[int, Piece]], owners: dict[int, dict[int, int]]
) -> bool:
    for pi, p in enumerate(variable):
        for f, _ in p.pairs:
            current = owners.get(p.seg, {}).get(f)
            picked = chosen.get(pi)
            if current is None and picked is not None and (f, _) in set(picked[1].pairs):
                return False
            if current is not None and (picked is None or picked[0] != current or f not in {x for x, _ in picked[1].pairs}):
                return False
    return True
