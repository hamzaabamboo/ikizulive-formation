from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .appearance import MemberPrototype, appearance_distance

INF_COST = 1e9
MAX_SPEED_MPS = 4.5


def make_visible_obs(
    fidx: int, tid: int, member_id: str, det: dict, g, dx: float, dy: float, det_idx: int
) -> dict:
    return {
        "frame_idx": fidx,
        "track_id": tid,
        "member_id": member_id,
        "x": dx,
        "y": dy,
        "z": 0.0,
        "is_airborne": False,
        "raw_x": dx,
        "raw_y": dy,
        "occluded": False,
        "visible": True,
        "partial": bool(g.partial),
        "anchor": g.anchor,
        "heading": float(det.get("heading", 0.0)),
        "bbox": tuple(float(v) for v in det["bbox"]),
        "foot_uv": (float(g.foot_u), float(g.foot_v)),
        "keypoints": g.keypoints,
        "confidence": float(det["confidence"]),
        "exp_h": float(g.exp_h),
        "_det_idx": det_idx,
        "_observed": True,
    }


def enforce_frame_exclusivity(per_member: dict[int, dict[int, dict]]) -> None:
    by_frame: dict[int, list[tuple[int, int]]] = {}
    for tid, obs_map in per_member.items():
        for fidx, obs in obs_map.items():
            di = obs.get("_det_idx", -1)
            if di >= 0:
                by_frame.setdefault(fidx, []).append((tid, di))

    for fidx, entries in by_frame.items():
        by_det: dict[int, list[int]] = {}
        for tid, di in entries:
            by_det.setdefault(di, []).append(tid)
        for di, tids in by_det.items():
            if len(tids) <= 1:
                continue
            best_tid = tids[0]
            best_dist = INF_COST
            for tid in tids:
                obs = per_member[tid][fidx]
                neighbors = [
                    per_member[tid][nf]
                    for nf in (fidx - 1, fidx + 1)
                    if nf in per_member[tid]
                ]
                if neighbors:
                    d = sum(math.hypot(obs["x"] - nb["x"], obs["y"] - nb["y"]) for nb in neighbors) / len(neighbors)
                else:
                    d = 10.0
                if d < best_dist:
                    best_dist = d
                    best_tid = tid
            for tid in tids:
                if tid != best_tid:
                    per_member[tid].pop(fidx, None)


def _step_ok(
    fa: int,
    xa: float,
    ya: float,
    fb: int,
    xb: float,
    yb: float,
    frame_times: list[float],
) -> bool:
    if fa == fb:
        return True
    dt = abs(frame_times[fb] - frame_times[fa])
    if dt <= 1e-6:
        return True
    dist = math.hypot(xb - xa, yb - ya)
    return dist <= MAX_SPEED_MPS * dt


def _collect_gaps(per_member: dict[int, dict[int, dict]]) -> dict[int, list[tuple[int, int]]]:
    gaps: dict[int, list[tuple[int, int]]] = {}
    for tid, obs_map in per_member.items():
        fs = sorted(obs_map.keys())
        tid_gaps: list[tuple[int, int]] = []
        for fa, fb in zip(fs[:-1], fs[1:]):
            if fb - fa > 1:
                tid_gaps.append((fa, fb))
        gaps[tid] = tid_gaps
    return gaps


def _claimed_by_frame(per_member: dict[int, dict[int, dict]], n_frames: int) -> list[set[int]]:
    claimed: list[set[int]] = [set() for _ in range(n_frames)]
    for obs_map in per_member.values():
        for fidx, obs in obs_map.items():
            di = obs.get("_det_idx", -1)
            if 0 <= fidx < n_frames and di >= 0:
                claimed[fidx].add(di)
    return claimed


def _seed_partial_anchors(
    cache: list[dict],
    per_member: dict[int, dict[int, dict]],
    prototypes: list[MemberPrototype],
    frame_times: list[float],
) -> int:
    protos = sorted(prototypes, key=lambda p: p.track_id)
    gaps_by_tid = _collect_gaps(per_member)
    claimed = _claimed_by_frame(per_member, len(cache))

    gap_lookup: dict[int, dict[int, tuple[int, int]]] = {}
    for tid, g_list in gaps_by_tid.items():
        if not g_list:
            continue
        gap_lookup[tid] = {
            f: (fa, fb) for fa, fb in g_list if fb - fa >= 20 for f in range(fa + 1, fb)
        }

    seeded = 0
    last_seed_by_tid: dict[int, int] = {}
    for fidx, fdata in enumerate(cache):
        dets = fdata["dets"]
        n_d = len(dets)
        if n_d < 2 or not bool(np.all(fdata["bib_valid"]) and np.all(fdata["pants_valid"])):
            continue
        guarded, xy_arr = fdata["guarded"], fdata["xy"]
        f_bib, f_bval, f_pants, f_pval, f_tw = (
            fdata["bib_lab"], fdata["bib_valid"], fdata["pants_lab"], fdata["pants_valid"], fdata["torso_width"]
        )

        cost = np.zeros((len(protos), n_d), dtype=np.float64)
        for mi, pr in enumerate(protos):
            for di in range(n_d):
                db, dp, _ = appearance_distance(
                    f_bib[di], bool(f_bval[di]), f_pants[di], bool(f_pval[di]),
                    pr, torso_width=float(f_tw[di]), exp_h=float(guarded[di].exp_h),
                )
                cost[mi, di] = 0.25 * db + 0.22 * dp

        ri, ci = linear_sum_assignment(cost)
        for mi, di in zip(ri, ci):
            if di in claimed[fidx]:
                continue
            pr = protos[mi]
            tid = pr.track_id
            if fidx in per_member[tid] or (tid in last_seed_by_tid and fidx - last_seed_by_tid[tid] < 35):
                continue
            gap = gap_lookup.get(tid, {}).get(fidx)
            if gap is None:
                continue
            c_match = float(cost[mi, di])
            if c_match >= 3.6:
                continue
            margin_m = min(float(cost[mj, di]) - c_match for mj in range(len(protos)) if mj != mi)
            margin_d = min(float(cost[mi, dj]) - c_match for dj in range(n_d) if dj != di)
            if margin_m <= 1.6 or margin_d <= 1.4:
                continue

            fa, fb = gap
            obs_a, obs_b = per_member[tid][fa], per_member[tid][fb]
            dx, dy = float(xy_arr[di, 0]), float(xy_arr[di, 1])
            if not _step_ok(fa, obs_a["x"], obs_a["y"], fidx, dx, dy, frame_times):
                continue
            if not _step_ok(fidx, dx, dy, fb, obs_b["x"], obs_b["y"], frame_times):
                continue

            obs = make_visible_obs(fidx, tid, pr.member_id, dets[di], guarded[di], dx, dy, di)
            obs["_recovered"] = True
            per_member[tid][fidx] = obs
            claimed[fidx].add(di)
            last_seed_by_tid[tid] = fidx
            seeded += 1
    return seeded


def _pair_app_cost(
    fdata: dict,
    di: int,
    proto: MemberPrototype,
    tracklet_app: dict[int, tuple[np.ndarray, bool, np.ndarray, bool]],
    same_seg_tid: bool,
    dt_cur: int,
) -> float:
    g = fdata["guarded"][di]
    overlaps = fdata["overlaps"]
    f_bib = fdata["bib_lab"]
    f_bval = fdata["bib_valid"]
    f_pants = fdata["pants_lab"]
    f_pval = fdata["pants_valid"]
    f_tw = fdata["torso_width"]
    seg_tid = int(fdata["seg_tids"][di])

    d_bib, d_pants, _ = appearance_distance(
        f_bib[di], bool(f_bval[di]), f_pants[di], bool(f_pval[di]),
        proto, torso_width=float(f_tw[di]), exp_h=float(g.exp_h),
    )
    tb, tb_ok, tp, tp_ok = tracklet_app.get(
        seg_tid, (f_bib[di], bool(f_bval[di]), f_pants[di], bool(f_pval[di]))
    )
    dt_bib, dt_pants, _ = appearance_distance(
        tb, tb_ok, tp, tp_ok, proto, torso_width=20.0, exp_h=200.0
    )

    bib_ok = bool(f_bval[di]) and float(f_tw[di]) >= 0.09 * float(g.exp_h) and overlaps[di] < 0.25
    pants_ok = bool(f_pval[di]) and overlaps[di] < 0.35
    if same_seg_tid and dt_cur <= 3:
        bw = 0.22 if bib_ok else 0.0
        pw = 0.16 if pants_ok else 0.0
        return bw * min(d_bib, 25.0) + pw * min(d_pants, 20.0) - 0.35
    eff_bib = 0.5 * d_bib + 0.5 * dt_bib if bib_ok else (dt_bib if tb_ok else 14.0)
    eff_pants = 0.5 * d_pants + 0.5 * dt_pants if pants_ok else (dt_pants if tp_ok else 11.0)
    return 0.24 * min(eff_bib, 25.0) + 0.20 * min(eff_pants, 20.0) + (-0.15 if same_seg_tid else 0.0)


def _sweep_gaps(
    cache: list[dict],
    tracklet_app: dict[int, tuple[np.ndarray, bool, np.ndarray, bool]],
    per_member: dict[int, dict[int, dict]],
    gaps_by_tid: dict[int, list[tuple[int, int]]],
    base_claimed: list[set[int]],
    protos_by_tid: dict[int, MemberPrototype],
    frame_times: list[float],
    forward: bool,
) -> dict[int, dict[int, dict[int, dict]]]:
    n_frames = len(cache)
    tids = sorted(protos_by_tid.keys())
    recovered: dict[int, dict[int, dict[int, dict]]] = {
        tid: {gi: {} for gi in range(len(gaps_by_tid[tid]))} for tid in tids
    }

    active_by_frame: dict[int, list[tuple[int, int]]] = {}
    for tid in tids:
        for gi, (fa, fb) in enumerate(gaps_by_tid[tid]):
            for f in range(fa + 1, fb):
                active_by_frame.setdefault(f, []).append((tid, gi))

    cur_state: dict[tuple[int, int], tuple[int, float, float, int]] = {}
    for tid in tids:
        for gi, (fa, fb) in enumerate(gaps_by_tid[tid]):
            anchor_f = fa if forward else fb
            obs = per_member[tid][anchor_f]
            di = obs.get("_det_idx", -1)
            seg_tid = int(cache[anchor_f]["seg_tids"][di]) if di >= 0 else -1
            cur_state[(tid, gi)] = (anchor_f, float(obs["x"]), float(obs["y"]), seg_tid)

    sweep_claimed = [set(s) for s in base_claimed]
    frame_order = range(n_frames) if forward else range(n_frames - 1, -1, -1)
    unmatched_cost = 18.0

    for fidx in frame_order:
        entries = active_by_frame.get(fidx)
        if not entries:
            continue
        fdata = cache[fidx]
        dets = fdata["dets"]
        if not dets:
            continue
        unclaimed = [di for di in range(len(dets)) if di not in sweep_claimed[fidx]]
        if not unclaimed:
            continue

        n_m = len(entries)
        n_d = len(unclaimed)
        cost = np.full((n_m, n_d + n_m), INF_COST, dtype=np.float64)
        for mi in range(n_m):
            cost[mi, n_d + mi] = unmatched_cost

        xy_arr = fdata["xy"]
        guarded = fdata["guarded"]
        seg_tids = fdata["seg_tids"]

        for mi, (tid, gi) in enumerate(entries):
            fa, fb = gaps_by_tid[tid][gi]
            obs_a = per_member[tid][fa]
            obs_b = per_member[tid][fb]
            cur_f, cur_x, cur_y, cur_seg_tid = cur_state[(tid, gi)]
            dt_cur = abs(fidx - cur_f)

            end_f = fb if forward else fa
            end_obs = obs_b if forward else obs_a
            end_x, end_y = float(end_obs["x"]), float(end_obs["y"])

            start_f = fa if forward else fb
            start_obs = obs_a if forward else obs_b
            start_x, start_y = float(start_obs["x"]), float(start_obs["y"])

            t_span = abs(frame_times[end_f] - frame_times[cur_f])
            t_cur_step = abs(frame_times[fidx] - frame_times[cur_f])
            alpha = t_cur_step / max(1e-6, t_span)
            x_est = cur_x + alpha * (end_x - cur_x)
            y_est = cur_y + alpha * (end_y - cur_y)

            for ui, di in enumerate(unclaimed):
                dx, dy = float(xy_arr[di, 0]), float(xy_arr[di, 1])
                seg_tid = int(seg_tids[di])
                same_seg = seg_tid == cur_seg_tid and cur_seg_tid >= 0
                if not _step_ok(cur_f, cur_x, cur_y, fidx, dx, dy, frame_times):
                    continue
                if not _step_ok(fidx, dx, dy, end_f, end_x, end_y, frame_times):
                    continue
                if not _step_ok(start_f, start_x, start_y, fidx, dx, dy, frame_times):
                    continue

                dist_cur = math.hypot(dx - cur_x, dy - cur_y)
                dist_corr = math.hypot(dx - x_est, dy - y_est)
                app_c = _pair_app_cost(fdata, di, protos_by_tid[tid], tracklet_app, same_seg, dt_cur)
                cost[mi, ui] = 2.6 * dist_cur + 1.2 * dist_corr + app_c

        ri, ci = linear_sum_assignment(cost)
        for mi, ui in zip(ri, ci):
            if ui >= n_d or cost[mi, ui] >= unmatched_cost:
                continue
            tid, gi = entries[mi]
            di = unclaimed[ui]
            dx, dy = float(xy_arr[di, 0]), float(xy_arr[di, 1])
            pr = protos_by_tid[tid]
            obs = make_visible_obs(fidx, tid, pr.member_id, dets[di], guarded[di], dx, dy, di)
            recovered[tid][gi][fidx] = obs
            cur_state[(tid, gi)] = (fidx, dx, dy, int(seg_tids[di]))
            sweep_claimed[fidx].add(di)

    return recovered


def _merge_gap_pair(
    fa: int,
    obs_a: dict,
    fb: int,
    obs_b: dict,
    fwd_map: dict[int, dict],
    bwd_map: dict[int, dict],
    frame_times: list[float],
) -> dict[int, dict]:
    if not fwd_map and not bwd_map:
        return {}

    common = [
        f
        for f in sorted(set(fwd_map.keys()) & set(bwd_map.keys()))
        if fwd_map[f]["_det_idx"] == bwd_map[f]["_det_idx"]
    ]
    if common:
        fwd_keys = [fa] + sorted(fwd_map.keys())
        bwd_keys = sorted(bwd_map.keys()) + [fb]
        best_mid = common[0]
        best_score = -INF_COST
        for mf in common:
            prev_f = max(f for f in fwd_keys if f < mf)
            next_f = min(f for f in bwd_keys if f > mf)
            o_prev = obs_a if prev_f == fa else fwd_map[prev_f]
            o_mid = fwd_map[mf]
            o_next = obs_b if next_f == fb else bwd_map[next_f]
            if not _step_ok(prev_f, o_prev["x"], o_prev["y"], mf, o_mid["x"], o_mid["y"], frame_times):
                continue
            if not _step_ok(mf, o_mid["x"], o_mid["y"], next_f, o_next["x"], o_next["y"], frame_times):
                continue
            d_left = math.hypot(o_mid["x"] - o_prev["x"], o_mid["y"] - o_prev["y"]) / max(1e-4, frame_times[mf] - frame_times[prev_f])
            d_right = math.hypot(o_next["x"] - o_mid["x"], o_next["y"] - o_mid["y"]) / max(1e-4, frame_times[next_f] - frame_times[mf])
            cnt = sum(1 for f in fwd_map if f <= mf) + sum(1 for f in bwd_map if f > mf)
            score = float(cnt) - 0.4 * (d_left + d_right)
            if score > best_score:
                best_score = score
                best_mid = mf
        if best_score > -INF_COST * 0.5:
            merged = {f: obs for f, obs in fwd_map.items() if f <= best_mid}
            for f, obs in bwd_map.items():
                if f > best_mid:
                    merged[f] = obs
            return merged

    fwd_fs = [fa] + sorted(fwd_map.keys())
    bwd_fs = sorted(bwd_map.keys()) + [fb]
    best_pair: tuple[int, int] | None = None
    best_score = -INF_COST
    for i1, f1 in enumerate(fwd_fs):
        o1 = obs_a if f1 == fa else fwd_map[f1]
        for i2, f2 in enumerate(bwd_fs):
            if f2 <= f1:
                continue
            o2 = obs_b if f2 == fb else bwd_map[f2]
            if not _step_ok(f1, o1["x"], o1["y"], f2, o2["x"], o2["y"], frame_times):
                continue
            dt = max(1e-4, frame_times[f2] - frame_times[f1])
            dist = math.hypot(o2["x"] - o1["x"], o2["y"] - o1["y"])
            spd = dist / dt
            count = i1 + (len(bwd_fs) - 1 - i2)
            score = float(count) - 0.5 * spd - 0.2 * dist
            if score > best_score:
                best_score = score
                best_pair = (f1, f2)

    if best_pair is not None:
        f1, f2 = best_pair
        merged = {f: obs for f, obs in fwd_map.items() if f <= f1}
        for f, obs in bwd_map.items():
            if f >= f2:
                merged[f] = obs
        return merged

    return {}


def _prune_step_violations(per_member: dict[int, dict[int, dict]], frame_times: list[float]) -> None:
    for tid, obs_map in per_member.items():
        changed = True
        while changed:
            changed = False
            fs = sorted(obs_map.keys())
            for i in range(len(fs) - 1):
                f1, f2 = fs[i], fs[i + 1]
                o1, o2 = obs_map[f1], obs_map[f2]
                if not _step_ok(f1, o1["x"], o1["y"], f2, o2["x"], o2["y"], frame_times):
                    if o1.get("_recovered") and not o2.get("_recovered"):
                        obs_map.pop(f1, None)
                    elif o2.get("_recovered") and not o1.get("_recovered"):
                        obs_map.pop(f2, None)
                    elif o2.get("_recovered"):
                        obs_map.pop(f2, None)
                    elif o1.get("_recovered"):
                        obs_map.pop(f1, None)
                    else:
                        continue
                    changed = True
                    break


def _recover_boundary_gaps(
    cache: list[dict],
    tracklet_app: dict[int, tuple[np.ndarray, bool, np.ndarray, bool]],
    per_member: dict[int, dict[int, dict]],
    prototypes: list[MemberPrototype],
    frame_times: list[float],
    active_start: int,
    active_end: int,
) -> int:
    protos = sorted(prototypes, key=lambda p: p.track_id)
    protos_by_tid = {p.track_id: p for p in protos}
    claimed = _claimed_by_frame(per_member, len(cache))
    added = 0

    for tid in sorted(per_member.keys()):
        obs_map = per_member[tid]
        if not obs_map:
            continue
        pr = protos_by_tid[tid]

        # Sweep backward from first_obs down to active_start
        first_f = min(obs_map.keys())
        if first_f > active_start:
            cur_f = first_f
            cur_obs = obs_map[first_f]
            cur_x, cur_y = float(cur_obs["x"]), float(cur_obs["y"])
            di0 = cur_obs.get("_det_idx", -1)
            cur_seg = int(cache[first_f]["seg_tids"][di0]) if di0 >= 0 else -1
            for fidx in range(first_f - 1, active_start - 1, -1):
                fdata = cache[fidx]
                dets = fdata["dets"]
                if not dets:
                    continue
                xy_arr = fdata["xy"]
                guarded = fdata["guarded"]
                seg_tids = fdata["seg_tids"]
                best_di = -1
                best_score = INF_COST
                for di in range(len(dets)):
                    if di in claimed[fidx]:
                        continue
                    dx, dy = float(xy_arr[di, 0]), float(xy_arr[di, 1])
                    if not _step_ok(fidx, dx, dy, cur_f, cur_x, cur_y, frame_times):
                        continue
                    seg_tid = int(seg_tids[di])
                    same_seg = seg_tid == cur_seg and cur_seg >= 0
                    app_c = _pair_app_cost(fdata, di, pr, tracklet_app, same_seg, cur_f - fidx)
                    # Require strong appearance evidence when stepping into unanchored leading span
                    other_best = min(
                        (
                            _pair_app_cost(fdata, di, op, tracklet_app, False, cur_f - fidx)
                            for op in protos
                            if op.track_id != tid
                        ),
                        default=10.0,
                    )
                    if not same_seg and (app_c > 3.2 or (other_best - app_c) < 0.8):
                        continue
                    if same_seg and app_c > 4.5:
                        continue
                    dist = math.hypot(dx - cur_x, dy - cur_y)
                    score = 2.0 * dist + app_c
                    if score < best_score:
                        best_score = score
                        best_di = di
                if best_di >= 0:
                    dx, dy = float(xy_arr[best_di, 0]), float(xy_arr[best_di, 1])
                    obs = make_visible_obs(fidx, tid, pr.member_id, dets[best_di], guarded[best_di], dx, dy, best_di)
                    obs["_recovered"] = True
                    obs_map[fidx] = obs
                    claimed[fidx].add(best_di)
                    cur_f, cur_x, cur_y = fidx, dx, dy
                    cur_seg = int(seg_tids[best_di])
                    added += 1

        # Sweep forward from last_obs up to active_end
        last_f = max(obs_map.keys())
        if last_f < active_end:
            cur_f = last_f
            cur_obs = obs_map[last_f]
            cur_x, cur_y = float(cur_obs["x"]), float(cur_obs["y"])
            di0 = cur_obs.get("_det_idx", -1)
            cur_seg = int(cache[last_f]["seg_tids"][di0]) if di0 >= 0 else -1
            for fidx in range(last_f + 1, active_end + 1):
                fdata = cache[fidx]
                dets = fdata["dets"]
                if not dets:
                    continue
                xy_arr = fdata["xy"]
                guarded = fdata["guarded"]
                seg_tids = fdata["seg_tids"]
                best_di = -1
                best_score = INF_COST
                for di in range(len(dets)):
                    if di in claimed[fidx]:
                        continue
                    dx, dy = float(xy_arr[di, 0]), float(xy_arr[di, 1])
                    if not _step_ok(cur_f, cur_x, cur_y, fidx, dx, dy, frame_times):
                        continue
                    seg_tid = int(seg_tids[di])
                    same_seg = seg_tid == cur_seg and cur_seg >= 0
                    app_c = _pair_app_cost(fdata, di, pr, tracklet_app, same_seg, fidx - cur_f)
                    other_best = min(
                        (
                            _pair_app_cost(fdata, di, op, tracklet_app, False, fidx - cur_f)
                            for op in protos
                            if op.track_id != tid
                        ),
                        default=10.0,
                    )
                    if not same_seg and (app_c > 3.2 or (other_best - app_c) < 0.8):
                        continue
                    if same_seg and app_c > 4.5:
                        continue
                    dist = math.hypot(dx - cur_x, dy - cur_y)
                    score = 2.0 * dist + app_c
                    if score < best_score:
                        best_score = score
                        best_di = di
                if best_di >= 0:
                    dx, dy = float(xy_arr[best_di, 0]), float(xy_arr[best_di, 1])
                    obs = make_visible_obs(fidx, tid, pr.member_id, dets[best_di], guarded[best_di], dx, dy, best_di)
                    obs["_recovered"] = True
                    obs_map[fidx] = obs
                    claimed[fidx].add(best_di)
                    cur_f, cur_x, cur_y = fidx, dx, dy
                    cur_seg = int(seg_tids[best_di])
                    added += 1

    enforce_frame_exclusivity(per_member)
    _prune_step_violations(per_member, frame_times)
    return added


def recover_missing_gaps(
    cache: list[dict],
    tracklet_app: dict[int, tuple[np.ndarray, bool, np.ndarray, bool]],
    per_member: dict[int, dict[int, dict]],
    prototypes: list[MemberPrototype],
    frame_times: list[float],
    active_range: tuple[int, int] | None = None,
) -> int:
    protos_by_tid = {p.track_id: p for p in prototypes}
    n_frames = len(cache)
    total_recovered = 0

    for _ in range(2):
        seeded = _seed_partial_anchors(cache, per_member, prototypes, frame_times)
        total_recovered += seeded
        gaps_by_tid = _collect_gaps(per_member)
        base_claimed = _claimed_by_frame(per_member, n_frames)

        fwd_rec = _sweep_gaps(
            cache, tracklet_app, per_member, gaps_by_tid, base_claimed, protos_by_tid, frame_times, forward=True
        )
        bwd_rec = _sweep_gaps(
            cache, tracklet_app, per_member, gaps_by_tid, base_claimed, protos_by_tid, frame_times, forward=False
        )

        added_pass = 0
        for tid, g_list in gaps_by_tid.items():
            for gi, (fa, fb) in enumerate(g_list):
                merged = _merge_gap_pair(
                    fa, per_member[tid][fa], fb, per_member[tid][fb],
                    fwd_rec[tid][gi], bwd_rec[tid][gi], frame_times,
                )
                for f, obs in merged.items():
                    if f not in per_member[tid]:
                        obs["_recovered"] = True
                        per_member[tid][f] = obs
                        added_pass += 1

        enforce_frame_exclusivity(per_member)
        _prune_step_violations(per_member, frame_times)
        total_recovered += added_pass
        if seeded == 0 and added_pass == 0:
            break

    if active_range is not None:
        total_recovered += _recover_boundary_gaps(
            cache, tracklet_app, per_member, prototypes, frame_times, active_range[0], active_range[1]
        )

    return total_recovered
