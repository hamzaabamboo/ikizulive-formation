from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .appearance import MemberPrototype, appearance_distance
from .gap_recovery import MAX_SPEED_MPS, make_visible_obs

INF_COST = 1e9


@dataclass
class MemberState:
    proto: MemberPrototype
    initialized: bool = False
    last_frame: int = -1
    last_x: float = 0.0
    last_y: float = 0.0
    vel_x: float = 0.0
    vel_y: float = 0.0
    last_seg_tid: int = -1



def discover_partial_anchors_in_interval(
    cache: list[dict],
    prototypes: list[MemberPrototype],
    frame_times: list[float],
    fa: int,
    fb: int,
    assign_a: dict[int, int],
    assign_b: dict[int, int],
) -> dict[int, list[tuple[int, int]]]:
    protos = sorted(prototypes, key=lambda p: p.track_id)
    per_tid: dict[int, list[tuple[int, int]]] = {p.track_id: [] for p in protos}
    last_f: dict[int, int] = {tid: fa for tid in per_tid}
    last_xy: dict[int, tuple[float, float]] = {}
    end_xy: dict[int, tuple[float, float]] = {}
    for tid, di in assign_a.items():
        last_xy[tid] = (float(cache[fa]["xy"][di, 0]), float(cache[fa]["xy"][di, 1]))
    for tid, di in assign_b.items():
        end_xy[tid] = (float(cache[fb]["xy"][di, 0]), float(cache[fb]["xy"][di, 1]))

    for fidx in range(fa + 1, fb):
        fdata = cache[fidx]
        dets = fdata["dets"]
        n_d = len(dets)
        if n_d < 2:
            continue
        guarded = fdata["guarded"]
        xy_arr = fdata["xy"]
        f_bib = fdata["bib_lab"]
        f_bval = fdata["bib_valid"]
        f_pants = fdata["pants_lab"]
        f_pval = fdata["pants_valid"]
        f_tw = fdata["torso_width"]
        overlaps = fdata["overlaps"]

        cost = np.full((len(protos), n_d), 100.0, dtype=np.float64)
        for di in range(n_d):
            if not (bool(f_bval[di]) and bool(f_pval[di])) or overlaps[di] >= 0.22:
                continue
            if float(f_tw[di]) < 0.09 * float(guarded[di].exp_h):
                continue
            for mi, pr in enumerate(protos):
                db, dp, _ = appearance_distance(
                    f_bib[di], True, f_pants[di], True, pr,
                    torso_width=float(f_tw[di]), exp_h=float(guarded[di].exp_h),
                )
                cost[mi, di] = 0.25 * db + 0.22 * dp

        ri, ci = linear_sum_assignment(cost)
        for mi, di in zip(ri, ci):
            c_match = float(cost[mi, di])
            if c_match >= 3.4:
                continue
            margin_m = min(float(cost[mj, di]) - c_match for mj in range(len(protos)) if mj != mi)
            margin_d = min((float(cost[mi, dj]) - c_match for dj in range(n_d) if dj != di), default=2.0)
            if margin_m <= 1.6 or margin_d <= 1.4:
                continue
            tid = protos[mi].track_id
            if fidx - last_f[tid] < 20:
                continue
            dx, dy = float(xy_arr[di, 0]), float(xy_arr[di, 1])
            if tid in last_xy:
                dt_l = max(1e-4, frame_times[fidx] - frame_times[last_f[tid]])
                if math.hypot(dx - last_xy[tid][0], dy - last_xy[tid][1]) > MAX_SPEED_MPS * dt_l:
                    continue
            if tid in end_xy:
                dt_r = max(1e-4, frame_times[fb] - frame_times[fidx])
                if math.hypot(end_xy[tid][0] - dx, end_xy[tid][1] - dy) > MAX_SPEED_MPS * dt_r:
                    continue
            per_tid[tid].append((fidx, di))
            last_f[tid] = fidx
            last_xy[tid] = (dx, dy)

    return per_tid


def track_from_seed(
    cache: list[dict],
    tracklet_app: dict[int, tuple[np.ndarray, bool, np.ndarray, bool]],
    frame_indices: list[int],
    prototypes: list[MemberPrototype],
    frame_times: list[float],
    seed_frame: int,
    seed_assign: dict[int, int],
    partial_anchors: dict[int, dict[int, int]] | None = None,
) -> tuple[dict[int, dict[int, dict]], int]:
    states = [MemberState(proto=p) for p in sorted(prototypes, key=lambda item: item.track_id)]
    state_by_tid = {s.proto.track_id: s for s in states}
    obs_out: dict[int, dict[int, dict]] = {s.proto.track_id: {} for s in states}
    gated_rejects = 0
    p_anc = partial_anchors or {}

    seed_data = cache[seed_frame]
    for tid, di in seed_assign.items():
        st = state_by_tid[tid]
        det = seed_data["dets"][di]
        g = seed_data["guarded"][di]
        dx, dy = float(seed_data["xy"][di, 0]), float(seed_data["xy"][di, 1])
        st.initialized = True
        st.last_frame = seed_frame
        st.last_x = dx
        st.last_y = dy
        st.vel_x = 0.0
        st.vel_y = 0.0
        st.last_seg_tid = int(seed_data["seg_tids"][di])
        obs_out[tid][seed_frame] = make_visible_obs(
            seed_frame, tid, st.proto.member_id, det, g, dx, dy, di
        )

    for fidx in frame_indices:
        if fidx == seed_frame:
            continue
        fdata = cache[fidx]
        dets = fdata["dets"]
        if not dets:
            continue
        guarded = fdata["guarded"]
        xy_arr = fdata["xy"]
        overlaps = fdata["overlaps"]
        f_bib = fdata["bib_lab"]
        f_bval = fdata["bib_valid"]
        f_pants = fdata["pants_lab"]
        f_pval = fdata["pants_valid"]
        f_tw = fdata["torso_width"]
        seg_tids = fdata["seg_tids"]
        frame_p_anc = p_anc.get(fidx, {})

        n_m = len(states)
        n_d = len(dets)
        unmatched_cost = 36.0
        cost = np.full((n_m, n_d + n_m), INF_COST, dtype=np.float64)
        for mi in range(n_m):
            cost[mi, n_d + mi] = unmatched_cost

        for mi, st in enumerate(states):
            tid = st.proto.track_id
            pinned_di = frame_p_anc.get(tid)
            for di, det in enumerate(dets):
                if pinned_di is not None and di != pinned_di:
                    continue
                if any(other_tid != tid and other_di == di for other_tid, other_di in frame_p_anc.items()):
                    continue

                dx, dy = float(xy_arr[di, 0]), float(xy_arr[di, 1])
                g = guarded[di]
                seg_tid = int(seg_tids[di])
                d_bib, d_pants, _ = appearance_distance(
                    f_bib[di],
                    bool(f_bval[di]),
                    f_pants[di],
                    bool(f_pval[di]),
                    st.proto,
                    torso_width=float(f_tw[di]),
                    exp_h=float(g.exp_h),
                )

                tb, tb_ok, tp, tp_ok = tracklet_app.get(
                    seg_tid, (f_bib[di], bool(f_bval[di]), f_pants[di], bool(f_pval[di]))
                )
                dt_bib, dt_pants, _ = appearance_distance(
                    tb, tb_ok, tp, tp_ok, st.proto, torso_width=20.0, exp_h=200.0
                )

                bib_ok = bool(f_bval[di]) and float(f_tw[di]) >= 0.09 * float(g.exp_h) and overlaps[di] < 0.25
                same_seg = seg_tid == st.last_seg_tid and st.last_seg_tid >= 0

                if not st.initialized:
                    cost[mi, di] = 0.4 * dt_bib + 0.3 * dt_pants + 12.0
                    continue

                dt_frames = abs(fidx - st.last_frame)
                dt_sec = max(1e-4, abs(frame_times[fidx] - frame_times[st.last_frame]))
                # Allow small raw homography jitter only on 1-frame same-segment continuation;
                # require strict 4.5*elapsed on any gap or tracklet switch.
                d_max = max(MAX_SPEED_MPS * dt_sec, 0.30) if (dt_frames == 1 and same_seg) else MAX_SPEED_MPS * dt_sec
                dist_last = math.hypot(dx - st.last_x, dy - st.last_y)
                if dist_last > d_max:
                    gated_rejects += 1
                    continue

                pred_dt = min(dt_sec, 0.25)
                pred_x = st.last_x + st.vel_x * pred_dt
                pred_y = st.last_y + st.vel_y * pred_dt
                dist_pred = math.hypot(dx - pred_x, dy - pred_y)

                if same_seg and dt_frames <= 3:
                    bib_w = 0.22 if bib_ok else 0.0
                    pants_w = 0.16 if (bool(f_pval[di]) and overlaps[di] < 0.35) else 0.0
                    soft_app = bib_w * d_bib + pants_w * d_pants
                    tid_bonus = -0.30 if dt_frames == 1 else -0.15
                else:
                    eff_bib = 0.5 * d_bib + 0.5 * dt_bib if bib_ok else (dt_bib if tb_ok else 15.0)
                    eff_pants = 0.5 * d_pants + 0.5 * dt_pants if (bool(f_pval[di]) and overlaps[di] < 0.35) else (dt_pants if tp_ok else 12.0)
                    soft_app = 0.95 * eff_bib + 0.85 * eff_pants
                    tid_bonus = -0.15 if same_seg else 0.0

                anchor_bonus = -4.0 if pinned_di == di else 0.0
                gap_penalty = min(4.0, 0.04 * max(0, dt_frames - 1))
                cost[mi, di] = 3.5 * dist_pred + 1.2 * dist_last + soft_app + tid_bonus + gap_penalty + anchor_bonus

        row_ind, col_ind = linear_sum_assignment(cost)
        for mi, di in zip(row_ind, col_ind):
            if di >= n_d or cost[mi, di] >= INF_COST * 0.5:
                continue
            st = states[mi]
            det = dets[di]
            g = guarded[di]
            dx, dy = float(xy_arr[di, 0]), float(xy_arr[di, 1])
            dt_sec = max(1e-4, abs(frame_times[fidx] - frame_times[st.last_frame])) if st.initialized else 1.0
            if st.initialized:
                inst_vx = max(-MAX_SPEED_MPS, min(MAX_SPEED_MPS, (dx - st.last_x) / dt_sec))
                inst_vy = max(-MAX_SPEED_MPS, min(MAX_SPEED_MPS, (dy - st.last_y) / dt_sec))
                st.vel_x = 0.65 * st.vel_x + 0.35 * inst_vx
                st.vel_y = 0.65 * st.vel_y + 0.35 * inst_vy
            else:
                st.initialized = True
                st.vel_x = 0.0
                st.vel_y = 0.0

            st.last_frame = fidx
            st.last_x = dx
            st.last_y = dy
            st.last_seg_tid = int(seg_tids[di])
            obs_out[st.proto.track_id][fidx] = make_visible_obs(
                fidx, st.proto.track_id, st.proto.member_id, det, g, dx, dy, di
            )

    return obs_out, gated_rejects


def feasible_bridge(
    f1: int,
    o1: dict,
    f2: int,
    o2: dict,
    frame_times: list[float],
) -> bool:
    if f2 <= f1:
        return False
    dt = max(1e-4, frame_times[f2] - frame_times[f1])
    dist = math.hypot(o2["x"] - o1["x"], o2["y"] - o1["y"])
    return dist <= MAX_SPEED_MPS * dt


def merge_interval_bidirectional(
    f_start: int,
    f_end: int,
    fwd: dict[int, dict],
    bwd: dict[int, dict],
    frame_times: list[float],
) -> dict[int, dict]:
    common = [
        f
        for f in sorted(set(fwd.keys()) & set(bwd.keys()))
        if fwd[f]["_det_idx"] == bwd[f]["_det_idx"]
    ]
    if common:
        fwd_keys = sorted(fwd.keys())
        bwd_keys = sorted(bwd.keys())
        best_mid = common[len(common) // 2]
        best_score = -INF_COST
        target_mid = 0.5 * (f_start + f_end)
        for mf in common:
            prev_f = max((f for f in fwd_keys if f < mf), default=None)
            next_f = min((f for f in bwd_keys if f > mf), default=None)
            cont_pen = 0.0
            if prev_f is not None:
                dt_l = max(1e-4, frame_times[mf] - frame_times[prev_f])
                spd_l = math.hypot(fwd[mf]["x"] - fwd[prev_f]["x"], fwd[mf]["y"] - fwd[prev_f]["y"]) / dt_l
                if (mf - prev_f) > 1 and spd_l > MAX_SPEED_MPS:
                    continue
                cont_pen += spd_l
            if next_f is not None:
                dt_r = max(1e-4, frame_times[next_f] - frame_times[mf])
                spd_r = math.hypot(bwd[next_f]["x"] - bwd[mf]["x"], bwd[next_f]["y"] - bwd[mf]["y"]) / dt_r
                if (next_f - mf) > 1 and spd_r > MAX_SPEED_MPS:
                    continue
                cont_pen += spd_r
            cnt = sum(1 for f in fwd_keys if f <= mf) + sum(1 for f in bwd_keys if f > mf)
            score = float(cnt) - 0.5 * cont_pen - 0.001 * abs(mf - target_mid)
            if score > best_score:
                best_score = score
                best_mid = mf
        if best_score > -INF_COST * 0.5:
            merged = {f: obs for f, obs in fwd.items() if f <= best_mid}
            for f, obs in bwd.items():
                if f > best_mid:
                    merged[f] = obs
            return merged

    fwd_frames = sorted(fwd.keys())
    bwd_frames = sorted(bwd.keys())
    best_pair: tuple[int, int] | None = None
    best_score = -INF_COST
    for i1, f1 in enumerate(fwd_frames):
        idx = bisect_right(bwd_frames, f1)
        for i2 in range(idx, len(bwd_frames)):
            f2 = bwd_frames[i2]
            if not feasible_bridge(f1, fwd[f1], f2, bwd[f2], frame_times):
                continue
            dt = max(1e-4, frame_times[f2] - frame_times[f1])
            dist = math.hypot(bwd[f2]["x"] - fwd[f1]["x"], bwd[f2]["y"] - fwd[f1]["y"])
            spd = dist / dt
            count = (i1 + 1) + (len(bwd_frames) - i2)
            score = float(count) - 0.8 * spd - 0.3 * dist - 0.01 * (f2 - f1)
            if score > best_score:
                best_score = score
                best_pair = (f1, f2)

    if best_pair is not None:
        f1, f2 = best_pair
        merged = {f: obs for f, obs in fwd.items() if f <= f1}
        for f, obs in bwd.items():
            if f >= f2:
                merged[f] = obs
        return merged

    # Impossible bridge between fwd and bwd: keep only anchors so gap_recovery can resolve cleanly.
    merged = {}
    if f_start in fwd:
        merged[f_start] = fwd[f_start]
    if f_end in bwd:
        merged[f_end] = bwd[f_end]
    return merged
