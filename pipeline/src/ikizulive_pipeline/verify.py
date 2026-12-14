from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .height_guard import LIMB_SEGMENTS, TORSO_SEGMENTS, HeightModel, expected_height_px
from shared.schema.formation import FormationDocument, FrameData

MAX_SPEED_MPS = 4.5


def _infer_active_range(doc: FormationDocument) -> tuple[int, int]:
    vis_fs = [f.frame_idx for f in doc.frames if any(d.visible for d in f.dancers)]
    if not vis_fs:
        return (0, -1)
    return (min(vis_fs), max(vis_fs))


def compute_trajectory_metrics(
    doc: FormationDocument,
    active_range: tuple[int, int] | None = None,
    height_model: HeightModel | None = None,
) -> dict:
    total_frames = len(doc.frames)
    a_start, a_end = active_range if active_range is not None else _infer_active_range(doc)
    per_member_frames: dict[int, list[tuple[int, float, float, float, float, bool]]] = {}
    all_xs: list[float] = []
    all_ys: list[float] = []
    obs_disps: list[float] = []
    airborne_frames = 0
    peak_z = 0.0
    visible_total = 0
    partial_total = 0
    bad_limbs = 0
    active_visible_counts: list[int] = []
    observed_active = 0
    occluded_active = 0
    duplicate_track_frames = 0
    duplicate_member_frames = 0
    pose3d_missing_observed = 0
    pose3d_bad_ground = 0
    synthetic_observed_violations = 0
    vis_by_tid: dict[int, list[bool]] = {}

    for frame in doc.frames:
        f_vis = 0
        tids_seen: set[int] = set()
        mids_seen: set[str] = set()
        dup_tid = False
        dup_mid = False
        vis_in_frame: set[int] = set()
        in_active = a_start <= frame.frame_idx <= a_end

        for d in frame.dancers:
            if not d.visible:
                continue
            f_vis += 1
            visible_total += 1
            vis_in_frame.add(d.track_id)
            if d.track_id in tids_seen:
                dup_tid = True
            tids_seen.add(d.track_id)
            if d.member_id:
                if d.member_id in mids_seen:
                    dup_mid = True
                mids_seen.add(d.member_id)

            if d.occluded:
                if d.pose_3d is not None or d.confidence > 0.0 or any(k[2] > 0.05 for k in d.keypoints):
                    synthetic_observed_violations += 1
            else:
                obs_disps.append(math.hypot(d.x - d.raw_x, d.y - d.raw_y))

            if in_active:
                if d.occluded:
                    occluded_active += 1
                else:
                    observed_active += 1
                    if d.pose_3d is not None and len(d.pose_3d) == 17:
                        min_lower_y = min(d.pose_3d[idx][1] for idx in range(7))
                        if min_lower_y < 0.035:
                            pose3d_bad_ground += 1
                    elif d.pose_3d is None:
                        pose3d_missing_observed += 1

            if d.partial:
                partial_total += 1
            per_member_frames.setdefault(d.track_id, []).append(
                (frame.frame_idx, frame.t, d.x, d.y, d.z, bool(d.occluded))
            )
            all_xs.append(d.x)
            all_ys.append(d.y)
            if d.is_airborne:
                airborne_frames += 1
            if d.z > peak_z:
                peak_z = d.z

            kpts = d.keypoints
            l_sh, r_sh = kpts[5], kpts[6]
            l_hp, r_hp = kpts[11], kpts[12]
            sh_pts = [p[1] for p in (l_sh, r_sh) if p[2] >= 0.30]
            hp_pts = [p[1] for p in (l_hp, r_hp) if p[2] >= 0.30]
            if height_model is not None and sh_pts:
                sh_v = sum(sh_pts) / len(sh_pts)
                hip_v = (sum(hp_pts) / len(hp_pts)) if hp_pts else None
                eh = expected_height_px(sh_v, hip_v, height_model)
            elif len(sh_pts) == 2 and len(hp_pts) == 2:
                th = (sum(hp_pts) / 2.0) - (sum(sh_pts) / 2.0)
                eh = max(80.0, min(420.0, 2.29 * th + 14.0)) if th >= 25.0 else 220.0
            else:
                eh = 220.0
            for a, b in LIMB_SEGMENTS:
                if kpts[a][2] >= 0.25 and kpts[b][2] >= 0.25:
                    if math.hypot(kpts[a][0] - kpts[b][0], kpts[a][1] - kpts[b][1]) > 0.52 * eh:
                        bad_limbs += 1
            for a, b in TORSO_SEGMENTS:
                if kpts[a][2] >= 0.25 and kpts[b][2] >= 0.25:
                    if math.hypot(kpts[a][0] - kpts[b][0], kpts[a][1] - kpts[b][1]) > 0.72 * eh:
                        bad_limbs += 1

        for m in doc.roster:
            vis_by_tid.setdefault(m.number, []).append(m.number in vis_in_frame)
        if dup_tid:
            duplicate_track_frames += 1
        if dup_mid:
            duplicate_member_frames += 1
        if in_active:
            active_visible_counts.append(f_vis)

    short_dropouts = 0
    isolated_blips = 0
    for flags in vis_by_tid.values():
        n = len(flags)
        i = 0
        while i < n:
            if flags[i]:
                j = i
                while j + 1 < n and flags[j + 1]:
                    j += 1
                run_len = j - i + 1
                if run_len <= 3 and i >= 8 and (n - 1 - j) >= 8:
                    if all(not flags[k] for k in range(i - 8, i)) and all(not flags[k] for k in range(j + 1, j + 9)):
                        isolated_blips += 1
                i = j + 1
            else:
                j = i
                while j + 1 < n and not flags[j + 1]:
                    j += 1
                if i > 0 and j < n - 1 and 1 <= (j - i + 1) <= 15:
                    short_dropouts += 1
                i = j + 1

    steps_m: list[float] = []
    speeds_mps: list[float] = []
    teleports: list[dict] = []
    occluded_spans: list[tuple[int, float, int, int, int]] = []
    member_coverage: dict[str, dict] = {}

    roster_by_num = {m.number: m.id for m in doc.roster}
    for tid in sorted(per_member_frames.keys()):
        pts = sorted(per_member_frames[tid], key=lambda item: item[0])
        mid = roster_by_num.get(tid, str(tid))
        obs_cnt = sum(1 for p in pts if not p[5])
        member_coverage[mid] = {
            "track_id": tid,
            "visible_frames": len(pts),
            "observed_frames": obs_cnt,
            "visible_pct": round(100.0 * len(pts) / max(1, total_frames), 2),
        }
        i = 0
        while i < len(pts):
            if pts[i][5]:
                j = i
                while j + 1 < len(pts) and pts[j + 1][5]:
                    j += 1
                occluded_spans.append(
                    (j - i + 1, round(pts[j][1] - pts[i][1], 3), tid, pts[i][0], pts[j][0])
                )
                i = j + 1
            else:
                i += 1

        for a, b in zip(pts[:-1], pts[1:]):
            dt = b[1] - a[1]
            if dt <= 1e-6:
                continue
            dist = math.hypot(b[2] - a[2], b[3] - a[3])
            spd = dist / dt
            if b[0] - a[0] == 1:
                steps_m.append(dist)
            speeds_mps.append(spd)
            if spd > MAX_SPEED_MPS + 1e-6:
                teleports.append(
                    {
                        "member_id": mid,
                        "track_id": tid,
                        "frame_a": a[0],
                        "frame_b": b[0],
                        "dt": round(dt, 4),
                        "step_m": round(dist, 4),
                        "speed_mps": round(spd, 3),
                    }
                )

    occluded_spans.sort(reverse=True)
    x_arr = np.array(all_xs, dtype=np.float64) if all_xs else np.zeros(1)
    y_arr = np.array(all_ys, dtype=np.float64) if all_ys else np.zeros(1)
    disp_arr = np.array(obs_disps, dtype=np.float64) if obs_disps else np.zeros(1)
    active_slots = max(1, observed_active + occluded_active)
    return {
        "frames": total_frames,
        "active_start": a_start,
        "active_end": a_end,
        "active_slots": observed_active + occluded_active,
        "active_transitions": len(speeds_mps),
        "duration_sec": doc.video.duration_sec,
        "max_step_m": round(max(steps_m, default=0.0), 4),
        "max_speed_mps": round(max(speeds_mps, default=0.0), 4),
        "p99_speed_mps": round(float(np.percentile(speeds_mps, 99)) if speeds_mps else 0.0, 4),
        "teleport_count": len(teleports),
        "teleports_sample": teleports[:10],
        "obs_disp_mean_m": round(float(disp_arr.mean()), 4),
        "obs_disp_p95_m": round(float(np.percentile(disp_arr, 95)), 4),
        "obs_disp_max_m": round(float(disp_arr.max()), 4),
        "min_visible_members": min(active_visible_counts, default=0),
        "max_visible_members": max(active_visible_counts, default=0),
        "avg_visible_members": round(float(np.mean(active_visible_counts)) if active_visible_counts else 0.0, 3),
        "observed_active": observed_active,
        "occluded_active": occluded_active,
        "observed_pct": round(100.0 * observed_active / active_slots, 2),
        "occluded_pct": round(100.0 * occluded_active / active_slots, 2),
        "longest_occluded_span_frames": occluded_spans[0][0] if occluded_spans else 0,
        "longest_occluded_span_sec": occluded_spans[0][1] if occluded_spans else 0.0,
        "top_occluded_spans": occluded_spans[:10],
        "duplicate_track_frames": duplicate_track_frames,
        "duplicate_member_frames": duplicate_member_frames,
        "pose3d_missing_observed": pose3d_missing_observed,
        "pose3d_bad_ground": pose3d_bad_ground,
        "synthetic_observed_violations": synthetic_observed_violations,
        "short_dropouts": short_dropouts,
        "isolated_blips": isolated_blips,
        "partial_pct": round(100.0 * partial_total / max(1, visible_total), 2),
        "bad_limbs": bad_limbs,
        "airborne_frames": airborne_frames,
        "peak_z": round(peak_z, 3),
        "x_min": round(float(x_arr.min()), 3),
        "x_max": round(float(x_arr.max()), 3),
        "y_min": round(float(y_arr.min()), 3),
        "y_max": round(float(y_arr.max()), 3),
        "member_coverage": member_coverage,
    }


def check_formation_invariants(doc: FormationDocument, metrics: dict, pose_checks: bool = True) -> list[str]:
    failures: list[str] = []
    expected_tids = {m.number for m in doc.roster}
    expected = len(expected_tids)
    a_start = int(metrics["active_start"])
    a_end = int(metrics["active_end"])
    bad_frames = []
    for f in doc.frames:
        if a_start <= f.frame_idx <= a_end:
            vis = [d for d in f.dancers if d.visible]
            if len(vis) != expected or {d.track_id for d in vis} != expected_tids:
                bad_frames.append(f.frame_idx)
    if bad_frames:
        failures.append(f"{len(bad_frames)} active frames without exactly {expected} visible members (first {bad_frames[:5]})")
    checks = [
        (metrics["min_visible_members"] == expected, f"min_visible_members={metrics['min_visible_members']}"),
        (metrics["max_visible_members"] == expected, f"max_visible_members={metrics['max_visible_members']}"),
        (metrics["duplicate_track_frames"] == 0, f"duplicate_track_frames={metrics['duplicate_track_frames']}"),
        (metrics["duplicate_member_frames"] == 0, f"duplicate_member_frames={metrics['duplicate_member_frames']}"),
        (metrics["teleport_count"] == 0, f"teleport_count={metrics['teleport_count']} sample={metrics['teleports_sample'][:3]}"),
        (metrics["max_speed_mps"] <= MAX_SPEED_MPS + 1e-6, f"max_speed_mps={metrics['max_speed_mps']}"),
        (metrics["bad_limbs"] == 0, f"bad_limbs={metrics['bad_limbs']}"),
        (metrics["short_dropouts"] == 0, f"short_dropouts={metrics['short_dropouts']}"),
        (metrics["isolated_blips"] == 0, f"isolated_blips={metrics['isolated_blips']}"),
    ]
    if pose_checks:
        checks += [
            (metrics["pose3d_bad_ground"] == 0, f"pose3d_bad_ground={metrics['pose3d_bad_ground']}"),
            (metrics["synthetic_observed_violations"] == 0, f"synthetic_observed_violations={metrics['synthetic_observed_violations']}"),
        ]
    failures.extend(message for ok, message in checks if not ok)
    return failures


def assert_formation_invariants(doc: FormationDocument, metrics: dict) -> None:
    failures = check_formation_invariants(doc, metrics)
    if failures:
        raise AssertionError("; ".join(failures))


def verify_pv9_spot_checks(doc: FormationDocument) -> dict:
    if len(doc.frames) <= 3147:
        raise ValueError("PV9 spot checks need a document with more than 3147 frames")
    f120_vis = sum(1 for d in doc.frames[120].dancers if d.visible)
    f307_vis = sum(1 for d in doc.frames[307].dancers if d.visible)
    f3147_vis = sum(1 for d in doc.frames[3147].dancers if d.visible)
    mai_f120 = next((d for d in doc.frames[120].dancers if d.visible and d.member_id == "mai"), None)
    assert f120_vis == 10, f120_vis
    assert f307_vis == 10, f307_vis
    assert f3147_vis == 10, f3147_vis
    assert mai_f120 is not None and mai_f120.anchor == "ankles" and not mai_f120.partial and not mai_f120.occluded, mai_f120
    return {
        "frame_120_visible": f120_vis,
        "frame_307_visible": f307_vis,
        "frame_3147_visible": f3147_vis,
        "mai_f120": {
            "anchor": mai_f120.anchor,
            "partial": mai_f120.partial,
            "occluded": mai_f120.occluded,
            "foot_uv": [round(float(mai_f120.foot_uv[0]), 1), round(float(mai_f120.foot_uv[1]), 1)],
        },
    }


def pick_spread_keyframes(frames: list[FrameData], count: int = 3) -> list[int]:
    n = len(frames)
    if n == 0:
        return []
    ranges = [
        (int(n * 0.12), int(n * 0.28)),
        (int(n * 0.44), int(n * 0.62)),
        (int(n * 0.76), int(n * 0.92)),
    ][:count]
    chosen: list[int] = []
    for lo, hi in ranges:
        best_idx = lo
        best_score = (-1, -1.0)
        for f in frames[lo : hi + 1]:
            vis = [d for d in f.dancers if d.visible]
            xs = sorted(d.foot_uv[0] for d in vis)
            min_gap = min((xs[i + 1] - xs[i] for i in range(len(xs) - 1)), default=0.0)
            score = (len(vis), min_gap)
            if score > best_score:
                best_score = score
                best_idx = f.frame_idx
        chosen.append(best_idx)
    return chosen


def export_annotated_keyframe(
    video_path: Path,
    frame_data: FrameData,
    out_path: Path,
    roster_colors: dict[str, str],
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_data.frame_idx)
    ok, img = cap.read()
    cap.release()
    if not ok or img is None:
        raise RuntimeError(f"Could not read frame {frame_data.frame_idx} from {video_path}")

    visible_dancers = [d for d in frame_data.dancers if d.visible]
    for dancer in visible_dancers:
        x1, y1, x2, y2 = (int(round(v)) for v in dancer.bbox)
        color = (220, 220, 220)
        if dancer.member_id and dancer.member_id in roster_colors:
            hex_c = roster_colors[dancer.member_id].lstrip("#")
            if len(hex_c) == 6:
                color = (int(hex_c[4:6], 16), int(hex_c[2:4], 16), int(hex_c[0:2], 16))

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        for a, b in LIMB_SEGMENTS + TORSO_SEGMENTS:
            ka, kb = dancer.keypoints[a], dancer.keypoints[b]
            if ka[2] >= 0.30 and kb[2] >= 0.30:
                cv2.line(
                    img,
                    (int(round(ka[0])), int(round(ka[1]))),
                    (int(round(kb[0])), int(round(kb[1]))),
                    color,
                    2,
                    cv2.LINE_AA,
                )

        fu, fv = int(round(dancer.foot_uv[0])), int(round(dancer.foot_uv[1]))
        cv2.circle(img, (fu, fv), 5, (0, 255, 255) if dancer.is_airborne else (0, 0, 255), -1)

        tags = [f"#{dancer.track_id} {dancer.member_id or ''}".strip()]
        if dancer.occluded:
            tags.append("[OCC]")
        if dancer.partial and dancer.anchor:
            tags.append(f"[{dancer.anchor}]")
        if dancer.is_airborne:
            tags.append(f"[Z={dancer.z:.2f}]")
        label = " ".join(tags)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly = max(th + 8, y1 - 6)
        cv2.rectangle(img, (x1, ly - th - 6), (x1 + tw + 8, ly + 4), (15, 15, 20), -1)
        cv2.putText(img, label, (x1 + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    header = f"frame={frame_data.frame_idx} t={frame_data.t:.2f}s visible={len(visible_dancers)}"
    cv2.rectangle(img, (12, 12), (560, 46), (15, 15, 20), -1)
    cv2.putText(img, header, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
