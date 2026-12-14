from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LIMB_SEGMENTS: tuple[tuple[int, int], ...] = (
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)
TORSO_SEGMENTS: tuple[tuple[int, int], ...] = ((5, 11), (6, 12))


@dataclass
class JointFloorModel:
    slope_v_to_h: float
    intercept_v_to_h: float
    floor_ratio: float


@dataclass
class HeightModel:
    torso_slope: float
    torso_intercept: float
    shoulder_slope: float
    shoulder_intercept: float
    knee: JointFloorModel
    hip: JointFloorModel
    head: JointFloorModel
    elbow: JointFloorModel
    wrist: JointFloorModel
    inliers: int


@dataclass
class GuardedDetection:
    foot_u: float
    foot_v: float
    partial: bool
    exp_h: float
    anchor: str
    keypoints: list[tuple[float, float, float]]


def _robust_linear_fit(
    x: np.ndarray,
    y: np.ndarray,
    default_slope: float,
    default_int: float,
) -> tuple[float, float, int]:
    if len(x) < 10:
        return default_slope, default_int, len(x)
    slope, intercept = np.polyfit(x, y, 1)
    residuals = np.abs(y - (slope * x + intercept))
    mad = float(np.median(residuals)) + 1e-6
    inliers = residuals <= max(12.0, 2.5 * 1.4826 * mad)
    if np.sum(inliers) >= 10:
        slope, intercept = np.polyfit(x[inliers], y[inliers], 1)
    return float(slope), float(intercept), int(np.sum(inliers))


def _fit_joint_model(
    joint_vs: list[float],
    full_hs: list[float],
    ratios: list[float],
    default_slope: float,
    default_int: float,
    default_ratio: float,
) -> JointFloorModel:
    if len(joint_vs) < 10:
        return JointFloorModel(default_slope, default_int, default_ratio)
    s, i, _ = _robust_linear_fit(
        np.array(joint_vs, dtype=np.float64),
        np.array(full_hs, dtype=np.float64),
        default_slope,
        default_int,
    )
    return JointFloorModel(s, i, float(np.median(ratios)))


def fit_perspective_height_model(raw_frames: list[dict]) -> HeightModel:
    shoulder_vs: list[float] = []
    torso_hs: list[float] = []
    full_hs: list[float] = []
    knee_vs, knee_hs, knee_ratios = [], [], []
    hip_vs, hip_hs, hip_ratios = [], [], []
    head_vs, head_hs, head_ratios = [], [], []
    elb_vs, elb_hs, elb_ratios = [], [], []
    wri_vs, wri_hs, wri_ratios = [], [], []

    for frame in raw_frames:
        for det in frame["detections"]:
            kpts = det["keypoints"]
            l_sh, r_sh = kpts[5], kpts[6]
            l_hp, r_hp = kpts[11], kpts[12]
            l_ank, r_ank = kpts[15], kpts[16]
            if min(l_sh[2], r_sh[2], l_hp[2], r_hp[2], l_ank[2], r_ank[2]) < 0.5:
                continue
            if abs(l_ank[1] - r_ank[1]) > 18.0:
                continue
            sh_v = 0.5 * (l_sh[1] + r_sh[1])
            hp_v = 0.5 * (l_hp[1] + r_hp[1])
            ank_v = 0.5 * (l_ank[1] + r_ank[1])
            th = hp_v - sh_v
            dh = ank_v - sh_v
            if not (25.0 <= th <= 260.0 and 60.0 <= dh <= 700.0 and ank_v > hp_v > sh_v):
                continue

            shoulder_vs.append(sh_v)
            torso_hs.append(th)
            full_hs.append(dh)

            hip_vs.append(hp_v)
            hip_hs.append(dh)
            hip_ratios.append((ank_v - hp_v) / dh)

            l_kn, r_kn = kpts[13], kpts[14]
            if l_kn[2] >= 0.5 and r_kn[2] >= 0.5:
                kn_v = 0.5 * (l_kn[1] + r_kn[1])
                if hp_v < kn_v < ank_v:
                    knee_vs.append(kn_v)
                    knee_hs.append(dh)
                    knee_ratios.append((ank_v - kn_v) / dh)

            head_pts = [kpts[i][1] for i in range(5) if kpts[i][2] >= 0.5]
            if head_pts:
                hd_v = sum(head_pts) / len(head_pts)
                if hd_v < sh_v:
                    head_vs.append(hd_v)
                    head_hs.append(dh)
                    head_ratios.append((ank_v - hd_v) / dh)

            if kpts[7][2] >= 0.5 and kpts[8][2] >= 0.5:
                el_v = 0.5 * (kpts[7][1] + kpts[8][1])
                elb_vs.append(el_v)
                elb_hs.append(dh)
                elb_ratios.append((ank_v - el_v) / dh)

            if kpts[9][2] >= 0.5 and kpts[10][2] >= 0.5:
                wr_v = 0.5 * (kpts[9][1] + kpts[10][1])
                wri_vs.append(wr_v)
                wri_hs.append(dh)
                wri_ratios.append((ank_v - wr_v) / dh)

    t_slope, t_int, inliers = _robust_linear_fit(
        np.array(torso_hs, dtype=np.float64), np.array(full_hs, dtype=np.float64), 2.25, 17.0
    )
    s_slope, s_int, _ = _robust_linear_fit(
        np.array(shoulder_vs, dtype=np.float64), np.array(full_hs, dtype=np.float64), -1.2, 820.0
    )
    return HeightModel(
        torso_slope=t_slope,
        torso_intercept=t_int,
        shoulder_slope=s_slope,
        shoulder_intercept=s_int,
        knee=_fit_joint_model(knee_vs, knee_hs, knee_ratios, -1.5, 1100.0, 0.288),
        hip=_fit_joint_model(hip_vs, hip_hs, hip_ratios, -1.4, 980.0, 0.594),
        head=_fit_joint_model(head_vs, head_hs, head_ratios, -1.25, 810.0, 1.148),
        elbow=_fit_joint_model(elb_vs, elb_hs, elb_ratios, -1.25, 860.0, 0.869),
        wrist=_fit_joint_model(wri_vs, wri_hs, wri_ratios, -1.2, 840.0, 0.935),
        inliers=inliers,
    )


def _mean_confident_xy(
    kpts: list[list[float]] | list[tuple[float, float, float]],
    indices: tuple[int, ...],
    min_conf: float,
) -> tuple[float, float] | None:
    pts = [kpts[i] for i in indices if kpts[i][2] >= min_conf]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def expected_height_px(
    sh_v: float,
    hip_v: float | None,
    model: HeightModel,
) -> float:
    if hip_v is not None and 25.0 <= (hip_v - sh_v) <= 260.0:
        return max(80.0, min(420.0, model.torso_slope * (hip_v - sh_v) + model.torso_intercept))
    return max(110.0, min(380.0, model.shoulder_slope * sh_v + model.shoulder_intercept))


def _expected_height_at_joint(joint_v: float, jm: JointFloorModel) -> float:
    return max(110.0, min(380.0, jm.slope_v_to_h * joint_v + jm.intercept_v_to_h))


def clean_outlier_keypoints(
    kpts_raw: list[list[float]] | list[tuple[float, float, float]],
    bbox: tuple[float, float, float, float] | list[float],
    model: HeightModel,
) -> tuple[list[tuple[float, float, float]], float]:
    kpts: list[list[float]] = [[float(k[0]), float(k[1]), float(k[2])] for k in kpts_raw]
    bx1, by1, bx2, by2 = bbox
    sh_xy = _mean_confident_xy(kpts, (5, 6), 0.30)
    sh_v = sh_xy[1] if sh_xy is not None else by1 + 0.18 * (by2 - by1)
    hip_xy = _mean_confident_xy(kpts, (11, 12), 0.30)
    hip_v = hip_xy[1] if hip_xy is not None and 25.0 <= (hip_xy[1] - sh_v) <= 260.0 else None
    exp_h = expected_height_px(sh_v, hip_v, model)

    for sh_i, hp_i in TORSO_SEGMENTS:
        if kpts[sh_i][2] >= 0.25 and kpts[hp_i][2] >= 0.25:
            if math.hypot(kpts[sh_i][0] - kpts[hp_i][0], kpts[sh_i][1] - kpts[hp_i][1]) > 0.72 * exp_h:
                kpts[hp_i][2] = 0.0

    chain_pairs = (
        (5, 7, 9),
        (6, 8, 10),
        (11, 13, 15),
        (12, 14, 16),
    )
    for prox, mid, dist in chain_pairs:
        if kpts[prox][2] >= 0.25 and kpts[mid][2] >= 0.25:
            if math.hypot(kpts[prox][0] - kpts[mid][0], kpts[prox][1] - kpts[mid][1]) > 0.52 * exp_h:
                kpts[mid][2] = 0.0
                if kpts[dist][2] >= 0.25:
                    if math.hypot(kpts[prox][0] - kpts[dist][0], kpts[prox][1] - kpts[dist][1]) > 0.90 * exp_h:
                        kpts[dist][2] = 0.0
        if kpts[mid][2] >= 0.25 and kpts[dist][2] >= 0.25:
            if math.hypot(kpts[mid][0] - kpts[dist][0], kpts[mid][1] - kpts[dist][1]) > 0.52 * exp_h:
                kpts[dist][2] = 0.0

    sh_xy = _mean_confident_xy(kpts, (5, 6), 0.30)
    sh_v = sh_xy[1] if sh_xy is not None else by1 + 0.18 * (by2 - by1)
    hip_xy = _mean_confident_xy(kpts, (11, 12), 0.30)
    hip_v = hip_xy[1] if hip_xy is not None and 25.0 <= (hip_xy[1] - sh_v) <= 260.0 else None
    exp_h = expected_height_px(sh_v, hip_v, model)
    return [(k[0], k[1], k[2]) for k in kpts], exp_h


def _clamp_foot_to_bbox(
    fv: float,
    bbox: tuple[float, float, float, float] | list[float],
    ref_v: float,
    tol_frac: float = 0.03,
    cap_frac: float = 0.08,
    frame_h: float = 1080.0,
) -> float:
    by1, by2 = float(bbox[1]), float(bbox[3])
    bh = max(1.0, by2 - by1)
    if by2 < frame_h - 8.0 and ref_v <= by2 + tol_frac * bh:
        return min(fv, by2 + cap_frac * bh)
    return fv


def sanitize_and_guard_detection(
    det: dict,
    model: HeightModel,
    min_ratio: float = 0.68,
    max_ratio: float = 1.28,
    frame_h: float = 1080.0,
) -> GuardedDetection | None:
    raw_kpts = det["keypoints"]
    if not any(k[2] >= 0.25 for k in raw_kpts):
        return None

    kpts, exp_h = clean_outlier_keypoints(raw_kpts, det["bbox"], model)
    if not any(k[2] >= 0.25 for k in kpts):
        return None

    bbox = det["bbox"]
    for conf_thresh in (0.30, 0.25):
        sh_xy = _mean_confident_xy(kpts, (5, 6), conf_thresh)
        hip_xy = _mean_confident_xy(kpts, (11, 12), conf_thresh)

        kn_pts = [kpts[i] for i in (13, 14) if kpts[i][2] >= conf_thresh]
        ank_pts = [kpts[i] for i in (15, 16) if kpts[i][2] >= conf_thresh]
        low_pts = kn_pts + ank_pts
        kn_ank_pairs = [
            (kpts[k_i], kpts[a_i])
            for k_i, a_i in ((13, 15), (14, 16))
            if kpts[k_i][2] >= conf_thresh and kpts[a_i][2] >= conf_thresh
        ]

        if low_pts:
            max_low_v = max(p[1] for p in low_pts)
            standing_leg = (
                bool(ank_pts)
                and hip_xy is not None
                and (max(p[1] for p in ank_pts) - hip_xy[1]) > 0.42 * exp_h
                and (sh_xy is None or (max(p[1] for p in ank_pts) - sh_xy[1]) >= min_ratio * exp_h)
            )
            folded_leg = any((a[1] - k[1]) <= 0.16 * exp_h for k, a in kn_ank_pairs)
            deep_crouch = hip_xy is not None and (max_low_v - hip_xy[1]) <= 0.40 * exp_h
            if not standing_leg and (folded_leg or deep_crouch):
                floor_v = max_low_v
                cands = [p for p in low_pts if p[1] >= max_low_v - 0.06 * exp_h]
                if hip_xy is not None and hip_xy[1] > max_low_v:
                    floor_v = hip_xy[1]
                    cands = [(hip_xy[0], hip_xy[1], 1.0)]
                floor_u = sum(p[0] for p in cands) / len(cands)
                floor_v = _clamp_foot_to_bbox(floor_v, bbox, max_low_v, frame_h=frame_h)
                return GuardedDetection(float(floor_u), float(floor_v), False, float(exp_h), "ankles", kpts)

        l_ank, r_ank = kpts[15], kpts[16]
        ank_ok = False
        ank_u = 0.0
        ank_v = 0.0
        if l_ank[2] >= conf_thresh and r_ank[2] >= conf_thresh:
            dv = abs(l_ank[1] - r_ank[1])
            lower_ank = l_ank if l_ank[1] >= r_ank[1] else r_ank
            mid_u = 0.5 * (l_ank[0] + r_ank[0])
            mid_v = 0.5 * (l_ank[1] + r_ank[1])
            planted_u = (0.65 * lower_ank[0] + 0.35 * hip_xy[0]) if hip_xy is not None else lower_ank[0]
            planted_v = lower_ank[1]
            t_blend = max(0.0, min(1.0, (dv - 0.02 * exp_h) / max(1.0, 0.025 * exp_h)))
            ank_u = (1.0 - t_blend) * mid_u + t_blend * planted_u
            ank_v = (1.0 - t_blend) * mid_v + t_blend * planted_v
            ank_ok = True
        elif l_ank[2] >= conf_thresh or r_ank[2] >= conf_thresh:
            only_ank = l_ank if l_ank[2] >= conf_thresh else r_ank
            ank_u, ank_v = only_ank[0], only_ank[1]
            ank_ok = True

        if ank_ok:
            body_ok = True
            if sh_xy is not None:
                obs_h = ank_v - sh_xy[1]
                body_ok = min_ratio * exp_h <= obs_h <= max_ratio * exp_h
            elif hip_xy is not None:
                obs_leg = ank_v - hip_xy[1]
                body_ok = 0.32 * exp_h <= obs_leg <= 0.78 * exp_h
            if body_ok:
                ank_v = _clamp_foot_to_bbox(ank_v, bbox, ank_v, tol_frac=0.05, frame_h=frame_h)
                return GuardedDetection(float(ank_u), float(ank_v), False, float(exp_h), "ankles", kpts)

        if kn_pts:
            if len(kn_pts) == 2 and abs(kn_pts[0][1] - kn_pts[1][1]) > 0.03 * exp_h:
                low_kn = kn_pts[0] if kn_pts[0][1] >= kn_pts[1][1] else kn_pts[1]
                kn_u, kn_v = low_kn[0], low_kn[1]
            else:
                kn_u = sum(p[0] for p in kn_pts) / len(kn_pts)
                kn_v = sum(p[1] for p in kn_pts) / len(kn_pts)
            row_h = _expected_height_at_joint(kn_v, model.knee)
            if hip_xy is not None and (kn_v - hip_xy[1]) <= 0.16 * exp_h:
                fv = kn_v + 0.04 * row_h
            else:
                fv = kn_v + model.knee.floor_ratio * row_h
            fv = _clamp_foot_to_bbox(fv, bbox, kn_v, frame_h=frame_h)
            return GuardedDetection(float(kn_u), float(fv), True, float(row_h), "knees", kpts)

        if hip_xy is not None:
            row_h = _expected_height_at_joint(hip_xy[1], model.hip)
            fv = hip_xy[1] + model.hip.floor_ratio * row_h
            return GuardedDetection(float(hip_xy[0]), float(fv), True, float(row_h), "hips", kpts)

        if sh_xy is not None:
            row_h = max(110.0, min(380.0, model.shoulder_slope * sh_xy[1] + model.shoulder_intercept))
            fv = sh_xy[1] + row_h
            return GuardedDetection(float(sh_xy[0]), float(fv), True, float(row_h), "shoulders", kpts)

        head_xy = _mean_confident_xy(kpts, (0, 1, 2, 3, 4), conf_thresh)
        if head_xy is not None:
            row_h = _expected_height_at_joint(head_xy[1], model.head)
            fv = head_xy[1] + model.head.floor_ratio * row_h
            return GuardedDetection(float(head_xy[0]), float(fv), True, float(row_h), "head", kpts)

        arm_pts = [(idx, kpts[idx]) for idx in (7, 8, 9, 10) if kpts[idx][2] >= conf_thresh]
        if arm_pts:
            low_idx, low_pt = max(arm_pts, key=lambda item: item[1][1])
            jm = model.elbow if low_idx in (7, 8) else model.wrist
            row_h = _expected_height_at_joint(low_pt[1], jm)
            fv = low_pt[1] + jm.floor_ratio * row_h
            return GuardedDetection(float(low_pt[0]), float(fv), True, float(row_h), "arm", kpts)

    return None


def guard_detection_foot(
    det: dict,
    model: HeightModel,
    min_ratio: float = 0.68,
    max_ratio: float = 1.28,
) -> tuple[float, float, bool, float] | None:
    res = sanitize_and_guard_detection(det, model, min_ratio=min_ratio, max_ratio=max_ratio)
    if res is None:
        return None
    return res.foot_u, res.foot_v, res.partial, res.exp_h
