from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .calibration import build_median_background, load_homography, project_uv_batch
from .height_guard import HeightModel, guard_detection_foot

HEAD_TO_ANKLE_M = 1.78
REFERENCE_FOCAL_PX = 860.0
STAGE_WIDTH_M = 10.0
STAGE_DEPTH_M = 6.0
SAME_CAMERA_MAX_SHIFT_PX = 4.0
SAME_CAMERA_MIN_INLIERS = 150
FOOT_PERCENTILES = (1, 5, 50, 95, 99)


def fit_height_line(raw_frames: list[dict]) -> tuple[float, float, int]:
    foot_v: list[float] = []
    height_px: list[float] = []
    for frame in raw_frames:
        for det in frame["detections"]:
            k = det["keypoints"]
            if min(k[i][2] for i in (5, 6, 11, 12, 15, 16)) < 0.5 or abs(k[15][1] - k[16][1]) > 18.0:
                continue
            head = [k[i][1] for i in range(5) if k[i][2] >= 0.5]
            sh, hp, an = (k[5][1] + k[6][1]) / 2, (k[11][1] + k[12][1]) / 2, (k[15][1] + k[16][1]) / 2
            if len(head) < 3 or not an > hp > sh:
                continue
            foot_v.append(an)
            height_px.append(an - sum(head) / len(head))
    x, y = np.array(foot_v), np.array(height_px)
    if len(x) < 200:
        raise RuntimeError(f"Too few full-body detections for homography fit: {len(x)}")
    slope, intercept = np.polyfit(x, y, 1)
    for _ in range(3):
        res = np.abs(y - (slope * x + intercept))
        keep = res < max(6.0, 3.0 * 1.4826 * float(np.median(res)))
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
    return float(slope), float(-intercept / slope), int(keep.sum())


class GroundModel:
    def __init__(self, slope: float, horizon_v: float, width: int, height: int, focal_px: float = REFERENCE_FOCAL_PX):
        self.cx, self.cy, self.f = width / 2.0, height / 2.0, focal_px
        self.pitch = math.atan2(self.cy - horizon_v, focal_px)
        self.cam_h = HEAD_TO_ANKLE_M * math.cos(self.pitch) / slope
        self.horizon_v = horizon_v

    def to_ground(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = u - self.cx, v - self.cy
        s, c = math.sin(self.pitch), math.cos(self.pitch)
        d_y = y * c + self.f * s
        d_z = self.f * c - y * s
        t = self.cam_h / np.maximum(d_y, 1e-6)
        return t * x, t * d_z

    def to_image(self, gx: float, gz: float) -> tuple[float, float]:
        s, c = math.sin(self.pitch), math.cos(self.pitch)
        yc = self.cam_h * c - gz * s
        zc = self.cam_h * s + gz * c
        return self.cx + self.f * gx / zc, self.cy + self.f * yc / zc


def foot_points(raw_frames: list[dict], height_model: HeightModel) -> np.ndarray:
    pts = []
    for frame in raw_frames:
        for det in frame["detections"]:
            g = guard_detection_foot(det, height_model)
            if g is not None:
                pts.append((g[0], g[1]))
    return np.array(pts, dtype=np.float64)


def scatter_percentiles(uvs: np.ndarray) -> dict[str, list[float]]:
    return {
        "u_percentiles": np.percentile(uvs[:, 0], FOOT_PERCENTILES).round(1).tolist(),
        "v_percentiles": np.percentile(uvs[:, 1], FOOT_PERCENTILES).round(1).tolist(),
    }


def derive_homography(raw_frames: list[dict], height_model: HeightModel, width: int, height: int) -> dict:
    slope, horizon_v, inliers = fit_height_line(raw_frames)
    model = GroundModel(slope, horizon_v, width, height)
    uvs = foot_points(raw_frames, height_model)
    near_v, far_v = np.percentile(uvs[:, 1], [99.5, 0.5])
    _, z_near = model.to_ground(np.array([width / 2.0]), np.array([near_v]))
    _, z_far = model.to_ground(np.array([width / 2.0]), np.array([far_v]))
    span = float(z_far[0] - z_near[0])
    z0 = float(z_near[0]) - max(0.25, (STAGE_DEPTH_M - span) / 2.0)
    half = STAGE_WIDTH_M / 2.0
    stage_points = [(-half, 0.0), (half, 0.0), (half, STAGE_DEPTH_M), (-half, STAGE_DEPTH_M)]
    image_points = [model.to_image(x, y + z0) for x, y in stage_points]
    return {
        "image_points": [[round(u, 1), round(v, 1)] for u, v in image_points],
        "stage_points": [list(p) for p in stage_points],
        "calibrated": True,
        "derivation": {
            "method": "pinhole ground plane from per-video person-height line",
            "height_line_slope": round(slope, 4),
            "horizon_v": round(horizon_v, 1),
            "inliers": inliers,
            "camera_height_m": round(model.cam_h, 3),
            "focal_px_assumed": REFERENCE_FOCAL_PX,
            "head_to_ankle_m_assumed": HEAD_TO_ANKLE_M,
            "scale_constants_fitted_to": "homography_default.json on PV9lbj7hH5k foot scatter",
            "foot_depth_span_m": round(span, 2),
        },
    }


def compare_backgrounds(bg_a: np.ndarray, bg_b: np.ndarray) -> dict:
    ga = cv2.cvtColor(bg_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(bg_b, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(4000)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    result = {"inliers": 0, "median_shift_px": None, "ncc": None}
    small_a = cv2.resize(cv2.GaussianBlur(ga, (0, 0), 3), (192, 108)).astype(np.float32).ravel()
    small_b = cv2.resize(cv2.GaussianBlur(gb, (0, 0), 3), (192, 108)).astype(np.float32).ravel()
    result["ncc"] = round(float(np.corrcoef(small_a, small_b)[0, 1]), 4)
    if da is None or db is None:
        return result
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return result
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if mask is None:
        return result
    inl = mask.ravel().astype(bool)
    result["inliers"] = int(inl.sum())
    if inl.any():
        result["median_shift_px"] = round(float(np.median(np.linalg.norm(pb[inl] - pa[inl], axis=1))), 2)
    return result


def decide_homography(
    video_path: Path,
    raw_frames: list[dict],
    height_model: HeightModel,
    width: int,
    height: int,
    reference_video: Path,
    reference_homography: Path,
    out_homography: Path,
    out_report: Path,
) -> dict:
    uvs = foot_points(raw_frames, height_model)
    comparison = compare_backgrounds(build_median_background(video_path), build_median_background(reference_video))
    same_camera = (
        comparison["inliers"] >= SAME_CAMERA_MIN_INLIERS
        and comparison["median_shift_px"] is not None
        and comparison["median_shift_px"] <= SAME_CAMERA_MAX_SHIFT_PX
    )
    report = {"background_vs_reference": comparison, "foot_scatter": scatter_percentiles(uvs), "same_camera_as_reference": same_camera}
    if same_camera:
        out_homography.write_text(reference_homography.read_text())
        report["decision"] = "reuse reference homography"
    else:
        derived = derive_homography(raw_frames, height_model, width, height)
        out_homography.write_text(json.dumps(derived, indent=1))
        report["decision"] = "derived per-video homography"
        report["derivation"] = derived["derivation"]
        _, matrix = load_homography(out_homography)
        xy = project_uv_batch(uvs, matrix)
        report["stage_xy_percentiles"] = {
            "x_p1_50_99": np.percentile(xy[:, 0], [1, 50, 99]).round(2).tolist(),
            "y_p1_50_99": np.percentile(xy[:, 1], [1, 50, 99]).round(2).tolist(),
        }
    out_report.write_text(json.dumps(report, indent=1))
    return report
