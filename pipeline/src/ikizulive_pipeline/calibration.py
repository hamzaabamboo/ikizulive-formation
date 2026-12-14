from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.schema.formation import HomographyCalibration


def load_homography(homography_path: Path) -> tuple[HomographyCalibration, np.ndarray]:
    data = json.loads(homography_path.read_text())
    src = np.array(data["image_points"], dtype=np.float32)
    dst = np.array(data["stage_points"], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    calibration = HomographyCalibration(
        matrix=tuple(tuple(float(v) for v in row) for row in matrix.tolist()),
        image_points=tuple((float(p[0]), float(p[1])) for p in data["image_points"]),
        stage_points=tuple((float(p[0]), float(p[1])) for p in data["stage_points"]),
        calibrated=bool(data.get("calibrated", True)),
    )
    return calibration, matrix


def project_uv(u: float, v: float, matrix: np.ndarray) -> tuple[float, float]:
    pts = np.array([[[u, v]]], dtype=np.float32)
    proj = cv2.perspectiveTransform(pts, matrix)
    return float(proj[0, 0, 0]), float(proj[0, 0, 1])


def project_uv_batch(uvs: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if len(uvs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    pts = uvs.reshape(-1, 1, 2).astype(np.float32)
    proj = cv2.perspectiveTransform(pts, matrix)
    return proj.reshape(-1, 2).astype(np.float64)


def build_median_background(video_path: Path, sample_count: int = 25) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(0, total - 1), sample_count, dtype=int)
    frames: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, img = cap.read()
        if ok and img is not None:
            frames.append(img)
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not read frames from {video_path}")
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def render_floor_scatter_calibration(
    uvs: np.ndarray,
    video_path: Path,
    homography_path: Path,
    out_path: Path,
    stage_width_m: float = 10.0,
    stage_depth_m: float = 6.0,
) -> dict[str, list[float]]:
    bg = build_median_background(video_path)
    h, w = bg.shape[:2]

    heat = np.zeros((h, w), dtype=np.float32)
    valid = uvs[(uvs[:, 0] >= 0) & (uvs[:, 0] < w) & (uvs[:, 1] >= 0) & (uvs[:, 1] < h)]
    xs = valid[:, 0].astype(int)
    ys = valid[:, 1].astype(int)
    np.add.at(heat, (ys, xs), 1.0)
    heat = cv2.GaussianBlur(heat, (15, 15), 0)
    if heat.max() > 0:
        norm_heat = np.clip(heat / (np.percentile(heat[heat > 0], 98) + 1e-6), 0.0, 1.0)
        heat_u8 = (norm_heat * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
        mask = norm_heat > 0.03
        bg[mask] = cv2.addWeighted(bg, 0.45, colored, 0.55, 0)[mask]

    for pt in valid[::5]:
        cv2.circle(bg, (int(round(pt[0])), int(round(pt[1]))), 1, (0, 255, 255), -1)

    _, matrix = load_homography(homography_path)
    inv_matrix = np.linalg.inv(matrix)
    half_w = stage_width_m * 0.5

    for gx in np.linspace(-half_w, half_w, int(stage_width_m) + 1):
        pts = np.array([[[gx, 0.0]], [[gx, stage_depth_m]]], dtype=np.float32)
        uv_line = cv2.perspectiveTransform(pts, inv_matrix).reshape(-1, 2)
        p1 = (int(round(uv_line[0, 0])), int(round(uv_line[0, 1])))
        p2 = (int(round(uv_line[1, 0])), int(round(uv_line[1, 1])))
        color = (0, 255, 0) if abs(gx) == half_w or gx == 0.0 else (0, 160, 0)
        thickness = 2 if abs(gx) == half_w else 1
        cv2.line(bg, p1, p2, color, thickness, cv2.LINE_AA)

    for gy in np.linspace(0.0, stage_depth_m, int(stage_depth_m) + 1):
        pts = np.array([[[-half_w, gy]], [[half_w, gy]]], dtype=np.float32)
        uv_line = cv2.perspectiveTransform(pts, inv_matrix).reshape(-1, 2)
        p1 = (int(round(uv_line[0, 0])), int(round(uv_line[0, 1])))
        p2 = (int(round(uv_line[1, 0])), int(round(uv_line[1, 1])))
        color = (0, 255, 0) if gy in (0.0, stage_depth_m) else (0, 160, 0)
        thickness = 2 if gy in (0.0, stage_depth_m) else 1
        cv2.line(bg, p1, p2, color, thickness, cv2.LINE_AA)

    u_pcts = np.percentile(valid[:, 0], [1, 5, 50, 95, 99]).round(1).tolist()
    v_pcts = np.percentile(valid[:, 1], [1, 5, 50, 95, 99]).round(1).tolist()
    banner = f"u_p1/5/50/95/99={u_pcts} | v_p1/5/50/95/99={v_pcts}"
    cv2.rectangle(bg, (12, 12), (1260, 48), (15, 15, 20), -1)
    cv2.putText(bg, banner, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), bg)
    return {"u_percentiles": u_pcts, "v_percentiles": v_pcts}
