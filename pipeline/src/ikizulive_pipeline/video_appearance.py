from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SCALE = 0.5
KP_CONF = 0.4
MIN_PIXELS = 40


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


BIB_DELTA_E = 18.0


def _region_pixels(frame: np.ndarray, top: np.ndarray, bottom: np.ndarray, half_width: float) -> np.ndarray | None:
    h, w, _ = frame.shape
    x0 = int(max(0, min(top[0], bottom[0]) - half_width))
    x1 = int(min(w, max(top[0], bottom[0]) + half_width))
    y0 = int(max(0, min(top[1], bottom[1])))
    y1 = int(min(h, max(top[1], bottom[1])))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    patch = frame[y0:y1, x0:x1].reshape(-1, 3)
    if len(patch) < MIN_PIXELS:
        return None
    return srgb_to_lab(patch)


def _region_lab(frame: np.ndarray, top: np.ndarray, bottom: np.ndarray, half_width: float) -> np.ndarray | None:
    pixels = _region_pixels(frame, top, bottom, half_width)
    return None if pixels is None else np.median(pixels, axis=0)


def dancer_features(frame: np.ndarray, keypoints: np.ndarray, prototypes: np.ndarray) -> np.ndarray | None:
    kp = keypoints.copy()
    kp[:, :2] *= SCALE
    if np.any(kp[[5, 6, 11, 12], 2] < KP_CONF):
        return None
    shoulders = kp[[5, 6], :2].mean(axis=0)
    hips = kp[[11, 12], :2].mean(axis=0)
    torso = hips - shoulders
    bib_top = shoulders + 0.25 * torso
    bib_bottom = shoulders + 0.75 * torso
    half = 0.5 * abs(kp[5, 0] - kp[6, 0]) * 0.55
    pixels = _region_pixels(frame, bib_top, bib_bottom, half)
    if pixels is None:
        return None
    bib = np.median(pixels, axis=0)
    fractions = np.array(
        [(np.linalg.norm(pixels - proto[:3], axis=-1) < BIB_DELTA_E).mean() for proto in prototypes]
    )
    upright = abs(torso[1]) / max(np.linalg.norm(torso), 1e-6)
    torso_px = np.linalg.norm(torso) / SCALE
    pants = np.array([np.nan, np.nan, np.nan])
    if np.all(kp[[13, 14], 2] >= KP_CONF):
        knees = kp[[13, 14], :2].mean(axis=0)
        leg = knees - hips
        found = _region_lab(frame, hips + 0.3 * leg, hips + 0.8 * leg, abs(kp[11, 0] - kp[12, 0]) * 0.4)
        if found is not None:
            pants = found
    return np.concatenate([bib, pants, fractions, [upright, torso_px]])


def decode_frames(video: Path, width: int, height: int):
    w, h = int(width * SCALE), int(height * SCALE)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    size = w * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    proc.wait()
