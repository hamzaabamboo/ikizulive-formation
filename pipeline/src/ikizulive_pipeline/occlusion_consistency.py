from __future__ import annotations

import numpy as np

MAX_SPEED_MPS = 4.5
GRID_STEP_M = 0.25
GRID_RADIUS = 6
MIN_COVER = 0.6
UNCOVERED_PENALTY = 40.0
DEVIATION_WEIGHT = 1.0
SPEED_SOFT_LIMIT_MPS = 3.5
SPEED_PENALTY = 6.0
OFFSET_CHANGE_WEIGHT = 25.0
START_END_SPEED_PENALTY = 1e4
HARD_SPEED_MPS = 4.2
HARD_SPEED_PENALTY = 1e4
DEFAULT_ASPECT = 0.38


def _offsets() -> np.ndarray:
    axis = np.arange(-GRID_RADIUS, GRID_RADIUS + 1) * GRID_STEP_M
    return np.array([(dx, dy) for dx in axis for dy in axis])


def _inverse_project(xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homog = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(matrix).T
    return homog[:, :2] / homog[:, 2:3]


def _boxes(uv: np.ndarray, height: float, width: float) -> np.ndarray:
    return np.stack([uv[:, 0] - width / 2, uv[:, 1] - height, uv[:, 0] + width / 2, uv[:, 1]], axis=1)


def _cover(boxes: np.ndarray, occluders: np.ndarray) -> np.ndarray:
    if len(occluders) == 0:
        return np.zeros(len(boxes))
    ix = np.clip(np.minimum(boxes[:, None, 2], occluders[None, :, 2]) - np.maximum(boxes[:, None, 0], occluders[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(boxes[:, None, 3], occluders[None, :, 3]) - np.maximum(boxes[:, None, 1], occluders[None, :, 1]), 0, None)
    area = np.maximum(1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))[:, None]
    in_front = occluders[None, :, 3] >= boxes[:, None, 3] - 10.0
    return np.where(in_front, ix * iy / area, 0.0).max(axis=1)


def _visible_boxes(trajectories: dict[int, list[dict]], frame: int, skip_tid: int) -> np.ndarray:
    boxes = [
        item["bbox"]
        for tid, frames_list in trajectories.items()
        if tid != skip_tid and (item := frames_list[frame]).get("visible", False) and not item.get("occluded", False)
    ]
    return np.array(boxes, dtype=np.float64).reshape(-1, 4)


def _hidden_runs(frames_list: list[dict], lo: int, hi: int) -> list[tuple[int, int]]:
    runs, start = [], None
    for f in range(lo, hi + 2):
        hidden = f <= hi and frames_list[f].get("occluded", False)
        if hidden and start is None:
            start = f
        if not hidden and start is not None:
            runs.append((start, f - 1))
            start = None
    return runs


def _viterbi(unary: np.ndarray, base: np.ndarray, offsets: np.ndarray, dts: np.ndarray, start_xy, end_xy) -> np.ndarray:
    n, k = unary.shape
    cost = unary.copy()
    if start_xy is not None:
        step = np.hypot(*(base[0] + offsets - start_xy).T) / dts[0]
        cost[0] += START_END_SPEED_PENALTY * np.maximum(0.0, step - HARD_SPEED_MPS) ** 2
    back = np.zeros((n, k), dtype=np.int32)
    delta_off = np.hypot(offsets[:, None, 0] - offsets[None, :, 0], offsets[:, None, 1] - offsets[None, :, 1])
    for i in range(1, n):
        move = (base[i] + offsets)[None, :, :] - (base[i - 1] + offsets)[:, None, :]
        speed = np.hypot(move[..., 0], move[..., 1]) / dts[i]
        trans = SPEED_PENALTY * np.maximum(0.0, speed - SPEED_SOFT_LIMIT_MPS) ** 2 + HARD_SPEED_PENALTY * np.maximum(0.0, speed - HARD_SPEED_MPS) ** 2 + OFFSET_CHANGE_WEIGHT * delta_off**2
        total = cost[i - 1][:, None] + trans
        back[i] = total.argmin(axis=0)
        cost[i] += total.min(axis=0)
    if end_xy is not None:
        step = np.hypot(*(base[-1] + offsets - end_xy).T) / dts[-1]
        cost[-1] += START_END_SPEED_PENALTY * np.maximum(0.0, step - HARD_SPEED_MPS) ** 2
    path = np.zeros(n, dtype=np.int32)
    path[-1] = cost[-1].argmin()
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def _apply(frames_list: list[dict], run: tuple[int, int], xy: np.ndarray, matrix: np.ndarray, size: tuple[float, float]) -> None:
    uv = _inverse_project(xy, matrix)
    for k, f in enumerate(range(run[0], run[1] + 1)):
        item = frames_list[f]
        item["x"] = item["raw_x"] = round(float(xy[k, 0]), 3)
        item["y"] = item["raw_y"] = round(float(xy[k, 1]), 3)
        height = float(item.get("exp_h", size[0])) or size[0]
        box = _boxes(uv[k : k + 1], height, height * size[1])[0]
        item["bbox"] = tuple(float(v) for v in box)
        item["foot_uv"] = (float(uv[k, 0]), float(uv[k, 1]))


def make_hidden_consistent(
    trajectories: dict[int, list[dict]], matrix: np.ndarray, frame_times: list[float], active_start: int, active_end: int
) -> dict[str, int]:
    offsets = _offsets()
    stats = {"runs": 0, "frames": 0, "moved_frames": 0}
    for tid, frames_list in trajectories.items():
        for run in _hidden_runs(frames_list, active_start, active_end):
            a, b = run
            frames = list(range(a, b + 1))
            base = np.array([[frames_list[f]["x"], frames_list[f]["y"]] for f in frames])
            heights = np.array([float(frames_list[f].get("exp_h", 0.0)) or 200.0 for f in frames])
            widths = np.array([max(1.0, frames_list[f]["bbox"][2] - frames_list[f]["bbox"][0]) for f in frames])
            aspects = widths / heights
            aspect = float(np.median(aspects)) if np.isfinite(aspects).all() else DEFAULT_ASPECT
            unary = np.zeros((len(frames), len(offsets)))
            for i, f in enumerate(frames):
                uv = _inverse_project(base[i] + offsets, matrix)
                cover = _cover(_boxes(uv, heights[i], heights[i] * aspect), _visible_boxes(trajectories, f, tid))
                unary[i] = DEVIATION_WEIGHT * np.hypot(offsets[:, 0], offsets[:, 1]) ** 2 + UNCOVERED_PENALTY * np.maximum(0.0, MIN_COVER - cover)
            dts = np.array([max(1e-4, frame_times[f] - frame_times[max(f - 1, 0)]) for f in frames])
            start_xy = (frames_list[a - 1]["x"], frames_list[a - 1]["y"]) if a > 0 and frames_list[a - 1].get("visible") and not frames_list[a - 1].get("occluded") else None
            end_xy = (frames_list[b + 1]["x"], frames_list[b + 1]["y"]) if b + 1 < len(frames_list) and not frames_list[b + 1].get("occluded") and frames_list[b + 1].get("visible") else None
            path = _viterbi(unary, base, offsets, dts, np.array(start_xy) if start_xy else None, np.array(end_xy) if end_xy else None)
            xy = base + offsets[path]
            _apply(frames_list, run, xy, matrix, (200.0, aspect))
            stats["runs"] += 1
            stats["frames"] += len(frames)
            stats["moved_frames"] += int((path != int(len(offsets) // 2)).sum())
    return stats
