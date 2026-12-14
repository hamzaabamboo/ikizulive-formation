from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .calibration import project_uv_batch
from .height_guard import HeightModel, guard_detection_foot

PV9LBJ7HH5K_KEYFRAME_GT: dict[int, dict[int, str]] = {
    1428: {
        101: "akira",
        4: "polka",
        103: "midori",
        131: "miracle",
        100: "yukuri",
        133: "shion",
        114: "aurora",
        134: "noriko",
        137: "mai",
        92: "hanabi",
    },
    4239: {
        332: "miracle",
        352: "akira",
        325: "midori",
        298: "polka",
        301: "shion",
        249: "aurora",
        355: "mai",
        282: "yukuri",
        343: "noriko",
        357: "hanabi",
    },
    6286: {
        667: "miracle",
        588: "shion",
        644: "aurora",
        621: "mai",
        680: "hanabi",
        682: "midori",
        497: "polka",
        598: "akira",
        536: "yukuri",
        594: "noriko",
    },
}
KEYFRAME_GT = PV9LBJ7HH5K_KEYFRAME_GT


@dataclass
class MemberPrototype:
    track_id: int
    member_id: str
    bib_lab: tuple[float, float, float]
    pants_luma: float
    pants_lab: tuple[float, float, float]


@dataclass
class TorsoFeatures:
    bib_lab: np.ndarray
    bib_valid: np.ndarray
    pants_lab: np.ndarray
    pants_valid: np.ndarray
    torso_width: np.ndarray
    frame_offsets: np.ndarray

    def slice_frame(self, fidx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s = int(self.frame_offsets[fidx])
        e = int(self.frame_offsets[fidx + 1])
        return (
            self.bib_lab[s:e],
            self.bib_valid[s:e],
            self.pants_lab[s:e],
            self.pants_valid[s:e],
            self.torso_width[s:e],
        )


def _poly_area(pts: np.ndarray) -> float:
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _cv_lab_to_cie(lab_pixels: np.ndarray) -> tuple[float, float, float]:
    med = np.median(lab_pixels, axis=0)
    return (
        float(med[0]) * (100.0 / 255.0),
        float(med[1]) - 128.0,
        float(med[2]) - 128.0,
    )


def _extract_detection_appearance(
    bgr: np.ndarray,
    det: dict,
    frame_w: int,
    frame_h: int,
) -> tuple[tuple[float, float, float], bool, tuple[float, float, float], bool, float]:
    kpts = det["keypoints"]
    bib_lab = (50.0, 0.0, 0.0)
    bib_valid = False
    torso_w = 0.0

    if all(kpts[idx][2] >= 0.30 for idx in (5, 6, 11, 12)):
        poly = np.array(
            [
                [kpts[5][0], kpts[5][1]],
                [kpts[6][0], kpts[6][1]],
                [kpts[12][0], kpts[12][1]],
                [kpts[11][0], kpts[11][1]],
            ],
            dtype=np.float32,
        )
        poly[:, 0] = np.clip(poly[:, 0], 0.0, frame_w - 1.0)
        poly[:, 1] = np.clip(poly[:, 1], 0.0, frame_h - 1.0)
        area = _poly_area(poly)
        sh_w = abs(float(kpts[5][0] - kpts[6][0]))
        hp_w = abs(float(kpts[11][0] - kpts[12][0]))
        torso_w = max(sh_w, hp_w)
        x0 = max(0, int(math.floor(float(poly[:, 0].min()))))
        y0 = max(0, int(math.floor(float(poly[:, 1].min()))))
        x1 = min(frame_w, int(math.ceil(float(poly[:, 0].max()))) + 1)
        y1 = min(frame_h, int(math.ceil(float(poly[:, 1].max()))) + 1)
        if area >= 120.0 and (x1 - x0) >= 6 and (y1 - y0) >= 8:
            roi = bgr[y0:y1, x0:x1]
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            poly_i = np.round(poly - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(mask, [poly_i], 255)
            nz = mask > 0
            if int(np.count_nonzero(nz)) >= 40:
                lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
                bib_lab = _cv_lab_to_cie(lab_roi[nz])
                bib_valid = True

    pants_lab = (25.0, 0.0, 0.0)
    pants_valid = False
    leg_pairs = ((11, 13), (13, 15), (12, 14), (14, 16))
    active_segs = [(kpts[a], kpts[b]) for a, b in leg_pairs if kpts[a][2] >= 0.30 and kpts[b][2] >= 0.30]
    if active_segs:
        bx0, by0, bx1, by1 = det["bbox"]
        x0 = max(0, int(math.floor(bx0)))
        y0 = max(0, int(math.floor(by0)))
        x1 = min(frame_w, int(math.ceil(bx1)) + 1)
        y1 = min(frame_h, int(math.ceil(by1)) + 1)
        if (x1 - x0) >= 6 and (y1 - y0) >= 8:
            pmask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            thick = max(5, min(12, int(round(0.08 * max(1.0, bx1 - bx0)))))
            for p_a, p_b in active_segs:
                pt1 = (int(round(p_a[0])) - x0, int(round(p_a[1])) - y0)
                pt2 = (int(round(p_b[0])) - x0, int(round(p_b[1])) - y0)
                cv2.line(pmask, pt1, pt2, 255, thick)
            nz_p = pmask > 0
            if int(np.count_nonzero(nz_p)) >= 30:
                lab_roi = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)
                pants_lab = _cv_lab_to_cie(lab_roi[nz_p])
                pants_valid = True

    return bib_lab, bib_valid, pants_lab, pants_valid, torso_w


def extract_or_load_torso_features(
    video_path: Path,
    raw_frames: list[dict],
    cache_path: Path,
) -> TorsoFeatures:
    n_frames = len(raw_frames)
    offsets = np.zeros(n_frames + 1, dtype=np.int32)
    for i, fr in enumerate(raw_frames):
        offsets[i + 1] = offsets[i] + len(fr["detections"])
    total_dets = int(offsets[-1])

    if cache_path.exists():
        try:
            data = np.load(cache_path)
            if (
                int(data["num_frames"]) == n_frames
                and int(data["total_dets"]) == total_dets
                and np.array_equal(data["frame_offsets"], offsets)
            ):
                return TorsoFeatures(
                    bib_lab=data["bib_lab"].astype(np.float32),
                    bib_valid=data["bib_valid"].astype(bool),
                    pants_lab=data["pants_lab"].astype(np.float32),
                    pants_valid=data["pants_valid"].astype(bool),
                    torso_width=data["torso_width"].astype(np.float32),
                    frame_offsets=offsets,
                )
        except Exception:
            pass

    bib_lab = np.zeros((total_dets, 3), dtype=np.float32)
    bib_valid = np.zeros(total_dets, dtype=bool)
    pants_lab = np.zeros((total_dets, 3), dtype=np.float32)
    pants_valid = np.zeros(total_dets, dtype=bool)
    torso_width = np.zeros(total_dets, dtype=np.float32)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")

    for fidx, fr in enumerate(raw_frames):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read frame {fidx} from {video_path}")
        fh, fw = bgr.shape[:2]
        base = int(offsets[fidx])
        for di, det in enumerate(fr["detections"]):
            b_lab, b_ok, p_lab, p_ok, tw = _extract_detection_appearance(bgr, det, fw, fh)
            idx = base + di
            bib_lab[idx] = b_lab
            bib_valid[idx] = b_ok
            pants_lab[idx] = p_lab
            pants_valid[idx] = p_ok
            torso_width[idx] = tw
    cap.release()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        num_frames=np.int32(n_frames),
        total_dets=np.int32(total_dets),
        frame_offsets=offsets,
        bib_lab=bib_lab,
        bib_valid=bib_valid,
        pants_lab=pants_lab,
        pants_valid=pants_valid,
        torso_width=torso_width,
    )
    return TorsoFeatures(
        bib_lab=bib_lab,
        bib_valid=bib_valid,
        pants_lab=pants_lab,
        pants_valid=pants_valid,
        torso_width=torso_width,
        frame_offsets=offsets,
    )


def seed_prototypes_from_keyframes(
    raw_frames: list[dict],
    features: TorsoFeatures,
    roster_path: Path,
    prototypes_out_path: Path | None = None,
    keyframe_gt: dict[int, dict[int, str]] | None = None,
) -> list[MemberPrototype]:
    if keyframe_gt is None:
        if prototypes_out_path is not None and prototypes_out_path.exists():
            protos, _, _ = load_prototypes(prototypes_out_path)
            return protos
        keyframe_gt = PV9LBJ7HH5K_KEYFRAME_GT

    roster = json.loads(roster_path.read_text())
    bib_samples: dict[str, list[tuple[np.ndarray, float]]] = {m["id"]: [] for m in roster}
    pants_samples: dict[str, list[np.ndarray]] = {m["id"]: [] for m in roster}

    for fidx, tid_map in keyframe_gt.items():
        if fidx >= len(raw_frames):
            continue
        f_bib, f_bval, f_pants, f_pval, f_tw = features.slice_frame(fidx)
        for di, det in enumerate(raw_frames[fidx]["detections"]):
            mid = tid_map.get(int(det["track_id"]))
            if mid is None:
                continue
            if f_bval[di]:
                bib_samples[mid].append((f_bib[di], float(f_tw[di])))
            if f_pval[di]:
                pants_samples[mid].append(f_pants[di])

    prototypes: list[MemberPrototype] = []
    for m in roster:
        mid = m["id"]
        b_list = bib_samples[mid]
        wide_b = [b for b, tw in b_list if tw >= 16.0]
        use_b = wide_b if wide_b else [b for b, _ in b_list]
        if use_b:
            med_b = np.median(np.stack(use_b, axis=0), axis=0)
            b_tuple = (round(float(med_b[0]), 2), round(float(med_b[1]), 2), round(float(med_b[2]), 2))
        else:
            b_tuple = (50.0, 0.0, 0.0)

        p_list = pants_samples[mid]
        if p_list:
            med_p = np.median(np.stack(p_list, axis=0), axis=0)
            p_tuple = (round(float(med_p[0]), 2), round(float(med_p[1]), 2), round(float(med_p[2]), 2))
        else:
            p_tuple = (20.0, 0.0, 0.0)

        prototypes.append(
            MemberPrototype(
                track_id=int(m["number"]),
                member_id=mid,
                bib_lab=b_tuple,
                pants_luma=p_tuple[0],
                pants_lab=p_tuple,
            )
        )

    if prototypes_out_path is not None:
        anchor_f = sorted(keyframe_gt.keys())[0] if keyframe_gt else 0
        payload = {
            "anchor_frame": anchor_f,
            "anchor_track_map": {str(k): v for k, v in keyframe_gt.get(anchor_f, {}).items()},
            "prototypes": [
                {
                    "track_id": p.track_id,
                    "member_id": p.member_id,
                    "bib_lab": list(p.bib_lab),
                    "pants_luma": p.pants_luma,
                    "pants_lab": list(p.pants_lab),
                }
                for p in prototypes
            ],
        }
        prototypes_out_path.write_text(json.dumps(payload, indent=2))

    return prototypes


def load_prototypes(path: Path) -> tuple[list[MemberPrototype], int | None, dict[int, str]]:
    data = json.loads(path.read_text())
    protos = [
        MemberPrototype(
            track_id=int(p["track_id"]),
            member_id=str(p["member_id"]),
            bib_lab=tuple(float(v) for v in p["bib_lab"]),
            pants_luma=float(p["pants_luma"]),
            pants_lab=tuple(float(v) for v in p["pants_lab"]),
        )
        for p in data["prototypes"]
    ]
    anchor_frame = data.get("anchor_frame")
    anchor_map = {int(k): str(v) for k, v in data.get("anchor_track_map", {}).items()}
    return protos, int(anchor_frame) if anchor_frame is not None else None, anchor_map


def bbox_front_overlaps(dets: list[dict]) -> list[float]:
    n = len(dets)
    overlaps = [0.0] * n
    for i in range(n):
        ax1, ay1, ax2, ay2 = dets[i]["bbox"]
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        max_ov = 0.0
        for j in range(n):
            if i == j:
                continue
            bx1, by1, bx2, by2 = dets[j]["bbox"]
            if by2 <= ay2:
                continue
            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)
            if ix2 > ix1 and iy2 > iy1:
                ov = ((ix2 - ix1) * (iy2 - iy1)) / area_a
                if ov > max_ov:
                    max_ov = ov
        overlaps[i] = max_ov
    return overlaps


def appearance_distance(
    bib_lab: np.ndarray,
    bib_valid: bool,
    pants_lab: np.ndarray,
    pants_valid: bool,
    proto: MemberPrototype,
    torso_width: float = 20.0,
    exp_h: float = 200.0,
) -> tuple[float, float, float]:
    if bib_valid:
        d_bib = math.sqrt(
            0.35 * (float(bib_lab[0]) - proto.bib_lab[0]) ** 2
            + (float(bib_lab[1]) - proto.bib_lab[1]) ** 2
            + (float(bib_lab[2]) - proto.bib_lab[2]) ** 2
        )
        if torso_width < 0.09 * exp_h:
            d_bib *= 0.4
    else:
        d_bib = 18.0

    if pants_valid:
        d_luma = abs(float(pants_lab[0]) - proto.pants_lab[0])
        d_pants = d_luma + 0.35 * math.hypot(
            float(pants_lab[1]) - proto.pants_lab[1],
            float(pants_lab[2]) - proto.pants_lab[2],
        )
    else:
        d_luma = 15.0
        d_pants = 15.0
    return d_bib, d_pants, d_luma


def discover_clean_anchors(
    raw_frames: list[dict],
    features: TorsoFeatures,
    prototypes: list[MemberPrototype],
    height_model: HeightModel,
    matrix: np.ndarray,
    fps: float,
    min_spacing_frames: int = 120,
    keyframe_gt: dict[int, dict[int, str]] | None = None,
) -> list[tuple[int, dict[int, int]]]:
    protos = sorted(prototypes, key=lambda p: p.track_id)
    proto_by_mid = {p.member_id: p.track_id for p in protos}
    gt_frames = keyframe_gt or {}
    candidates: list[tuple[int, dict[int, int], dict[int, tuple[float, float]]]] = []

    for frame in raw_frames:
        fidx = int(frame["frame_idx"])
        dets = frame["detections"]
        if len(dets) != 10:
            continue

        if fidx in gt_frames:
            gt_map = gt_frames[fidx]
            assign = {}
            for di, d in enumerate(dets):
                mid = gt_map.get(int(d["track_id"]))
                if mid is not None and mid in proto_by_mid:
                    assign[proto_by_mid[mid]] = di
            if len(assign) == 10:
                guarded = [guard_detection_foot(d, height_model) for d in dets]
                if all(g is not None for g in guarded):
                    uv_arr = np.array([[g[0], g[1]] for g in guarded], dtype=np.float64)
                    xy_arr = project_uv_batch(uv_arr, matrix)
                    pos = {tid: (float(xy_arr[di, 0]), float(xy_arr[di, 1])) for tid, di in assign.items()}
                    candidates.append((fidx, assign, pos))
                    continue

        guarded = [guard_detection_foot(d, height_model) for d in dets]
        if any(g is None for g in guarded):
            continue

        f_bib, f_bval, f_pants, f_pval, f_tw = features.slice_frame(fidx)
        if not bool(np.all(f_bval) and np.all(f_pval)):
            continue

        cost = np.zeros((10, 10), dtype=np.float64)
        for mi, pr in enumerate(protos):
            for di in range(10):
                db, dp, _ = appearance_distance(
                    f_bib[di],
                    bool(f_bval[di]),
                    f_pants[di],
                    bool(f_pval[di]),
                    pr,
                    torso_width=float(f_tw[di]),
                    exp_h=float(guarded[di][3]),
                )
                cost[mi, di] = 0.25 * db + 0.22 * dp

        ri, ci = linear_sum_assignment(cost)
        max_c = max(cost[m, d] for m, d in zip(ri, ci))
        mean_c = float(np.mean([cost[m, d] for m, d in zip(ri, ci)]))
        min_swap = min(
            (cost[ri[a], ci[b]] + cost[ri[b], ci[a]] - cost[ri[a], ci[a]] - cost[ri[b], ci[b]])
            for a in range(10)
            for b in range(a + 1, 10)
        )
        if mean_c < 4.5 and max_c < 11.5 and min_swap > 0.9:
            uv_arr = np.array([[g[0], g[1]] for g in guarded], dtype=np.float64)
            xy_arr = project_uv_batch(uv_arr, matrix)
            assign = {protos[m].track_id: int(d) for m, d in zip(ri, ci)}
            pos = {protos[m].track_id: (float(xy_arr[d, 0]), float(xy_arr[d, 1])) for m, d in zip(ri, ci)}
            candidates.append((fidx, assign, pos))

    selected: list[tuple[int, dict[int, int]]] = []
    last_f = -min_spacing_frames
    last_pos: dict[int, tuple[float, float]] | None = None
    for fidx, assign, pos in candidates:
        is_gt = fidx in gt_frames
        if not is_gt and fidx - last_f < min_spacing_frames:
            continue
        if last_pos is not None and not is_gt:
            dt = max(1e-4, float(raw_frames[fidx].get("t", fidx / fps)) - float(raw_frames[last_f].get("t", last_f / fps)))
            max_speed = max(
                math.hypot(pos[tid][0] - last_pos[tid][0], pos[tid][1] - last_pos[tid][1]) / dt
                for tid in pos
            )
            if max_speed > 4.5:
                continue
        selected.append((fidx, assign))
        last_f = fidx
        last_pos = pos
    return selected
