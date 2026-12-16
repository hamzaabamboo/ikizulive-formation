from __future__ import annotations

import json
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


from shared.schema.formation import FormationDocument

from .calibration import render_floor_scatter_calibration
from .contact_sheet import render_contact_sheets
from .download import download_video
from .formation_build import build_formation
from .gpu_stages import lift_on_colab, track_on_colab
from .height_guard import fit_perspective_height_model
from .homography import decide_homography, foot_points
from .identity import seed_identity
from .label_remap import load_keyframe_labels, resolve_labels
from .appearance import extract_or_load_torso_features
from .music import analyze_music
from .paths import (
    DEFAULT_HOMOGRAPHY_PATH,
    OUTPUT_ROOT,
    REFERENCE_KEYFRAMES_PATH,
    REFERENCE_PROTOTYPES_PATH,
    REFERENCE_VIDEO_ID,
    ROSTER_PATH,
    VideoPaths,
)
from .stabilize_run import stabilize_file
from .stage_state import STAGES, StageState
from .verify import (
    check_formation_invariants,
    compute_trajectory_metrics,
    verify_pv9_spot_checks,
)


@dataclass
class Target:
    paths: VideoPaths
    state: StageState
    error: str | None = None

    @property
    def video_id(self) -> str:
        return self.paths.video_id


@dataclass
class RunConfig:
    gpu: str = "T4"
    tracker: str = "mhmr2"
    colab_session: str | None = None
    force: str | None = None
    until: str = STAGES[-1]
    gpu_reports: list[dict] = field(default_factory=list)


def _outputs(p: VideoPaths) -> dict[str, list[Path]]:
    return {
        "download": [p.video, p.audio, p.meta],
        "track": [p.raw_tracks],
        "music": [p.music],
        "homography": [p.homography, p.homography_report, p.scatter],
        "identity": [p.prototypes, p.features],
        "pass_a": [p.kpts],
        "lift": [p.pose3d],
        "pass_b": [p.formation_raw, p.build_report],
        "stabilize": [p.formation, p.stabilize_report],
        "verify": [p.verify_report],
    }


def _load_raw(p: VideoPaths) -> dict:
    return json.loads(p.raw_tracks.read_text())


def _stage_download(t: Target) -> dict:
    return download_video(t.paths)


def _stage_music(t: Target) -> dict:
    return analyze_music(t.paths.audio, t.paths.music)


def _stage_homography(t: Target) -> dict:
    p = t.paths
    raw = _load_raw(p)
    h_model = fit_perspective_height_model(raw["frames"])
    ref = VideoPaths(REFERENCE_VIDEO_ID)
    if p.video_id == REFERENCE_VIDEO_ID:
        p.homography.write_text(DEFAULT_HOMOGRAPHY_PATH.read_text())
        uvs = foot_points(raw["frames"], h_model)
        report = {"decision": "reference video uses reference homography", "same_camera_as_reference": True}
        p.homography_report.write_text(json.dumps(report, indent=1))
    else:
        report = decide_homography(
            p.video, raw["frames"], h_model, int(raw["video"]["width"]), int(raw["video"]["height"]),
            ref.video, DEFAULT_HOMOGRAPHY_PATH, p.homography, p.homography_report,
        )
        uvs = foot_points(raw["frames"], h_model)
    render_floor_scatter_calibration(uvs, p.video, p.homography, p.scatter)
    return {"decision": report["decision"]}


def _stage_identity(t: Target) -> dict:
    p = t.paths
    raw = _load_raw(p)
    frames = raw["frames"]
    features = extract_or_load_torso_features(p.video, frames, p.features)
    h_model = fit_perspective_height_model(frames)
    manual, manual_resolution = resolve_labels(load_keyframe_labels(p.manual_keyframes), frames)
    result = seed_identity(frames, features, ROSTER_PATH, REFERENCE_PROTOTYPES_PATH, h_model, p.prototypes, "reference bib prototypes", manual)
    report = result.report
    report["manual_keyframes_resolution"] = manual_resolution
    if p.video_id == REFERENCE_VIDEO_ID:
        hand, hand_resolution = resolve_labels(load_keyframe_labels(REFERENCE_KEYFRAMES_PATH), frames)
        report["hand_label_resolution"] = hand_resolution
        report["agreement_with_hand_labelled_keyframes"] = _compare_with_hand_labels(result.track_labels, hand)
    p.file("identity_report.json").write_text(json.dumps(report, indent=1))
    return {"seed_frames": report["final_seed_frames"]}


def _compare_with_hand_labels(track_labels: dict[int, str], hand_labels: dict[int, dict[int, str]]) -> dict:
    result = {}
    for fidx, hand in hand_labels.items():
        ok = sum(1 for tid, mid in hand.items() if track_labels.get(tid) == mid)
        wrong = sum(1 for tid, mid in hand.items() if tid in track_labels and track_labels[tid] != mid)
        result[str(fidx)] = f"{ok}/{len(hand)} agree, {wrong} wrong, {len(hand) - ok - wrong} unlabelled"
    return result


def _stage_pass_a(t: Target) -> dict:
    return build_formation(t.paths, "", with_pose3d=False)["stitch"]


def _stage_pass_b(t: Target) -> dict:
    meta = json.loads(t.paths.meta.read_text())
    report = build_formation(t.paths, meta["title"], with_pose3d=True)
    t.paths.build_report.write_text(json.dumps(report, indent=1, default=str))
    return {"invariant_failures": len(report["invariant_failures"])}


def _stage_stabilize(t: Target) -> dict:
    p = t.paths
    stabilize_file(p.formation_raw, p.formation, p.stabilize_report, p.raw_tracks, p.homography)
    return {}


def _stage_verify(t: Target) -> dict:
    p = t.paths
    p.verify_dir.mkdir(parents=True, exist_ok=True)
    doc = FormationDocument.model_validate_json(p.formation.read_text())
    raw = _load_raw(p)
    h_model = fit_perspective_height_model(raw["frames"])
    active = [int(fr["frame_idx"]) for fr in raw["frames"] if fr["detections"]]
    metrics = compute_trajectory_metrics(doc, active_range=(min(active), max(active)), height_model=h_model)
    failures = check_formation_invariants(doc, metrics, pose_checks=False)
    report: dict = {"invariant_failures": failures, "invariants_pass": not failures, "metrics": metrics}
    if p.video_id == REFERENCE_VIDEO_ID:
        try:
            report["reference_spot_checks"] = verify_pv9_spot_checks(doc)
        except AssertionError as exc:
            report["reference_spot_checks_failed"] = repr(exc)
    report["contact_sheets"] = render_contact_sheets(doc, p.video, p.verify_dir)
    p.verify_report.write_text(json.dumps(report, indent=1, default=str))
    return {"invariants_pass": not failures, "failures": len(failures)}


PER_VIDEO: dict[str, Callable[[Target], dict]] = {
    "download": _stage_download,
    "music": _stage_music,
    "homography": _stage_homography,
    "identity": _stage_identity,
    "pass_a": _stage_pass_a,
    "pass_b": _stage_pass_b,
    "stabilize": _stage_stabilize,
    "verify": _stage_verify,
}
GPU_STAGES = {"track": track_on_colab, "lift": lift_on_colab}


def _pending(targets: list[Target], stage: str) -> list[Target]:
    return [t for t in targets if t.error is None and not t.state.done(stage, _outputs(t.paths)[stage])]


def run_stage(targets: list[Target], stage: str, cfg: RunConfig) -> None:
    todo = _pending(targets, stage)
    skipped = len([t for t in targets if t.error is None]) - len(todo)
    print(f"== {stage}: {len(todo)} to run, {skipped} cached", flush=True)
    if stage in GPU_STAGES and todo:
        try:
            paths = [t.paths for t in todo]
            if stage == "track":
                report = track_on_colab(paths, cfg.gpu, cfg.tracker, cfg.colab_session)
            else:
                report = GPU_STAGES[stage](paths, cfg.gpu, cfg.colab_session)
        except Exception:
            for t in todo:
                t.error = f"{stage}: {traceback.format_exc(limit=3)}"
            return
        cfg.gpu_reports.append(report)
        for t in todo:
            t.state.mark(stage, **report)
        return
    for t in todo:
        print(f"-- {t.video_id}: {stage}", flush=True)
        try:
            info = PER_VIDEO[stage](t)
            t.state.mark(stage, **info)
        except Exception:
            t.error = f"{stage}: {traceback.format_exc(limit=4)}"
            print(t.error, flush=True)


def process(video_ids: list[str], cfg: RunConfig, root: Path = OUTPUT_ROOT) -> list[Target]:
    targets = []
    for vid in video_ids:
        paths = VideoPaths(vid, root)
        paths.dir.mkdir(parents=True, exist_ok=True)
        target = Target(paths, StageState(paths.state))
        if cfg.force:
            target.state.invalidate_from(cfg.force)
        targets.append(target)
    for stage in STAGES[: STAGES.index(cfg.until) + 1]:
        run_stage(targets, stage, cfg)
    return targets


def summarize(t: Target) -> dict:
    p = t.paths
    if t.error:
        return {"video": t.video_id, "error": t.error}
    if not p.verify_report.exists():
        return {"video": t.video_id, "stages_done": [s for s in STAGES if s in t.state.data]}
    rep = json.loads(p.verify_report.read_text())
    m = rep["metrics"]
    return {
        "video": t.video_id,
        "frames": m["frames"],
        "active_range": [m["active_start"], m["active_end"]],
        "observed_pct": m["observed_pct"],
        "invariants_pass": rep["invariants_pass"],
        "invariant_failures": rep["invariant_failures"],
        "teleports": m["teleport_count"],
        "isolated_blips": m["isolated_blips"],
        "formation": str(p.formation),
    }
