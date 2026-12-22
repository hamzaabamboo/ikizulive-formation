import numpy as np
import pytest

from ikizulive_pipeline.body_tracks import complete_body, pose_offsets
from ikizulive_pipeline.ground_contact import airborne_height, floor_scale, hip_ground, jump_lift, pixels_per_metre, shared_jump
from ikizulive_pipeline.occlusion_geometry import Projector
from ikizulive_pipeline.occlusion_placement import place_hidden_behind
from ikizulive_pipeline.reconstruct import PLACEMENT_DEVIATION, PLACEMENT_REACH_M, off_the_wall, stayed_put
from ikizulive_pipeline.stage_path import solve_stage_path, stage_noise
from ikizulive_pipeline.stray_sightings import believable_slivers, stray_frames

FPS = 30.0
IMAGE = [[-173.7, 815], [2093.7, 815], [1354.3, 656], [565.7, 656]]
STAGE = [[-5, 0], [5, 0], [5, 6], [-5, 6]]
STANDING = {
    0: (0, 0.88), 1: (-0.1, 0.88), 4: (0.1, 0.88), 2: (-0.1, 0.5), 5: (0.1, 0.5), 3: (-0.1, 0.05), 6: (0.1, 0.05),
    7: (0, 1.1), 8: (0, 1.4), 9: (0, 1.5), 10: (0, 1.65), 11: (0.18, 1.38), 14: (-0.18, 1.38),
    12: (0.2, 1.1), 15: (-0.2, 1.1), 13: (0.2, 0.9), 16: (-0.2, 0.9),
}


def standing(frames):
    pose = np.zeros((frames, 17, 3))
    for joint, point in STANDING.items():
        pose[:, joint, :2] = point
    return pose


@pytest.fixture
def projector():
    return Projector(IMAGE, STAGE)


def dancer(projector, heights, kick=None, depth=3.0):
    n = len(heights)
    rng = np.random.default_rng(1)
    stage = np.c_[np.zeros(n), np.full(n, depth)]
    ground = projector.image(stage)
    scale = pixels_per_metre(projector, ground)
    pose = standing(n)
    ankles = np.stack([ground + np.c_[side * 0.1 * scale, -scale * heights] for side in (1, -1)], 1) + rng.normal(0, 2, (n, 2, 2))
    if kick is not None:
        ankles[kick, 0, 1] -= 0.5 * scale[kick]
        pose[kick, 6, 1] = 0.55
    hips = ground[:, 1] - scale * (0.88 + heights) + rng.normal(0, 2, n)
    everywhere = np.ones(n, bool)
    lift = jump_lift(ankles[:, :, 1].max(1), hips, floor_scale(projector, ankles[:, :, 1].max(1), everywhere, FPS), everywhere, FPS)
    observed = hip_ground(projector, ankles, ground[:, 0], lift, pose, scale)
    noise = stage_noise(projector.to_stage, ground, np.full((n, 2), 7.0))
    seen = np.ones(n, bool)
    return solve_stage_path(observed, noise, seen, seen, stage, FPS, 0.3), airborne_height(lift, FPS)


def test_jump_raises_the_dancer_instead_of_moving_them_back(projector):
    t = np.arange(150) / FPS
    heights = sum(np.clip(0.3 - 4.9 * (t - c) ** 2, 0, None) for c in (1.0, 1.6, 2.2, 3.5))
    path, found = dancer(projector, heights)
    assert np.abs(path[:, 1] - 3.0).max() < 0.2
    assert found[105] == pytest.approx(0.3, abs=0.06)


def test_kick_is_neither_a_jump_nor_a_step_back(projector):
    kick = np.zeros(150, bool)
    kick[60:78] = True
    path, found = dancer(projector, np.zeros(150), kick)
    assert np.abs(path[:, 1] - 3.0).max() < 0.2
    assert not found.any()


def test_walking_back_is_not_a_jump(projector):
    y = np.linspace(0.5, 5.5, 120)
    ground = projector.image(np.c_[np.zeros(120), y])
    scale = pixels_per_metre(projector, ground)
    assert not jump_lift(ground[:, 1], ground[:, 1] - 0.88 * scale, scale, np.ones(120, bool), FPS).any()


def test_hidden_dancer_jumps_with_the_group():
    heights = np.zeros((5, 10))
    heights[:4, 3:6] = 0.2
    seen = np.ones((5, 10), bool)
    seen[4] = False
    assert shared_jump(heights, seen)[4] == pytest.approx(0.2)
    heights[1:4] = 0
    assert not shared_jump(heights, seen).any()


@pytest.mark.parametrize("gap", [10, 40, 120, 240])
def test_hidden_stage_path_stays_between_its_ends(gap):
    n = gap + 160
    t = np.arange(n)
    hidden = (t >= 80) & (t < 80 + gap)
    x = np.where(t < 80, (t - 80) * 0.05, np.where(hidden, 0.0, (79 + gap - t) * 0.05))
    truth = np.c_[x, np.full(n, 3.0)]
    path = solve_stage_path(truth, np.full((n, 2), 0.1), ~hidden, ~hidden, np.c_[np.zeros(n), truth[:, 1]], FPS, 1.5)
    assert np.abs(path[hidden, 0]).max() < 0.15


@pytest.mark.parametrize("gap", [40, 120, 240])
def test_hidden_skeleton_does_not_drift_away(gap):
    n = gap + 160
    t = np.arange(n)
    hidden = (t >= 80) & (t < 80 + gap)
    pose = standing(n)
    scale = np.full(n, 160.0)
    root = np.tile([900.0, 500.0], (n, 1))
    points = pose_offsets(pose) * 160 + root[:, None] + [40, 0]
    conf = np.where(hidden[:, None], 0.0, 0.9) * np.ones((n, 17))
    out, _, _ = complete_body(points, conf, np.zeros((n, 17, 2)), np.zeros(n, bool), pose, scale, root, FPS)
    drift = np.linalg.norm(out[hidden][:, [5, 6, 11, 12]] - points[hidden][:, [5, 6, 11, 12]], axis=2)
    assert drift.max() < 8


def test_hidden_dancer_is_not_sent_across_the_stage_or_off_screen(projector):
    def person(name, x, y, occluded):
        u, v = projector.image(np.array([[x, y]]))[0]
        return {"member_id": name, "x": x, "y": y, "visible": True, "occluded": occluded, "bbox": [u - 40, v - 230, u + 40, v], "foot_uv": [u, v]}

    frames = [{"dancers": [person("hidden", 4.0, 3.0, 10 <= i < 70), person("cover", 1.2, 1.0, False)]} for i in range(80)]
    doc = {"video": {"width": 1920, "height": 1080, "fps": FPS}, "frames": frames}
    place_hidden_behind(doc, projector, FPS, PLACEMENT_REACH_M, PLACEMENT_DEVIATION, 12, exits=False)
    moved = [np.hypot(f["dancers"][0]["x"] - 4.0, f["dancers"][0]["y"] - 3.0) for f in frames]
    assert max(moved) < 0.3


def sighted(frames, where, likes, locked=(), accounted=()):
    track, rows = [], []
    for i in range(frames):
        x = where(i)
        box = [0, 0, 0, 0] if x is None else [x - 40, 400, x + 40, 630]
        track.append({"visible": True, "occluded": x is None, "bbox": box, "keypoints": [[(box[0] + box[2]) / 2, 480 + j, 0.9] for j in range(17)]})
        rows.append([] if x is None else [(0, {"bbox": box}, np.log([likes(i), 1 - likes(i)]))])
    return stray_frames(track, rows, 0, np.full(frames, 105.0), set(locked), FPS, [{k: np.array([5000.0, 480.0]) for k in (0, *accounted)}] * frames)


def test_a_few_frames_on_another_dancer_are_not_a_sighting():
    where = lambda i: 945.0 if i < 60 or i >= 160 else 700.0 if 128 <= i < 132 else None
    assert np.flatnonzero(sighted(200, where, lambda i: 0.95)).tolist() == [128, 129, 130, 131]
    assert not sighted(200, where, lambda i: 0.95, locked=[129]).any()


def test_a_glimpse_on_the_way_is_kept():
    where = lambda i: 945.0 - 2.5 * (np.clip(i, 60, 160) - 60) if i < 60 or i >= 160 or 108 <= i < 112 else None
    assert not sighted(220, where, lambda i: 0.95).any()


def test_a_view_of_someone_unaccounted_for_is_dropped_but_a_covered_member_is_kept():
    where = lambda i: 945.0 if i < 60 or i >= 160 else 860.0 if 90 <= i < 120 else None
    likes = lambda i: 0.95 if i < 60 or i >= 160 else 0.02
    assert sighted(200, where, likes)[90:120].all()
    assert not sighted(200, where, likes, accounted=[1]).any()


def test_a_matching_colour_on_someone_else_does_not_attract_a_hidden_dancer():
    known = np.ones(120, bool)
    known[40:80] = False
    across = np.where(known, 767.0, 0.0)
    scale = np.full(120, 100.0)
    assert not believable_slivers(known, across, {i: 948.0 for i in range(41, 68)}, scale, FPS)
    assert believable_slivers(known, across, {i: 775.0 for i in range(41, 68)}, scale, FPS) == set(range(41, 68))


def test_a_name_is_dropped_when_it_jumps_faster_than_anyone_can_move():
    where = lambda i: 455.0 if i < 20 else 1327.0 if i >= 26 else None
    assert np.flatnonzero(sighted(200, where, lambda i: 0.95)).tolist() == list(range(20))


def test_the_handrail_is_not_a_bib():
    rail = {(i, "polka"): [0.1, 500 + 3 * i, 540.0, 0, 0, 0, 0, 0.18, 1.0] for i in range(60)}
    bib = {(100 + i, "polka"): [0.4, 900, 531.0 + i % 9, 0, 0, 0, 0, 0.5, 1.0] for i in range(30)}
    assert off_the_wall({**rail, **bib}).keys() == bib.keys()


def test_a_name_sliding_onto_a_neighbour_is_cut_where_the_bib_changes():
    where = lambda i: 700.0 + 6 * np.clip(i - 100, 0, 15)
    stray = np.flatnonzero(sighted(200, where, lambda i: 0.95 if i < 108 else 0.05))
    assert abs(stray[0] - 108) <= 2 and stray[-1] == 199


def test_a_jump_at_the_back_of_the_stage_is_not_inflated(projector):
    t = np.arange(150) / FPS
    heights = np.clip(0.4 - 4.9 * (t - 2.5) ** 2, 0, None)
    path, found = dancer(projector, heights, depth=5.8)
    assert found.max() == pytest.approx(0.4, abs=0.08)
    assert np.abs(path[:, 1] - 5.8).max() < 0.25


def test_nobody_goes_higher_than_their_airtime_allows():
    lift = np.zeros(60)
    lift[20:28] = 1.5
    assert airborne_height(lift, FPS).max() < 0.2


def test_someone_seen_in_the_same_spot_before_and_after_stayed_there():
    known = np.ones(300, bool)
    known[50:140] = False
    known[180:240] = False
    path = np.zeros((300, 2))
    path[180:, 0] = np.linspace(0, 2, 120)
    trust = stayed_put(known, path, FPS)
    assert trust[50:140].all() and not trust[181:239].any()
