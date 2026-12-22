import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from apply_placements import place
from compact_tracks import decode_track, encode_track
from ikizulive_pipeline.video_camera import KEYS, fit_camera, project

CAMERA = dict(zip(KEYS, [0.01, 3.4, 2.0, 0.01, -0.002, 870.0]))
POSE = [[0, 0.9, 0], [-0.1, 0.9, 0], [-0.1, 0.5, 0], [-0.1, 0.06, 0], [0.1, 0.9, 0], [0.1, 0.5, 0.3], [0.1, 0.2, 0.1], [0, 1.1, 0],
        [0, 1.3, 0], [0, 1.4, 0], [0, 1.6, 0], [0.2, 1.3, 0], [0.4, 1.5, 0], [0.5, 1.7, 0], [-0.2, 1.3, 0], [-0.2, 1.1, 0], [-0.2, 0.9, 0]]


def dancer(x, y, occluded=False):
    return {"x": x, "y": y, "z": 0.0, "occluded": occluded, "partial": False, "visible": True, "pose_stable": True, "is_airborne": False,
            "anchor": "hips", "heading": -1.2, "bbox": [900.0, 500.0, 980.0, 800.0], "foot_uv": [940.0, 800.0],
            "keypoints": [[900.0 + i, 500.0 + 10 * i, 0.9] for i in range(17)], "pose_3d": [list(map(float, p)) for p in POSE]}


def test_tracks_survive_a_round_trip():
    frames = [dancer(1 + i / 100, 3.0) for i in range(5)] + [None] + [dancer(1.5, 3.2, True)]
    data = encode_track(frames)
    decoded = decode_track({"data": data, "absent": [5]}, 7)
    assert decoded[5] is None
    assert encode_track(decoded) == data
    assert decoded[6]["x"] == 1.5 and decoded[6]["occluded"] is True


def test_hidden_dancer_mirrors_her_partner_and_rejoins_her_own_path():
    tracks = {"partner": [dancer(1.4, 4.2) for _ in range(60)], "hidden": [dancer(5.0, 2.9) for _ in range(40)] + [dancer(-1.3, 4.2) for _ in range(20)]}
    place(tracks, {"member": "hidden", "frames": [0, 40], "like": "partner", "mirror": True, "fade": 1}, CAMERA)
    first = tracks["hidden"][0]
    assert (first["x"], first["y"]) == pytest.approx((-1.4, 4.2))
    assert first["occluded"] is True
    assert first["pose_3d"][14] == pytest.approx([-0.2, 1.3, 0])
    assert first["pose_3d"][16] == pytest.approx([-0.5, 1.7, 0])
    steps = [abs(a["x"] - b["x"]) for a, b in zip(tracks["hidden"], tracks["hidden"][1:])]
    assert max(steps) < 0.2
    assert project(CAMERA, [[-1.4, 4.2, 0.0]])[0] == pytest.approx(first["foot_uv"], abs=0.1)


def test_camera_fit_recovers_the_camera():
    rng = np.random.default_rng(1)
    points = np.column_stack([rng.uniform(-4, 4, 400), rng.uniform(1, 6, 400), rng.uniform(0, 1.7, 400)])
    camera, error = fit_camera(points, project(CAMERA, points) + rng.normal(0, 2, (400, 2)))
    assert error < 4
    assert camera["distance"] == pytest.approx(3.4, abs=0.15)
    assert camera["height"] == pytest.approx(2.0, abs=0.05)
