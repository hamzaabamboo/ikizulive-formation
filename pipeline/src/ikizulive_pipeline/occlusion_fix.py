from __future__ import annotations

from .occlusion_geometry import Projector
from .occlusion_claims import claim_unassigned, revert_jumping_claims
from .occlusion_placement import place_hidden_behind
from .occlusion_speed import enforce_speed, final_speed_clamp
from .occlusion_keypoints import clean_all_keypoints

MAX_ROUNDS = 4
REFINE_ROUNDS = 2


def fix_document(doc: dict, raw_frames: list, homography: dict) -> dict:
    proj = Projector(homography["image_points"], homography["stage_points"])
    fps = float(doc["video"]["fps"])
    claimed = claim_unassigned(doc, raw_frames, proj, fps)
    reverted = 0
    placed: dict = {}
    for _ in range(MAX_ROUNDS):
        placed = place_hidden_behind(doc, proj, fps)
        step = revert_jumping_claims(doc, fps)
        reverted += step
        if step == 0:
            break
    speed = enforce_speed(doc, proj, fps)
    for _ in range(REFINE_ROUNDS):
        placed = place_hidden_behind(doc, proj, fps)
        speed = enforce_speed(doc, proj, fps)
    limbs = clean_all_keypoints(doc, raw_frames)
    final = final_speed_clamp(doc, fps)
    return {"claimed": claimed, "reverted": reverted, **placed, **speed, "keypoints_cleaned": limbs, "final_speed_moves": final}
