from __future__ import annotations

import json
from pathlib import Path

import anny
import torch

HEAD_PREFIXES = ("oris", "special", "levator", "risorius", "temporalis", "oculi", "orbicularis", "eye", "tongue")


def main() -> None:
    model = anny.create_fullbody_model(local_changes=True, pose_parameterization="root_relative_world", remove_unattached_vertices=False)
    labels = list(model.bone_labels)
    out = model()
    verts = out["vertices"][0]
    heads = out["bone_poses"][0, :, :3, -1]
    head, eyes = heads[labels.index("head")], 0.5 * (heads[labels.index("eye.L")] + heads[labels.index("eye.R")])
    up = head - heads[labels.index("neck01")]
    forward = eyes - head
    forward = forward - (forward @ up) / (up @ up) * up
    forward = forward / forward.norm()
    head_ids = {i for i, n in enumerate(labels) if n in ("head", "jaw") or n.startswith(HEAD_PREFIXES)}
    dominant = model.vertex_bone_indices.gather(1, model.vertex_bone_weights.argmax(dim=1, keepdim=True)).flatten()
    on_head = torch.tensor([int(b) in head_ids for b in dominant.tolist()])
    in_base = dominant != labels.index("root")
    score = (verts - eyes) @ forward
    score[~(on_head & in_base)] = -1e9
    nose = int(score.argmax())
    extent = lambda m: [round(float(v), 3) for v in (verts[m].max(0).values - verts[m].min(0).values)]
    result = {
        "num_vertices": len(verts),
        "body_vertices": int(in_base.sum()),
        "root_only_vertices": torch.nonzero(~in_base).flatten().tolist(),
        "nose_vertex": nose,
        "nose_forward_of_eyes_m": round(float(score[nose]), 4),
        "extent_all_m": extent(torch.ones(len(verts), dtype=torch.bool)),
        "extent_base_m": extent(in_base),
    }
    print(json.dumps(result))
    Path("body_vertices.json").write_text(json.dumps({"nose_vertex": nose, "body_vertices": torch.nonzero(in_base).flatten().tolist()}))
    Path("bone_labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    main()
