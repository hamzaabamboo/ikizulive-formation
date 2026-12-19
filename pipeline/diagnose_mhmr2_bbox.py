from __future__ import annotations

import argparse
import json
from collections import Counter

import cv2
import torch
from multihmr2 import init_hmr_session
from multihmr2.utils import perspective_projection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bone-labels", required=True)
    parser.add_argument("--frame", type=int, required=True)
    args = parser.parse_args()
    labels = json.load(open(args.bone_labels))
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    _, bgr = cap.read()
    session = init_hmr_session(args.checkpoint)
    pred = session(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    persons = pred.persons
    K = pred.K.float().reshape(-1, 3, 3)[:1].expand(len(pred), 3, 3)
    v2d = perspective_projection(persons.v3d.float(), K)
    import anny
    model = anny.create_fullbody_model(local_changes=True, pose_parameterization="root_relative_world", remove_unattached_vertices=False)
    dominant = model.vertex_bone_indices.gather(1, model.vertex_bone_weights.argmax(dim=1, keepdim=True)).flatten().cpu()
    for p in range(len(pred)):
        j = persons.j2d[p].float()
        jlo, jhi = j.min(0).values, j.max(0).values
        pad = 0.25 * (jhi[1] - jlo[1])
        out = ((v2d[p] < jlo - pad) | (v2d[p] > jhi + pad)).any(dim=1)
        bones = Counter(labels[int(b)] for b in dominant[out].tolist())
        vlo, vhi = v2d[p].min(0).values, v2d[p].max(0).values
        print(json.dumps({
            "person": p,
            "joint_box": [round(float(x), 1) for x in (*jlo, *jhi)],
            "vertex_box": [round(float(x), 1) for x in (*vlo, *vhi)],
            "outlier_vertices": int(out.sum()),
            "outlier_bones": bones.most_common(6),
            "outlier_ids_sample": torch.nonzero(out).flatten()[:12].tolist(),
        }))


if __name__ == "__main__":
    main()
