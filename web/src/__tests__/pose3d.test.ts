import { describe, expect, it } from "vitest";
import type { DancerObservation, Keypoint, Vec3 } from "@shared/schema/formation.ts";
import {
  createMannequinGeometries,
  createMannequinRig,
  disposeMannequinGeometries,
  disposeMannequinMaterials,
  updateMannequinRig,
} from "../lib/mannequin3d";
import { H36M, buildSkeleton3D, computeJointVisibility } from "../lib/pose3d";

function emptyKeypoints(): Keypoint[] {
  return Array.from({ length: 17 }, () => [0, 0, 0] as Keypoint);
}

function makeObservation(keypoints: Keypoint[]): DancerObservation {
  return {
    track_id: 1,
    member_id: "polka",
    x: 0,
    y: 2,
    raw_x: 0,
    raw_y: 2,
    heading: -Math.PI / 2,
    bbox: [500, 200, 580, 420],
    foot_uv: [540, 420],
    keypoints,
    confidence: 0.9,
    visible: true,
    partial: true,
    anchor: "shoulders",
  };
}

describe("visible-only 3D bones", () => {
  it("treats empty keypoints as all 17 hidden without observed evidence", () => {
    const vis = computeJointVisibility(makeObservation([]));
    expect(vis).toHaveLength(17);
    expect(vis.every((v) => !v)).toBe(true);
  });

  it("hides legs, pelvis, and unconfident arms when only head + shoulders + left arm are confident", () => {
    const kps = emptyKeypoints();
    kps[0] = [540, 220, 0.92];
    kps[5] = [520, 260, 0.88];
    kps[6] = [560, 260, 0.85];
    kps[7] = [500, 300, 0.8];
    kps[9] = [485, 340, 0.75];
    kps[11] = [525, 350, 0.12];
    kps[12] = [555, 350, 0.1];
    kps[15] = [520, 420, 0.05];
    kps[16] = [560, 420, 0.05];

    const dancer = makeObservation(kps);
    const skeleton = buildSkeleton3D(dancer, false);

    expect(skeleton.jointVisible[H36M.HEAD_TOP]).toBe(true);
    expect(skeleton.jointVisible[H36M.THORAX]).toBe(true);
    expect(skeleton.jointVisible[H36M.L_SHOULDER]).toBe(true);
    expect(skeleton.jointVisible[H36M.L_ELBOW]).toBe(true);
    expect(skeleton.jointVisible[H36M.L_WRIST]).toBe(true);
    expect(skeleton.jointVisible[H36M.PELVIS]).toBe(false);
    expect(skeleton.jointVisible[H36M.SPINE]).toBe(false);
    expect(skeleton.jointVisible[H36M.L_HIP]).toBe(false);
    expect(skeleton.jointVisible[H36M.L_ANKLE]).toBe(false);
    expect(skeleton.jointVisible[H36M.R_ELBOW]).toBe(false);

    const geos = createMannequinGeometries();
    const rig = createMannequinRig(geos, 1);
    updateMannequinRig(rig, skeleton, "polka", "#fae264", false, false, false);

    expect(rig.headGroup.visible).toBe(true);
    expect(rig.torsoMesh.visible).toBe(true);
    expect(rig.bibMesh.visible).toBe(true);
    expect(rig.lUpperArm.visible).toBe(true);
    expect(rig.lForearm.visible).toBe(true);

    expect(rig.pelvisMesh.visible).toBe(false);
    expect(rig.lThigh.visible).toBe(false);
    expect(rig.lCalf.visible).toBe(false);
    expect(rig.lShoe.visible).toBe(false);
    expect(rig.rThigh.visible).toBe(false);
    expect(rig.rCalf.visible).toBe(false);
    expect(rig.rShoe.visible).toBe(false);
    expect(rig.rUpperArm.visible).toBe(false);
    expect(rig.rForearm.visible).toBe(false);

    expect(rig.materials.bib.transparent).toBe(false);
    expect(rig.materials.bib.opacity).toBe(1);

    disposeMannequinMaterials(rig.materials);
    disposeMannequinGeometries(geos);
  });
});

describe("kneeling and sitting 3D grounding", () => {
  const LOWER_JOINTS = [
    H36M.L_ANKLE,
    H36M.R_ANKLE,
    H36M.L_KNEE,
    H36M.R_KNEE,
    H36M.PELVIS,
    H36M.L_HIP,
    H36M.R_HIP,
  ] as const;

  it("grounds pose_3d kneeling/sitting poses using minimum visible lower-body joint y >= 0.04", () => {
    const pose3d: Vec3[] = Array.from({ length: 17 }, () => [0, 0.5, 0] as Vec3);
    pose3d[H36M.PELVIS] = [0, 0.18, 0];
    pose3d[H36M.R_HIP] = [0.1, 0.18, 0];
    pose3d[H36M.R_KNEE] = [0.12, -0.18, 0.25];
    pose3d[H36M.R_ANKLE] = [0.12, -0.02, -0.15];
    pose3d[H36M.L_HIP] = [-0.1, 0.18, 0];
    pose3d[H36M.L_KNEE] = [-0.12, -0.14, 0.25];
    pose3d[H36M.L_ANKLE] = [-0.12, 0.0, -0.15];
    pose3d[H36M.SPINE] = [0, 0.42, 0];
    pose3d[H36M.THORAX] = [0, 0.68, 0];
    pose3d[H36M.NECK] = [0, 0.78, 0];
    pose3d[H36M.HEAD_TOP] = [0, 1.0, 0];

    const kps = emptyKeypoints();
    for (let i = 0; i < 17; i++) {
      kps[i] = [540, 300, 0.9];
    }

    const dancer: DancerObservation = {
      ...makeObservation(kps),
      partial: false,
      anchor: "ankles",
      pose_3d: pose3d,
    };

    const skeleton = buildSkeleton3D(dancer, false);
    const lowerYs = LOWER_JOINTS.filter((idx) => skeleton.jointVisible[idx]).map(
      (idx) => skeleton.joints[idx][1],
    );
    expect(Math.min(...lowerYs)).toBeCloseTo(0.04);
    for (const y of lowerYs) {
      expect(y).toBeGreaterThanOrEqual(0.04 - 1e-6);
    }
    expect(skeleton.joints[H36M.R_ANKLE][1]).toBeCloseTo(0.2);
  });

  it("grounds COCO-17 fallback kneeling poses cleanly with knees lower in image than ankles", () => {
    const kps = emptyKeypoints();
    kps[0] = [540, 240, 0.9];
    kps[5] = [520, 280, 0.9];
    kps[6] = [560, 280, 0.9];
    kps[11] = [525, 360, 0.85];
    kps[12] = [555, 360, 0.85];
    kps[13] = [520, 420, 0.85];
    kps[14] = [560, 425, 0.85];
    kps[15] = [525, 390, 0.85];
    kps[16] = [555, 390, 0.85];

    const dancer: DancerObservation = {
      ...makeObservation(kps),
      partial: false,
      anchor: "ankles",
      foot_uv: [540, 425],
    };

    const skeleton = buildSkeleton3D(dancer, false);
    const lowerYs = LOWER_JOINTS.filter((idx) => skeleton.jointVisible[idx]).map(
      (idx) => skeleton.joints[idx][1],
    );
    expect(Math.min(...lowerYs)).toBeCloseTo(0.04);
    for (const y of lowerYs) {
      expect(y).toBeGreaterThanOrEqual(0.04 - 1e-6);
    }
    expect(skeleton.joints[H36M.L_ANKLE][1]).toBeGreaterThan(0.04);
  });
});

describe("occluded dancer uncertainty", () => {
  it("never marks synthetic or occluded poses as observed joints", () => {
    const pose3d: Vec3[] = Array.from({ length: 17 }, () => [0, 0.9, 0] as Vec3);
    pose3d[H36M.PELVIS] = [0, 0.85, 0];
    pose3d[H36M.R_HIP] = [0.1, 0.85, 0];
    pose3d[H36M.R_KNEE] = [0.1, 0.45, 0.03];
    pose3d[H36M.R_ANKLE] = [0.1, 0.1, 0];
    pose3d[H36M.L_HIP] = [-0.1, 0.85, 0];
    pose3d[H36M.L_KNEE] = [-0.1, 0.45, 0.03];
    pose3d[H36M.L_ANKLE] = [-0.1, 0.08, 0];
    pose3d[H36M.SPINE] = [0, 1.05, 0];
    pose3d[H36M.THORAX] = [0, 1.32, 0];
    pose3d[H36M.NECK] = [0, 1.42, 0];
    pose3d[H36M.HEAD_TOP] = [0, 1.65, 0];
    pose3d[H36M.L_SHOULDER] = [-0.17, 1.34, 0];
    pose3d[H36M.L_ELBOW] = [-0.24, 1.08, 0.02];
    pose3d[H36M.L_WRIST] = [-0.28, 0.86, 0.06];
    pose3d[H36M.R_SHOULDER] = [0.17, 1.34, 0];
    pose3d[H36M.R_ELBOW] = [0.24, 1.08, 0.02];
    pose3d[H36M.R_WRIST] = [0.28, 0.86, 0.06];

    const dancer: DancerObservation = {
      ...makeObservation(emptyKeypoints()),
      visible: true,
      occluded: true,
      partial: false,
      pose_3d: pose3d,
    };

    const skeleton = buildSkeleton3D(dancer, false);
    expect(skeleton.fromPose3D).toBe(true);
    expect(skeleton.jointVisible).toHaveLength(17);
    expect(skeleton.jointVisible.every((v) => !v)).toBe(true);

    const geos = createMannequinGeometries();
    const rig = createMannequinRig(geos, 1);
    updateMannequinRig(rig, skeleton, "polka", "#fae264", false, false, true);

    expect(rig.torsoMesh.visible).toBe(false);
    expect(rig.pelvisMesh.visible).toBe(false);
    expect(rig.lThigh.visible).toBe(false);
    expect(rig.rCalf.visible).toBe(false);
    expect(rig.headGroup.visible).toBe(false);

    disposeMannequinMaterials(rig.materials);
    disposeMannequinGeometries(geos);
  });
});
