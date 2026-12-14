import { describe, expect, it } from "vitest";
import type { DancerObservation, FormationDocument } from "@shared/schema/formation.ts";
import {
  collectTrailsByTrack,
  interpolateDancersAtTime,
} from "../lib/formationLookup";
import { createDemoFormationDocument } from "../lib/demoFormation";

function makeDancer(overrides: Partial<DancerObservation>): DancerObservation {
  return {
    track_id: 1,
    member_id: "polka",
    x: 0,
    y: 2,
    z: 0,
    raw_x: 0,
    raw_y: 2,
    heading: -Math.PI / 2,
    bbox: [100, 100, 160, 280],
    foot_uv: [130, 280],
    keypoints: [],
    confidence: 0.9,
    visible: true,
    ...overrides,
  };
}

function makeDoc(frames: { frame_idx: number; t: number; dancers: DancerObservation[] }[]): FormationDocument {
  const base = createDemoFormationDocument();
  return {
    ...base,
    frames,
  };
}

describe("formationLookup visible-only rules", () => {
  it("handles bracket boundary visibility at alpha = 0.5 without double-blanking", () => {
    const doc = makeDoc([
      {
        frame_idx: 0,
        t: 0,
        dancers: [
          makeDancer({ track_id: 1, x: 0, visible: true, partial: true, anchor: "shoulders" }),
          makeDancer({ track_id: 2, x: 1, visible: false }),
          makeDancer({ track_id: 3, x: 2, visible: true }),
        ],
      },
      {
        frame_idx: 1,
        t: 0.1,
        dancers: [
          makeDancer({ track_id: 1, x: 0.5, visible: true, partial: true, anchor: "shoulders" }),
          makeDancer({ track_id: 2, x: 1.5, visible: true }),
          makeDancer({ track_id: 3, x: 2.5, visible: false }),
        ],
      },
    ]);

    const atStart = interpolateDancersAtTime(doc, 0);
    expect(atStart.map((d) => d.track_id)).toEqual([1, 3]);

    const beforeMid = interpolateDancersAtTime(doc, 0.04);
    expect(beforeMid.map((d) => d.track_id)).toEqual([1, 3]);
    expect(beforeMid.find((d) => d.track_id === 3)?.x).toBe(2);

    const atMid = interpolateDancersAtTime(doc, 0.05);
    expect(atMid.map((d) => d.track_id)).toEqual([1, 2]);
    expect(atMid[0].x).toBeCloseTo(0.25);
    expect(atMid[0].visible).toBe(true);
    expect(atMid[0].partial).toBe(true);
    expect(atMid[0].anchor).toBe("shoulders");
    expect(atMid[1].x).toBe(1.5);
  });

  it("limits a 1-frame dropout to a single frame interval", () => {
    const doc = makeDoc([
      { frame_idx: 0, t: 0.0, dancers: [makeDancer({ track_id: 1, x: 1, visible: true })] },
      { frame_idx: 1, t: 0.1, dancers: [makeDancer({ track_id: 1, x: 9, visible: false })] },
      { frame_idx: 2, t: 0.2, dancers: [makeDancer({ track_id: 1, x: 2, visible: true })] },
    ]);

    expect(interpolateDancersAtTime(doc, 0.04).map((d) => d.x)).toEqual([1]);
    expect(interpolateDancersAtTime(doc, 0.05)).toEqual([]);
    expect(interpolateDancersAtTime(doc, 0.1)).toEqual([]);
    expect(interpolateDancersAtTime(doc, 0.14)).toEqual([]);
    expect(interpolateDancersAtTime(doc, 0.16).map((d) => d.x)).toEqual([2]);
  });

  it("lerps keypoint confidence when both sides > 0.05 and steps cleanly when one side is 0", () => {
    const doc = makeDoc([
      {
        frame_idx: 0,
        t: 0.0,
        dancers: [
          makeDancer({
            track_id: 1,
            keypoints: [
              [100, 200, 0.45],
              [120, 220, 0.8],
            ],
          }),
        ],
      },
      {
        frame_idx: 1,
        t: 0.1,
        dancers: [
          makeDancer({
            track_id: 1,
            keypoints: [
              [110, 210, 0.25],
              [0, 0, 0],
            ],
          }),
        ],
      },
    ]);

    const firstHalf = interpolateDancersAtTime(doc, 0.04)[0];
    expect(firstHalf.keypoints[0][2]).toBeCloseTo(0.37);
    expect(firstHalf.keypoints[1]).toEqual([120, 220, 0.8]);

    const secondHalf = interpolateDancersAtTime(doc, 0.06)[0];
    expect(secondHalf.keypoints[0][2]).toBeCloseTo(0.33);
    expect(secondHalf.keypoints[1]).toEqual([0, 0, 0]);
  });

  it("resets trails across visible === false and time gaps > 0.2s", () => {
    const doc = makeDoc([
      { frame_idx: 0, t: 0.0, dancers: [makeDancer({ track_id: 1, x: 0, y: 1, visible: true })] },
      { frame_idx: 1, t: 0.1, dancers: [makeDancer({ track_id: 1, x: 0.5, y: 1, visible: true })] },
      { frame_idx: 2, t: 0.2, dancers: [makeDancer({ track_id: 1, x: 5, y: 5, visible: false })] },
      { frame_idx: 3, t: 0.3, dancers: [makeDancer({ track_id: 1, x: 2, y: 2, visible: true })] },
      { frame_idx: 4, t: 0.4, dancers: [makeDancer({ track_id: 1, x: 2.2, y: 2, visible: true })] },
      { frame_idx: 5, t: 0.75, dancers: [makeDancer({ track_id: 1, x: -3, y: 4, visible: true })] },
      { frame_idx: 6, t: 0.85, dancers: [makeDancer({ track_id: 1, x: -2.8, y: 4, visible: true })] },
    ]);

    const trails = collectTrailsByTrack(doc, 0.85, 1.5);
    const t1 = trails.get(1);
    expect(t1).toBeDefined();
    expect(t1?.map((p) => p.x)).toEqual([-3, -2.8]);

    const beforeGap = collectTrailsByTrack(doc, 0.4, 1.5);
    expect(beforeGap.get(1)?.map((p) => p.x)).toEqual([2, 2.2]);
  });

  it("interpolates pose_3d and preserves trails continuously across occluded: true frames", () => {
    const poseA = Array.from({ length: 17 }, () => [0, 1, 0] as [number, number, number]);
    const poseB = Array.from({ length: 17 }, () => [2, 1, 0] as [number, number, number]);
    const doc = makeDoc([
      {
        frame_idx: 0,
        t: 0.0,
        dancers: [makeDancer({ track_id: 1, x: 0, y: 2, visible: true, occluded: false, pose_3d: poseA })],
      },
      {
        frame_idx: 1,
        t: 0.1,
        dancers: [makeDancer({ track_id: 1, x: 1, y: 2, visible: true, occluded: true, pose_3d: poseB })],
      },
      {
        frame_idx: 2,
        t: 0.2,
        dancers: [makeDancer({ track_id: 1, x: 2, y: 2, visible: true, occluded: false, pose_3d: poseB })],
      },
    ]);

    const mid = interpolateDancersAtTime(doc, 0.05)[0];
    expect(mid.occluded).toBe(true);
    expect(mid.pose_3d?.[0]).toEqual([1, 1, 0]);

    const trails = collectTrailsByTrack(doc, 0.2, 1.5);
    expect(trails.get(1)?.map((p) => p.x)).toEqual([0, 1, 2]);
  });
});
