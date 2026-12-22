import { describe, expect, it } from "vitest";
import * as THREE from "three";
import { BONE, REST, SIZE, restBones } from "../lib/figure/body";
import { CHARACTERS, NEUTRAL } from "../lib/figure/characters";
import { createPose, poseFigure } from "../lib/figure/pose";
import { ShapeBuilder } from "../lib/figure/shapes";
import { IKIZULIVE_ROSTER } from "../lib/formationLookup";
import { finalizeSkeleton, type Vec3 } from "../lib/pose3d";

const STANDING: Vec3[] = [
  [0, 0.9, 0], [-0.1, 0.88, 0], [-0.11, 0.47, 0.03], [-0.12, 0.06, 0], [0.1, 0.88, 0], [0.11, 0.47, 0.03], [0.12, 0.06, 0],
  [0, 1.1, 0], [0, 1.32, 0], [0, 1.42, 0.02], [0, 1.62, 0.03],
  [0.17, 1.36, 0], [0.42, 1.36, 0], [0.42, 1.6, 0], [-0.17, 1.36, 0], [-0.27, 1.12, 0.02], [-0.33, 0.9, 0.1],
];

const KNEELING = STANDING.map((p, i): Vec3 => {
  if (i === 2 || i === 5) return [p[0], 0.05, 0.3];
  if (i === 3 || i === 6) return [p[0], 0.05, -0.1];
  return [p[0], p[1] - 0.45, p[2]];
});

function posed(joints: Vec3[]) {
  const pose = createPose();
  poseFigure(finalizeSkeleton(joints, joints.map(() => true), [0, 0, 1], false, true), pose);
  return pose;
}

function lowest(pose: ReturnType<typeof posed>, geometry: THREE.BufferGeometry, tail: THREE.Vector3): number {
  const rest = restBones(tail);
  const position = geometry.getAttribute("position");
  const bones = geometry.getAttribute("skinIndex");
  const weights = geometry.getAttribute("skinWeight");
  let low = Infinity;
  for (let i = 0; i < position.count; i++) {
    let y = 0;
    for (let k = 0; k < 4; k++) {
      const bone = bones.getComponent(i, k);
      const p = new THREE.Vector3().fromBufferAttribute(position, i).sub(rest[bone]).applyQuaternion(pose.rotation[bone]).add(pose.position[bone]);
      y += p.y * weights.getComponent(i, k);
    }
    if (bones.getComponent(i, 0) >= BONE.L_THIGH && bones.getComponent(i, 0) <= BONE.R_FOOT) low = Math.min(low, y);
  }
  return low;
}

function geometryOf(id: string): THREE.BufferGeometry {
  const builder = new ShapeBuilder();
  CHARACTERS[id].build(builder);
  return builder.build();
}

describe("low-poly figures", () => {
  it("gives every member her own light model with valid skinning", () => {
    const sizes = new Set<string>();
    for (const { id } of IKIZULIVE_ROSTER) {
      expect(CHARACTERS[id], id).toBeDefined();
      const geometry = geometryOf(id);
      const position = geometry.getAttribute("position");
      const weights = geometry.getAttribute("skinWeight");
      expect(position.count).toBeLessThan(1200);
      for (let i = 0; i < position.count; i++) {
        expect(Number.isFinite(position.getX(i) + position.getY(i) + position.getZ(i))).toBe(true);
        expect(weights.getX(i) + weights.getY(i) + weights.getZ(i) + weights.getW(i)).toBeCloseTo(1, 4);
      }
      sizes.add(Array.from(geometry.getAttribute("color").array.slice(0, 3000)).map((c) => c.toFixed(2)).join());
    }
    expect(sizes.size).toBe(IKIZULIVE_ROSTER.length);
    const builder = new ShapeBuilder();
    NEUTRAL.build(builder);
    expect(builder.build().getAttribute("position").count).toBeGreaterThan(300);
  });

  it("stands on the floor and keeps the head on top", () => {
    const pose = posed(STANDING);
    expect(Math.abs(lowest(pose, geometryOf("akira"), CHARACTERS.akira.tail))).toBeLessThan(0.02);
    expect(pose.top.y).toBeGreaterThan(1.4);
    expect(pose.top.y).toBeLessThan(1.65);
  });

  it("rests on the knees when kneeling instead of sinking or floating", () => {
    const pose = posed(KNEELING);
    const low = lowest(pose, geometryOf("akira"), CHARACTERS.akira.tail);
    expect(low).toBeGreaterThan(-0.035);
    expect(low).toBeLessThan(0.03);
    expect(pose.position[BONE.PELVIS].y).toBeLessThan(0.6);
  });

  it("points each limb the way the dancer does", () => {
    const { position } = posed(STANDING);
    const upper = position[BONE.L_FORE].clone().sub(position[BONE.L_ARM]);
    expect(upper.length()).toBeCloseTo(SIZE.upperArm, 3);
    expect(upper.normalize().x).toBeGreaterThan(0.98);
    const shin = position[BONE.L_FOOT].clone().sub(position[BONE.L_SHIN]);
    expect(shin.normalize().y).toBeLessThan(-0.98);
    expect(position[BONE.HEAD].y).toBeGreaterThan(REST.shoulderY - 0.1);
  });
});
