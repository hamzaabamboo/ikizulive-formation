import { describe, expect, it } from "vitest";
import * as THREE from "three";
import { VIDEO_FRAME, cropFor, regionOf, videoView } from "../lib/cameraLens";

const SHOT = { x: 0.01, distance: 3.34, height: 2.01, pitch: 0.03, yaw: -0.02, focal_px: 862.9 };

function filmed(x: number, y: number, z: number): [number, number] {
  const dx = x - SHOT.x;
  const dy = y + SHOT.distance;
  const dz = z - SHOT.height;
  const side = dx * Math.cos(SHOT.yaw) - dy * Math.sin(SHOT.yaw);
  const ahead = dx * Math.sin(SHOT.yaw) + dy * Math.cos(SHOT.yaw);
  const depth = ahead * Math.cos(SHOT.pitch) - dz * Math.sin(SHOT.pitch);
  const up = ahead * Math.sin(SHOT.pitch) + dz * Math.cos(SHOT.pitch);
  return [960 + (SHOT.focal_px * side) / depth, 540 - (SHOT.focal_px * up) / depth];
}

describe("video camera view", () => {
  it("puts stage points on the same pixels as the fitted camera, mirrored too", () => {
    for (const mirror of [false, true]) {
      const view = videoView(SHOT, mirror);
      const camera = new THREE.PerspectiveCamera(view.fov, VIDEO_FRAME.w / VIDEO_FRAME.h, 0.1, 100);
      camera.position.copy(view.pos);
      camera.lookAt(view.target);
      camera.updateMatrixWorld();
      for (const [x, y, z] of [[0, 3, 0], [-3.2, 4.5, 1.6], [2.1, 1.2, 0.9]]) {
        const ndc = new THREE.Vector3(mirror ? -x : x, z, -y).project(camera);
        const [u, v] = filmed(x, y, z);
        expect(((ndc.x + 1) / 2) * 1920).toBeCloseTo(mirror ? 1920 - u : u, 0);
        expect(((1 - ndc.y) / 2) * 1080).toBeCloseTo(v, 0);
      }
    }
  });

  it("crops to the dancers at any panel shape without cutting them", () => {
    const view = videoView(SHOT, false);
    const region = regionOf([new THREE.Vector3(-2, 0, -4), new THREE.Vector3(2, 1.7, -3)], view);
    for (const aspect of [0.7, 1.15, 2.4]) {
      const crop = cropFor(region, aspect);
      expect(crop.w / crop.h).toBeCloseTo(aspect, 5);
      expect(crop.x).toBeLessThanOrEqual(region.x + 1e-6);
      expect(crop.x + crop.w).toBeGreaterThanOrEqual(region.x + region.w - 1e-6);
      expect(crop.y).toBeLessThanOrEqual(region.y + 1e-6);
      expect(crop.y + crop.h).toBeGreaterThanOrEqual(region.y + region.h - 1e-6);
    }
  });
});
