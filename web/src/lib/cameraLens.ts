import * as THREE from "three";
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { VideoCamera } from "@shared/schema/formation.ts";
import { STAGE_FOV_DEG } from "./cameraFit";

export interface PixelBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface VideoLens {
  fov: number;
  region: PixelBox;
}

export const VIDEO_FRAME = { w: 1920, h: 1080 };
const REGION_PAD = 0.04;
const STAGE_CENTER_M = 3;
const LOWEST_ORBIT = Math.PI * 0.485;
const LOWEST_VIDEO_ORBIT = Math.PI * 0.58;

export function videoView(shot: VideoCamera, mirror: boolean): { pos: THREE.Vector3; target: THREE.Vector3; fov: number } {
  const side = mirror ? -1 : 1;
  const pos = new THREE.Vector3(side * shot.x, shot.height, shot.distance);
  const ahead = new THREE.Vector3(
    side * Math.sin(shot.yaw) * Math.cos(shot.pitch),
    -Math.sin(shot.pitch),
    -Math.cos(shot.yaw) * Math.cos(shot.pitch),
  );
  return {
    pos,
    target: pos.clone().addScaledVector(ahead, shot.distance + STAGE_CENTER_M),
    fov: THREE.MathUtils.radToDeg(2 * Math.atan(VIDEO_FRAME.h / 2 / shot.focal_px)),
  };
}

export function regionOf(points: THREE.Vector3[], view: { pos: THREE.Vector3; target: THREE.Vector3; fov: number }): PixelBox {
  const camera = new THREE.PerspectiveCamera(view.fov, VIDEO_FRAME.w / VIDEO_FRAME.h, 0.1, 100);
  camera.position.copy(view.pos);
  camera.lookAt(view.target);
  camera.updateMatrixWorld();
  const box = new THREE.Box2();
  const ndc = new THREE.Vector3();
  for (const p of points) {
    ndc.copy(p).project(camera);
    box.expandByPoint(new THREE.Vector2(((ndc.x + 1) / 2) * VIDEO_FRAME.w, ((1 - ndc.y) / 2) * VIDEO_FRAME.h));
  }
  const pad = VIDEO_FRAME.w * REGION_PAD;
  const left = Math.max(0, box.min.x - pad);
  const top = Math.max(0, box.min.y - pad);
  return {
    x: left,
    y: top,
    w: Math.min(VIDEO_FRAME.w, box.max.x + pad) - left,
    h: Math.min(VIDEO_FRAME.h, box.max.y + pad) - top,
  };
}

export function cropFor({ x, y, w, h }: PixelBox, aspect: number): PixelBox {
  const width = Math.max(w, h * aspect);
  const height = width / aspect;
  const inside = (start: number, size: number, full: number) =>
    size >= full ? (full - size) / 2 : Math.max(0, Math.min(full - size, start));
  return {
    x: inside(x + (w - width) / 2, width, VIDEO_FRAME.w),
    y: inside(y + (h - height) / 2, height, VIDEO_FRAME.h),
    w: width,
    h: height,
  };
}

export function applyLens(
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls,
  lens: VideoLens | null | undefined,
  aspect: number,
): void {
  controls.maxPolarAngle = lens ? LOWEST_VIDEO_ORBIT : LOWEST_ORBIT;
  if (lens) {
    const crop = cropFor(lens.region, aspect);
    camera.fov = lens.fov;
    camera.setViewOffset(VIDEO_FRAME.w, VIDEO_FRAME.h, crop.x, crop.y, crop.w, crop.h);
    return;
  }
  camera.clearViewOffset();
  camera.fov = STAGE_FOV_DEG;
  camera.aspect = aspect;
  camera.updateProjectionMatrix();
}
