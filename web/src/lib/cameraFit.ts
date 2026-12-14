import * as THREE from "three";

export const STAGE_FOV_DEG = 45;
const FIT_MARGIN = 0.95;
const MIN_DISTANCE = 2;
const MAX_DISTANCE = 80;
const BODY_TOP_M = 2.4;
const SIDE_PAD_M = 0.3;

export function stageFitPoints(widthM: number, depthM: number): THREE.Vector3[] {
  const halfW = widthM / 2 + SIDE_PAD_M;
  const points: THREE.Vector3[] = [];
  for (const x of [-halfW, halfW]) {
    for (const y of [0, BODY_TOP_M]) {
      for (const z of [SIDE_PAD_M, -depthM - SIDE_PAD_M]) points.push(new THREE.Vector3(x, y, z));
    }
  }
  return points;
}

function fits(camera: THREE.PerspectiveCamera, points: THREE.Vector3[]): boolean {
  camera.updateMatrixWorld();
  const ndc = new THREE.Vector3();
  return points.every((p) => {
    ndc.copy(p).project(camera);
    return Math.abs(ndc.x) <= FIT_MARGIN && Math.abs(ndc.y) <= FIT_MARGIN && ndc.z < 1;
  });
}

export function fitCameraPosition(
  direction: THREE.Vector3,
  target: THREE.Vector3,
  points: THREE.Vector3[],
  aspect: number,
): THREE.Vector3 {
  const camera = new THREE.PerspectiveCamera(STAGE_FOV_DEG, aspect, 0.1, 200);
  const dir = direction.clone().normalize();
  const place = (distance: number) => {
    camera.position.copy(target).addScaledVector(dir, distance);
    camera.lookAt(target);
  };
  let lo = MIN_DISTANCE;
  let hi = MAX_DISTANCE;
  for (let i = 0; i < 28; i++) {
    const mid = (lo + hi) / 2;
    place(mid);
    if (fits(camera, points)) hi = mid;
    else lo = mid;
  }
  place(hi);
  return camera.position.clone();
}
