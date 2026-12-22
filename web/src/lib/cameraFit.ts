import * as THREE from "three";

export const STAGE_FOV_DEG = 30;
const FIT_MARGIN = 0.95;
const MIN_DISTANCE = 2;
const MAX_DISTANCE = 80;
const BODY_TOP_M = 1.7;
const SIDE_PAD_M = 0.35;
const CENTER_ROUNDS = 4;

export interface StageArea {
  left: number;
  right: number;
  front: number;
  back: number;
}

export function areaFitPoints({ left, right, front, back }: StageArea): THREE.Vector3[] {
  const points: THREE.Vector3[] = [];
  for (const x of [left - SIDE_PAD_M, right + SIDE_PAD_M]) {
    for (const y of [0, BODY_TOP_M]) {
      for (const z of [-front + SIDE_PAD_M, -back - SIDE_PAD_M]) points.push(new THREE.Vector3(x, y, z));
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

function offCenter(camera: THREE.PerspectiveCamera, points: THREE.Vector3[]): THREE.Vector2 {
  camera.updateMatrixWorld();
  const box = new THREE.Box2();
  const ndc = new THREE.Vector3();
  for (const p of points) {
    ndc.copy(p).project(camera);
    box.expandByPoint(new THREE.Vector2(ndc.x, ndc.y));
  }
  return box.getCenter(new THREE.Vector2());
}

export function fitCamera(
  direction: THREE.Vector3,
  points: THREE.Vector3[],
  aspect: number,
): { pos: THREE.Vector3; target: THREE.Vector3 } {
  const camera = new THREE.PerspectiveCamera(STAGE_FOV_DEG, aspect, 0.1, 200);
  const dir = direction.clone().normalize();
  const target = new THREE.Box3().setFromPoints(points).getCenter(new THREE.Vector3());
  const place = (distance: number) => {
    camera.position.copy(target).addScaledVector(dir, distance);
    camera.lookAt(target);
  };
  let reach = MAX_DISTANCE;
  for (let round = 0; round < CENTER_ROUNDS; round++) {
    let lo = MIN_DISTANCE;
    let hi = MAX_DISTANCE;
    for (let i = 0; i < 24; i++) {
      const mid = (lo + hi) / 2;
      place(mid);
      if (fits(camera, points)) hi = mid;
      else lo = mid;
    }
    reach = hi;
    place(reach);
    if (round === CENTER_ROUNDS - 1) break;
    const off = offCenter(camera, points);
    const half = Math.tan((STAGE_FOV_DEG * Math.PI) / 360) * reach;
    target
      .addScaledVector(new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0), off.x * half * aspect)
      .addScaledVector(new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1), off.y * half);
  }
  place(reach);
  return { pos: camera.position.clone(), target };
}
