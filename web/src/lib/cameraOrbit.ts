import * as THREE from "three";
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export type OrbitMove = readonly [dTheta: number, dPhi: number, zoom: number];

const KEY_STEP = 0.15;

export const ORBIT_KEY_MOVES: Record<string, OrbitMove> = {
  ArrowLeft: [-KEY_STEP, 0, 1],
  ArrowRight: [KEY_STEP, 0, 1],
  ArrowUp: [0, -KEY_STEP, 1],
  ArrowDown: [0, KEY_STEP, 1],
  "+": [0, 0, 0.88],
  "=": [0, 0, 0.88],
  "-": [0, 0, 1.14],
};

export function orbitCamera(
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls,
  [dTheta, dPhi, zoom]: OrbitMove,
): void {
  const offset = camera.position.clone().sub(controls.target);
  const spherical = new THREE.Spherical().setFromVector3(offset);
  spherical.theta += dTheta;
  spherical.phi = THREE.MathUtils.clamp(spherical.phi + dPhi, controls.minPolarAngle, controls.maxPolarAngle);
  spherical.radius = THREE.MathUtils.clamp(spherical.radius * zoom, controls.minDistance, controls.maxDistance);
  camera.position.copy(controls.target).add(offset.setFromSpherical(spherical));
  controls.update();
}
