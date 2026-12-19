import * as THREE from "three";
import { token } from "./theme";

export function addStageLights(scene: THREE.Scene): THREE.DirectionalLight {
  const ambientLight = new THREE.AmbientLight(token("--color-fg"), 0.52);
  const hemiLight = new THREE.HemisphereLight(token("--color-fg"), token("--color-ink"), 0.62);
  const keyLight = new THREE.DirectionalLight(token("--color-fg"), 1.45);
  keyLight.position.set(4.5, 11, 5.5);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 1;
  keyLight.shadow.camera.far = 28;
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 0.02;

  const rimLight = new THREE.DirectionalLight(token("--color-soft"), 0.4);
  rimLight.position.set(-6, 5, -8);
  const fillLight = new THREE.DirectionalLight(token("--color-soft"), 0.34);
  fillLight.position.set(0, 3, 9);
  scene.add(
    ambientLight,
    hemiLight,
    keyLight,
    keyLight.target,
    rimLight,
    fillLight,
  );
  return keyLight;
}
