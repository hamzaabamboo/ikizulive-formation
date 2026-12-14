import * as THREE from "three";
import { font, token, withAlpha } from "./theme";

function drawFloorTextTexture(
  text: string,
  color: string,
  font: string,
  width = 256,
  height = 96,
): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.clearRect(0, 0, width, height);
    ctx.font = font;
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, width / 2, height / 2);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function disposeMaterialWithMaps(mat: THREE.Material): void {
  if ("map" in mat && mat.map instanceof THREE.Texture) {
    mat.map.dispose();
  }
  mat.dispose();
}

export function disposeGroupResources(group: THREE.Group): void {
  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.Line) {
      obj.geometry.dispose();
      const mat = obj.material;
      if (Array.isArray(mat)) {
        for (const m of mat) {
          disposeMaterialWithMaps(m);
        }
      } else {
        disposeMaterialWithMaps(mat);
      }
    }
  });
  group.clear();
}

export function buildStageFloor(
  stageGroup: THREE.Group,
  widthM: number,
  depthM: number,
  stepM: number,
  mirror: boolean,
): void {
  disposeGroupResources(stageGroup);

  const halfW = widthM / 2;

  const apron = new THREE.Mesh(
    new THREE.PlaneGeometry(42, 42),
    new THREE.MeshStandardMaterial({
      color: token("--color-ink"),
      roughness: 0.96,
      metalness: 0.04,
    }),
  );
  apron.rotation.x = -Math.PI / 2;
  apron.position.set(0, -0.062, -depthM / 2);
  apron.receiveShadow = true;
  stageGroup.add(apron);

  const deck = new THREE.Mesh(
    new THREE.BoxGeometry(widthM, 0.06, depthM),
    new THREE.MeshStandardMaterial({
      color: token("--color-floor"),
      roughness: 0.84,
      metalness: 0.14,
    }),
  );
  deck.position.set(0, -0.03, -depthM / 2);
  deck.receiveShadow = true;
  stageGroup.add(deck);

  const rimPts = [
    new THREE.Vector3(-halfW, 0.003, 0),
    new THREE.Vector3(halfW, 0.003, 0),
    new THREE.Vector3(halfW, 0.003, -depthM),
    new THREE.Vector3(-halfW, 0.003, -depthM),
  ];
  const rimLine = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(rimPts),
    new THREE.LineBasicMaterial({
      color: token("--color-mute"),
      transparent: true,
      opacity: 0.5,
    }),
  );
  stageGroup.add(rimLine);

  const frontEdge = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-halfW, 0.005, 0),
      new THREE.Vector3(halfW, 0.005, 0),
    ]),
    new THREE.LineBasicMaterial({
      color: token("--color-fg"),
      transparent: true,
      opacity: 0.6,
    }),
  );
  stageGroup.add(frontEdge);

  const gridPts: number[] = [];
  const maxMark = Math.floor(halfW - 0.001);
  for (let m = -maxMark; m <= maxMark; m += stepM) {
    if (Math.abs(m) < 0.001) continue;
    const gx = mirror ? -m : m;
    gridPts.push(gx, 0.002, 0, gx, 0.002, -depthM);
  }
  const depthSteps = Math.floor(depthM / stepM);
  for (let d = 1; d < depthSteps; d++) {
    const gz = -d * stepM;
    gridPts.push(-halfW, 0.002, gz, halfW, 0.002, gz);
  }
  if (gridPts.length > 0) {
    const gridGeo = new THREE.BufferGeometry();
    gridGeo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(gridPts, 3),
    );
    const gridLines = new THREE.LineSegments(
      gridGeo,
      new THREE.LineBasicMaterial({
        color: token("--color-mute"),
        transparent: true,
        opacity: 0.16,
      }),
    );
    stageGroup.add(gridLines);
  }

  const centerLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.004, 0),
      new THREE.Vector3(0, 0.004, -depthM),
    ]),
    new THREE.LineDashedMaterial({
      color: token("--color-soft"),
      dashSize: 0.24,
      gapSize: 0.18,
      transparent: true,
      opacity: 0.48,
    }),
  );
  centerLine.computeLineDistances();
  stageGroup.add(centerLine);

  for (let m = -maxMark; m <= maxMark; m += stepM) {
    const isCenter = Math.abs(m) < 0.001;
    const gx = mirror ? -m : m;
    const label = String(Math.abs(Math.round(m)));
    const texFront = drawFloorTextTexture(
      label,
      isCenter ? token("--color-fg") : withAlpha(token("--color-mute"), 0.9),
      isCenter ? font(700, 44) : font(600, 38),
      128,
      96,
    );
    const texBack = texFront.clone();
    texBack.needsUpdate = true;

    const frontMarker = new THREE.Mesh(
      new THREE.PlaneGeometry(0.45, 0.34),
      new THREE.MeshBasicMaterial({
        map: texFront,
        transparent: true,
        depthWrite: false,
      }),
    );
    frontMarker.rotation.x = -Math.PI / 2;
    frontMarker.position.set(gx, 0.004, 0.34);
    stageGroup.add(frontMarker);

    const backMarker = new THREE.Mesh(
      new THREE.PlaneGeometry(0.45, 0.34),
      new THREE.MeshBasicMaterial({
        map: texBack,
        transparent: true,
        depthWrite: false,
      }),
    );
    backMarker.rotation.x = -Math.PI / 2;
    backMarker.position.set(gx, 0.004, -depthM - 0.34);
    stageGroup.add(backMarker);
  }

  const frontBadge = new THREE.Mesh(
    new THREE.PlaneGeometry(2.6, 0.48),
    new THREE.MeshBasicMaterial({
      map: drawFloorTextTexture(
        "FRONT / CAMERA",
        withAlpha(token("--color-soft"), 0.92),
        font(700, 32),
        384,
        72,
      ),
      transparent: true,
      depthWrite: false,
    }),
  );
  frontBadge.rotation.x = -Math.PI / 2;
  frontBadge.position.set(0, 0.004, 0.78);
  stageGroup.add(frontBadge);

  const backBadge = new THREE.Mesh(
    new THREE.PlaneGeometry(1.6, 0.42),
    new THREE.MeshBasicMaterial({
      map: drawFloorTextTexture(
        "BACK",
        withAlpha(token("--color-mute"), 0.72),
        font(700, 30),
        256,
        68,
      ),
      transparent: true,
      depthWrite: false,
    }),
  );
  backBadge.rotation.x = -Math.PI / 2;
  backBadge.position.set(0, 0.004, -depthM - 0.74);
  stageGroup.add(backBadge);
}
