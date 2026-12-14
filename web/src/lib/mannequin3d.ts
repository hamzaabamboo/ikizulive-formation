import * as THREE from "three";
import { H36M, type Skeleton3D, type Vec3 } from "./pose3d";

export interface MannequinGeometries {
  taperedLimb: THREE.CylinderGeometry;
  torsoBase: THREE.CylinderGeometry;
  bibVest: THREE.CylinderGeometry;
  pelvisBlock: THREE.CylinderGeometry;
  box: THREE.BoxGeometry;
  sphere: THREE.SphereGeometry;
  hairCap: THREE.SphereGeometry;
  shoe: THREE.CapsuleGeometry;
}

export interface MannequinMaterials {
  bib: THREE.MeshStandardMaterial;
  torso: THREE.MeshStandardMaterial;
  sleeve: THREE.MeshStandardMaterial;
  pants: THREE.MeshStandardMaterial;
  skin: THREE.MeshStandardMaterial;
  hair: THREE.MeshStandardMaterial;
  shoe: THREE.MeshStandardMaterial;
  eyes: THREE.MeshBasicMaterial;
  all: THREE.Material[];
  shadowCasters: THREE.Mesh[];
}

export interface MannequinRig {
  figureGroup: THREE.Group;
  materials: MannequinMaterials;
  torsoMesh: THREE.Mesh;
  bibMesh: THREE.Mesh;
  bibStrapL: THREE.Mesh;
  bibStrapR: THREE.Mesh;
  pelvisMesh: THREE.Mesh;
  neckMesh: THREE.Mesh;
  lThigh: THREE.Mesh;
  lCalf: THREE.Mesh;
  rThigh: THREE.Mesh;
  rCalf: THREE.Mesh;
  lUpperArm: THREE.Mesh;
  lForearm: THREE.Mesh;
  rUpperArm: THREE.Mesh;
  rForearm: THREE.Mesh;
  lShoulderCap: THREE.Mesh;
  rShoulderCap: THREE.Mesh;
  lElbowCap: THREE.Mesh;
  rElbowCap: THREE.Mesh;
  lHand: THREE.Mesh;
  rHand: THREE.Mesh;
  lHipCap: THREE.Mesh;
  rHipCap: THREE.Mesh;
  lKneeCap: THREE.Mesh;
  rKneeCap: THREE.Mesh;
  lAnkleCap: THREE.Mesh;
  rAnkleCap: THREE.Mesh;
  lShoe: THREE.Mesh;
  rShoe: THREE.Mesh;
  headGroup: THREE.Group;
}

const LIGHT_PANTS_MEMBERS = new Set(["polka", "hanabi", "aurora"]);
const GREY_PANTS_MEMBERS = new Set(["shion", "midori"]);

const BASE_COLORS = {
  torso: new THREE.Color("#1e2433"),
  sleeve: new THREE.Color("#d0d7e6"),
  skin: new THREE.Color("#ebe6e0"),
  hair: new THREE.Color("#1e2230"),
  shoe: new THREE.Color("#181c26"),
  eyes: new THREE.Color("#1a1e2c"),
  pantsLight: new THREE.Color("#cfd6e4"),
  pantsGrey: new THREE.Color("#6e778b"),
  pantsDark: new THREE.Color("#252b3b"),
  dimTarget: new THREE.Color("#334155"),
};

const UP_AXIS = new THREE.Vector3(0, 1, 0);
const TMP_A = new THREE.Vector3();
const TMP_B = new THREE.Vector3();
const TMP_MID = new THREE.Vector3();
const TMP_DIR = new THREE.Vector3();
const TMP_QUAT = new THREE.Quaternion();
const TMP_RIGHT = new THREE.Vector3();
const TMP_UP = new THREE.Vector3();
const TMP_FWD = new THREE.Vector3();
const TMP_MAT = new THREE.Matrix4();
const TMP_COLOR = new THREE.Color();

export function createMannequinGeometries(): MannequinGeometries {
  const shoe = new THREE.CapsuleGeometry(0.5, 1.0, 6, 12);
  shoe.rotateX(-Math.PI / 2);

  return {
    taperedLimb: new THREE.CylinderGeometry(0.72, 1.0, 1, 14),
    torsoBase: new THREE.CylinderGeometry(1.0, 0.78, 1, 16),
    bibVest: new THREE.CylinderGeometry(0.96, 0.92, 1, 16),
    pelvisBlock: new THREE.CylinderGeometry(0.84, 1.0, 1, 16),
    box: new THREE.BoxGeometry(1, 1, 1),
    sphere: new THREE.SphereGeometry(1, 14, 12),
    hairCap: new THREE.SphereGeometry(
      1,
      16,
      12,
      0,
      Math.PI * 2,
      0,
      Math.PI * 0.58,
    ),
    shoe,
  };
}

export function disposeMannequinGeometries(geos: MannequinGeometries): void {
  geos.taperedLimb.dispose();
  geos.torsoBase.dispose();
  geos.bibVest.dispose();
  geos.pelvisBlock.dispose();
  geos.box.dispose();
  geos.sphere.dispose();
  geos.hairCap.dispose();
  geos.shoe.dispose();
}

export function disposeMannequinMaterials(materials: MannequinMaterials): void {
  for (const m of materials.all) {
    m.dispose();
  }
}

function makePart(
  geo: THREE.BufferGeometry,
  mat: THREE.Material,
  trackId: number,
  parent: THREE.Object3D,
  shadowCasters: THREE.Mesh[],
  castShadow = true,
): THREE.Mesh {
  const mesh = new THREE.Mesh(geo, mat);
  mesh.userData.trackId = trackId;
  mesh.castShadow = castShadow;
  mesh.receiveShadow = castShadow;
  parent.add(mesh);
  if (castShadow) {
    shadowCasters.push(mesh);
  }
  return mesh;
}

export function createMannequinRig(
  geos: MannequinGeometries,
  trackId: number,
): MannequinRig {
  const figureGroup = new THREE.Group();
  const shadowCasters: THREE.Mesh[] = [];

  const bib = new THREE.MeshStandardMaterial({
    color: "#94a3b8",
    emissive: "#94a3b8",
    emissiveIntensity: 0.16,
    roughness: 0.55,
    metalness: 0.06,
  });
  const torso = new THREE.MeshStandardMaterial({
    color: BASE_COLORS.torso,
    roughness: 0.72,
    metalness: 0.08,
  });
  const sleeve = new THREE.MeshStandardMaterial({
    color: BASE_COLORS.sleeve,
    roughness: 0.68,
    metalness: 0.04,
  });
  const pants = new THREE.MeshStandardMaterial({
    color: BASE_COLORS.pantsDark,
    roughness: 0.75,
    metalness: 0.05,
  });
  const skin = new THREE.MeshStandardMaterial({
    color: BASE_COLORS.skin,
    roughness: 0.52,
    metalness: 0.02,
  });
  const hair = new THREE.MeshStandardMaterial({
    color: BASE_COLORS.hair,
    roughness: 0.62,
    metalness: 0.08,
  });
  const shoe = new THREE.MeshStandardMaterial({
    color: BASE_COLORS.shoe,
    roughness: 0.58,
    metalness: 0.1,
  });
  const eyes = new THREE.MeshBasicMaterial({
    color: BASE_COLORS.eyes,
  });

  const materials: MannequinMaterials = {
    bib,
    torso,
    sleeve,
    pants,
    skin,
    hair,
    shoe,
    eyes,
    all: [bib, torso, sleeve, pants, skin, hair, shoe, eyes],
    shadowCasters,
  };

  const torsoMesh = makePart(geos.torsoBase, torso, trackId, figureGroup, shadowCasters);
  const bibMesh = makePart(geos.bibVest, bib, trackId, figureGroup, shadowCasters);
  const bibStrapL = makePart(geos.box, bib, trackId, figureGroup, shadowCasters);
  const bibStrapR = makePart(geos.box, bib, trackId, figureGroup, shadowCasters);
  const pelvisMesh = makePart(geos.pelvisBlock, pants, trackId, figureGroup, shadowCasters);
  const neckMesh = makePart(geos.taperedLimb, skin, trackId, figureGroup, shadowCasters);

  const lThigh = makePart(geos.taperedLimb, pants, trackId, figureGroup, shadowCasters);
  const lCalf = makePart(geos.taperedLimb, pants, trackId, figureGroup, shadowCasters);
  const rThigh = makePart(geos.taperedLimb, pants, trackId, figureGroup, shadowCasters);
  const rCalf = makePart(geos.taperedLimb, pants, trackId, figureGroup, shadowCasters);

  const lUpperArm = makePart(geos.taperedLimb, sleeve, trackId, figureGroup, shadowCasters);
  const lForearm = makePart(geos.taperedLimb, skin, trackId, figureGroup, shadowCasters);
  const rUpperArm = makePart(geos.taperedLimb, sleeve, trackId, figureGroup, shadowCasters);
  const rForearm = makePart(geos.taperedLimb, skin, trackId, figureGroup, shadowCasters);

  const lShoulderCap = makePart(geos.sphere, sleeve, trackId, figureGroup, shadowCasters);
  const rShoulderCap = makePart(geos.sphere, sleeve, trackId, figureGroup, shadowCasters);
  const lElbowCap = makePart(geos.sphere, skin, trackId, figureGroup, shadowCasters);
  const rElbowCap = makePart(geos.sphere, skin, trackId, figureGroup, shadowCasters);
  const lHand = makePart(geos.sphere, skin, trackId, figureGroup, shadowCasters);
  const rHand = makePart(geos.sphere, skin, trackId, figureGroup, shadowCasters);

  const lHipCap = makePart(geos.sphere, pants, trackId, figureGroup, shadowCasters);
  const rHipCap = makePart(geos.sphere, pants, trackId, figureGroup, shadowCasters);
  const lKneeCap = makePart(geos.sphere, pants, trackId, figureGroup, shadowCasters);
  const rKneeCap = makePart(geos.sphere, pants, trackId, figureGroup, shadowCasters);
  const lAnkleCap = makePart(geos.sphere, pants, trackId, figureGroup, shadowCasters);
  const rAnkleCap = makePart(geos.sphere, pants, trackId, figureGroup, shadowCasters);

  const lShoe = makePart(geos.shoe, shoe, trackId, figureGroup, shadowCasters);
  const rShoe = makePart(geos.shoe, shoe, trackId, figureGroup, shadowCasters);

  const headGroup = new THREE.Group();
  figureGroup.add(headGroup);

  const headSphere = makePart(geos.sphere, skin, trackId, headGroup, shadowCasters);
  headSphere.scale.set(0.95, 1.08, 0.98);

  const hairMesh = makePart(geos.hairCap, hair, trackId, headGroup, shadowCasters);
  hairMesh.scale.setScalar(1.06);
  hairMesh.rotation.x = -0.4;

  const eyeL = makePart(geos.sphere, eyes, trackId, headGroup, shadowCasters, false);
  eyeL.position.set(0.35, 0.04, 0.92);
  eyeL.scale.set(0.11, 0.15, 0.08);

  const eyeR = makePart(geos.sphere, eyes, trackId, headGroup, shadowCasters, false);
  eyeR.position.set(-0.35, 0.04, 0.92);
  eyeR.scale.set(0.11, 0.15, 0.08);

  return {
    figureGroup,
    materials,
    torsoMesh,
    bibMesh,
    bibStrapL,
    bibStrapR,
    pelvisMesh,
    neckMesh,
    lThigh,
    lCalf,
    rThigh,
    rCalf,
    lUpperArm,
    lForearm,
    rUpperArm,
    rForearm,
    lShoulderCap,
    rShoulderCap,
    lElbowCap,
    rElbowCap,
    lHand,
    rHand,
    lHipCap,
    rHipCap,
    lKneeCap,
    rKneeCap,
    lAnkleCap,
    rAnkleCap,
    lShoe,
    rShoe,
    headGroup,
  };
}

function getPantsBaseColor(memberId: string | null): THREE.Color {
  if (memberId && LIGHT_PANTS_MEMBERS.has(memberId)) {
    return BASE_COLORS.pantsLight;
  }
  if (memberId && GREY_PANTS_MEMBERS.has(memberId)) {
    return BASE_COLORS.pantsGrey;
  }
  return BASE_COLORS.pantsDark;
}

function syncMaterialOpacity(mat: THREE.Material, opacity: number): void {
  const shouldBeTransparent = opacity < 0.99;
  const shouldWriteDepth = !shouldBeTransparent;
  if (
    mat.transparent !== shouldBeTransparent ||
    mat.depthWrite !== shouldWriteDepth
  ) {
    mat.transparent = shouldBeTransparent;
    mat.depthWrite = shouldWriteDepth;
    mat.needsUpdate = true;
  }
  mat.opacity = opacity;
}

function applyTintAndOpacity(
  mat: THREE.MeshStandardMaterial,
  base: THREE.Color,
  isDimmed: boolean,
  opacity: number,
): void {
  TMP_COLOR.copy(base);
  if (isDimmed) {
    TMP_COLOR.lerp(BASE_COLORS.dimTarget, 0.56);
  }
  mat.color.copy(TMP_COLOR);
  syncMaterialOpacity(mat, opacity);
}

function placeTaperedLimb(
  mesh: THREE.Mesh,
  a: Vec3,
  b: Vec3,
  rx: number,
  visible = true,
  rz = rx,
): void {
  if (!visible) {
    mesh.visible = false;
    return;
  }
  TMP_A.set(a[0], a[1], a[2]);
  TMP_B.set(b[0], b[1], b[2]);
  TMP_DIR.subVectors(TMP_B, TMP_A);
  const len = TMP_DIR.length();
  if (len < 1e-4) {
    mesh.visible = false;
    return;
  }
  mesh.visible = true;
  TMP_MID.addVectors(TMP_A, TMP_B).multiplyScalar(0.5);
  TMP_DIR.divideScalar(len);
  TMP_QUAT.setFromUnitVectors(UP_AXIS, TMP_DIR);
  mesh.position.copy(TMP_MID);
  mesh.quaternion.copy(TMP_QUAT);
  mesh.scale.set(rx, len, rz);
}

function placeJointSphere(
  mesh: THREE.Mesh,
  p: Vec3,
  radius: number,
  visible = true,
): void {
  mesh.visible = visible;
  if (!visible) return;
  mesh.position.set(p[0], p[1], p[2]);
  mesh.scale.setScalar(radius);
}

export function updateMannequinRig(
  rig: MannequinRig,
  skeleton: Skeleton3D,
  memberId: string | null,
  colorHex: string,
  isFocused: boolean,
  isDimmed: boolean,
  isOccluded: boolean,
): void {
  const { materials } = rig;
  const opacity = isDimmed ? 0.24 : 1;

  TMP_COLOR.set(colorHex);
  if (isDimmed) {
    TMP_COLOR.lerp(BASE_COLORS.dimTarget, 0.58);
  }
  materials.bib.color.copy(TMP_COLOR);
  materials.bib.emissive.copy(TMP_COLOR);
  materials.bib.emissiveIntensity = isFocused
    ? 0.42
    : isDimmed
      ? 0.05
      : isOccluded
        ? 0.1
        : 0.16;
  syncMaterialOpacity(materials.bib, opacity);

  applyTintAndOpacity(materials.torso, BASE_COLORS.torso, isDimmed, opacity);
  applyTintAndOpacity(materials.sleeve, BASE_COLORS.sleeve, isDimmed, opacity);
  applyTintAndOpacity(
    materials.pants,
    getPantsBaseColor(memberId),
    isDimmed,
    opacity,
  );
  applyTintAndOpacity(materials.skin, BASE_COLORS.skin, isDimmed, opacity);
  applyTintAndOpacity(materials.hair, BASE_COLORS.hair, isDimmed, opacity);
  applyTintAndOpacity(materials.shoe, BASE_COLORS.shoe, isDimmed, opacity);
  syncMaterialOpacity(materials.eyes, isDimmed ? 0.22 : 0.95);

  const castShadow = !isDimmed;
  for (const m of materials.shadowCasters) {
    m.castShadow = castShadow;
  }

  const j = skeleton.joints;
  const v = skeleton.jointVisible;
  const pelvis = j[H36M.PELVIS];
  const spine = j[H36M.SPINE];
  const thorax = j[H36M.THORAX];
  const neck = j[H36M.NECK];

  TMP_RIGHT.set(
    skeleton.torsoRight[0],
    skeleton.torsoRight[1],
    skeleton.torsoRight[2],
  );
  TMP_UP.set(skeleton.torsoUp[0], skeleton.torsoUp[1], skeleton.torsoUp[2]);
  TMP_FWD.set(
    skeleton.torsoForward[0],
    skeleton.torsoForward[1],
    skeleton.torsoForward[2],
  );
  TMP_MAT.makeBasis(TMP_RIGHT, TMP_UP, TMP_FWD);
  TMP_QUAT.setFromRotationMatrix(TMP_MAT);

  const showPelvis = v[H36M.PELVIS] && v[H36M.SPINE];
  rig.pelvisMesh.visible = showPelvis;
  if (showPelvis) {
    TMP_A.set(pelvis[0], pelvis[1], pelvis[2]);
    TMP_B.set(spine[0], spine[1], spine[2]);
    const pelvisLen = Math.max(0.14, TMP_A.distanceTo(TMP_B) + 0.05);
    TMP_MID.addVectors(TMP_A, TMP_B).multiplyScalar(0.5);
    rig.pelvisMesh.position.copy(TMP_MID);
    rig.pelvisMesh.quaternion.copy(TMP_QUAT);
    rig.pelvisMesh.scale.set(0.132, pelvisLen, 0.09);
  }

  const showTorso = v[H36M.THORAX];
  rig.torsoMesh.visible = showTorso;
  rig.bibMesh.visible = showTorso;
  rig.bibStrapL.visible = showTorso && v[H36M.L_SHOULDER];
  rig.bibStrapR.visible = showTorso && v[H36M.R_SHOULDER];

  if (showTorso) {
    TMP_B.set(thorax[0], thorax[1], thorax[2]);
    if (v[H36M.SPINE]) {
      TMP_A.set(spine[0], spine[1], spine[2]);
    } else {
      TMP_A.copy(TMP_B).addScaledVector(TMP_UP, -0.22);
    }
    const upperTorsoLen = Math.max(0.18, TMP_A.distanceTo(TMP_B) + 0.04);
    TMP_MID.addVectors(TMP_A, TMP_B).multiplyScalar(0.5);
    rig.torsoMesh.position.copy(TMP_MID);
    rig.torsoMesh.quaternion.copy(TMP_QUAT);
    rig.torsoMesh.scale.set(0.148, upperTorsoLen, 0.094);

    const bibBottomT = 0.14;
    TMP_A.lerp(TMP_B, bibBottomT);
    const bibLen = Math.max(0.15, TMP_A.distanceTo(TMP_B) * 0.94);
    TMP_MID.addVectors(TMP_A, TMP_B).multiplyScalar(0.5);
    rig.bibMesh.position.copy(TMP_MID);
    rig.bibMesh.quaternion.copy(TMP_QUAT);
    rig.bibMesh.scale.set(0.138, bibLen, 0.106);

    const strapYOffset = bibLen * 0.5 + 0.015;
    rig.bibStrapL.position
      .copy(TMP_MID)
      .addScaledVector(TMP_UP, strapYOffset)
      .addScaledVector(TMP_RIGHT, 0.088);
    rig.bibStrapL.quaternion.copy(TMP_QUAT);
    rig.bibStrapL.scale.set(0.032, 0.045, 0.092);

    rig.bibStrapR.position
      .copy(TMP_MID)
      .addScaledVector(TMP_UP, strapYOffset)
      .addScaledVector(TMP_RIGHT, -0.088);
    rig.bibStrapR.quaternion.copy(TMP_QUAT);
    rig.bibStrapR.scale.set(0.032, 0.045, 0.092);
  }

  placeTaperedLimb(
    rig.neckMesh,
    thorax,
    neck,
    0.044,
    v[H36M.THORAX] && v[H36M.NECK],
  );

  placeTaperedLimb(
    rig.lThigh,
    j[H36M.L_HIP],
    j[H36M.L_KNEE],
    0.066,
    v[H36M.L_HIP] && v[H36M.L_KNEE],
  );
  placeTaperedLimb(
    rig.lCalf,
    j[H36M.L_KNEE],
    j[H36M.L_ANKLE],
    0.05,
    v[H36M.L_KNEE] && v[H36M.L_ANKLE],
  );
  placeTaperedLimb(
    rig.rThigh,
    j[H36M.R_HIP],
    j[H36M.R_KNEE],
    0.066,
    v[H36M.R_HIP] && v[H36M.R_KNEE],
  );
  placeTaperedLimb(
    rig.rCalf,
    j[H36M.R_KNEE],
    j[H36M.R_ANKLE],
    0.05,
    v[H36M.R_KNEE] && v[H36M.R_ANKLE],
  );

  placeTaperedLimb(
    rig.lUpperArm,
    j[H36M.L_SHOULDER],
    j[H36M.L_ELBOW],
    0.048,
    v[H36M.L_SHOULDER] && v[H36M.L_ELBOW],
  );
  placeTaperedLimb(
    rig.lForearm,
    j[H36M.L_ELBOW],
    j[H36M.L_WRIST],
    0.036,
    v[H36M.L_ELBOW] && v[H36M.L_WRIST],
  );
  placeTaperedLimb(
    rig.rUpperArm,
    j[H36M.R_SHOULDER],
    j[H36M.R_ELBOW],
    0.048,
    v[H36M.R_SHOULDER] && v[H36M.R_ELBOW],
  );
  placeTaperedLimb(
    rig.rForearm,
    j[H36M.R_ELBOW],
    j[H36M.R_WRIST],
    0.036,
    v[H36M.R_ELBOW] && v[H36M.R_WRIST],
  );

  placeJointSphere(
    rig.lShoulderCap,
    j[H36M.L_SHOULDER],
    0.052,
    v[H36M.L_SHOULDER],
  );
  placeJointSphere(
    rig.rShoulderCap,
    j[H36M.R_SHOULDER],
    0.052,
    v[H36M.R_SHOULDER],
  );
  placeJointSphere(
    rig.lElbowCap,
    j[H36M.L_ELBOW],
    0.036,
    v[H36M.L_ELBOW] && (v[H36M.L_SHOULDER] || v[H36M.L_WRIST]),
  );
  placeJointSphere(
    rig.rElbowCap,
    j[H36M.R_ELBOW],
    0.036,
    v[H36M.R_ELBOW] && (v[H36M.R_SHOULDER] || v[H36M.R_WRIST]),
  );
  placeJointSphere(
    rig.lHand,
    j[H36M.L_WRIST],
    0.034,
    v[H36M.L_ELBOW] && v[H36M.L_WRIST],
  );
  placeJointSphere(
    rig.rHand,
    j[H36M.R_WRIST],
    0.034,
    v[H36M.R_ELBOW] && v[H36M.R_WRIST],
  );

  placeJointSphere(
    rig.lHipCap,
    j[H36M.L_HIP],
    0.064,
    v[H36M.L_HIP] && (v[H36M.L_KNEE] || showPelvis),
  );
  placeJointSphere(
    rig.rHipCap,
    j[H36M.R_HIP],
    0.064,
    v[H36M.R_HIP] && (v[H36M.R_KNEE] || showPelvis),
  );
  placeJointSphere(
    rig.lKneeCap,
    j[H36M.L_KNEE],
    0.049,
    v[H36M.L_KNEE] && (v[H36M.L_HIP] || v[H36M.L_ANKLE]),
  );
  placeJointSphere(
    rig.rKneeCap,
    j[H36M.R_KNEE],
    0.049,
    v[H36M.R_KNEE] && (v[H36M.R_HIP] || v[H36M.R_ANKLE]),
  );
  placeJointSphere(
    rig.lAnkleCap,
    j[H36M.L_ANKLE],
    0.036,
    v[H36M.L_ANKLE] && v[H36M.L_KNEE],
  );
  placeJointSphere(
    rig.rAnkleCap,
    j[H36M.R_ANKLE],
    0.036,
    v[H36M.R_ANKLE] && v[H36M.R_KNEE],
  );

  const [fx, , fz] = skeleton.facingDir;
  const shoeYaw = Math.atan2(fx, fz);
  const lAnkle = j[H36M.L_ANKLE];
  const rAnkle = j[H36M.R_ANKLE];

  rig.lShoe.visible = v[H36M.L_ANKLE];
  if (rig.lShoe.visible) {
    rig.lShoe.position.set(
      lAnkle[0] + fx * 0.048,
      lAnkle[1] - 0.006,
      lAnkle[2] + fz * 0.048,
    );
    rig.lShoe.rotation.set(0, shoeYaw, 0);
    rig.lShoe.scale.set(0.088, 0.068, 0.112);
  }

  rig.rShoe.visible = v[H36M.R_ANKLE];
  if (rig.rShoe.visible) {
    rig.rShoe.position.set(
      rAnkle[0] + fx * 0.048,
      rAnkle[1] - 0.006,
      rAnkle[2] + fz * 0.048,
    );
    rig.rShoe.rotation.set(0, shoeYaw, 0);
    rig.rShoe.scale.set(0.088, 0.068, 0.112);
  }

  rig.headGroup.visible = v[H36M.NECK] && v[H36M.HEAD_TOP];
  if (rig.headGroup.visible) {
    TMP_RIGHT.set(
      skeleton.headRight[0],
      skeleton.headRight[1],
      skeleton.headRight[2],
    );
    TMP_UP.set(skeleton.headUp[0], skeleton.headUp[1], skeleton.headUp[2]);
    TMP_FWD.set(
      skeleton.headForward[0],
      skeleton.headForward[1],
      skeleton.headForward[2],
    );
    TMP_MAT.makeBasis(TMP_RIGHT, TMP_UP, TMP_FWD);
    rig.headGroup.quaternion.setFromRotationMatrix(TMP_MAT);
    rig.headGroup.position.set(
      skeleton.headCenter[0],
      skeleton.headCenter[1],
      skeleton.headCenter[2],
    );
    rig.headGroup.scale.setScalar(skeleton.headRadius);
  }
}
