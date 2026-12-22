import * as THREE from "three";
import { H36M, type Skeleton3D, type Vec3 } from "../pose3d";
import { BONE, REST, SIZE } from "./body";
import { smooth } from "./shapes";

export interface FigurePose {
  position: THREE.Vector3[];
  rotation: THREE.Quaternion[];
  top: THREE.Vector3;
}

const DOWN = new THREE.Vector3(0, -1, 0);
const AHEAD = new THREE.Vector3(0, 0, 1);
const TOE_DROP = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.55);
const BASIS = new THREE.Matrix4();
const X = new THREE.Vector3();
const Y = new THREE.Vector3();
const Z = new THREE.Vector3();
const DIR = new THREE.Vector3();
const LOCAL = new THREE.Vector3();
const POINT = new THREE.Vector3();
const SWING = new THREE.Quaternion();
const FLAT = new THREE.Quaternion();
const TURN = new THREE.Quaternion();

export function createPose(): FigurePose {
  const count = Object.keys(BONE).length;
  return {
    position: Array.from({ length: count }, () => new THREE.Vector3()),
    rotation: Array.from({ length: count }, () => new THREE.Quaternion()),
    top: new THREE.Vector3(),
  };
}

function between(a: Vec3, b: Vec3, out: THREE.Vector3): THREE.Vector3 {
  return out.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
}

function basis(out: THREE.Quaternion, right: THREE.Vector3, up: THREE.Vector3, skeleton: Skeleton3D): void {
  if (right.lengthSq() < 1e-5) right.fromArray(skeleton.torsoRight);
  if (up.lengthSq() < 1e-5) up.fromArray(skeleton.torsoUp);
  right.normalize();
  up.addScaledVector(right, -up.dot(right));
  if (up.lengthSq() < 1e-6) up.fromArray(skeleton.torsoUp);
  up.normalize();
  Z.crossVectors(right, up).normalize();
  right.crossVectors(up, Z);
  out.setFromRotationMatrix(BASIS.makeBasis(right, up, Z));
}

function swing(out: THREE.Quaternion, parent: THREE.Quaternion, rest: THREE.Vector3, dir: THREE.Vector3): void {
  if (dir.lengthSq() < 1e-6) {
    out.copy(parent);
    return;
  }
  LOCAL.copy(dir).normalize().applyQuaternion(SWING.copy(parent).invert());
  out.copy(parent).multiply(TURN.setFromUnitVectors(rest, LOCAL));
}

const from = (out: THREE.Vector3, origin: THREE.Vector3, q: THREE.Quaternion, x: number, y: number, z = 0) =>
  out.set(x, y, z).applyQuaternion(q).add(origin);

function clearHead(hand: THREE.Vector3, head: THREE.Vector3): boolean {
  DIR.subVectors(hand, head);
  const gap = SIZE.headR + 0.03;
  const d = DIR.length();
  if (d >= gap) return false;
  if (d < 1e-4) DIR.set(0, 0, 1);
  hand.copy(head).addScaledVector(DIR.normalize(), gap);
  return true;
}

export function poseFigure(skeleton: Skeleton3D, pose: FigurePose): void {
  const j = skeleton.joints;
  const { position: p, rotation: q } = pose;

  basis(q[BONE.PELVIS], between(j[H36M.R_HIP], j[H36M.L_HIP], X), between(j[H36M.PELVIS], j[H36M.SPINE], Y), skeleton);
  basis(q[BONE.CHEST], between(j[H36M.R_SHOULDER], j[H36M.L_SHOULDER], X), between(j[H36M.SPINE], j[H36M.THORAX], Y), skeleton);
  X.fromArray(skeleton.headRight);
  Y.fromArray(skeleton.headUp);
  basis(q[BONE.HEAD], X, Y, skeleton);
  q[BONE.HEAD].slerp(q[BONE.CHEST], 0.15);

  p[BONE.PELVIS].set(j[H36M.PELVIS][0], SIZE.pelvisY, j[H36M.PELVIS][2]);
  from(p[BONE.CHEST], p[BONE.PELVIS], q[BONE.PELVIS], 0, SIZE.waistUp);
  from(p[BONE.HEAD], p[BONE.CHEST], q[BONE.CHEST], 0, SIZE.neckUp);
  const skull = from(new THREE.Vector3(), p[BONE.HEAD], q[BONE.HEAD], 0, SIZE.headUp, 0.01);

  const arm = (side: 1 | -1, upper: number, fore: number, shoulder: number, elbow: number, wrist: number) => {
    const rest = POINT.set(side, 0, 0).clone();
    from(p[upper], p[BONE.CHEST], q[BONE.CHEST], side * SIZE.shoulderX, SIZE.shoulderY);
    swing(q[upper], q[BONE.CHEST], rest, between(j[shoulder], j[elbow], DIR));
    from(p[fore], p[upper], q[upper], side * SIZE.upperArm, 0);
    swing(q[fore], q[upper], rest, between(j[elbow], j[wrist], DIR));
    const hand = from(new THREE.Vector3(), p[fore], q[fore], side * (SIZE.foreArm + SIZE.hand), 0);
    if (clearHead(hand, skull)) swing(q[fore], q[upper], rest, DIR.subVectors(hand, p[fore]));
  };
  arm(1, BONE.L_ARM, BONE.L_FORE, H36M.L_SHOULDER, H36M.L_ELBOW, H36M.L_WRIST);
  arm(-1, BONE.R_ARM, BONE.R_FORE, H36M.R_SHOULDER, H36M.R_ELBOW, H36M.R_WRIST);

  const lowAnkle = Math.min(j[H36M.L_ANKLE][1], j[H36M.R_ANKLE][1]);
  let floor = Infinity;
  const touch = (y: number) => {
    floor = Math.min(floor, y);
  };
  const leg = (side: 1 | -1, thigh: number, shin: number, foot: number, hip: number, knee: number, ankle: number) => {
    from(p[thigh], p[BONE.PELVIS], q[BONE.PELVIS], side * SIZE.hipX, SIZE.hipY);
    swing(q[thigh], q[BONE.PELVIS], DOWN, between(j[hip], j[knee], DIR));
    from(p[shin], p[thigh], q[thigh], 0, -SIZE.thigh);
    swing(q[shin], q[thigh], DOWN, between(j[knee], j[ankle], DIR));
    from(p[foot], p[shin], q[shin], 0, -SIZE.shin);
    const slope = DIR.copy(DOWN).applyQuaternion(q[shin]).y;
    const free = Math.max(smooth(0.05, 0.22, j[ankle][1] - lowAnkle), smooth(-0.55, -0.2, slope));
    Z.copy(AHEAD).applyQuaternion(q[shin]).setY(0);
    if (Z.lengthSq() < 0.04) Z.fromArray(skeleton.facingDir).setY(0);
    FLAT.setFromUnitVectors(AHEAD, Z.normalize());
    if (Z.z < -0.9999) FLAT.set(0, 1, 0, 0);
    q[foot].copy(q[shin]).multiply(TOE_DROP);
    q[foot].slerp(FLAT, 1 - free);
    touch(from(POINT, p[foot], q[foot], 0, -SIZE.sole, -0.045).y);
    touch(from(POINT, p[foot], q[foot], 0, -SIZE.sole + 0.018, 0.112).y);
    touch(from(POINT, p[foot], q[foot], 0, -SIZE.sole, 0.06).y);
    touch(p[shin].y - SIZE.knee);
  };
  leg(1, BONE.L_THIGH, BONE.L_SHIN, BONE.L_FOOT, H36M.L_HIP, H36M.L_KNEE, H36M.L_ANKLE);
  leg(-1, BONE.R_THIGH, BONE.R_SHIN, BONE.R_FOOT, H36M.R_HIP, H36M.R_KNEE, H36M.R_ANKLE);
  touch(p[BONE.PELVIS].y - SIZE.seat);
  touch(p[BONE.CHEST].y - SIZE.seat);
  touch(skull.y - SIZE.headR);

  for (const point of p) point.y -= floor;
  pose.top.copy(skull).setY(skull.y - floor + SIZE.headR);
}

export function hang(
  pose: FigurePose,
  bone: number,
  rest: THREE.Vector3,
  sway: THREE.Vector3,
  stiff: number,
): void {
  const { position: p, rotation: q } = pose;
  LOCAL.copy(rest).setY(rest.y - REST.neckY);
  p[bone].copy(LOCAL).applyQuaternion(q[BONE.HEAD]).add(p[BONE.HEAD]);
  DIR.copy(DOWN).applyQuaternion(q[BONE.HEAD]).multiplyScalar(stiff).addScaledVector(DOWN, 1 - stiff).add(sway);
  if (bone === BONE.HAIR) {
    Z.copy(AHEAD).applyQuaternion(q[BONE.CHEST]);
    Y.copy(DOWN).applyQuaternion(q[BONE.CHEST]);
    const inside = DIR.normalize().dot(Z) - Y.dot(Z) + 0.04;
    if (inside > 0) DIR.addScaledVector(Z, -inside);
  }
  swing(q[bone], q[BONE.HEAD], DOWN, DIR);
}
