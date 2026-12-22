import * as THREE from "three";

export const BONE = {
  PELVIS: 0,
  CHEST: 1,
  HEAD: 2,
  L_ARM: 3,
  L_FORE: 4,
  R_ARM: 5,
  R_FORE: 6,
  L_THIGH: 7,
  L_SHIN: 8,
  L_FOOT: 9,
  R_THIGH: 10,
  R_SHIN: 11,
  R_FOOT: 12,
  HAIR: 13,
  TAIL_L: 14,
  TAIL_R: 15,
} as const;

export const SIZE = {
  pelvisY: 0.84,
  waistUp: 0.12,
  neckUp: 0.27,
  headUp: 0.155,
  shoulderX: 0.13,
  shoulderY: 0.235,
  upperArm: 0.24,
  foreArm: 0.21,
  hand: 0.045,
  hipX: 0.068,
  hipY: -0.04,
  thigh: 0.385,
  shin: 0.355,
  sole: 0.06,
  knee: 0.045,
  seat: 0.11,
  headR: 0.135,
} as const;

const chestY = SIZE.pelvisY + SIZE.waistUp;
const neckY = chestY + SIZE.neckUp;
const shoulderY = chestY + SIZE.shoulderY;
const hipY = SIZE.pelvisY + SIZE.hipY;
const kneeY = hipY - SIZE.thigh;

export const REST = {
  chestY,
  neckY,
  shoulderY,
  hipY,
  kneeY,
  ankleY: kneeY - SIZE.shin,
  elbowX: SIZE.shoulderX + SIZE.upperArm,
  wristX: SIZE.shoulderX + SIZE.upperArm + SIZE.foreArm,
  head: new THREE.Vector3(0, neckY + SIZE.headUp, 0.01),
  nape: new THREE.Vector3(0, neckY + 0.06, -0.09),
};

export function restBones(tail: THREE.Vector3): THREE.Vector3[] {
  const v = (x: number, y: number, z = 0) => new THREE.Vector3(x, y, z);
  return [
    v(0, SIZE.pelvisY),
    v(0, chestY),
    v(0, neckY),
    v(SIZE.shoulderX, shoulderY),
    v(REST.elbowX, shoulderY),
    v(-SIZE.shoulderX, shoulderY),
    v(-REST.elbowX, shoulderY),
    v(SIZE.hipX, hipY),
    v(SIZE.hipX, kneeY),
    v(SIZE.hipX, REST.ankleY),
    v(-SIZE.hipX, hipY),
    v(-SIZE.hipX, kneeY),
    v(-SIZE.hipX, REST.ankleY),
    REST.nape.clone(),
    tail.clone(),
    v(-tail.x, tail.y, tail.z),
  ];
}
