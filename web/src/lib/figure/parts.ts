import * as THREE from "three";
import { BONE, REST, SIZE } from "./body";
import { ShapeBuilder, smooth, type Skin } from "./shapes";

const v = (x: number, y: number, z = 0) => new THREE.Vector3(x, y, z);
const FRONT = v(0, 0, 1);
const SKULL = v(0.103, 0.132, 0.112);
const HAIR = v(0.119, 0.147, 0.13);
export const SKIN = "#ffdfcf";

export function onHead(angle: number, down: number, lift = 1): THREE.Vector3 {
  return v(
    Math.sin(angle) * Math.sin(down) * HAIR.x * lift,
    Math.cos(down) * HAIR.y * lift,
    Math.cos(angle) * Math.sin(down) * HAIR.z * lift,
  ).add(REST.head);
}

const hairSkin: Skin = (p) => {
  const loose = smooth(REST.neckY + 0.02, REST.neckY - 0.1, p.y);
  return [[BONE.HEAD, 1 - loose], [BONE.HAIR, loose]];
};

export function head(b: ShapeBuilder, eyes: string): void {
  b.ball(REST.head, SKULL, {
    bone: BONE.HEAD, paint: SKIN, detail: 10,
    shape: (p) => {
      if (p.y < 0) p.x *= 1 - 0.34 * p.y ** 2;
      if (p.y < 0) p.z *= 1 - 0.12 * p.y ** 2;
    },
  });
  for (const s of [-1, 1]) {
    b.ball(v(s * 0.041, -0.018, 0.101).add(REST.head), v(0.0125, 0.023, 0.009), { bone: BONE.HEAD, paint: eyes });
  }
}

export function hair(b: ShapeBuilder, color: string, length: number, wide = 1, zigzag = 0.012): void {
  const cols = 14;
  const rows = length > 0.2 ? 6 : 5;
  const half = Math.PI / 2;
  b.grid(
    (u, t) => {
      const col = Math.round(u * cols) % cols;
      const a = (col / cols) * Math.PI * 2;
      const front = Math.abs(Math.atan2(Math.sin(a), Math.cos(a)));
      const row = Math.round(t * rows);
      if (front < 0.95) return onHead(a, (row / rows) * 1.05);
      if (row <= 3) return onHead(a, [0, 0.55, 1.1, half][row]);
      const fall = (row - 3) / (rows - 3);
      const p = onHead(a, half, 1 + (wide - 1) * fall);
      p.y -= fall * (length * (front < 1.4 ? 0.85 : 1) + (col % 2) * zigzag);
      return p;
    },
    { cols, rows, bone: hairSkin, paint: color },
  );
}

export function fringe(b: ShapeBuilder, color: string, ends: number[], reach = 1.15): void {
  const cols = ends.length - 1;
  b.grid(
    (u, t) => {
      const a = (u * 2 - 1) * reach;
      const end = ends[Math.round(u * cols)];
      const row = Math.round(t * 3);
      return row === 3 ? onHead(a, end, 0.95) : onHead(a, 0.45 + (end - 0.45) * (row / 2), [0.98, 1.06, 1.08][row]);
    },
    { cols, rows: 3, open: true, bone: BONE.HEAD, paint: color },
  );
}

export function tail(b: ShapeBuilder, root: THREE.Vector3, steps: [number, number, number][], wide: number, color: string): void {
  const side = root.x >= 0 ? 1 : -1;
  const bone = root.x >= 0 ? BONE.TAIL_L : BONE.TAIL_R;
  b.tube([root, ...steps.map(([x, y, z]) => root.clone().add(v(side * x, y, z)))], (t) => {
    const k = Math.sin(Math.PI * (0.18 + 0.8 * t)) + 0.02;
    return [wide * k, wide * 0.8 * k];
  }, {
    thin: FRONT, sides: 5, rows: 4, paint: color,
    bone: (p) => {
      const loose = smooth(0.02, 0.12, p.distanceTo(root));
      return [[BONE.HEAD, 1 - loose], [bone, loose]];
    },
  });
}

export function bow(b: ShapeBuilder, at: THREE.Vector3, size: number, color: string, bone: number, turn = 0): void {
  const q = new THREE.Quaternion().setFromAxisAngle(v(0, 1, 0), turn);
  for (const s of [-1, 1]) {
    b.tube([at, at.clone().add(v(s * size, size * 0.12).applyQuaternion(q))], (t) => [size * (0.12 + 0.5 * t), size * (0.14 + 0.2 * t)], {
      thin: FRONT.clone().applyQuaternion(q), sides: 4, rows: 1, bone, paint: color,
    });
  }
}

export function gem(b: ShapeBuilder, at: THREE.Vector3, size: number, color: string, bone: number = BONE.HEAD): void {
  b.ball(at, v(size, size, size), { bone, paint: color, detail: 5 });
}

export function star(b: ShapeBuilder, angle: number, down: number, size: number, color: string): void {
  const out = onHead(angle, down).sub(REST.head).normalize();
  const turn = new THREE.Euler().setFromQuaternion(new THREE.Quaternion().setFromUnitVectors(FRONT, out));
  const points = Array.from({ length: 10 }, (_, i): [number, number] => {
    const k = i % 2 ? size * 0.5 : size;
    return [Math.sin((i / 5) * Math.PI) * k, Math.cos((i / 5) * Math.PI) * k];
  });
  b.badge(onHead(angle, down, 1.12), points, 0.016, turn, { bone: BONE.HEAD, paint: color });
}

export function clip(b: ShapeBuilder, angle: number, down: number, length: number, tilt: number, color: string): void {
  const out = onHead(angle, down).sub(REST.head).normalize();
  const q = new THREE.Quaternion().setFromUnitVectors(FRONT, out).multiply(new THREE.Quaternion().setFromAxisAngle(FRONT, tilt));
  const half = v(0, length / 2).applyQuaternion(q);
  const at = onHead(angle, down, 1.12);
  b.tube([at.clone().add(half), at.clone().sub(half)], () => [0.009, 0.008], { thin: out, sides: 4, rows: 1, bone: BONE.HEAD, paint: color });
}

export function catEars(b: ShapeBuilder, shell: string, inner: string): void {
  const band = [-1.5, -0.9, -0.3, 0.3, 0.9, 1.5].map((a) => v(Math.sin(a) * 0.131, Math.cos(a) * 0.16).add(REST.head));
  b.tube(band, () => [0.014, 0.01], { thin: (p) => p.clone().sub(REST.head).normalize(), sides: 4, rows: 8, bone: BONE.HEAD, paint: shell });
  for (const s of [-1, 1]) {
    b.ball(v(s * 0.128, -0.008).add(REST.head), v(0.022, 0.042, 0.042), { bone: BONE.HEAD, paint: inner, detail: 7 });
    const base = v(s * 0.075, 0.128).add(REST.head);
    b.tube([base, base.clone().add(v(s * 0.03, 0.082))], (t) => [0.045 * (1.02 - t), 0.024 * (1.05 - t)], { thin: FRONT, sides: 4, rows: 1, bone: BONE.HEAD, paint: shell });
    b.tube([base.clone().add(v(0, 0.008, 0.018)), base.clone().add(v(s * 0.021, 0.06, 0.008))], (t) => [0.026 * (1.02 - t), 0.012 * (1.05 - t)], { thin: FRONT, sides: 4, rows: 1, bone: BONE.HEAD, paint: inner });
  }
}

export interface Outfit {
  top: string;
  sleeve?: string;
  cuff?: string;
  sleeveTo?: number;
  loose?: number;
  belt?: string;
  skirt?: { color: string; length: number; wide: number; hem?: string };
  shorts?: string;
  leg?: string;
  legTo?: number;
  boot?: boolean;
  shoe: string;
}

const trunk: Skin = (p) => {
  const up = smooth(SIZE.pelvisY + 0.02, REST.chestY + 0.06, p.y);
  return [[BONE.PELVIS, 1 - up], [BONE.CHEST, up]];
};

const skirtSkin: Skin = (p) => {
  const down = smooth(SIZE.pelvisY + 0.03, REST.hipY - 0.14, p.y) * 0.8;
  const left = smooth(-0.08, 0.08, p.x);
  return [[BONE.PELVIS, 1 - down], [BONE.L_THIGH, down * left], [BONE.R_THIGH, down * (1 - left)]];
};

export function dress(b: ShapeBuilder, o: Outfit): void {
  const { top, sleeve = top, cuff = sleeve, sleeveTo = 1, loose = 0.044, belt = top, skirt, shorts, leg = SKIN, legTo = 0, boot = false, shoe } = o;
  const base = shorts ?? skirt?.color ?? top;
  const { neckY, chestY, shoulderY, hipY, kneeY, ankleY, elbowX, wristX } = REST;
  b.lathe([[neckY + 0.06, 0.036], [neckY - 0.012, 0.042]], { bone: BONE.CHEST, paint: SKIN, sides: 6, depth: 1 });
  b.lathe(
    [[neckY + 0.002, 0.046], [shoulderY + 0.008, 0.12], [chestY + 0.13, 0.118], [chestY + 0.03, 0.09], [chestY - 0.02, 0.088], [SIZE.pelvisY - 0.01, skirt ? 0.1 : 0.12], [hipY - 0.07, 0.085]],
    { bone: trunk, caps: true, depth: 0.72, paint: (_, t) => (t < 0.5 ? top : t < 0.67 ? belt : base) },
  );
  if (skirt) {
    const from = chestY - 0.015;
    const hips = SIZE.pelvisY - 0.01;
    const hem = from - skirt.length;
    const at = (t: number): [number, number] => [hips + (hem - hips) * t, 0.148 + (skirt.wide - 0.148) * t];
    b.lathe([[from, 0.092], at(0), at(0.78), at(1)], {
      sides: 10, depth: 0.86, bone: skirtSkin, paint: (_, t) => (t > 0.67 ? (skirt.hem ?? skirt.color) : skirt.color),
    });
  }
  for (const s of [1, -1] as const) {
    const [arm, fore, thigh, shin, foot] = s > 0
      ? [BONE.L_ARM, BONE.L_FORE, BONE.L_THIGH, BONE.L_SHIN, BONE.L_FOOT]
      : [BONE.R_ARM, BONE.R_FORE, BONE.R_THIGH, BONE.R_SHIN, BONE.R_FOOT];
    const armSkin: Skin = (p) => {
      const bend = smooth(elbowX - 0.03, elbowX + 0.03, Math.abs(p.x));
      return [[arm, 1 - bend], [fore, bend]];
    };
    const from = SIZE.shoulderX - 0.035;
    const reach = (t: number) => v(s * (from + (wristX - from) * t), shoulderY - 0.012);
    b.tube([reach(sleeveTo - 0.12), reach(1)], (t) => [0.027 - 0.005 * t, 0.027 - 0.005 * t], { thin: FRONT, rows: 3, bone: armSkin, paint: SKIN });
    b.tube([reach(0), reach(sleeveTo)], (t) => [0.037 + (loose - 0.037) * t, 0.037 + (loose - 0.037) * t], {
      thin: FRONT, sides: 6, rows: 6, bone: armSkin, paint: (_, t) => (t > 0.83 ? cuff : sleeve),
    });
    b.ball(v(s * (wristX + 0.035), shoulderY - 0.012), v(0.048, 0.03, 0.024), { bone: fore, paint: SKIN });

    const x = s * SIZE.hipX;
    const high = hipY + 0.03;
    const legSkin: Skin = (p) => {
      const bend = smooth(kneeY + 0.04, kneeY - 0.04, p.y);
      return [[thigh, 1 - bend], [shin, bend]];
    };
    const girth = [0.064, 0.058, 0.05, 0.043, 0.044, 0.041, 0.033, 0.029];
    b.tube([v(x, high), v(x, ankleY - 0.02)], (t) => {
      const r = girth[Math.round(t * 7)] + (shorts && t < 0.35 ? 0.012 : 0) + (boot && 1 - t < legTo ? 0.01 : 0);
      return [r, r];
    }, { thin: FRONT, sides: 6, rows: 7, bone: legSkin, paint: (_, t) => (shorts && t < 0.29 ? shorts : 1 - t < legTo ? leg : SKIN) });
    b.ball(v(x, 0.034, 0.03), v(0.04, 0.042, 0.088), { bone: foot, paint: shoe, shape: (p) => { if (p.y < 0) p.y *= 0.8; } });
  }
}

export const chest = (y: number, out = 0.09) => v(0, REST.chestY + y, out);
