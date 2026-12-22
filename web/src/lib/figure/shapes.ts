import * as THREE from "three";

export type Weights = [number, number][];
export type Skin = number | ((p: THREE.Vector3) => Weights);
export type Paint = string | ((u: number, v: number) => string);
export type Surface = (u: number, v: number) => THREE.Vector3;

export interface Finish {
  bone: Skin;
  paint: Paint;
}

interface GridOptions extends Finish {
  cols: number;
  rows: number;
  open?: boolean;
  caps?: boolean;
}

const SHADES: Record<string, string> = {};
const TMP = new THREE.Color();
const HSL = { h: 0, s: 0, l: 0 };

export function setShade(color: string, shade: string): void {
  SHADES[color] = shade;
}

function shadeOf(color: string): THREE.Color {
  if (SHADES[color]) return new THREE.Color(SHADES[color]);
  TMP.set(color).getHSL(HSL, THREE.SRGBColorSpace);
  const pale = HSL.l > 0.86;
  const hue = pale ? 0.72 : HSL.h + (HSL.h > 0.08 && HSL.h < 0.6 ? 0.03 : -0.02);
  return new THREE.Color().setHSL(
    (hue + 1) % 1,
    pale ? 0.32 : Math.min(1, HSL.s * 1.05),
    pale ? HSL.l - 0.11 : HSL.l * 0.74,
    THREE.SRGBColorSpace,
  );
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export { smooth };

export class ShapeBuilder {
  private positions: number[] = [];
  private normals: number[] = [];
  private colors: number[] = [];
  private shades: number[] = [];
  private bones: number[] = [];
  private weights: number[] = [];
  private index: number[] = [];

  public grid(surface: Surface, opts: GridOptions): void {
    const { cols, rows, open = false, caps = false } = opts;
    const points: THREE.Vector3[] = [];
    const span = open ? cols + 1 : cols;
    for (let r = 0; r <= rows; r++) {
      for (let c = 0; c < span; c++) points.push(surface(c / cols, r / rows));
    }
    const at = (r: number, c: number) => r * span + (open ? c : c % cols);
    const faces: { tri: [number, number, number]; paint: string }[] = [];
    const paintAt = (u: number, v: number) => (typeof opts.paint === "string" ? opts.paint : opts.paint(u, v));
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const paint = paintAt((c + 0.5) / cols, (r + 0.5) / rows);
        faces.push({ tri: [at(r, c), at(r + 1, c), at(r + 1, c + 1)], paint });
        faces.push({ tri: [at(r, c), at(r + 1, c + 1), at(r, c + 1)], paint });
      }
    }
    if (caps) {
      for (const r of [0, rows]) {
        const middle = new THREE.Vector3();
        for (let c = 0; c < span; c++) middle.add(points[at(r, c)]);
        points.push(middle.divideScalar(span));
        const hub = points.length - 1;
        const paint = paintAt(0.5, r / rows);
        for (let c = 0; c < cols; c++) {
          faces.push({ tri: r === 0 ? [hub, at(r, c), at(r, c + 1)] : [hub, at(r, c + 1), at(r, c)], paint });
        }
      }
    }
    this.add(points, faces, opts);
  }

  public ball(center: THREE.Vector3, size: THREE.Vector3Like, opts: Finish & { turn?: THREE.Euler; detail?: number; shape?: (p: THREE.Vector3) => void }): void {
    const detail = opts.detail ?? 6;
    const turn = opts.turn && new THREE.Quaternion().setFromEuler(opts.turn);
    this.grid(
      (u, v) => {
        const a = u * Math.PI * 2;
        const f = v * Math.PI;
        const p = new THREE.Vector3(Math.sin(a) * Math.sin(f), Math.cos(f), Math.cos(a) * Math.sin(f));
        opts.shape?.(p);
        p.set(p.x * size.x, p.y * size.y, p.z * size.z);
        if (turn) p.applyQuaternion(turn);
        return p.add(center);
      },
      { ...opts, cols: detail, rows: Math.max(3, Math.round(detail * 0.6)) },
    );
  }

  public tube(
    path: THREE.Vector3[],
    radius: (t: number) => [number, number],
    opts: Finish & { thin: THREE.Vector3 | ((p: THREE.Vector3) => THREE.Vector3); sides?: number; rows?: number },
  ): void {
    const curve = new THREE.CatmullRomCurve3(path, false, "centripetal");
    const sides = opts.sides ?? 5;
    const rows = opts.rows ?? path.length;
    const frames = Array.from({ length: rows + 1 }, (_, i) => {
      const t = i / rows;
      const p = curve.getPoint(t);
      const along = curve.getTangent(t);
      const hint = typeof opts.thin === "function" ? opts.thin(p) : opts.thin;
      const wide = new THREE.Vector3().crossVectors(along, hint).normalize();
      const thin = new THREE.Vector3().crossVectors(wide, along).normalize();
      return { p, wide, thin, r: radius(t) };
    });
    this.grid(
      (u, v) => {
        const { p, wide, thin, r } = frames[Math.round(v * rows)];
        const a = u * Math.PI * 2;
        return p.clone().addScaledVector(wide, Math.cos(a) * r[0]).addScaledVector(thin, Math.sin(a) * r[1]);
      },
      { ...opts, cols: sides, rows, caps: true },
    );
  }

  public lathe(
    profile: [number, number][],
    opts: Finish & { sides?: number; depth?: number; z?: number; ripple?: (angle: number, v: number) => number; caps?: boolean },
  ): void {
    const rows = profile.length - 1;
    const { depth = 0.82, z = 0, ripple } = opts;
    this.grid(
      (u, v) => {
        const [y, r] = profile[Math.round(v * rows)];
        const a = u * Math.PI * 2;
        const k = r * (ripple ? ripple(a, v) : 1);
        return new THREE.Vector3(Math.sin(a) * k, y, Math.cos(a) * k * depth + z);
      },
      { ...opts, cols: opts.sides ?? 8, rows },
    );
  }

  public badge(center: THREE.Vector3, outline: [number, number][], thick: number, turn: THREE.Euler, opts: Finish): void {
    const q = new THREE.Quaternion().setFromEuler(turn);
    const n = outline.length;
    this.grid(
      (u, v) => {
        const [x, y] = outline[Math.round(u * n) % n];
        const row = Math.round(v * 3);
        const k = row === 0 || row === 3 ? 0.82 : 1;
        return new THREE.Vector3(x * k, y * k, (row < 2 ? 0.5 : -0.5) * thick).applyQuaternion(q).add(center);
      },
      { ...opts, cols: n, rows: 3, caps: true },
    );
  }

  public build(): THREE.BufferGeometry {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(this.positions, 3));
    geometry.setAttribute("normal", new THREE.Float32BufferAttribute(this.normals, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(this.colors, 3));
    geometry.setAttribute("shade", new THREE.Float32BufferAttribute(this.shades, 3));
    geometry.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(this.bones, 4));
    geometry.setAttribute("skinWeight", new THREE.Float32BufferAttribute(this.weights, 4));
    geometry.setIndex(this.index);
    return geometry;
  }

  private add(points: THREE.Vector3[], faces: { tri: [number, number, number]; paint: string }[], finish: Finish): void {
    const key = (p: THREE.Vector3) => `${Math.round(p.x * 5e3)},${Math.round(p.y * 5e3)},${Math.round(p.z * 5e3)}`;
    const keys = points.map(key);
    const center = points.reduce((sum, p) => sum.add(p), new THREE.Vector3()).divideScalar(points.length);
    const normals = new Map<string, THREE.Vector3>();
    const ab = new THREE.Vector3();
    const ac = new THREE.Vector3();
    let outward = 0;
    for (const { tri } of faces) {
      const [a, b, c] = tri.map((i) => points[i]);
      const n = ab.subVectors(b, a).cross(ac.subVectors(c, a));
      outward += n.dot(ac.addVectors(a, b).add(c).divideScalar(3).sub(center));
      for (const i of tri) {
        const sum = normals.get(keys[i]) ?? new THREE.Vector3();
        normals.set(keys[i], sum.add(n));
      }
    }
    const flip = outward < 0;
    const seen = new Map<string, number>();
    const vertex = (i: number, paint: string): number => {
      const id = `${i}|${paint}`;
      const known = seen.get(id);
      if (known !== undefined) return known;
      const p = points[i];
      const n = (normals.get(keys[i]) ?? new THREE.Vector3(0, 1, 0)).clone().normalize().multiplyScalar(flip ? -1 : 1);
      const base = TMP.set(paint);
      const next = this.positions.length / 3;
      this.positions.push(p.x, p.y, p.z);
      this.normals.push(n.x, n.y, n.z);
      this.colors.push(base.r, base.g, base.b);
      const shade = shadeOf(paint);
      this.shades.push(shade.r, shade.g, shade.b);
      const w: Weights = typeof finish.bone === "number" ? [[finish.bone, 1]] : finish.bone(p);
      const total = w.reduce((s, [, k]) => s + k, 0) || 1;
      for (let k = 0; k < 4; k++) {
        this.bones.push(w[k]?.[0] ?? 0);
        this.weights.push((w[k]?.[1] ?? 0) / total);
      }
      seen.set(id, next);
      return next;
    };
    for (const { tri, paint } of faces) {
      const [a, b, c] = tri.map((i) => vertex(i, paint));
      this.index.push(...(flip ? [a, c, b] : [a, b, c]));
    }
  }
}
