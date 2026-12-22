import * as THREE from "three";
import type { Skeleton3D } from "../pose3d";
import { token } from "../theme";
import { BONE, restBones } from "./body";
import { CHARACTERS, NEUTRAL, type Character } from "./characters";
import { createPose, hang, poseFigure, type FigurePose } from "./pose";
import { ShapeBuilder } from "./shapes";
import { bodyMaterial, rimMaterial, type ToonUniforms } from "./toon";

interface CharacterAssets {
  character: Character;
  geometry: THREE.BufferGeometry;
}

export class FigureLibrary {
  public readonly touch = new THREE.CapsuleGeometry(0.26, 1.05, 2, 8).translate(0, 0.78, 0);
  private readonly made = new Map<string, CharacterAssets>();

  public get(memberId: string | null): CharacterAssets {
    const key = memberId && CHARACTERS[memberId] ? memberId : "";
    const known = this.made.get(key);
    if (known) return known;
    const character = CHARACTERS[key] ?? NEUTRAL;
    const builder = new ShapeBuilder();
    character.build(builder);
    const assets = { character, geometry: builder.build() };
    this.made.set(key, assets);
    return assets;
  }

  public dispose(): void {
    this.touch.dispose();
    for (const { geometry } of this.made.values()) geometry.dispose();
    this.made.clear();
  }
}

interface Sway {
  bone: number;
  at: THREE.Vector3;
  speed: THREE.Vector3;
  offset: THREE.Vector3;
}

export interface FigureRig {
  group: THREE.Group;
  bones: THREE.Bone[];
  rest: THREE.Vector3[];
  skeleton: THREE.Skeleton;
  body: THREE.SkinnedMesh;
  rim: THREE.SkinnedMesh;
  veil: THREE.SkinnedMesh;
  toon: ToonUniforms;
  rimColor: THREE.Color;
  pose: FigurePose;
  sways: Sway[];
  time: number;
  assets: CharacterAssets | null;
  materials: THREE.Material[];
}

const SPRING = 95;
const DRAG = 9;
const STEP = 1 / 60;
const LONGEST_GAP = 0.2;
const ROOT = new THREE.Vector3();
const PULL = new THREE.Vector3();

export function createFigureRig(library: FigureLibrary, trackId: number): FigureRig {
  const group = new THREE.Group();
  const bones = Object.keys(BONE).map(() => new THREE.Bone());
  group.add(...bones);
  const skeleton = new THREE.Skeleton(bones, bones.map(() => new THREE.Matrix4()));
  const toon = bodyMaterial();
  const rim = rimMaterial();
  const veil = new THREE.MeshBasicMaterial({ colorWrite: false, transparent: true });
  const empty = new THREE.BufferGeometry();
  const skinned = (material: THREE.Material, order: number) => {
    const mesh = new THREE.SkinnedMesh(empty, material);
    mesh.bind(skeleton, new THREE.Matrix4());
    mesh.frustumCulled = false;
    mesh.renderOrder = order;
    mesh.raycast = () => {};
    group.add(mesh);
    return mesh;
  };
  const rig: FigureRig = {
    group,
    bones,
    rest: [],
    skeleton,
    body: skinned(toon, 2),
    rim: skinned(rim, 0),
    veil: skinned(veil, 1),
    toon: toon.uniforms,
    rimColor: rim.uniforms.uColor.value as THREE.Color,
    pose: createPose(),
    sways: [BONE.HAIR, BONE.TAIL_L, BONE.TAIL_R].map((bone) => ({
      bone, at: new THREE.Vector3(), speed: new THREE.Vector3(), offset: new THREE.Vector3(),
    })),
    time: Number.NaN,
    assets: null,
    materials: [toon, rim, veil],
  };

  const touch = new THREE.Mesh(library.touch);
  touch.visible = false;
  touch.userData.trackId = trackId;
  group.add(touch);
  return rig;
}

function wear(rig: FigureRig, assets: CharacterAssets): void {
  if (rig.assets === assets) return;
  rig.assets = assets;
  rig.rest = restBones(assets.character.tail);
  rig.rest.forEach((p, i) => rig.skeleton.boneInverses[i].makeTranslation(-p.x, -p.y, -p.z));
  for (const mesh of [rig.body, rig.rim, rig.veil]) mesh.geometry = assets.geometry;
  rig.time = Number.NaN;
}

function swayHair(rig: FigureRig, time: number, origin: THREE.Vector3): void {
  const dt = time - rig.time;
  const fresh = !(dt >= 0 && dt < LONGEST_GAP);
  rig.time = time;
  for (const sway of rig.sways) {
    const rest = rig.rest[sway.bone];
    hang(rig.pose, sway.bone, rest, PULL.set(0, 0, 0), 0.5);
    ROOT.copy(rig.pose.position[sway.bone]).add(origin);
    if (fresh) {
      sway.at.copy(ROOT);
      sway.speed.set(0, 0, 0);
    }
    for (let left = fresh ? 0 : dt; left > 1e-5; left -= STEP) {
      const h = Math.min(STEP, left);
      sway.speed.addScaledVector(PULL.subVectors(ROOT, sway.at), SPRING * h).multiplyScalar(Math.exp(-DRAG * h));
      sway.at.addScaledVector(sway.speed, h);
    }
    sway.offset.subVectors(sway.at, ROOT).multiplyScalar(3.2).clampLength(0, 0.75);
    hang(rig.pose, sway.bone, rest, sway.offset, 0.5);
  }
}

export interface FigureState {
  memberId: string | null;
  color: string;
  time: number;
  origin: THREE.Vector3;
  mirror: boolean;
  focused: boolean;
  dimmed: boolean;
}

export function updateFigureRig(rig: FigureRig, library: FigureLibrary, skeleton: Skeleton3D, state: FigureState): void {
  const { memberId, color, time, origin, mirror, focused, dimmed } = state;
  wear(rig, library.get(memberId));
  poseFigure(skeleton, rig.pose);
  swayHair(rig, time, origin);
  rig.bones.forEach((bone, i) => {
    bone.position.copy(rig.pose.position[i]);
    bone.quaternion.copy(rig.pose.rotation[i]);
  });
  rig.group.scale.x = mirror ? -1 : 1;

  const body = rig.body.material as THREE.ShaderMaterial;
  if (body.transparent !== dimmed) {
    body.transparent = dimmed;
    body.depthWrite = !dimmed;
    body.needsUpdate = true;
  }
  rig.toon.uOpacity.value = dimmed ? 0.26 : 1;
  rig.toon.uFade.value = dimmed ? 0.35 : 0;
  rig.toon.uTint.value.set(token("--color-mute"));
  rig.body.castShadow = !dimmed;
  rig.veil.visible = dimmed;
  rig.rim.visible = !dimmed;
  rig.rimColor.set(color);
  const width = (rig.rim.material as THREE.ShaderMaterial).uniforms;
  width.uMinPx.value = focused ? 1.5 : 0.5;
  width.uMaxPx.value = focused ? 5 : 3;
}

export function disposeFigureRig(rig: FigureRig): void {
  for (const material of rig.materials) material.dispose();
  rig.skeleton.dispose();
}
