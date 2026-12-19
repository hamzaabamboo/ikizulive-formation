import * as THREE from "three";
import type { DancerObservation, FormationDocument, Member } from "@shared/schema/formation.ts";
import { resolveMemberId, type StageBounds, type TrailSample } from "./formationLookup";
import {
  disposeMannequinMaterials,
  updateMannequinRig,
  createMannequinRig,
  type MannequinGeometries,
  type MannequinRig,
} from "./mannequin3d";
import { H36M } from "./pose3d";
import { buildPresentedSkeleton3D } from "./blendPose";
import { font, token, withAlpha } from "./theme";

export interface SharedRigGeometries {
  mannequin: MannequinGeometries;
  shadow: THREE.CircleGeometry;
  ring: THREE.RingGeometry;
  dropLine: THREE.BufferGeometry;
}

export const MAX_TRAIL_POINTS = 120;

export interface DancerRig {
  trackId: number;
  root: THREE.Group;
  mannequin: MannequinRig;
  shadowMesh: THREE.Mesh;
  shadowMaterial: THREE.MeshBasicMaterial;
  ringMesh: THREE.Mesh;
  ringMaterial: THREE.MeshBasicMaterial;
  dropLine: THREE.Line;
  dropLineMaterial: THREE.LineBasicMaterial;
  labelSprite: THREE.Sprite;
  labelMaterial: THREE.SpriteMaterial;
  labelTexture: THREE.CanvasTexture;
  labelCanvas: HTMLCanvasElement;
  lastLabelKey: string;
  trailLine: THREE.Line;
  trailGeo: THREE.BufferGeometry;
  trailPositions: Float32Array;
  trailMaterial: THREE.LineBasicMaterial;
}

function redrawLabelCanvas(
  canvas: HTMLCanvasElement,
  text: string,
  color: string,
  isSelected: boolean,
  isFocused: boolean,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.font = font(700, 28);
  const textW = ctx.measureText(text).width;
  const pillW = Math.min(w - 12, Math.max(108, textW + 44));
  const pillH = 60;
  const x = (w - pillW) / 2;
  const y = (h - pillH) / 2;

  ctx.fillStyle = withAlpha(token("--color-ink"), 0.86);
  ctx.strokeStyle = isSelected ? token("--color-fg") : color;
  ctx.lineWidth = isSelected ? 5 : isFocused ? 4 : 0;
  ctx.beginPath();
  ctx.roundRect(x, y, pillW, pillH, 16);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = isSelected ? token("--color-fg") : color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, w / 2, h / 2 + 1);
}

export function disposeRig(rig: DancerRig): void {
  disposeMannequinMaterials(rig.mannequin.materials);
  rig.shadowMaterial.dispose();
  rig.ringMaterial.dispose();
  rig.dropLineMaterial.dispose();
  rig.labelTexture.dispose();
  rig.labelMaterial.dispose();
  rig.trailGeo.dispose();
  rig.trailMaterial.dispose();
}

export function createDancerRig(
  geos: SharedRigGeometries,
  trackId: number,
  dancersGroup: THREE.Group,
  trailsGroup: THREE.Group,
): DancerRig {
  const root = new THREE.Group();
  const mannequin = createMannequinRig(geos.mannequin, trackId);
  root.add(mannequin.figureGroup);

  const shadowMaterial = new THREE.MeshBasicMaterial({
    color: "#000000",
    transparent: true,
    opacity: 0.28,
    depthWrite: false,
  });
  const shadowMesh = new THREE.Mesh(geos.shadow, shadowMaterial);
  shadowMesh.position.y = 0.005;
  root.add(shadowMesh);

  const ringMaterial = new THREE.MeshBasicMaterial({
    color: token("--color-fg"),
    transparent: true,
    opacity: 0.9,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const ringMesh = new THREE.Mesh(geos.ring, ringMaterial);
  ringMesh.position.y = 0.008;
  ringMesh.visible = false;
  root.add(ringMesh);

  const dropLineMaterial = new THREE.LineBasicMaterial({
    color: token("--color-fg"),
    transparent: true,
    opacity: 0.45,
  });
  const dropLine = new THREE.Line(geos.dropLine, dropLineMaterial);
  dropLine.visible = false;
  root.add(dropLine);

  const labelCanvas = document.createElement("canvas");
  labelCanvas.width = 320;
  labelCanvas.height = 88;
  const labelTexture = new THREE.CanvasTexture(labelCanvas);
  labelTexture.colorSpace = THREE.SRGBColorSpace;
  const labelMaterial = new THREE.SpriteMaterial({
    map: labelTexture,
    transparent: true,
    depthTest: false,
  });
  const labelSprite = new THREE.Sprite(labelMaterial);
  labelSprite.scale.set(0.95, 0.26, 1);
  labelSprite.renderOrder = 10;
  mannequin.figureGroup.add(labelSprite);

  const trailPositions = new Float32Array(MAX_TRAIL_POINTS * 3);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute(
    "position",
    new THREE.BufferAttribute(trailPositions, 3),
  );
  trailGeo.setDrawRange(0, 0);
  const trailMaterial = new THREE.LineBasicMaterial({
    color: token("--color-mute"),
    transparent: true,
    opacity: 0.55,
  });
  const trailLine = new THREE.Line(trailGeo, trailMaterial);
  trailLine.frustumCulled = false;

  dancersGroup.add(root);
  trailsGroup.add(trailLine);

  const rig: DancerRig = {
    trackId,
    root,
    mannequin,
    shadowMesh,
    shadowMaterial,
    ringMesh,
    ringMaterial,
    dropLine,
    dropLineMaterial,
    labelSprite,
    labelMaterial,
    labelTexture,
    labelCanvas,
    lastLabelKey: "",
    trailLine,
    trailGeo,
    trailPositions,
    trailMaterial,
  };
  return rig;
}

export interface DancerRigUpdate {
  dancer: DancerObservation;
  doc: FormationDocument;
  poseTime: number;
  memberById: Map<string, Member>;
  focusMemberId: string | null;
  selectedTrackId: number | null;
  mirror: boolean;
  stageBounds: StageBounds;
  trail: TrailSample[] | undefined;
}

export function updateDancerRig(rig: DancerRig, input: DancerRigUpdate): void {
  const { dancer, doc, poseTime, memberById, focusMemberId, selectedTrackId, mirror, stageBounds, trail } = input;

  const memberId = resolveMemberId(dancer, doc.track_member_map);
  const member = memberId ? memberById.get(memberId) : undefined;
  const colorHex = member?.color ?? token("--color-mute");
  const isFocused = focusMemberId !== null && memberId === focusMemberId;
  const isDimmed = focusMemberId !== null && !isFocused;
  const isSelected = selectedTrackId === dancer.track_id;

  const stageX = mirror ? -dancer.x : dancer.x;
  const stageDepthZ = -(dancer.y - stageBounds.minY);
  const jumpZ = Math.max(0, dancer.z ?? 0);
  const isAirborne = dancer.is_airborne ?? jumpZ > 0.04;

  rig.root.position.set(stageX, 0, stageDepthZ);
  const skeleton = buildPresentedSkeleton3D(doc, dancer, poseTime, mirror);
  const left = skeleton.joints[H36M.L_ANKLE];
  const right = skeleton.joints[H36M.R_ANKLE];
  const planted = left[1] < right[1] ? left : right;
  const lift = Math.abs(left[1] - right[1]);
  const weight = Math.min(1, Math.max(0, (lift - 0.032) / 0.04));
  const support = (axis: 0 | 2) =>
    (1 - weight) * (left[axis] + right[axis]) * 0.5 + weight * planted[axis] * 0.65;
  const anchored = skeleton.fromPose3D && dancer.anchor === "ankles";
  rig.mannequin.figureGroup.position.set(
    anchored ? -support(0) : 0,
    jumpZ,
    anchored ? -support(2) : 0,
  );
  updateMannequinRig(
    rig.mannequin,
    skeleton,
    memberId,
    colorHex,
    isFocused,
    isDimmed,
  );

  const shadowScale = Math.max(0.16, 0.34 * (1 - jumpZ * 0.65));
  rig.shadowMesh.scale.set(shadowScale, 1, shadowScale);
  rig.shadowMaterial.opacity =
    (isDimmed ? 0.1 : 0.28) * Math.max(0.28, 1 - jumpZ * 0.65);

  if (isSelected || isFocused) {
    rig.ringMesh.visible = true;
    rig.ringMaterial.color.set(isSelected ? token("--color-fg") : colorHex);
    rig.ringMaterial.opacity = isSelected ? 0.95 : 0.8;
    const rScale = isFocused ? 1.25 : 1.08;
    rig.ringMesh.scale.set(rScale, 1, rScale);
  } else if (isAirborne && !isDimmed) {
    rig.ringMesh.visible = true;
    rig.ringMaterial.color.set(colorHex);
    rig.ringMaterial.opacity = 0.45;
    rig.ringMesh.scale.set(0.88, 1, 0.88);
  } else {
    rig.ringMesh.visible = false;
  }

  if (isAirborne && jumpZ > 0.04) {
    rig.dropLine.visible = true;
    rig.dropLine.scale.set(1, jumpZ, 1);
    rig.dropLineMaterial.color.set(colorHex);
    rig.dropLineMaterial.opacity = isDimmed ? 0.12 : 0.48;
  } else {
    rig.dropLine.visible = false;
  }

  const labelText = member
    ? `${member.number} ${member.short_name}`
    : `#${dancer.track_id}`;
  const labelKey = `${labelText}|${colorHex}|${isSelected ? 1 : 0}|${isFocused ? 1 : 0}`;
  if (rig.lastLabelKey !== labelKey) {
    redrawLabelCanvas(
      rig.labelCanvas,
      labelText,
      colorHex,
      isSelected,
      isFocused,
    );
    rig.labelTexture.needsUpdate = true;
    rig.lastLabelKey = labelKey;
  }
  const anchorJoint = skeleton.jointVisible[H36M.HEAD_TOP]
    ? skeleton.headCenter
    : skeleton.jointVisible[H36M.THORAX]
      ? skeleton.joints[H36M.THORAX]
      : skeleton.jointVisible[H36M.PELVIS]
        ? skeleton.joints[H36M.PELVIS]
        : ([0, 0.85, 0] as const);
  rig.labelSprite.position.set(
    anchorJoint[0],
    anchorJoint[1] + 0.3,
    anchorJoint[2],
  );
  rig.labelMaterial.opacity = isDimmed ? 0.25 : 1;

  if (trail && trail.length >= 2) {
    const count = Math.min(MAX_TRAIL_POINTS, trail.length);
    const startIdx = trail.length - count;
    for (let i = 0; i < count; i++) {
      const sample = trail[startIdx + i];
      const tx = mirror ? -sample.x : sample.x;
      const tz = -(sample.y - stageBounds.minY);
      rig.trailPositions[i * 3] = tx;
      rig.trailPositions[i * 3 + 1] = 0.012;
      rig.trailPositions[i * 3 + 2] = tz;
    }
    const posAttr = rig.trailGeo.getAttribute(
      "position",
    ) as THREE.BufferAttribute;
    posAttr.needsUpdate = true;
    rig.trailGeo.setDrawRange(0, count);
    rig.trailMaterial.color.set(colorHex);
    rig.trailMaterial.opacity = isDimmed ? 0.09 : isFocused ? 0.85 : 0.48;
    rig.trailLine.visible = true;
  }
}
