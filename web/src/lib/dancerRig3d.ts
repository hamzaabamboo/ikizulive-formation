import * as THREE from "three";
import type { DancerObservation, FormationDocument, Member } from "@shared/schema/formation.ts";
import { resolveMemberId, type StageBounds, type TrailSample } from "./formationLookup";
import { BONE } from "./figure/body";
import {
  createFigureRig,
  disposeFigureRig,
  updateFigureRig,
  type FigureLibrary,
  type FigureRig,
} from "./figure/rig";
import { viewSize } from "./figure/toon";
import { buildPresentedSkeleton3D } from "./blendPose";
import { font, token, withAlpha } from "./theme";

export interface SharedRigGeometries {
  characters: FigureLibrary;
  shadow: THREE.CircleGeometry;
  ring: THREE.RingGeometry;
  dropLine: THREE.BufferGeometry;
}

export const MAX_TRAIL_POINTS = 120;

export interface DancerRig {
  trackId: number;
  root: THREE.Group;
  figure: FigureRig;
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
  labelText: LabelText | null;
  trailLine: THREE.Line;
  trailGeo: THREE.BufferGeometry;
  trailPositions: Float32Array;
  trailMaterial: THREE.LineBasicMaterial;
}

const LABEL = { width: 320, height: 88, pill: 58, font: 38, perPx: 3.2, fullFigurePx: 120 };

export interface LabelText {
  short: string;
  full: string;
  color: string;
  selected: boolean;
  focused: boolean;
}

function drawLabel(canvas: HTMLCanvasElement, text: string, { color, selected, focused }: LabelText): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, LABEL.width, LABEL.height);
  ctx.font = font(700, LABEL.font);
  const pillW = Math.min(LABEL.width - 12, Math.max(LABEL.pill, ctx.measureText(text).width + 32));
  const x = (LABEL.width - pillW) / 2;
  const y = LABEL.height - LABEL.pill - 6;
  ctx.fillStyle = withAlpha(token("--color-ink"), 0.86);
  ctx.beginPath();
  ctx.roundRect(x, y, pillW, LABEL.pill, LABEL.pill / 2);
  ctx.fill();
  if (selected || focused) {
    ctx.strokeStyle = selected ? token("--color-fg") : color;
    ctx.lineWidth = 5;
    ctx.stroke();
  }
  ctx.fillStyle = selected ? token("--color-fg") : color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, LABEL.width / 2, y + LABEL.pill / 2 + 2);
}

const HEAD = new THREE.Vector3();

export function syncLabel(rig: DancerRig, camera: THREE.PerspectiveCamera): void {
  const { labelText, labelSprite } = rig;
  if (!labelText || !labelSprite.visible) return;
  const tan = 1 / camera.projectionMatrix.elements[5];
  const distance = labelSprite.getWorldPosition(HEAD).distanceTo(camera.position);
  const figurePx = (1.6 * viewSize.y) / (2 * tan * distance);
  const full = labelText.selected || labelText.focused || figurePx >= LABEL.fullFigurePx;
  const text = full ? labelText.full : labelText.short;
  const key = `${text}|${labelText.color}|${labelText.selected}|${labelText.focused}`;
  if (rig.lastLabelKey !== key) {
    drawLabel(rig.labelCanvas, text, labelText);
    rig.labelTexture.needsUpdate = true;
    rig.lastLabelKey = key;
  }
  const unit = (2 * tan) / viewSize.y / LABEL.perPx;
  labelSprite.scale.set(LABEL.width * unit, LABEL.height * unit, 1);
}

export function disposeRig(rig: DancerRig): void {
  disposeFigureRig(rig.figure);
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
  const figure = createFigureRig(geos.characters, trackId);
  root.add(figure.group);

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
  labelCanvas.width = LABEL.width;
  labelCanvas.height = LABEL.height;
  const labelTexture = new THREE.CanvasTexture(labelCanvas);
  labelTexture.colorSpace = THREE.SRGBColorSpace;
  const labelMaterial = new THREE.SpriteMaterial({
    map: labelTexture,
    transparent: true,
    depthTest: false,
    sizeAttenuation: false,
    toneMapped: false,
  });
  const labelSprite = new THREE.Sprite(labelMaterial);
  labelSprite.center.set(0.5, 0);
  labelSprite.renderOrder = 10;
  root.add(labelSprite);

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
    figure,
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
    labelText: null,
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

const ORIGIN = new THREE.Vector3();

export function updateDancerRig(rig: DancerRig, geos: SharedRigGeometries, input: DancerRigUpdate): void {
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
  const skeleton = buildPresentedSkeleton3D(doc, dancer, poseTime, false);
  updateFigureRig(rig.figure, geos.characters, skeleton, {
    memberId,
    color: colorHex,
    time: poseTime,
    origin: ORIGIN.set(dancer.x, jumpZ, stageDepthZ),
    mirror,
    focused: isFocused || isSelected,
    dimmed: isDimmed,
  });
  const { position, top } = rig.figure.pose;
  const left = position[BONE.L_FOOT];
  const right = position[BONE.R_FOOT];
  const planted = left.y < right.y ? left : right;
  const weight = Math.min(1, Math.max(0, (Math.abs(left.y - right.y) - 0.032) / 0.04));
  const support = (axis: "x" | "z") =>
    (1 - weight) * (left[axis] + right[axis]) * 0.5 + weight * planted[axis] * 0.65;
  const anchored = skeleton.fromPose3D && dancer.anchor === "ankles";
  const side = mirror ? -1 : 1;
  rig.figure.group.position.set(
    anchored ? -side * support("x") : 0,
    jumpZ,
    anchored ? -support("z") : 0,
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

  rig.labelText = {
    short: member ? String(member.number) : `#${dancer.track_id}`,
    full: member ? `${member.number} ${member.short_name}` : `#${dancer.track_id}`,
    color: colorHex,
    selected: isSelected,
    focused: isFocused,
  };
  rig.labelSprite.position.copy(top).setX(side * top.x).add(rig.figure.group.position);
  rig.labelSprite.position.y += 0.05;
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
