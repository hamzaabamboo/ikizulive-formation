import * as THREE from "three";
import type { DancerObservation, FormationDocument } from "@shared/schema/formation.ts";
import type { CameraPreset } from "../components/CameraToolbar";
import { areaFitPoints, fitCamera, type StageArea } from "./cameraFit";
import { regionOf, videoView, type VideoLens } from "./cameraLens";
import { resolveMemberId, type StageBounds } from "./formationLookup";

export interface CameraTween {
  pos: THREE.Vector3;
  target: THREE.Vector3;
  lens?: VideoLens;
}

export interface PresetContext {
  doc: FormationDocument;
  dancers: DancerObservation[];
  focusMemberId: string | null;
  mirror: boolean;
  stageBounds: StageBounds;
}

const FRONT_DIRECTION = new THREE.Vector3(0, Math.sin(0.42), Math.cos(0.42));
const ISO_DIRECTION = new THREE.Vector3(6.2, 4.45, 7.32);
const TOP_DIRECTION = new THREE.Vector3(0, 1, 0.02);

const FOCUS_OFFSET = new THREE.Vector3(2.6, 1.9, 4.8);
const EDGE_SHARE = 0.01;
const SAMPLE_EVERY = 15;

const usedAreas = new WeakMap<object, StageArea>();

export function usedArea(doc: FormationDocument, minY: number): StageArea {
  const known = usedAreas.get(doc.frames);
  if (known) return known;
  const across: number[] = [];
  const deep: number[] = [];
  for (let i = 0; i < doc.frames.length; i += SAMPLE_EVERY) {
    for (const d of doc.frames[i].dancers) {
      across.push(d.x);
      deep.push(d.y - minY);
    }
  }
  const halfW = (doc.stage.width_m || 10) / 2;
  const depth = doc.stage.depth_m || 6;
  const edge = (values: number[], share: number, fallback: number) =>
    values.length > 0 ? values.sort((a, b) => a - b)[Math.round((values.length - 1) * share)] : fallback;
  const area = {
    left: Math.max(-halfW, edge(across, EDGE_SHARE, -halfW)),
    right: Math.min(halfW, edge(across, 1 - EDGE_SHARE, halfW)),
    front: Math.max(0, edge(deep, EDGE_SHARE, 0)),
    back: Math.min(depth, edge(deep, 1 - EDGE_SHARE, depth)),
  };
  usedAreas.set(doc.frames, area);
  return area;
}

export const REFIT_PRESETS: ReadonlyArray<CameraPreset> = ["video", "front", "iso", "top"];

export function computePresetTween(
  preset: CameraPreset,
  aspect: number,
  { doc, dancers, focusMemberId, mirror, stageBounds }: PresetContext,
): CameraTween {
  const area = usedArea(doc, stageBounds.minY);
  const seen = mirror ? { ...area, left: -area.right, right: -area.left } : area;
  const fitted = (direction: THREE.Vector3): CameraTween => fitCamera(direction, areaFitPoints(seen), aspect);

  if (preset === "video" && doc.video.camera) {
    const view = videoView(doc.video.camera, mirror);
    return { pos: view.pos, target: view.target, lens: { fov: view.fov, region: regionOf(areaFitPoints(seen), view) } };
  }
  if (preset === "front") return fitted(FRONT_DIRECTION);
  if (preset === "top") return fitted(TOP_DIRECTION);
  if (preset === "focus") {
    const focusedDancer =
      focusMemberId !== null
        ? dancers.find((d) => resolveMemberId(d, doc.track_member_map) === focusMemberId)
        : undefined;
    if (focusedDancer) {
      const sx = mirror ? -focusedDancer.x : focusedDancer.x;
      const sz = -(focusedDancer.y - stageBounds.minY);
      const sy = focusedDancer.z ?? 0;
      return {
        pos: new THREE.Vector3(sx, sy + 0.9, sz).add(FOCUS_OFFSET),
        target: new THREE.Vector3(sx, sy + 0.9, sz),
      };
    }
  }
  return fitted(ISO_DIRECTION);
}
