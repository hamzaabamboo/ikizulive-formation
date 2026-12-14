import * as THREE from "three";
import type { DancerObservation, FormationDocument } from "@shared/schema/formation.ts";
import type { CameraPreset } from "../components/CameraToolbar";
import { fitCameraPosition, stageFitPoints } from "./cameraFit";
import { resolveMemberId, type StageBounds } from "./formationLookup";

export interface CameraTween {
  pos: THREE.Vector3;
  target: THREE.Vector3;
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

export const REFIT_PRESETS: ReadonlyArray<CameraPreset> = ["front", "iso", "top"];

export function computePresetTween(
  preset: CameraPreset,
  aspect: number,
  { doc, dancers, focusMemberId, mirror, stageBounds }: PresetContext,
): CameraTween {
  const widthM = doc.stage.width_m || 10;
  const depthM = doc.stage.depth_m || 6;
  const centerZ = -depthM / 2;

  const fitPoints = stageFitPoints(widthM, depthM);
  const fitted = (direction: THREE.Vector3, target: THREE.Vector3): CameraTween => ({
    pos: fitCameraPosition(direction, target, fitPoints, aspect),
    target,
  });

  if (preset === "front") return fitted(FRONT_DIRECTION, new THREE.Vector3(0, 0.9, centerZ));
  if (preset === "top") return fitted(TOP_DIRECTION, new THREE.Vector3(0, 0, centerZ));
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
        pos: new THREE.Vector3(sx + 1.7, sy + 2.05, sz + 3.1),
        target: new THREE.Vector3(sx, sy + 0.9, sz),
      };
    }
  }
  return fitted(ISO_DIRECTION, new THREE.Vector3(0, 0.75, centerZ));
}
