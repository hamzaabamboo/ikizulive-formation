import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Focus,
  LocateFixed,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { OrbitMove } from "../lib/cameraOrbit";

export type CameraPreset = "front" | "iso" | "top" | "focus";

const PRESETS: ReadonlyArray<{ id: Exclude<CameraPreset, "focus">; label: string }> = [
  { id: "front", label: "Front" },
  { id: "iso", label: "Iso" },
  { id: "top", label: "Top" },
];

const ORBIT_BUTTONS: ReadonlyArray<{ label: string; icon: typeof ArrowLeft; move: OrbitMove }> = [
  { label: "Orbit left", icon: ArrowLeft, move: [-0.3, 0, 1] },
  { label: "Orbit right", icon: ArrowRight, move: [0.3, 0, 1] },
  { label: "Orbit up", icon: ArrowUp, move: [0, -0.2, 1] },
  { label: "Orbit down", icon: ArrowDown, move: [0, 0.2, 1] },
  { label: "Zoom in", icon: ZoomIn, move: [0, 0, 0.8] },
  { label: "Zoom out", icon: ZoomOut, move: [0, 0, 1.25] },
];

interface CameraToolbarProps {
  activePreset: CameraPreset;
  focusMemberId: string | null;
  onSelectPreset: (preset: CameraPreset) => void;
  onOrbit: (move: OrbitMove) => void;
}

export function CameraToolbar({ activePreset, focusMemberId, onSelectPreset, onOrbit }: CameraToolbarProps) {
  return (
    <div className="flex flex-wrap items-center gap-1.5 pb-2">
      {PRESETS.map((preset) => (
        <button
          key={preset.id}
          type="button"
          onClick={() => onSelectPreset(preset.id)}
          aria-pressed={activePreset === preset.id}
          className="btn btn-secondary"
        >
          {preset.label}
        </button>
      ))}
      <button
        type="button"
        onClick={() => onSelectPreset("focus")}
        aria-pressed={activePreset === "focus"}
        className="btn btn-secondary"
        title={
          focusMemberId ? "Orbit around focused member" : "Center stage (select a member chip to track)"
        }
      >
        {focusMemberId ? (
          <Focus className="h-4 w-4" aria-hidden="true" />
        ) : (
          <LocateFixed className="h-4 w-4" aria-hidden="true" />
        )}
        Focus
      </button>
      <div role="group" aria-label="Camera orbit" className="ml-auto hidden items-center gap-0.5 fine:flex">
        {ORBIT_BUTTONS.map(({ label, icon: Icon, move }) => (
          <button
            key={label}
            type="button"
            onClick={() => onOrbit(move)}
            aria-label={label}
            title={label}
            className="btn btn-quiet px-2"
          >
            <Icon className="h-4 w-4" aria-hidden="true" />
          </button>
        ))}
      </div>
    </div>
  );
}
