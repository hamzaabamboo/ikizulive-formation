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

export type CameraPreset = "video" | "front" | "iso" | "top" | "focus";

const PRESETS: ReadonlyArray<{ id: Exclude<CameraPreset, "focus">; label: string; title?: string }> = [
  { id: "video", label: "Video", title: "Same view as the video camera" },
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

interface CameraPresetsProps {
  activePreset: CameraPreset;
  focusMemberId: string | null;
  hasVideoCamera: boolean;
  onSelectPreset: (preset: CameraPreset) => void;
}

export function CameraPresets({ activePreset, focusMemberId, hasVideoCamera, onSelectPreset }: CameraPresetsProps) {
  const FocusIcon = focusMemberId ? Focus : LocateFixed;
  return (
    <div role="group" aria-label="Camera view" className="stage-presets segment mb-2 self-start">
      {PRESETS.filter(({ id }) => id !== "video" || hasVideoCamera).map((preset) => (
        <button
          key={preset.id}
          type="button"
          onClick={() => onSelectPreset(preset.id)}
          aria-pressed={activePreset === preset.id}
          title={preset.title}
          className="btn btn-quiet btn-option"
        >
          {preset.label}
        </button>
      ))}
      <button
        type="button"
        onClick={() => onSelectPreset("focus")}
        aria-pressed={activePreset === "focus"}
        className="btn btn-quiet btn-option"
        title={
          focusMemberId ? "Orbit around focused member" : "Center stage (select a member chip to track)"
        }
      >
        <FocusIcon className="h-4 w-4" aria-hidden="true" />
        Focus
      </button>
    </div>
  );
}

export function OrbitButtons({ onOrbit }: { onOrbit: (move: OrbitMove) => void }) {
  return (
    <div role="group" aria-label="Camera orbit" className="stage-orbit absolute bottom-1 right-1 hidden items-center fine:flex">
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
  );
}
