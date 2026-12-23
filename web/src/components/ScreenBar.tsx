import type { ReactNode } from "react";
import { Minimize } from "lucide-react";
import type { ScreenView } from "../hooks/useScreenMode";

const VIEWS: ReadonlyArray<{ id: ScreenView; label: string; shortLabel?: string }> = [
  { id: "video", label: "Video" },
  { id: "cam", label: "Member Cam", shortLabel: "Cam" },
  { id: "formation", label: "Formation" },
  { id: "3d", label: "3D" },
  { id: "split", label: "Split" },
];

interface ScreenBarProps {
  view: ScreenView;
  members: ReactNode;
  onShow: (view: ScreenView) => void;
  onClose: () => void;
}

export function ScreenBar({ view, members, onShow, onClose }: ScreenBarProps) {
  return (
    <div className="screen-top">
      <div role="group" aria-label="Big screen view" className="segment">
        {VIEWS.map(({ id, label, shortLabel = label }) => (
          <button
            key={id}
            type="button"
            onClick={() => onShow(id)}
            aria-pressed={view === id}
            aria-label={label}
            className="btn btn-quiet btn-option max-sm:px-2"
          >
            <span className="max-sm:hidden">{label}</span>
            <span className="sm:hidden">{shortLabel}</span>
          </button>
        ))}
      </div>
      <button type="button" onClick={onClose} aria-label="Exit big screen" className="btn btn-secondary screen-exit">
        <Minimize className="h-4 w-4" aria-hidden="true" />
        <span className="max-sm:hidden">Exit</span>
      </button>
      {members}
    </div>
  );
}
