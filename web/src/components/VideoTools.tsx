import { Eye, EyeOff, Maximize } from "lucide-react";

interface VideoToolsProps {
  showOverlay: boolean;
  onToggleOverlay: () => void;
  onBigScreen: () => void;
}

export function VideoTools({ showOverlay, onToggleOverlay, onBigScreen }: VideoToolsProps) {
  const EyeIcon = showOverlay ? Eye : EyeOff;
  return (
    <div className="video-tools absolute right-2 top-2 flex gap-2">
      <button
        type="button"
        onClick={onToggleOverlay}
        aria-pressed={showOverlay}
        aria-label="Overlay"
        className="btn btn-plate min-w-11 px-0 @sm:px-3"
      >
        <EyeIcon className="h-4 w-4" aria-hidden="true" />
        <span className="hidden @sm:inline">Overlay</span>
      </button>
      <button
        type="button"
        onClick={onBigScreen}
        aria-label="Big screen"
        className="big-screen btn btn-plate min-w-11 px-0 @sm:px-3"
      >
        <Maximize className="h-4 w-4" aria-hidden="true" />
        <span className="hidden @sm:inline">Big screen</span>
      </button>
    </div>
  );
}
