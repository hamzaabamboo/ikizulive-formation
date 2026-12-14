import { useEffect, useRef, useState } from "react";
import { Download, Ellipsis, FileJson, RotateCcw, Upload } from "lucide-react";
import type { SongManifestEntry } from "../lib/songLoader";

interface AppHeaderProps {
  title: string;
  subtitle: string;
  songs: SongManifestEntry[];
  songId: string | null;
  onSelectSong: (id: string) => void;
  onLoadVideo: () => void;
  onLoadJson: () => void;
  onDemo: () => void;
  onDownload: () => void;
}

export function AppHeader({
  title,
  subtitle,
  songs,
  songId,
  onSelectSong,
  onLoadVideo,
  onLoadJson,
  onDemo,
  onDownload,
}: AppHeaderProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const onPointer = (e: PointerEvent) => {
      if (!menuRef.current?.contains(e.target as Node)) setMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    document.addEventListener("pointerdown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const items = [
    { label: "Load .mp4", icon: Upload, run: onLoadVideo },
    { label: "Load .json", icon: FileJson, run: onLoadJson },
    { label: "Demo", icon: RotateCcw, run: onDemo },
    { label: "Download formation.json", icon: Download, run: onDownload },
  ];

  return (
    <header className="flex items-center gap-3 border-b border-line px-4 py-3">
      <div className="flex min-w-0 flex-1 flex-col gap-0.5 sm:flex-row sm:items-baseline sm:gap-3">
        <h1 className="truncate text-sm font-semibold text-fg">{title}</h1>
        <span className="truncate text-xs text-mute">{subtitle}</span>
      </div>

      {songs.length > 0 && (
        <select
          value={songId ?? ""}
          onChange={(e) => onSelectSong(e.target.value)}
          aria-label="Song"
          className="h-8 max-w-[11rem] shrink rounded-md bg-raised px-2 text-xs text-fg sm:max-w-xs"
        >
          {songId === null && <option value="">Choose song</option>}
          {songs.map((s) => (
            <option key={s.id} value={s.id}>
              {s.title}
            </option>
          ))}
        </select>
      )}

      <div ref={menuRef} className="relative shrink-0">
        <button
          type="button"
          onClick={() => setMenuOpen((v) => !v)}
          aria-expanded={menuOpen}
          aria-label="Files and export"
          className="inline-flex h-8 w-8 items-center justify-center rounded-md bg-raised text-fg hover:bg-line"
        >
          <Ellipsis className="h-4 w-4" />
        </button>
        {menuOpen && (
          <div className="absolute right-0 top-full z-40 mt-1.5 flex w-56 flex-col rounded-lg border border-line bg-surface p-1 shadow-xl shadow-black/50">
            {items.map(({ label, icon: Icon, run }) => (
              <button
                key={label}
                type="button"
                onClick={() => {
                  setMenuOpen(false);
                  run();
                }}
                className="inline-flex h-9 items-center gap-2.5 rounded-md px-3 text-left text-xs text-fg hover:bg-raised"
              >
                <Icon className="h-3.5 w-3.5 text-mute" />
                {label}
              </button>
            ))}
          </div>
        )}
      </div>
    </header>
  );
}
