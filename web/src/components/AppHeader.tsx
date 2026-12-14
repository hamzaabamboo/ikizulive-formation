import { useEffect, useRef, useState } from "react";
import { Download, FileJson, FlaskConical, FolderOpen, Upload } from "lucide-react";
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
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const onPointer = (e: PointerEvent) => {
      if (!menuRef.current?.contains(e.target as Node)) setMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setMenuOpen(false);
      triggerRef.current?.focus();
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
    { label: "Demo", icon: FlaskConical, run: onDemo },
    { label: "Download formation.json", icon: Download, run: onDownload },
  ];

  return (
    <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-4 py-2.5">
      <div className="flex min-w-0 flex-1 flex-col gap-0.5 sm:flex-row sm:items-baseline sm:gap-3">
        <h1 className="truncate text-base font-semibold text-fg">{title}</h1>
        <span className="text-xs text-mute sm:truncate">{subtitle}</span>
      </div>

      {songs.length > 0 && (
        <select
          value={songId ?? ""}
          onChange={(e) => onSelectSong(e.target.value)}
          aria-label="Song"
          className="btn btn-secondary order-last w-full min-w-0 bg-ink px-2 text-left sm:order-none sm:w-auto sm:max-w-xs"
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
          ref={triggerRef}
          type="button"
          onClick={() => setMenuOpen((v) => !v)}
          aria-expanded={menuOpen}
          aria-label="Files and export"
          className="btn btn-quiet px-0"
        >
          <FolderOpen className="h-4 w-4" aria-hidden="true" />
        </button>
        {menuOpen && (
          <div className="absolute right-0 top-full z-40 mt-1.5 flex w-60 flex-col rounded-lg border border-edge bg-surface p-1 shadow-xl shadow-black/50">
            {items.map(({ label, icon: Icon, run }) => (
              <button
                key={label}
                type="button"
                onClick={() => {
                  setMenuOpen(false);
                  triggerRef.current?.focus();
                  run();
                }}
                className="btn btn-quiet justify-start gap-2.5 text-left"
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                {label}
              </button>
            ))}
          </div>
        )}
      </div>
    </header>
  );
}
