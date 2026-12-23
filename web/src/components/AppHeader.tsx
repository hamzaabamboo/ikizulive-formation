import { useEffect, useRef, useState } from "react";
import { ChevronDown, Download, FileJson, FlaskConical, FolderOpen, Grid2x2, Upload } from "lucide-react";
import { parseSongTitle, type SongManifestEntry } from "../lib/songLoader";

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
  onSplitView: () => void;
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
  onSplitView,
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
    <header className="flex items-center gap-3 border-b border-line px-3 py-1.5 shell:px-4">
      <div className="flex min-w-0 flex-1 flex-col sm:flex-row sm:items-center sm:gap-x-3">
        <div className={songs.length > 0 ? "song-picker btn btn-quiet" : "min-w-0"}>
          <h1 className="text-base font-semibold leading-6 text-fg max-sm:whitespace-normal sm:truncate">{title}</h1>
          {songs.length > 0 && (
            <>
              <ChevronDown className="h-4 w-4 shrink-0" aria-hidden="true" />
              <select
                value={songId ?? ""}
                onChange={(e) => onSelectSong(e.target.value)}
                aria-label="Song"
                className="absolute -inset-px h-[calc(100%+2px)] w-[calc(100%+2px)] text-base opacity-0"
              >
                {songId === null && <option value="">Choose song</option>}
                {songs.map((s) => (
                  <option key={s.id} value={s.id}>
                    {parseSongTitle(s.title).name}
                  </option>
                ))}
              </select>
            </>
          )}
        </div>
        {subtitle && <span className="truncate text-xs text-mute max-sm:pb-1">{subtitle}</span>}
      </div>

      <button type="button" onClick={onSplitView} aria-label="Split view" className="btn btn-quiet shrink-0 max-sm:px-0">
        <Grid2x2 className="h-4 w-4" aria-hidden="true" />
        <span className="max-sm:hidden">Split view</span>
      </button>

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
