import { useEffect, useRef, useState } from "react";
import { ChevronDown, X } from "lucide-react";
import type { FormationDocument, Member } from "@shared/schema/formation.ts";

interface TrackAssignBarProps {
  loading: boolean;
  doc: FormationDocument;
  roster: Member[];
  trackIds: number[];
  activeTrackIds: number[];
  selectedTrackId: number | null;
  onSelectTrack: (trackId: number | null) => void;
  onAssignMember: (trackId: number, memberId: string | null) => void;
}

export function TrackAssignBar({
  loading,
  doc,
  roster,
  trackIds,
  activeTrackIds,
  selectedTrackId,
  onSelectTrack,
  onAssignMember,
}: TrackAssignBarProps) {
  const [showAll, setShowAll] = useState(false);
  const [open, setOpen] = useState(false);
  const sectionRef = useRef<HTMLElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const stepRef = useRef<HTMLDivElement | null>(null);
  const memberById = new Map(roster.map((m) => [m.id, m]));
  const currentAssignedId =
    selectedTrackId !== null ? (doc.track_member_map[String(selectedTrackId)] ?? null) : null;
  const selectedName = memberById.get(currentAssignedId ?? "")?.short_name ?? "unassigned";

  const visibleTrackIds = showAll || activeTrackIds.length === 0 ? trackIds : activeTrackIds;
  const expanded = !loading && open;

  const close = () => {
    setOpen(false);
    triggerRef.current?.focus();
  };

  useEffect(() => {
    if (!expanded) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      if (document.activeElement === document.body || sectionRef.current?.contains(document.activeElement)) {
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [expanded]);

  useEffect(() => {
    if (expanded && document.activeElement === document.body) {
      stepRef.current?.querySelector("button")?.focus();
    }
  }, [expanded, selectedTrackId]);

  return (
    <section ref={sectionRef} className="relative border-t border-line pt-1">
      <button
        ref={triggerRef}
        type="button"
        onClick={() => setOpen(!expanded)}
        aria-expanded={expanded}
        disabled={loading}
        className="btn btn-quiet w-full justify-between px-1 text-left -outline-offset-2"
      >
        <span>
          {loading
            ? "Tracks loading"
            : selectedTrackId !== null
              ? `Assign track #${selectedTrackId} (${selectedName})`
              : `Assign tracks (${visibleTrackIds.length})`}
        </span>
        <ChevronDown className={`h-4 w-4 transition-transform ${expanded ? "" : "rotate-180"}`} aria-hidden="true" />
      </button>

      {expanded && (
        <div className="absolute inset-x-0 bottom-full z-30 mb-1 flex flex-col gap-2 rounded-lg border border-edge bg-surface p-2 shadow-xl shadow-black/50">
          <div className="flex items-center justify-between gap-2">
            <span className="pl-1 text-sm text-soft">
              {selectedTrackId === null ? "Pick a track" : `Map track #${selectedTrackId} to`}
            </span>
            <button
              type="button"
              onClick={close}
              aria-label="Close track assignment"
              className="btn btn-quiet px-2"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          {selectedTrackId === null ? (
            <div ref={stepRef} className="track-list flex flex-wrap content-start items-center gap-1 overflow-y-auto max-sm:gap-2 pointer-coarse:gap-2">
              {visibleTrackIds.map((tid) => {
                const member = memberById.get(doc.track_member_map[String(tid)] ?? "");
                return (
                  <button
                    key={tid}
                    type="button"
                    onClick={() => onSelectTrack(tid)}
                    className="btn btn-quiet px-2 -outline-offset-2"
                  >
                    <span
                      className="h-2 w-2 rounded-full bg-mute"
                      style={member ? { backgroundColor: member.color } : undefined}
                    />
                    <span className="tabular-nums text-mute">#{tid}</span>
                    {member ? member.short_name : "Unassigned"}
                  </button>
                );
              })}
              {trackIds.length > activeTrackIds.length && activeTrackIds.length > 0 && (
                <button type="button" onClick={() => setShowAll((v) => !v)} className="btn btn-quiet underline">
                  {showAll ? `On frame (${activeTrackIds.length})` : `All (${trackIds.length})`}
                </button>
              )}
            </div>
          ) : (
            <>
              <div ref={stepRef} className="chip-grid">
                {roster.map((member) => (
                  <button
                    key={member.id}
                    type="button"
                    onClick={() => {
                      onAssignMember(selectedTrackId, member.id);
                      onSelectTrack(null);
                    }}
                    aria-pressed={currentAssignedId === member.id}
                    className="btn btn-quiet chip"
                  >
                    <span className="h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: member.color }} />
                    {member.short_name}
                  </button>
                ))}
              </div>
              <div className="flex justify-between">
                <button type="button" onClick={() => onSelectTrack(null)} className="btn btn-quiet">
                  Change track
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onAssignMember(selectedTrackId, null);
                    onSelectTrack(null);
                  }}
                  className="btn btn-quiet"
                >
                  Unassign
                </button>
              </div>
            </>
          )}
        </div>
      )}
    </section>
  );
}
