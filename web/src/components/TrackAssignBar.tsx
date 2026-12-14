import { useState } from "react";
import { ChevronDown, X } from "lucide-react";
import type { FormationDocument, Member } from "@shared/schema/formation.ts";

interface TrackAssignBarProps {
  doc: FormationDocument;
  roster: Member[];
  trackIds: number[];
  activeTrackIds: number[];
  selectedTrackId: number | null;
  onSelectTrack: (trackId: number | null) => void;
  onAssignMember: (trackId: number, memberId: string | null) => void;
}

export function TrackAssignBar({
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
  const memberById = new Map(roster.map((m) => [m.id, m]));
  const currentAssignedId =
    selectedTrackId !== null ? (doc.track_member_map[String(selectedTrackId)] ?? null) : null;

  const visibleTrackIds = showAll || activeTrackIds.length === 0 ? trackIds : activeTrackIds;
  const expanded = open || selectedTrackId !== null;

  return (
    <section className="border-t border-line pt-2">
      <button
        type="button"
        onClick={() => {
          if (selectedTrackId !== null) onSelectTrack(null);
          setOpen(!expanded);
        }}
        aria-expanded={expanded}
        className="flex h-7 w-full items-center justify-between gap-2 text-left text-xs text-mute hover:text-fg"
      >
        <span>
          Tracks ({visibleTrackIds.length})
          {selectedTrackId !== null ? ` · mapping #${selectedTrackId}` : " · assign members"}
        </span>
        <ChevronDown className={`h-4 w-4 transition-transform ${expanded ? "rotate-180" : ""}`} />
      </button>

      {expanded && (
        <div className="mt-2 flex max-h-40 flex-col gap-2 overflow-y-auto">
          <div className="flex flex-wrap items-center gap-1.5">
            {visibleTrackIds.map((tid) => {
              const memberId = doc.track_member_map[String(tid)] ?? null;
              const member = memberId ? memberById.get(memberId) : undefined;
              const isSelected = selectedTrackId === tid;
              return (
                <button
                  key={tid}
                  type="button"
                  onClick={() => onSelectTrack(isSelected ? null : tid)}
                  className={`inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs transition ${
                    isSelected ? "bg-fg text-ink" : "bg-raised text-fg hover:bg-line"
                  }`}
                >
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: member?.color ?? "#5a5a62" }}
                  />
                  <span className="tabular-nums opacity-60">#{tid}</span>
                  {member ? member.short_name : "Unassigned"}
                </button>
              );
            })}
            {trackIds.length > activeTrackIds.length && activeTrackIds.length > 0 && (
              <button
                type="button"
                onClick={() => setShowAll((v) => !v)}
                className="h-7 rounded-md px-2 text-xs text-mute hover:text-fg"
              >
                {showAll ? `On frame (${activeTrackIds.length})` : `All (${trackIds.length})`}
              </button>
            )}
          </div>

          {selectedTrackId !== null && (
            <div className="flex flex-wrap items-center gap-1.5 border-t border-line pt-2">
              <span className="mr-1 text-xs text-mute">
                Map track #{selectedTrackId} to
              </span>
              {roster.map((member) => {
                const isAssignedHere = currentAssignedId === member.id;
                return (
                  <button
                    key={member.id}
                    type="button"
                    onClick={() => {
                      onAssignMember(selectedTrackId, member.id);
                      onSelectTrack(null);
                    }}
                    className={`inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs transition ${
                      isAssignedHere ? "bg-fg text-ink" : "bg-raised text-fg hover:bg-line"
                    }`}
                  >
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: member.color }} />
                    {member.short_name}
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => {
                  onAssignMember(selectedTrackId, null);
                  onSelectTrack(null);
                }}
                className="h-7 rounded-md px-2 text-xs text-mute hover:text-fg"
              >
                Unassign
              </button>
              <button
                type="button"
                onClick={() => onSelectTrack(null)}
                aria-label="Close track assignment"
                className="ml-auto inline-flex h-7 w-7 items-center justify-center rounded-md text-mute hover:text-fg"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
