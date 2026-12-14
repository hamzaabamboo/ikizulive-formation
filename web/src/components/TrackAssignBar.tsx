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
    <section className="border-t border-line pt-1">
      <button
        type="button"
        onClick={() => {
          if (selectedTrackId !== null) onSelectTrack(null);
          setOpen(!expanded);
        }}
        aria-expanded={expanded}
        className="btn btn-quiet w-full justify-between text-left"
      >
        <span>
          Tracks ({visibleTrackIds.length})
          {selectedTrackId !== null ? ` · mapping #${selectedTrackId}` : " · assign members"}
        </span>
        <ChevronDown className={`h-4 w-4 transition-transform ${expanded ? "rotate-180" : ""}`} aria-hidden="true" />
      </button>

      {expanded && (
        <div className="mt-2 flex flex-col gap-2">
          <div className="flex max-h-24 flex-wrap items-center gap-1.5 overflow-y-auto">
            {visibleTrackIds.map((tid) => {
              const memberId = doc.track_member_map[String(tid)] ?? null;
              const member = memberId ? memberById.get(memberId) : undefined;
              const isSelected = selectedTrackId === tid;
              return (
                <button
                  key={tid}
                  type="button"
                  onClick={() => onSelectTrack(isSelected ? null : tid)}
                  aria-pressed={isSelected}
                  className="btn btn-secondary px-2.5"
                >
                  <span
                    className="h-2.5 w-2.5 rounded-full bg-mute"
                    style={member ? { backgroundColor: member.color } : undefined}
                  />
                  <span className="tabular-nums text-soft">#{tid}</span>
                  {member ? member.short_name : "Unassigned"}
                </button>
              );
            })}
            {trackIds.length > activeTrackIds.length && activeTrackIds.length > 0 && (
              <button
                type="button"
                onClick={() => setShowAll((v) => !v)}
                className="btn btn-quiet"
              >
                {showAll ? `On frame (${activeTrackIds.length})` : `All (${trackIds.length})`}
              </button>
            )}
          </div>

          {selectedTrackId !== null && (
            <div className="flex flex-wrap items-center gap-1.5 border-t border-line pt-2">
              <span className="mr-1 text-sm text-soft">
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
                    aria-pressed={isAssignedHere}
                    className="btn btn-secondary px-2.5"
                  >
                    <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: member.color }} />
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
                className="btn btn-quiet"
              >
                Unassign
              </button>
              <button
                type="button"
                onClick={() => onSelectTrack(null)}
                aria-label="Close track assignment"
                className="btn btn-quiet ml-auto px-0"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
