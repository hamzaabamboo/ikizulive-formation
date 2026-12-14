import { useState } from "react";
import { Check, ChevronDown, UserCheck, X } from "lucide-react";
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
  const [mobileExpanded, setMobileExpanded] = useState(false);
  const memberById = new Map(roster.map((m) => [m.id, m]));
  const currentAssignedId =
    selectedTrackId !== null ? doc.track_member_map[String(selectedTrackId)] ?? null : null;

  const visibleTrackIds = showAll || activeTrackIds.length === 0 ? trackIds : activeTrackIds;
  const isExpandedOnMobile = mobileExpanded || selectedTrackId !== null;

  return (
    <section className="rounded-xl border border-white/10 bg-[#0c0e16] px-3 py-2 sm:px-3.5 sm:py-2.5">
      <button
        type="button"
        onClick={() => {
          if (selectedTrackId !== null) {
            onSelectTrack(null);
            setMobileExpanded(false);
          } else {
            setMobileExpanded((v) => !v);
          }
        }}
        aria-expanded={isExpandedOnMobile}
        className="flex min-h-[28px] w-full items-center justify-between gap-2 text-left lg:hidden"
      >
        <span className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-zinc-400 uppercase">
          <UserCheck className="h-3.5 w-3.5 text-zinc-400" />
          Tracks ({visibleTrackIds.length})
          <span className="font-normal tracking-normal normal-case text-zinc-500">
            · {selectedTrackId !== null ? `Mapping #${selectedTrackId}` : "Tap to map"}
          </span>
        </span>
        <ChevronDown
          className={`h-4 w-4 text-zinc-400 transition-transform ${
            isExpandedOnMobile ? "rotate-180" : ""
          }`}
        />
      </button>

      <div
        className={`${
          isExpandedOnMobile ? "mt-2 flex" : "hidden"
        } flex-wrap items-center gap-2 lg:mt-0 lg:flex`}
      >
        <div className="mr-1 hidden items-center gap-1.5 text-[11px] font-semibold tracking-wider text-zinc-400 uppercase lg:flex">
          <UserCheck className="h-3.5 w-3.5 text-zinc-400" />
          Tracks
        </div>

        {visibleTrackIds.map((tid) => {
          const memberId = doc.track_member_map[String(tid)] ?? null;
          const member = memberId ? memberById.get(memberId) : undefined;
          const isSelected = selectedTrackId === tid;
          return (
            <button
              key={tid}
              type="button"
              onClick={() => onSelectTrack(isSelected ? null : tid)}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs transition ${
                isSelected
                  ? "border-white bg-white/15 text-white"
                  : "border-white/10 bg-[#121522] text-zinc-300 hover:border-white/25"
              }`}
            >
              <span
                className="h-2.5 w-2.5 rounded-full"
                style={{ backgroundColor: member?.color ?? "#64748b" }}
              />
              <span className="tabular-nums text-[11px] text-zinc-400">#{tid}</span>
              <span className="font-medium">
                {member ? member.short_name : "Unassigned"}
              </span>
            </button>
          );
        })}

        {trackIds.length > activeTrackIds.length && activeTrackIds.length > 0 && (
          <button
            type="button"
            onClick={() => setShowAll((v) => !v)}
            className="ml-auto rounded-md border border-white/10 bg-white/5 px-2 py-1 text-[11px] font-medium text-zinc-400 transition hover:border-white/25 hover:text-zinc-200"
          >
            {showAll ? `On Frame (${activeTrackIds.length})` : `All (${trackIds.length})`}
          </button>
        )}
      </div>

      {selectedTrackId !== null && (
        <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-white/8 pt-2.5">
          <span className="mr-1 text-xs font-medium text-zinc-300">
            Map <span className="tabular-nums font-semibold text-white">Track #{selectedTrackId}</span> →
          </span>
          {roster.map((member) => {
            const isAssignedHere = currentAssignedId === member.id;
            const assignedElsewhere = Object.entries(doc.track_member_map).some(
              ([tid, mid]) => mid === member.id && Number(tid) !== selectedTrackId,
            );
            return (
              <button
                key={member.id}
                type="button"
                onClick={() => {
                  onAssignMember(selectedTrackId, member.id);
                  onSelectTrack(null);
                }}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs font-medium transition ${
                  isAssignedHere
                    ? "border-white bg-white/15 text-white"
                    : assignedElsewhere
                      ? "border-white/10 bg-white/4 text-zinc-400 hover:border-white/25 hover:text-zinc-200"
                      : "border-white/12 bg-[#121522] text-zinc-100 hover:border-white/30"
                }`}
              >
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: member.color }}
                />
                <span>{member.short_name}</span>
                {isAssignedHere && <Check className="h-3 w-3 text-emerald-400" />}
              </button>
            );
          })}

          <button
            type="button"
            onClick={() => {
              onAssignMember(selectedTrackId, null);
              onSelectTrack(null);
            }}
            className="rounded-md border border-white/10 bg-white/5 px-2 py-1 text-xs text-zinc-400 transition hover:border-red-400/40 hover:text-red-300"
          >
            Unassign
          </button>

          <button
            type="button"
            onClick={() => onSelectTrack(null)}
            aria-label="Close track assignment"
            className="ml-auto rounded-md p-1 text-zinc-500 transition hover:bg-white/10 hover:text-zinc-200"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
    </section>
  );
}
