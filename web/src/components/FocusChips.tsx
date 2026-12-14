import type { Member } from "@shared/schema/formation.ts";

interface FocusChipsProps {
  roster: Member[];
  focusMemberId: string | null;
  onToggleFocusMember: (memberId: string) => void;
}

export function FocusChips({ roster, focusMemberId, onToggleFocusMember }: FocusChipsProps) {
  return (
    <div className="no-scrollbar flex flex-nowrap items-center gap-1.5 overflow-x-auto md:flex-wrap md:overflow-visible">
      {roster.map((member) => {
        const isFocused = focusMemberId === member.id;
        return (
          <button
            key={member.id}
            type="button"
            onClick={() => onToggleFocusMember(member.id)}
            aria-pressed={isFocused}
            className={`inline-flex h-7 shrink-0 items-center gap-1.5 rounded-full px-3 text-xs transition ${
              isFocused ? "bg-fg text-ink" : "bg-raised text-fg hover:bg-line"
            }`}
          >
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: member.color }}
            />
            {member.short_name}
          </button>
        );
      })}
    </div>
  );
}
