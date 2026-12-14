import type { Member } from "@shared/schema/formation.ts";

interface FocusChipsProps {
  roster: Member[];
  focusMemberId: string | null;
  onToggleFocusMember: (memberId: string) => void;
}

export function FocusChips({ roster, focusMemberId, onToggleFocusMember }: FocusChipsProps) {
  return (
    <div role="group" aria-label="Focus member" className="no-scrollbar flex flex-nowrap items-center gap-2 overflow-x-auto shell:flex-wrap shell:overflow-visible">
      {roster.map((member) => {
        const isFocused = focusMemberId === member.id;
        return (
          <button
            key={member.id}
            type="button"
            onClick={() => onToggleFocusMember(member.id)}
            aria-pressed={isFocused}
            className="btn btn-secondary chip shrink-0"
          >
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: member.color }} />
            {member.short_name}
          </button>
        );
      })}
    </div>
  );
}
