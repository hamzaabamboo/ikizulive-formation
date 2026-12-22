import type { Member } from "@shared/schema/formation.ts";

interface FocusChipsProps {
  roster: Member[];
  focusMemberId: string | null;
  onToggleFocusMember: (memberId: string) => void;
}

export function FocusChips({ roster, focusMemberId, onToggleFocusMember }: FocusChipsProps) {
  return (
    <div role="group" aria-label="Focus member" className="chip-grid">
      {roster.map((member) => (
        <button
          key={member.id}
          type="button"
          onClick={() => onToggleFocusMember(member.id)}
          aria-pressed={focusMemberId === member.id}
          className="btn btn-quiet chip"
        >
          <span className="h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: member.color }} />
          {member.short_name}
        </button>
      ))}
    </div>
  );
}
