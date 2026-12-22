import type { ReactNode } from "react";
import type { Member } from "@shared/schema/formation.ts";

interface MemberFollowPanelProps {
  member: Member | null;
  hasFootage: boolean;
  follow: boolean;
  onToggleFollow: () => void;
  children: ReactNode;
}

export function MemberFollowPanel({ member, hasFootage, follow, onToggleFollow, children }: MemberFollowPanelProps) {
  const status = !follow
    ? "Video shows the full frame."
    : !member
      ? "Pick a member below to zoom in."
      : hasFootage
        ? `Video follows ${member.short_name}.`
        : `No tracked footage of ${member.short_name}. Pick another member.`;
  return (
    <div className="flex h-full min-h-0 flex-col gap-2">
      <div className="flex items-center gap-3">
        <button
          type="button"
          role="switch"
          aria-checked={follow}
          onClick={onToggleFollow}
          className="btn btn-secondary shrink-0"
        >
          Follow: {follow ? "On" : "Off"}
        </button>
        <p role="status" className="min-w-0 text-sm text-soft">
          {status}
        </p>
      </div>
      <div className="min-h-0 flex-1">{children}</div>
    </div>
  );
}
