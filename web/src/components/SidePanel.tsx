import { useState, type ReactNode } from "react";

export type PanelTab = "formation" | "3d" | "cam";

const TABS: ReadonlyArray<{ id: PanelTab; label: string }> = [
  { id: "formation", label: "Formation" },
  { id: "3d", label: "3D" },
  { id: "cam", label: "Member Cam" },
];

interface SidePanelProps {
  render: (tab: PanelTab) => ReactNode;
  footer: ReactNode;
}

export function SidePanel({ render, footer }: SidePanelProps) {
  const [tab, setTab] = useState<PanelTab>("formation");

  return (
    <div className="flex min-h-0 flex-col gap-3">
      <div role="tablist" className="flex gap-1.5">
        {TABS.map(({ id, label }) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            onClick={() => setTab(id)}
            className={`h-8 rounded-md px-3 text-xs transition ${
              tab === id ? "bg-fg text-ink" : "bg-raised text-fg hover:bg-line"
            }`}
          >
            {label}
          </button>
        ))}
      </div>
      <div className="h-[320px] min-h-0 sm:h-[380px] lg:h-auto lg:flex-1">{render(tab)}</div>
      {footer}
    </div>
  );
}
