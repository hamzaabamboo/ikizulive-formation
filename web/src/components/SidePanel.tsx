import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";

export type PanelTab = "formation" | "3d" | "cam";

const TABS: ReadonlyArray<{ id: PanelTab; label: string }> = [
  { id: "formation", label: "Formation" },
  { id: "3d", label: "3D" },
  { id: "cam", label: "Member Cam" },
];

interface SidePanelProps {
  render: (tab: PanelTab, active: boolean) => ReactNode;
  members: ReactNode;
  footer: ReactNode;
  onTabChange?: (tab: PanelTab) => void;
}

export function SidePanel({ render, members, footer, onTabChange }: SidePanelProps) {
  const [tab, setTab] = useState<PanelTab>("formation");
  useEffect(() => {
    onTabChange?.(tab);
  }, [onTabChange, tab]);
  const tabRefs = useRef<Record<PanelTab, HTMLButtonElement | null>>({
    formation: null,
    "3d": null,
    cam: null,
  });

  const moveTab = (e: KeyboardEvent<HTMLButtonElement>, index: number) => {
    const last = TABS.length - 1;
    const target =
      e.key === "ArrowRight" ? (index + 1) % TABS.length
      : e.key === "ArrowLeft" ? (index + last) % TABS.length
      : e.key === "Home" ? 0
      : e.key === "End" ? last
      : null;
    if (target === null) return;
    e.preventDefault();
    const next = TABS[target].id;
    setTab(next);
    tabRefs.current[next]?.focus();
  };

  return (
    <div className="viewer-side flex min-h-0 flex-col gap-3 shell:overflow-y-auto shell:[contain:size]">
      <div role="tablist" aria-label="Stage views" className="flex gap-1 border-b border-line">
        {TABS.map(({ id, label }, index) => (
          <button
            key={id}
            ref={(el) => {
              tabRefs.current[id] = el;
            }}
            id={`tab-${id}`}
            type="button"
            role="tab"
            aria-selected={tab === id}
            aria-controls="side-panel"
            tabIndex={tab === id ? 0 : -1}
            onClick={() => setTab(id)}
            onKeyDown={(e) => moveTab(e, index)}
            className="btn tab"
          >
            {label}
          </button>
        ))}
      </div>
      <div
        id="side-panel"
        role="tabpanel"
        aria-labelledby={`tab-${tab}`}
        className="h-[320px] min-h-0 shell:h-auto shell:min-h-[13rem] shell:flex-1"
      >
        {TABS.map(({ id }) => (
          <div key={id} hidden={tab !== id} className="h-full min-h-0">
            {render(id, tab === id)}
          </div>
        ))}
      </div>
      {members}
      {footer}
    </div>
  );
}
