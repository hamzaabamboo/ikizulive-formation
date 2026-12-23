import { useRef, type KeyboardEvent, type ReactNode } from "react";
import { Maximize } from "lucide-react";
import type { ScreenView } from "../hooks/useScreenMode";

export type PanelTab = "formation" | "3d" | "cam";

const TABS: ReadonlyArray<{ id: PanelTab; label: string }> = [
  { id: "formation", label: "Formation" },
  { id: "3d", label: "3D" },
  { id: "cam", label: "Member Cam" },
];

interface SidePanelProps {
  tab: PanelTab;
  screen: ScreenView | null;
  render: (tab: PanelTab, active: boolean) => ReactNode;
  members: ReactNode;
  footer: ReactNode;
  onTabChange: (tab: PanelTab) => void;
  onBigScreen: (view: ScreenView) => void;
}

export function SidePanel({ tab, screen, render, members, footer, onTabChange, onBigScreen }: SidePanelProps) {
  const isShown = (id: PanelTab) =>
    screen === null ? tab === id : screen === "split" || (screen === id && id !== "cam");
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
    onTabChange(next);
    tabRefs.current[next]?.focus();
  };

  return (
    <div className="viewer-side flex min-h-0 flex-col gap-3 shell:overflow-y-auto shell:[contain:size]">
      <div className="side-tabs flex border-b border-line">
        <div role="tablist" aria-label="Stage views" className="flex min-w-0 flex-1 gap-1">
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
              onClick={() => onTabChange(id)}
              onKeyDown={(e) => moveTab(e, index)}
              className="btn tab"
            >
              {label}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => onBigScreen(tab)}
          aria-label="Big screen"
          title="Big screen"
          className="btn btn-quiet shrink-0 px-2.5"
        >
          <Maximize className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>
      <div
        id="side-panel"
        role={screen ? undefined : "tabpanel"}
        aria-labelledby={screen ? undefined : `tab-${tab}`}
        className="h-[320px] min-h-0 shell:h-auto shell:min-h-[13rem] shell:flex-1"
      >
        {TABS.map(({ id, label }) => (
          <div key={id} hidden={!isShown(id)} data-tile={id} className="h-full min-h-0">
            {render(id, isShown(id))}
            {screen === "split" && id !== "cam" && <span className="tile-tag">{label}</span>}
          </div>
        ))}
      </div>
      {!screen && members}
      {!screen && footer}
    </div>
  );
}
