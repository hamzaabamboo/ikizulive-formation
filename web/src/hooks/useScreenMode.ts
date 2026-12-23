import { useCallback, useEffect, useRef, useState } from "react";

export type ScreenView = "video" | "cam" | "formation" | "3d" | "split";

const IDLE_MS = 3000;
const WAKE_EVENTS = ["pointermove", "pointerdown", "keydown", "focusin"] as const;
const CONTROLS = [".screen-top", ".viewer-transport", ".video-tools", ".stage-presets", ".stage-orbit"];
const BARS = { "--bar-top": ".screen-top", "--bar-bottom": ".viewer-transport" } as const;

function keyboardInControls(root: HTMLElement): boolean {
  return CONTROLS.some((part) => root.querySelector(`${part} :focus-visible`));
}

interface ScreenModeOptions {
  hasPick: boolean;
  onClearPick: () => void;
}

export function useScreenMode({ hasPick, onClearPick }: ScreenModeOptions) {
  const [view, setView] = useState<ScreenView | null>(null);
  const [controls, setControls] = useState(true);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLElement | null>(null);
  const pickRef = useRef({ hasPick, onClearPick });
  const isOpen = view !== null;

  const show = useCallback((next: ScreenView) => {
    if (!rootRef.current?.dataset.screen) triggerRef.current = document.activeElement as HTMLElement | null;
    setView(next);
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.()?.catch(() => {});
  }, []);

  const close = useCallback(() => {
    setView(null);
    if (document.fullscreenElement) document.exitFullscreen()?.catch(() => {});
  }, []);

  useEffect(() => {
    pickRef.current = { hasPick, onClearPick };
  }, [hasPick, onClearPick]);

  useEffect(() => {
    const root = rootRef.current;
    if (!isOpen || !root) return;
    root.focus({ preventScroll: true });
    const ro = new ResizeObserver((entries) => {
      for (const { target } of entries) {
        const name = target.matches(BARS["--bar-top"]) ? "--bar-top" : "--bar-bottom";
        root.style.setProperty(name, `${(target as HTMLElement).offsetHeight}px`);
      }
    });
    for (const bar of Object.values(BARS)) root.querySelectorAll(bar).forEach((el) => ro.observe(el));
    return () => {
      ro.disconnect();
      triggerRef.current?.focus({ preventScroll: true });
    };
  }, [isOpen]);

  useEffect(() => {
    const root = rootRef.current;
    if (!isOpen || !root) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const arm = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (keyboardInControls(root)) arm();
        else setControls(false);
      }, IDLE_MS);
    };
    let wakingTap = false;
    const wake = (e: Event) => {
      if (e instanceof PointerEvent) {
        if (e.type === "pointermove" && !e.movementX && !e.movementY) return;
        if (e.type === "pointerdown") {
          wakingTap = e.pointerType === "touch" && root.dataset.controls === "off" && root.contains(e.target as Node);
          if (wakingTap) e.stopPropagation();
        }
      }
      setControls(true);
      arm();
    };
    const dropWakingTap = (e: Event) => {
      if (wakingTap) e.stopPropagation();
      if (e.type === "click") wakingTap = false;
    };
    const onFullscreen = () => {
      if (!document.fullscreenElement) setView(null);
    };
    let hadPick = false;
    const beforeKey = () => {
      hadPick = pickRef.current.hasPick;
    };
    const onEscape = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (hadPick) pickRef.current.onClearPick();
      else close();
    };
    arm();
    for (const name of WAKE_EVENTS) window.addEventListener(name, wake, true);
    window.addEventListener("pointerup", dropWakingTap, true);
    window.addEventListener("click", dropWakingTap, true);
    window.addEventListener("keydown", beforeKey, true);
    window.addEventListener("keydown", onEscape);
    document.addEventListener("fullscreenchange", onFullscreen);
    return () => {
      clearTimeout(timer);
      setControls(true);
      for (const name of WAKE_EVENTS) window.removeEventListener(name, wake, true);
      window.removeEventListener("pointerup", dropWakingTap, true);
      window.removeEventListener("click", dropWakingTap, true);
      window.removeEventListener("keydown", beforeKey, true);
      window.removeEventListener("keydown", onEscape);
      document.removeEventListener("fullscreenchange", onFullscreen);
    };
  }, [close, isOpen]);

  const rootProps = {
    ref: rootRef,
    tabIndex: isOpen ? -1 : undefined,
    "data-screen": view ?? undefined,
    "data-controls": isOpen ? (controls ? "on" : "off") : undefined,
  };

  return { view, show, close, rootProps };
}
