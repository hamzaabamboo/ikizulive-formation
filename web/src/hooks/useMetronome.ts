import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { AudioGrid } from "@shared/schema/formation.ts";
import { MetronomeEngine, buildClicks, type MediaPosition } from "../lib/metronome";

interface MetronomeOptions {
  audio: AudioGrid;
  duration: number;
  active: boolean;
  volume: number;
  position: () => MediaPosition;
}

export function useMetronome({ audio, duration, active, volume, position }: MetronomeOptions) {
  const [enabled, setEnabled] = useState(false);
  const engineRef = useRef<MetronomeEngine | null>(null);
  engineRef.current ??= new MetronomeEngine();
  const volumeRef = useRef(volume);
  volumeRef.current = volume;
  const audible = volume > 0.001;
  const clicks = useMemo(() => buildClicks(audio, duration), [audio, duration]);

  useEffect(() => {
    const engine = engineRef.current;
    return () => engine?.dispose();
  }, []);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !enabled || !active || !audible) return;
    engine.start(clicks, () => volumeRef.current, position);
    return () => engine.stop();
  }, [active, audible, clicks, enabled, position]);

  const prime = useCallback(() => {
    engineRef.current?.prime();
  }, []);

  const toggle = useCallback(() => {
    prime();
    setEnabled((prev) => !prev);
  }, [prime]);

  return { enabled, toggle, prime };
}
