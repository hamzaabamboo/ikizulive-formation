import type { DancerObservation } from "@shared/schema/formation.ts";

export function nextTrackId(
  dancers: DancerObservation[],
  selectedTrackId: number | null,
  step: 1 | -1,
  mirror: boolean,
): number | null {
  const ordered = dancers
    .filter((d) => d.visible !== false)
    .sort((a, b) => (mirror ? b.x - a.x : a.x - b.x));
  if (ordered.length === 0) return null;
  const index = ordered.findIndex((d) => d.track_id === selectedTrackId);
  if (index === -1) return ordered[step === 1 ? 0 : ordered.length - 1].track_id;
  return ordered[(index + step + ordered.length) % ordered.length].track_id;
}

export function trackKeyAction(
  key: string,
  dancers: DancerObservation[],
  selectedTrackId: number | null,
  mirror: boolean,
): { handled: boolean; trackId?: number | null } {
  if (key === "ArrowRight" || key === "ArrowDown") {
    return { handled: true, trackId: nextTrackId(dancers, selectedTrackId, 1, mirror) };
  }
  if (key === "ArrowLeft" || key === "ArrowUp") {
    return { handled: true, trackId: nextTrackId(dancers, selectedTrackId, -1, mirror) };
  }
  if (key === "Escape") return { handled: true, trackId: null };
  return { handled: false };
}
