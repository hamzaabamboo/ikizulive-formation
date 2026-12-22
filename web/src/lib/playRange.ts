export interface PlayRange {
  start: number;
  end: number;
}

const EDGE_SEC = 0.05;

export function resolvePlayRange(trim: [number, number] | undefined, duration: number): PlayRange {
  const start = Math.max(0, trim?.[0] ?? 0);
  const end = Math.min(duration, trim?.[1] ?? duration);
  return end - start > 1 ? { start, end } : { start: 0, end: duration };
}

export function clampToRange(range: PlayRange, t: number): number {
  return Math.max(range.start, Math.min(range.end, t));
}

export function clipToRange<T extends PlayRange>(range: PlayRange, span: T): T {
  const start = clampToRange(range, span.start);
  return { ...span, start, end: Math.max(start + 0.1, Math.min(range.end, span.end)) };
}

export function needsRestart(range: PlayRange, t: number): boolean {
  return t < range.start || t >= range.end - EDGE_SEC;
}
