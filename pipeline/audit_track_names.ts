import { expandCompactSong } from "../web/src/lib/songLoader";
import { debounceOcclusion } from "../web/src/lib/formationLookup";

type Box = number[];
type Detection = { track_id: number; bbox: Box };
type Read = { f: number; label: string; read: string; r: Box };

const WINDOW = 15;
const MAJORITY = 0.8;
const MIN_READS = 2;
const root = process.argv[2] ?? "data/output/bib_ocr";
const songs = process.env.SONGS ?? "web/public/songs";

const area = (b: Box) => (b[2] - b[0]) * (b[3] - b[1]);
const inside = (crop: Box, box: Box) =>
  Math.max(0, Math.min(crop[2], box[2]) - Math.max(crop[0], box[0])) *
  Math.max(0, Math.min(crop[3], box[3]) - Math.max(crop[1], box[1])) / area(crop);
const same = (a: Box, b: Box) => a.every((v, i) => Math.abs(v - b[i]) < 0.05);

function trackOf(detections: Detection[], crop: Box): number | null {
  const holders = detections.filter((d) => inside(crop, d.bbox) >= 0.9).sort((a, b) => area(a.bbox) - area(b.bbox));
  return holders.length ? holders[0].track_id : null;
}

function expected(reads: { f: number; read: string }[], frame: number): string | null | "mixed" {
  const near = reads.filter((r) => Math.abs(r.f - frame) <= WINDOW);
  if (near.length < MIN_READS) return null;
  const counts = new Map<string, number>();
  for (const r of near) counts.set(r.read, (counts.get(r.read) ?? 0) + 1);
  const [name, count] = [...counts].sort((a, b) => b[1] - a[1])[0];
  return count >= MAJORITY * near.length ? name : "mixed";
}

const report: Record<string, unknown> = {};
for (const { id } of await Bun.file(`${songs}/index.json`).json()) {
  const readsFile = Bun.file(`${root}/reads-${id}.json`);
  if (!(await readsFile.exists())) continue;
  const raw: { detections: Detection[] }[] = (await Bun.file(`data/output/${id}/raw_tracks.json`).json()).frames;
  const doc = debounceOcclusion(expandCompactSong(await Bun.file(`${songs}/${id}.json`).json()));
  const byTrack = new Map<number, { f: number; read: string }[]>();
  for (const read of (await readsFile.json()) as Read[]) {
    const track = trackOf(raw[read.f].detections, read.r);
    if (track === null) continue;
    if (!byTrack.has(track)) byTrack.set(track, []);
    byTrack.get(track)!.push({ f: read.f, read: read.read });
  }
  let visible = 0, covered = 0, agree = 0, mixed = 0;
  const wrong: { f: number; label: string; expected: string; track: number }[] = [];
  doc.frames.forEach((frame, f) => {
    for (const d of frame.dancers) {
      if (d.visible === false || d.occluded) continue;
      visible++;
      const det = raw[f].detections.find((x) => same(x.bbox, d.bbox));
      const name = det && byTrack.has(det.track_id) ? expected(byTrack.get(det.track_id)!, f) : null;
      if (name === null) continue;
      covered++;
      if (name === "mixed") mixed++;
      else if (name === d.member_id) agree++;
      else wrong.push({ f, label: d.member_id, expected: name, track: det!.track_id });
    }
  });
  const runs: { label: string; expected: string; track: number; start: number; end: number; frames: number }[] = [];
  for (const w of wrong) {
    const last = runs.at(-1);
    if (last && last.label === w.label && last.expected === w.expected && last.track === w.track && w.f - last.end <= 15) {
      last.end = w.f;
      last.frames++;
    } else runs.push({ label: w.label, expected: w.expected, track: w.track, start: w.f, end: w.f, frames: 1 });
  }
  report[id] = { visible, covered, agree, mixed, wrong: wrong.length, runs };
  console.log(id, { visible, covered, agree, mixed, wrong: wrong.length, runs: runs.length });
}
await Bun.write(`${root}/track-audit.json`, JSON.stringify(report));
