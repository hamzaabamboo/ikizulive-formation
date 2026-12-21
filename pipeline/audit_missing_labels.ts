import { expandCompactSong } from "../web/src/lib/songLoader";
import { debounceOcclusion } from "../web/src/lib/formationLookup";

type Read = { f: number; label: string; read: string; r: number[] };
const root = process.argv[2] ?? "data/output/bib_ocr";
const songs = process.env.SONGS ?? "web/public/songs";
const GAP = 15;

const report: Record<string, unknown> = {};
for (const { id } of await Bun.file(`${songs}/index.json`).json()) {
  const file = Bun.file(`${root}/reads-${id}.json`);
  if (!(await file.exists())) continue;
  const doc = debounceOcclusion(expandCompactSong(await Bun.file(`${songs}/${id}.json`).json()));
  const reads = ((await file.json()) as Read[]).filter((r) => r.label.startsWith("?")).sort((a, b) => a.f - b.f);
  const runs: { member: string; track: number; start: number; end: number; reads: number; state: string; r: number[] }[] = [];
  for (const read of reads) {
    const track = Number(read.label.slice(1));
    const dancer = doc.frames[read.f].dancers.find((d) => d.member_id === read.read)!;
    const b = dancer.bbox;
    const inside = Math.max(0, Math.min(read.r[2], b[2]) - Math.max(read.r[0], b[0])) * Math.max(0, Math.min(read.r[3], b[3]) - Math.max(read.r[1], b[1])) /
      ((read.r[2] - read.r[0]) * (read.r[3] - read.r[1]));
    const state = dancer.visible === false ? "inactive" : dancer.occluded ? "hidden" : inside >= 0.9 ? "labelled" : "labelled-elsewhere";
    const last = runs.findLast((x) => x.member === read.read && x.track === track);
    if (last && read.f - last.end <= GAP) {
      last.end = read.f;
      last.reads++;
    } else runs.push({ member: read.read, track, start: read.f, end: read.f, reads: 1, state, r: read.r });
  }
  report[id] = runs;
  const counts: Record<string, number> = {};
  for (const run of runs) counts[run.state] = (counts[run.state] ?? 0) + 1;
  console.log(id, JSON.stringify({ reads: reads.length, runs: runs.length, multi: runs.filter((x) => x.reads > 1).length, ...counts }));
}
await Bun.write(`${root}/missing-labels.json`, JSON.stringify(report));
