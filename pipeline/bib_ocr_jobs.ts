import { expandCompactSong } from "../web/src/lib/songLoader";
import { debounceOcclusion } from "../web/src/lib/formationLookup";

const [song, step, out] = [process.argv[2], Number(process.argv[3]), process.argv[4]];
const songs = process.env.SONGS ?? "web/public/songs";
const doc = debounceOcclusion(expandCompactSong(await Bun.file(`${songs}/${song}.json`).json()));
const lines: string[] = [];
for (let f = 0; f < doc.frames.length; f += step) {
  const boxes = [];
  for (const d of doc.frames[f].dancers) {
    if (d.visible === false || d.occluded) continue;
    const [x1, y1, x2, y2] = d.bbox;
    const torso = [5, 6, 11, 12].map((i) => d.keypoints[i]).filter((p) => p && p[2] > 0.3);
    let r: number[];
    if (torso.length === 4) {
      const xs = torso.map((p) => p[0]);
      const ys = torso.map((p) => p[1]);
      const pad = 0.35 * (Math.max(...xs) - Math.min(...xs));
      r = [Math.min(...xs) - pad, Math.min(...ys) - 0.05 * (y2 - y1), Math.max(...xs) + pad, Math.max(...ys) + 0.03 * (y2 - y1)];
    } else {
      r = [x1, y1 + 0.15 * (y2 - y1), x2, y1 + 0.55 * (y2 - y1)];
    }
    r = [Math.max(x1, r[0]), Math.max(0, r[1]), Math.min(x2, r[2]), Math.min(doc.video.height, r[3])].map(Math.round);
    if (r[2] - r[0] < 12 || r[3] - r[1] < 12) continue;
    boxes.push({ m: d.member_id, r });
  }
  lines.push(JSON.stringify({ f, boxes }));
}
await Bun.write(out, lines.join("\n") + "\n");
console.log(song, lines.length);
