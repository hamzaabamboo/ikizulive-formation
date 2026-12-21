import { expandCompactSong } from "../web/src/lib/songLoader";
import { debounceOcclusion } from "../web/src/lib/formationLookup";

type Box = number[];
type Keypoint = number[];

const [song, step, out] = [process.argv[2], Number(process.argv[3]), process.argv[4]];
const skip = Number(process.env.SKIP ?? 0);
const songs = process.env.SONGS ?? "web/public/songs";
const doc = debounceOcclusion(expandCompactSong(await Bun.file(`${songs}/${song}.json`).json()));
const raw: { detections: { track_id: number; bbox: Box; keypoints: Keypoint[]; confidence: number }[] }[] =
  (await Bun.file(`data/output/${song}/raw_tracks.json`).json()).frames;

const iou = (a: Box, b: Box) => {
  const i = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
};

function bibRect([x1, y1, x2, y2]: Box, keypoints: Keypoint[]): Box | null {
  const torso = [5, 6, 11, 12].map((i) => keypoints[i]).filter((p) => p && p[2] > 0.3);
  let r: Box;
  if (torso.length === 4) {
    const xs = torso.map((p) => p[0]);
    const ys = torso.map((p) => p[1]);
    const pad = 0.35 * (Math.max(...xs) - Math.min(...xs));
    r = [Math.min(...xs) - pad, Math.min(...ys) - 0.05 * (y2 - y1), Math.max(...xs) + pad, Math.max(...ys) + 0.03 * (y2 - y1)];
  } else {
    r = [x1, y1 + 0.15 * (y2 - y1), x2, y1 + 0.55 * (y2 - y1)];
  }
  r = [Math.max(x1, r[0]), Math.max(0, r[1]), Math.min(x2, r[2]), Math.min(doc.video.height, r[3])].map(Math.round);
  return r[2] - r[0] < 12 || r[3] - r[1] < 12 ? null : r;
}

const lines: string[] = [];
for (let f = 0; f < doc.frames.length; f += step) {
  if (skip && f % skip === 0) continue;
  const boxes = [];
  const labelled: Box[] = [];
  for (const d of doc.frames[f].dancers) {
    if (d.visible === false || d.occluded) continue;
    labelled.push(d.bbox);
    const r = bibRect(d.bbox, d.keypoints);
    if (r) boxes.push({ m: d.member_id, r });
  }
  for (const det of raw[f]?.detections ?? []) {
    if (det.confidence < 0.5 || labelled.some((b) => iou(b, det.bbox) > 0.5)) continue;
    const r = bibRect(det.bbox, det.keypoints);
    if (r) boxes.push({ m: `?${det.track_id}`, r });
  }
  lines.push(JSON.stringify({ f, boxes }));
}
await Bun.write(out, lines.join("\n") + "\n");
console.log(song, lines.length);
