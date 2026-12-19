import { expandCompactSong } from "../web/src/lib/songLoader";
import { debounceOcclusion } from "../web/src/lib/formationLookup";
import { buildSkeleton3D } from "../web/src/lib/pose3d";

const root = process.argv[2] ?? "web/public/songs";
const references = await Promise.all(["returns", "rejected_returns"].map((name) =>
  Bun.file(import.meta.dir + "/reference/" + name + ".json").json()
));
for (const { id } of await Bun.file(root + "/index.json").json()) {
  const doc = expandCompactSong(await Bun.file(root + "/" + id + ".json").json());
  const viewer = debounceOcclusion(doc);
  for (const [mode, source] of [["raw", doc], ["viewer", viewer]] as const) {
    const gaps = [];
    let hidden = 0;
    let active = 0;
    let checked = 0;
    const errors = [];
    for (const [index, reference] of references.entries()) {
      for (const [frame, labels] of Object.entries(reference[id] ?? {})) {
        for (const [member, box] of Object.entries(labels as Record<string, number[]>)) {
          const p = source.frames[Number(frame)].dancers.find((d) => d.member_id === member);
          const present = p && p.visible !== false && !p.occluded && String(p.bbox) === String(box);
          checked++;
          if (!p || Boolean(present) !== (index === 0)) errors.push({ frame, member, box, index });
        }
      }
    }
    for (const key of Object.keys(source.track_member_map)) {
      const track = source.frames.map((f) => f.dancers.find((d) => d.track_id === Number(key)));
      let start = -1;
      for (let i = 0; i <= track.length; i++) {
        const d = track[i];
        if (d && d.visible !== false) {
          active++;
          if (!Number.isFinite(d.x + d.y) || !d.pose_3d || !buildSkeleton3D(d, false).joints.flat().every(Number.isFinite))
            throw Error(id + " invalid pose " + i);
        }
        if (d && d.visible !== false && d.occluded) {
          if (start < 0) start = i;
          hidden++;
          continue;
        }
        if (start < 0) continue;
        const before = track[start - 1];
        const bounded = before && before.visible !== false && d && d.visible !== false;
        let step = 0;
        for (let j = start; j <= i; j++) {
          const a = track[j - 1], b = track[j];
          if (!a || !b || a.visible === false || b.visible === false) continue;
          if (a.member_id !== b.member_id || b.member_id !== source.track_member_map[Number(key)])
            throw Error(id + " inconsistent identity " + j);
          step = Math.max(step, Math.hypot(a.x - b.x, a.y - b.y));
        }
        const alternatives = bounded ? source.frames[i].dancers.filter((p) =>
          !p.occluded && p.visible !== false && p.track_id !== d.track_id &&
          Math.hypot(p.x - before.x, p.y - before.y) < Math.hypot(d.x - before.x, d.y - before.y)
        ).map((p) => p.member_id) : [];
        const samples = [];
        if (mode === "viewer" && alternatives.length) {
          for (const direction of [-1, 1]) {
            const edge = direction < 0 ? start - 1 : i;
            for (let offset = 0; offset < 15; offset++) {
              const frame = edge + direction * offset;
              const p = track[frame];
              if (!p || p.occluded || p.visible === false) break;
              samples.push({ frame, bbox: p.bbox });
            }
          }
        }
        gaps.push({ member: source.track_member_map[Number(key)], start, end: i - 1,
          bounded: Boolean(bounded), step, alternatives, samples });
        start = -1;
      }
    }
    console.log(JSON.stringify({ id, mode, active, hidden, checked, errors, gaps }));
    if (errors.length) process.exitCode = 1;
  }
}
