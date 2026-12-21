import { expandCompactSong } from "../web/src/lib/songLoader";
import { debounceOcclusion } from "../web/src/lib/formationLookup";

const [song, ...frames] = process.argv.slice(2);
const doc = debounceOcclusion(expandCompactSong(await Bun.file(`${process.env.SONGS ?? "web/public/songs"}/${song}.json`).json()));
const result: Record<number, unknown[]> = {};
for (const f of frames.map(Number)) {
  result[f] = doc.frames[f].dancers
    .filter((d) => d.visible !== false && !d.occluded)
    .map((d) => ({ member: d.member_id, track: d.track_id, bbox: d.bbox }));
}
console.log(JSON.stringify(result));
