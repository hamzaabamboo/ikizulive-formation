# Facts on screen

Every claim or number in the promo comes from this list.

| Claim | Source |
|---|---|
| 6 songs | `web/public/songs/index.json` (6 entries) |
| 10 members | `shared/roster/ikizulive.json` (10 members) |
| Dancer overlay with member names on the video | `web/src/components/VideoStage.tsx`, Overlay toggle |
| Top-down formation view | Formation tab (`web/src/components/FormationRadar*`) |
| 3D stage with Front / Iso / Top / Focus cameras | 3D tab, `DESIGN.md` control hierarchy |
| Member Cam follows one member | Member Cam tab |
| 8-count bars, song sections, Loop 8, Loop section | `web/src/components/MusicTimeline.tsx`, `TransportBar.tsx` |
| 0.5× / 0.75× / 1.0× speed, Metronome, Mirror | `TransportBar.tsx` |
| Section names (Intro, Verse, Chorus…) | SongFormer output, `pipeline/sections/*.json` |

Footage: the group's own 定点カメラ practice videos, shown as captured in the app.
