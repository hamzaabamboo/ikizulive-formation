# antislop audit 001 follow-up, 2026-12-14

Scope: all 18 findings in `audit-001-2026-12-14.md`, approved for fixing. Exception: finding 17 is recorded, not changed. Rules read 1 to EOF: antislop, antislop-ui, antislop-human, antislop-layoutmobile.

Direction and reasons: `DESIGN.md` at the repo root.

Checks: `npx tsc -b` exit 0, `npx vitest run --pool=threads --poolOptions.threads.maxThreads=2` exit 0 (13 of 13 tests), `npm run build` exit 0. Browser: agent-browser session `antifix`, production build at 127.0.0.1:4173, viewports 1280x800, 900x800, 390x844 (also 640x800 and 800x600 for overflow). Screenshots in `data/output/design/antifix/`.

| # | Status | Evidence |
|---|--------|----------|
| 1 | fixed | `DESIGN.md` written: direction B, Design Read, dials ENERGY 1 / RHYTHM 2 / MOTION 1. |
| 2 | fixed | The `focus:outline-none` on the scrubber is gone. Computed outline on keyboard focus: solid 2px rgb(245, 197, 66). A global `:focus-visible` rule covers every control; inset (`-outline-offset-2`) inside clipped containers. |
| 3 | fixed | 390x844: 31 of 31 visible controls at 44px or more by 44px (0 under 44); also 0 under 44 after expanding More (44), 3D tab (53), Member Cam tab (43), Tracks (53) and Files menu (57). Rule: `.btn` min 44px under `pointer: coarse` or width under 640px; 8px gaps. |
| 4 | fixed | New shell layout from 640x520 up: fixed viewport, two columns, transport under the video. Play button bottom edge: 900x800 y=690 of 800, 640x800 y=576, 800x600 y=490 of 600; page height equals viewport (docH 800/800/600). 390 keeps the stack. |
| 5 | fixed | 0 elements with clipped text at 390, 640, 900 and 1280 (scrollWidth greater than clientWidth with overflow set). Phones and coarse pointers get a scrolling row of labelled section buttons; fine pointers hide a label that does not fit. Current section name is in the info line. Header: song select on its own full-width row at 390. |
| 6 | fixed | Radar: "Loading formation data" while loading, a cause-and-action message when no dancer is tracked. Member Cam: "Loading member cam", a failure message, and empty or no-footage messages naming the next step. Video: "Loading song" no longer draws overlay figures under it (screenshot `390-loading.png`). Error banner `role="alert"` (checked by blocking the song file: "Could not load ...", Dismiss); status messages `role="status"`. |
| 7 | fixed | Control edge `#74747d`: 4.14 on ink, 3.86 on surface, 3.51 on raised (contrast-check.py). Unplayed waveform uses the same value, 3.86 on surface (was 1.58). Played waveform `#b4b4bb` 8.68. Text pairs: mute on surface 5.29, soft on raised 7.88, amber on ink 11.81. Not measured: Overlay button border over live footage (varies with the video). |
| 8 | fixed | Computed cursor on the song select is pointer (was default); disabled controls not-allowed; `prefers-reduced-motion` rule present in compiled CSS plus camera tween snap and orbit damping off; `:active` rule present (fill and 1px press). |
| 9 | fixed | Tabs: `tablist`, `tab` with `aria-selected` and `aria-controls="side-panel"`, one `tabpanel` labelled by the active tab, roving tabindex (active 0, others -1), Arrow, Home, End. `aria-pressed` on camera presets, track buttons and assign buttons (18 pressed-capable controls). Loop 8 now uses the shared pressed style (amber border, inset ring and tint) like the other toggles. |
| 10 | fixed | Video and Formation canvases are focusable: Left and Right arrows cycle dancers (verified: two ArrowRight presses selected track #2), Escape clears, Space or Enter plays and pauses on the video. 3D: arrow keys orbit and plus and minus zoom (verified by before and after screenshots), plus six labelled orbit buttons for fine pointers. |
| 11 | fixed | One glyph per meaning, listed in `DESIGN.md`: Files is FolderOpen, Demo is FlaskConical, Focus without member is LocateFixed, Loop 8 is Repeat1, Loop section is Repeat, More is SlidersHorizontal. Icons are `aria-hidden`. The Lucide choice is recorded with its reason. |
| 12 | fixed | Inter dropped; system sans stack with Hiragino and Noto Sans JP, reason in `DESIGN.md`. Smallest DOM text is 12px (was 11px); controls 13px, 14px on phones; canvas labels 10 to 12px. |
| 13 | fixed | Hierarchy: Play is the only filled control; loop, speed, Loop section, presets, chips, tracks are bordered secondary; Metronome, Mirror, volume, orbit, track header are quiet. All controls and functions kept. |
| 14 | recorded | `DESIGN.md`: one blur (Overlay toggle on footage), one shadow (Files menu), no glow, with reasons. |
| 15 | fixed | The video is the focal point. Chips moved beside the views they filter, the transport sits under the video: the three full-width bottom bands are gone. Screenshots `1280.png`, `900.png`, `390-full.png`. |
| 16 | fixed | Cyan FRONT / CAMERA label and blue-tinted scene lights replaced by neutral tokens. Hex values moved to CSS variables read through `lib/theme.ts` in radar, timeline, video overlay, 3D scene and floor. Body background computes to rgb(15, 15, 16), the ink token. Remaining literal colours: mannequin costume colours (character art, recorded in `DESIGN.md`), pure black shadow material, and section colours in `musicGrid.ts` that are not rendered. |
| 17 | recorded | Dark only, no toggle; reason in `DESIGN.md` (stage footage review in dim rooms, 3D stage is a dark scene). No light theme added. |
| 18 | fixed | One-line reasons for colour, layout, type, spacing, icon, radius, blur and shadow in `DESIGN.md`. |

## Behaviour kept

Debounced occlusion and no ghost skeletons (the overlay draws nothing while a song loads), Member Cam smooth path (YouTubeCrop transform loop untouched), 16:9 video box at every height (`min(100%, 100cqh * 16 / 9)` inside the size container, now `shell:`), click on video to play or pause, YouTube chrome crop (`.yt-host iframe`), error copy for player errors, `VITE_BASE`.

## Not verified

- YouTube playback and Member Cam crop content past the first seconds (headless Chrome blocks the embed in places), audio behaviour, file loaders.
- Real touch device: the touch rules were measured at 390px width in a desktop Chrome with a fine pointer, so the coarse-pointer-only branches (flow section strip on a wide tablet, hidden orbit buttons) were not exercised.
- 200% zoom and on-screen keyboard.
- Stage3D.tsx remains over 500 lines (789, down from 803); a full split is outside this fix.
