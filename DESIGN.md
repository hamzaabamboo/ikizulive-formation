# Design direction: IKIZULIVE Formation Studio viewer

Direction: B, video first with a tabbed side panel.

Design Read: reading this as a dance-practice analysis tool for the members and staff reviewing a stage take, in a calm graphite style, dial ENERGY 1 / RHYTHM 2 / MOTION 1.

Dial: ENERGY 1 / RHYTHM 2 / MOTION 1

## Dials

- ENERGY 1. The footage is the content, so the chrome stays quiet. Nothing in the UI competes with the video for attention.
- RHYTHM 2. The player column (video, timeline, transport) and the analysis column (tabs, member chips, tracks) differ in density and shape on purpose. Within each column, controls repeat one grammar.
- MOTION 1. Only the playhead and the video move on their own. UI motion is limited to 120 ms colour and border transitions on hover, press and selection, the 150 ms mirror flip on the video, the 150 ms fade of the big screen controls, and the 3D camera tween. In 3D, long hair follows the dancer with a light spring; it moves only when the song does. `prefers-reduced-motion: reduce` removes the transitions, snaps the camera tween and turns off orbit damping. No loops, no entrance animation.

## Focal point and layout

- One focal point: the video. It sits at the top of the left column and is the largest surface at every width.
- Header: the song title is the song picker (the title text with a native select laid over it), then the artist and version, then Files. Reason: a separate picker repeated the title.
- Video and side panel sit side by side, with the timeline and one control row under them: play with time and count, sound (metronome, volume), practice tools (loop, speed, mirror). The practice tools take a second row when the row is under about 940px wide.
- Two layout states, because the viewer is used on phones, tablets and laptops:
  - Stack (under 900px wide or under 560px tall): header, video, transport, then the side panel; the page scrolls. The video is capped at `min(50dvh, max(7.5rem, 100dvh - 17rem))` tall and stays 16:9, so the timeline and Play stay near the top on short windows (Play is on screen from 400px tall up). Reason: the video must not push the transport below the fold, and a two-column shell under 900px leaves the video smaller than the side column.
  - Shell (900px wide and 560px tall or more): fixed viewport, no page scroll, and the window is always filled (`.viewer-grid`). The video gets the largest 16:9 size that leaves room for the timeline and controls. Width the video cannot use goes to the side panel, from `clamp(18rem, 27vw, 30rem)` up to 48% of the window. Height it cannot use goes to the waveform, from 44px to about 230px. Past those limits (nearly square or ultrawide windows) black bars surround the video.
  - The shell video box is 16:9 at every height through a size container (`100cqh * 16 / 9`).
  - On windows with height to spare (1200px wide and 740px tall or more, up to 2:1, or 1600px wide and 880px tall or more, up to 11:5) the timeline and controls run under both columns, so the side panel stays close to the height of its map. On short windows they sit under the video only, so the side panel keeps its full height. Reason: spare height under the page or inside the map panel read as unfinished.
- Overlay toggle and Big screen, side by side on the video: labelled when the video box is 384px wide or more, icon only (with an `aria-label`) below that, measured on the video box with a container query.
- Big screen fills the window with one view, or with four (Split). It opens from the video, from the end of the tab row (for the open tab) and from Split view in the header, and uses the browser's full screen when that is allowed. Reason: the map and the 3D stage are too small in the side panel to watch from across a rehearsal room.
  - Formation and 3D keep the dance video in the bottom right corner without its overlay. Reason: the footage is the reference, and labels are unreadable at that size.
  - Split shows Video, Formation, 3D and Member Cam in a 2 by 2 grid, or as four rows in portrait. Each tile is named in its corner. Member Cam follows the picked member, or the first of the roster when nobody is picked, so the other tiles stay in full colour.
  - The view switch, member chips, Exit, timeline and transport lie over the views and leave after 3 seconds without input, playing or paused. Any movement, key or tap brings them back; the first tap on a touch screen does only that. They stay while the keyboard focus is on them. Reason: they would hide the front row of the stage.
  - Phones keep the timeline and Play, with the other controls behind More. In landscape the section names, metronome and volume leave the bar. Reason: the full bar covered over half of the screen.
  - Escape clears a picked dancer first and then closes. In the browser's full screen the browser takes Escape and closes at once.
- The video player never moves in the page, it is only resized. Reason: moving a YouTube frame reloads it. The Member Cam tile is a second, muted player that follows the first (`lib/followClock.ts`): it jumps when it is more than 0.75 s away and otherwise plays slightly faster or slower until it is in step.
- Loading: the header shows the manifest song title and the picker selects it at once; the timeline is a neutral skeleton, the info line reads "Loading song", Play, Space and Loop section are disabled, and the track panel header is disabled. Reason: demo data must never read as the song.
- Track assignment shows only for a formation file loaded from the Files menu. Reason: every dancer in the songs is already named, so the row was dead weight there. It is a popover anchored above its header, over the side panel, so the active view keeps its height. It opens only from that header, one step at a time: pick a track, then pick a member. Selecting a dancer names the track in the header and does not open it. Reason: selecting is an everyday action and mapping is a rare correction, and the dialog covered the map. The track list shows four whole rows and then scrolls. Escape and Close return focus to the header. This is the second floating layer, with the same border and shadow as the Files menu.

## Colour

Graphite base, one amber accent, member colours only on members.

- Base: ink `#0f0f10`, surface `#17171a`, raised `#202024`, floor `#1b1b1f`, divider `#2a2a2e`. Reason: near-neutral dark keeps the stage footage the brightest, most saturated thing on screen.
- Text: fg `#ececef`, soft `#b4b4bb`, mute `#8b8b93`. Reason: three steps are enough for title, content and meta; all pass 4.5:1 on ink, surface and raised (mute on raised is 4.80).
- Control edge `#74747d`. Reason: control boundaries must reach 3:1 (non-text contrast). Measured 4.14 on ink, 3.86 on surface, 3.51 on raised. The unplayed waveform uses the same value (3.86 on surface).
- Accent amber `#f5c542`, used for the playhead, loop range, anything switched on or picked, the 3D selection ring and the focus ring. Reason: amber on graphite reads as a stage light and is not a member colour. 11.81:1 on ink. Never used for decoration or for primary buttons.
- Member colours (from the roster data) appear only on member dots, overlay skeletons, radar markers, 3D labels, trails and the outline around each 3D figure. Reason: they carry identity; spending them on chrome would dilute it.
- Tokens live once in `web/src/index.css` (`@theme`). Canvas and WebGL code read them through `web/src/lib/theme.ts`, so no hex value is repeated in drawing code. The page background is the `ink` token.
- Section colours in `musicGrid.ts` are not rendered in the UI; if they are surfaced later they need a decision against the single-accent rule.
- 3D figures are simple low-poly characters drawn in code (`web/src/lib/figure`, under 1000 points each, no downloads): about six heads tall, flat facets, small plain face, and one hair shape, outfit and signature item per member. A thin outline in the member colour replaces the practice bib. Their hair and outfit colours are character art, not UI colour. Reason: the figure must be told apart at the size of the side panel, and detail smaller than a facet is lost there.

## Theme: dark only (finding 17)

Dark only, no light theme and no toggle. Reason: the product is for reviewing stage footage in rehearsal rooms and dim spaces; a light chrome around a stage-lit video raises glare and lowers perceived contrast of the footage, and the 3D stage is a dark scene by construction. Because no toggle ships, R-34 does not apply. If a light theme is ever requested, it is a separate task that must pass every contrast check in both modes.

## Typography

System sans stack: `ui-sans-serif, system-ui, Hiragino Sans, Hiragino Kaku Gothic ProN, Noto Sans JP`.

- Reason: the content is Japanese song and member names; the system CJK faces render kana and kanji correctly with no font download and no layout shift. Inter was dropped because nothing loaded it, so it only applied where the viewer had it installed.
- Sizes: 16px titles, 14px time and info lines, 13px controls (14px on phones and touch), 12px meta and section labels, nothing under 12px in the DOM. Canvas labels are 10 to 12px. Reason: content text at 11px failed readability at phone width.
- Tabular numerals on time, bar count and speeds so the readout does not jitter while playing. Current time shows hundredths, duration shows whole seconds.

## Control hierarchy (finding 13)

All controls keep their function; weight differs by role.

- Primary: Play, a filled 44px circle in `fg`. The only filled control.
- Secondary: grouped options (loop, speed, camera view) share one `surface` plate (`.segment`) with no outlines. Overlay sits on a dark plate because it is over footage. Load and Follow keep a 1px `edge` border.
- Tertiary (quiet): Metronome with its BPM, Mirror, volume, orbit buttons (inside the 3D view), member chips (up to five equal columns, fewer when a name would not fit), track buttons, assignment header. Soft text, no border, fill only on hover. On phones Metronome and volume sit behind a labelled More button.
- Songs open where the dancing starts and stop before the announcement at the end (`video.trim`). The timeline, the readout and the section strip cover only that part, so 0:00 is the first moment of the dance. Links to YouTube keep the time of the full video. Reason: title cards and announcements are not rehearsal material.
- The metronome is scheduled ahead on the audio clock and accents count 1. Bars follow the song, including its short bars, so Loop 8 and section jumps always start on a count 1. Reason: a click fired from a redraw lands about 50 ms late, which dancers hear.
- The overlay stays hidden until the player shows real footage. Reason: the poster image is a different shot, so skeletons over it look misplaced.
- 3D views: Video puts the 3D camera where the real camera stood (`video.camera`, fitted per song) and crops to the dancers, so the figures line up with the footage; it is hidden when a file has no camera. Front, Iso and Top frame the part of the stage the song uses. Figures under 120px tall carry their number, larger or picked ones their name. Reason: names overlap at panel size, and the number matches the dot on the map.
- While YouTube runs an advert the song waits at its position with the overlay hidden, and starts with the footage. YouTube reports an advert as "unstarted" while its clock moves, so a moving clock is not proof that the song is playing. Adverts show on the public address, not on 127.0.0.1. If nothing moves for five seconds the start was blocked, and Play comes back.
- Play pressed before the YouTube player has loaded is remembered, and the video starts when it is ready.
- When the YouTube player drops out mid-song the viewer reloads it once at the same second. If it does not play within six seconds, not counting adverts, a message says so and offers another browser, YouTube itself or a local file. Reason: since 2026-12-02 YouTube cuts its own embed off after about 45 to 60 seconds in some browsers, and repeated reloads do not help there.
- The readout beside Play has a fixed width, so the controls keep their row when the section name changes. BPM sits on the Metronome button, and in the readout on phones where that button is behind More.
- Outlines are for state, not for every control. Reason: 37 outlined elements were on screen with a dancer selected, so no outline meant anything.
- State: switched on or picked is a 1px amber border plus a soft amber fill, never colour alone. Normal settings that are always one of a set (1x speed, camera view) use a neutral `edge` border and `line` fill (`.btn-option`), and Overlay shows its state with the eye icon. Reason: amber marks what differs from plain playback. Tabs use an amber underline. Reason: one grammar for "on", set by `aria-pressed`, `aria-selected` or `aria-current`, defined once in `index.css`.
- Radii: 6px for buttons, 8px for panels and the video, full pill for member chips and Play. Reason: chips are the only items that are people, and the pill marks them apart from actions.

## Spacing

4px scale with 8px between controls (12px between stacked groups). On touch and phone widths every control is at least 44px by 44px with 8px between neighbours, except inside a `.segment` plate, where the options touch and read as one strip. Reason: thumb accuracy, and a control group that reads as one strip when quiet.

## Icons (finding 11)

Lucide, kept as a deliberate choice: one 16px stroke weight matches the 1px control borders, and every needed glyph exists. The rule is one glyph per meaning:

- Files and export: FolderOpen. Demo: FlaskConical. Load: Upload. Download: Download. Load .json: FileJson.
- Loop 8 and Loop section are text only. Previous and next bar: ChevronLeft and ChevronRight.
- More controls: SlidersHorizontal. Mirror: FlipHorizontal2. Volume: Volume1, Volume2, VolumeX.
- Overlay: Eye and EyeOff. Big screen: Maximize, and Minimize for Exit. Split view: Grid2x2. 3D focus: Focus when a member is focused, LocateFixed for centre stage.
- Camera orbit: arrows; zoom: ZoomIn and ZoomOut. Track panel: ChevronDown, X.
- Every icon is `aria-hidden`; the control carries a visible label or an `aria-label`.

## Blur, shadow, glow (finding 14)

- Blur: one place, the two buttons on the video (`.btn-plate`). Reason: they sit on live footage of unknown brightness and need a legible plate. Nothing else blurs.
- Shadow: two elements, the Files menu and the track assignment popover (`shadow-xl`). Reason: they are the only floating layers above content, so they are the only things that are elevated. Everything else is flat.
- Glow: none. Selection uses a border and a soft fill.

## Interaction and states

- Pointer cursor on button, select, tab, summary, label and range, set once in the base layer; `not-allowed` on disabled.
- `:active` has a distinct fill and a 1px press; focus uses a 2px amber outline everywhere, inset on elements inside clipped containers.
- Tabs follow the tabs pattern: `tablist`, `tab` with `aria-selected` and `aria-controls`, one `tabpanel`, roving tabindex, Arrow, Home and End keys.
- Canvas views are focusable. Video and Formation: Left and Right (or Up and Down) cycle the dancer, Escape clears, Space or Enter on the video plays and pauses. 3D: arrow keys orbit, plus and minus zoom; the buttons do the same for pointer users with a fine pointer.
- The map draws the metre grid across its whole panel, with the stage edges and the centre line slightly stronger. Reason: a stage box inside the panel left the rest of the panel empty.
- Map names sit beside their dot, on the side with the least overlap (above, below, right, left), and keep that side until another is clearly better. No leader lines and no label boxes. Metre numbers are printed once, on the camera side. Reason: stacked labels covered the dots and stood apart from them.
- With a member focused, the video and the map name only that member and the selected dancer; the others stay as faint marks.
- Video labels use 10px text on a tight 12px plate when the video is under 480px wide. Reason: replayed over all six songs, that hid the fewest names.
- Loading, empty and error copy names the cause and the next step. The error banner is `role="alert"`; loading and empty messages are `role="status"`.
- Section strip: on phones and coarse pointers it is a scrolling row of labelled buttons; on fine pointers it stays proportional to the song and hides a label when it does not fit. The current section name is also in the readout beside Play. Reason: no truncated "V…" labels.

## Not decided here

- No logo, favicon or avatar assets exist; none were created. The title is plain text.
