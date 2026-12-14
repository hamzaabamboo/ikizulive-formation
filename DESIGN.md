# Design direction: IKIZULIVE Formation Studio viewer

Direction: B, video first with a tabbed side panel.

Design Read: reading this as a dance-practice analysis tool for the members and staff reviewing a stage take, in a calm graphite style, dial ENERGY 1 / RHYTHM 2 / MOTION 1.

Dial: ENERGY 1 / RHYTHM 2 / MOTION 1

## Dials

- ENERGY 1. The footage is the content, so the chrome stays quiet. Nothing in the UI competes with the video for attention.
- RHYTHM 2. The player column (video, timeline, transport) and the analysis column (tabs, member chips, tracks) differ in density and shape on purpose. Within each column, controls repeat one grammar.
- MOTION 1. Only the playhead and the video move on their own. UI motion is limited to 120 ms colour and border transitions on hover, press and selection, the 150 ms mirror flip on the video, and the 3D camera tween. `prefers-reduced-motion: reduce` removes the transitions, snaps the camera tween and turns off orbit damping. No loops, no entrance animation.

## Focal point and layout

- One focal point: the video. It sits at the top of the left column and is the largest surface at every width.
- Left column: video, then the transport (timeline, play and time, loop and speed, quiet toggles). Right column: Formation, 3D and Member Cam tabs, member chips, track assignment. Decision: controls attach to the thing they control, and the chips sit beside the three views they filter. Reason: this removes the full-width bottom bands that made the first version read as four stacked toolbars.
- Three layout states, because the viewer is used on phones, tablets and laptops:
  - Stack (under 640px wide or under 520px tall): header, video, transport, then the side panel; the page scrolls. Reason: a phone has no room for two columns, and the video and its transport must stay together.
  - Shell (640px wide and 520px tall or more): fixed viewport, two columns, no page scroll. The side column is `clamp(18rem, 38vw, 34rem)`. Reason: the transport must stay on screen on tablets and small laptops, which a plain stack pushes below the fold (1283px tall at 900px wide before this change).
  - The same shell widens with the viewport; the video box is 16:9 at every height through a size container.

## Colour

Graphite base, one amber accent, member colours only on members.

- Base: ink `#0f0f10`, surface `#17171a`, raised `#202024`, floor `#1b1b1f`, divider `#2a2a2e`. Reason: near-neutral dark keeps the stage footage the brightest, most saturated thing on screen.
- Text: fg `#ececef`, soft `#b4b4bb`, mute `#8b8b93`. Reason: three steps are enough for title, content and meta; all pass 4.5:1 on ink, surface and raised (mute on raised is 4.80).
- Control edge `#74747d`. Reason: control boundaries must reach 3:1 (non-text contrast). Measured 4.14 on ink, 3.86 on surface, 3.51 on raised. The unplayed waveform uses the same value (3.86 on surface).
- Accent amber `#f5c542`, used for the playhead, loop range, selected or pressed state, the 3D selection ring and the focus ring. Reason: amber on graphite reads as a stage light and is not a member colour. 11.81:1 on ink. Never used for decoration or for primary buttons.
- Member colours (from the roster data) appear only on member dots, overlay skeletons, radar markers, 3D labels and trails. Reason: they carry identity; spending them on chrome would dilute it.
- Tokens live once in `web/src/index.css` (`@theme`). Canvas and WebGL code read them through `web/src/lib/theme.ts`, so no hex value is repeated in drawing code. The page background is the `ink` token.
- Section colours in `musicGrid.ts` are not rendered in the UI; if they are surfaced later they need a decision against the single-accent rule.
- Mannequin costume colours in `mannequin3d.ts` are character art for the 3D figures, not UI colour. They stay as they are.

## Theme: dark only (finding 17)

Dark only, no light theme and no toggle. Reason: the product is for reviewing stage footage in rehearsal rooms and dim spaces; a light chrome around a stage-lit video raises glare and lowers perceived contrast of the footage, and the 3D stage is a dark scene by construction. Because no toggle ships, R-34 does not apply. If a light theme is ever requested, it is a separate task that must pass every contrast check in both modes.

## Typography

System sans stack: `ui-sans-serif, system-ui, Hiragino Sans, Hiragino Kaku Gothic ProN, Noto Sans JP`.

- Reason: the content is Japanese song and member names; the system CJK faces render kana and kanji correctly with no font download and no layout shift. Inter was dropped because nothing loaded it, so it only applied where the viewer had it installed.
- Sizes: 16px titles, 14px time and info lines, 13px controls (14px on phones and touch), 12px meta and section labels, nothing under 12px in the DOM. Canvas labels are 10 to 12px. Reason: content text at 11px failed readability at phone width.
- Tabular numerals on time, bar count and speeds so the readout does not jitter while playing.

## Control hierarchy (finding 13)

All controls keep their function; weight differs by role.

- Primary: Play, a filled 44px circle in `fg`. The only filled control.
- Secondary: loop 8 group with previous and next bar, speed group, Loop section, camera presets, Overlay (bordered so it stays visible over footage), member chips, track buttons. 1px `edge` border, transparent fill.
- Tertiary (quiet): Metronome, Mirror, volume, orbit buttons, Tracks header, Unassign, All. Soft text, no border, fill only on hover. On phones Metronome, Mirror and volume sit behind a labelled More button.
- State: pressed, selected or current is an amber border plus a soft amber fill, never colour alone. Tabs use an amber underline. Reason: one grammar for "on", set by `aria-pressed`, `aria-selected` or `aria-current`, defined once in `index.css`.
- Radii: 6px for buttons, 8px for panels and the video, full pill for member chips and Play. Reason: chips are the only items that are people, and the pill marks them apart from actions.

## Spacing

4px scale with 8px between controls (12px between stacked groups). On touch and phone widths every control is at least 44px by 44px with 8px between neighbours. Reason: thumb accuracy, and a control group that reads as one strip when quiet.

## Icons (finding 11)

Lucide, kept as a deliberate choice: one 16px stroke weight matches the 1px control borders, and every needed glyph exists. The rule is one glyph per meaning:

- Files and export: FolderOpen. Demo: FlaskConical. Load: Upload. Download: Download. Load .json: FileJson.
- Loop 8: Repeat1. Loop section: Repeat. Previous and next bar: ChevronLeft and ChevronRight.
- More controls: SlidersHorizontal. Mirror: FlipHorizontal2. Volume: Volume1, Volume2, VolumeX.
- Overlay: Eye and EyeOff. 3D focus: Focus when a member is focused, LocateFixed for centre stage.
- Camera orbit: arrows; zoom: ZoomIn and ZoomOut. Track panel: ChevronDown, X.
- Every icon is `aria-hidden`; the control carries a visible label or an `aria-label`.

## Blur, shadow, glow (finding 14)

- Blur: one element, the Overlay toggle on the video (`backdrop-blur-sm`). Reason: it sits on live footage of unknown brightness and needs a legible plate. Nothing else blurs.
- Shadow: one element, the Files menu (`shadow-xl`). Reason: it is the only floating layer above content, so it is the only thing that is elevated. Everything else is flat.
- Glow: none. Selection uses an inset ring and border.

## Interaction and states

- Pointer cursor on button, select, tab, summary, label and range, set once in the base layer; `not-allowed` on disabled.
- `:active` has a distinct fill and a 1px press; focus uses a 2px amber outline everywhere, inset on elements inside clipped containers.
- Tabs follow the tabs pattern: `tablist`, `tab` with `aria-selected` and `aria-controls`, one `tabpanel`, roving tabindex, Arrow, Home and End keys.
- Canvas views are focusable. Video and Formation: Left and Right (or Up and Down) cycle the dancer, Escape clears, Space or Enter on the video plays and pauses. 3D: arrow keys orbit, plus and minus zoom; the buttons do the same for pointer users with a fine pointer.
- Loading, empty and error copy names the cause and the next step. The error banner is `role="alert"`; loading and empty messages are `role="status"`.
- Section strip: on phones and coarse pointers it is a scrolling row of labelled buttons; on fine pointers it stays proportional to the song and hides a label when it does not fit. The current section name is also in the info line. Reason: no truncated "V…" labels.

## Not decided here

- No logo, favicon or avatar assets exist; none were created. The title is plain text.
