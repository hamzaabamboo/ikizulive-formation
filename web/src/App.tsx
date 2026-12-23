import { useCallback, useMemo, useRef, useState } from "react";
import { buildCropPath } from "./lib/cropPath";
import { AppHeader } from "./components/AppHeader";
import { FocusChips } from "./components/FocusChips";
import { MemberCamTile } from "./components/MemberCamTile";
import { MemberFollowPanel } from "./components/MemberFollowPanel";
import { ScreenBar } from "./components/ScreenBar";
import { SidePanel, type PanelTab } from "./components/SidePanel";
import { Stage3D } from "./components/Stage3D";
import { StageRadar } from "./components/StageRadar";
import { TrackAssignBar } from "./components/TrackAssignBar";
import { TransportBar } from "./components/TransportBar";
import { VideoStage } from "./components/VideoStage";
import { VideoTools } from "./components/VideoTools";
import { useFormationSource } from "./hooks/useFormationSource";
import { usePlayback } from "./hooks/usePlayback";
import { useScreenMode, type ScreenView } from "./hooks/useScreenMode";
import { parseSongTitle } from "./lib/songLoader";
import { isPlayerErrorMessage } from "./lib/videoClock";
import {
  IKIZULIVE_ROSTER,
  collectTrackIds,
  collectTrailsByTrack,
  computeStageYBounds,
  interpolateDancersAtTime,
} from "./lib/formationLookup";

function describeTitle(
  songTitle: string | null,
  artist: string | null,
  fallbackTitle: string,
): { title: string; subtitle: string } {
  if (!songTitle) return { title: fallbackTitle, subtitle: "" };
  const { name, version } = parseSongTitle(songTitle);
  return { title: name, subtitle: [artist, version].filter(Boolean).join(" ") };
}

export function App() {
  const [mirror, setMirror] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [focusMemberId, setFocusMemberId] = useState<string | null>(null);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const [panelTab, setPanelTab] = useState<PanelTab>("formation");
  const [follow, setFollow] = useState(true);
  const clearPick = useCallback(() => setSelectedTrackId(null), []);
  const screen = useScreenMode({ hasPick: selectedTrackId !== null, onClearPick: clearPick });

  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const jsonInputRef = useRef<HTMLInputElement | null>(null);
  const replacedRef = useRef<(kind: "song" | "json" | "demo") => void>(() => {});
  const videoReplacedRef = useRef<() => void>(() => {});

  const source = useFormationSource({
    onDocumentReplaced: (kind) => replacedRef.current(kind),
    onVideoReplaced: () => videoReplacedRef.current(),
  });
  const { doc } = source;

  const docDuration = useMemo(() => {
    const lastFrameT = doc.frames.length > 0 ? doc.frames[doc.frames.length - 1].t : 0;
    return Math.max(doc.video.duration_sec || 0, lastFrameT);
  }, [doc.frames, doc.video.duration_sec]);

  const playback = usePlayback({
    audio: doc.audio,
    docDuration,
    trim: doc.video.trim,
    locked: source.loading,
  });
  const { currentTime, poseTime, resetSource, clearLoop, clockRef } = playback;

  replacedRef.current = (kind) => {
    clearLoop();
    setSelectedTrackId(null);
    setFocusMemberId(null);
    if (kind === "song") resetSource(false);
    else if (kind === "demo") resetSource(true);
    else if (!clockRef.current) resetSource(false);
  };
  videoReplacedRef.current = () => {
    resetSource(false);
    clearLoop();
  };

  const roster = useMemo(
    () => (doc.roster && doc.roster.length > 0 ? doc.roster : IKIZULIVE_ROSTER),
    [doc.roster],
  );
  const memberById = useMemo(() => new Map(roster.map((m) => [m.id, m])), [roster]);
  const camShown = screen.view ? screen.view === "cam" || screen.view === "split" : panelTab === "cam";
  const camMemberId = focusMemberId ?? (screen.view ? (roster[0]?.id ?? null) : null);
  const camMember = memberById.get(camMemberId ?? "") ?? null;
  const camPath = useMemo(
    () => (camShown && camMemberId ? buildCropPath(doc, camMemberId) : null),
    [camMemberId, camShown, doc],
  );
  const videoFollows = screen.view ? screen.view === "cam" : follow;
  const isInset = screen.view === "formation" || screen.view === "3d";
  const stageBounds = useMemo(() => computeStageYBounds(doc), [doc]);
  const trackIds = useMemo(() => collectTrackIds(doc), [doc]);
  const dancers = useMemo(() => interpolateDancersAtTime(doc, poseTime), [doc, poseTime]);
  const trailsByTrack = useMemo(() => collectTrailsByTrack(doc, poseTime, 1.5), [doc, poseTime]);

  const headerSong = source.loading ? (source.pendingSong ?? source.song) : source.song;
  const { title, subtitle } = describeTitle(
    headerSong?.title ?? null,
    headerSong?.artist ?? null,
    source.loading
      ? "Loading song"
      : source.origin === "demo"
        ? "Synthetic 10-member demo"
        : doc.video.title || "Local project",
  );
  const togglePlay = source.loading ? () => {} : playback.togglePlay;

  const onFile = (handler: (file: File) => void) => (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) handler(file);
  };

  const toggleFocus = (id: string) => setFocusMemberId((prev) => (prev === id ? null : id));

  const showScreen = (view: ScreenView) => {
    screen.show(view);
    if (view !== "video" && view !== "split") setPanelTab(view);
  };

  const members = <FocusChips roster={roster} focusMemberId={focusMemberId} onToggleFocusMember={toggleFocus} />;

  return (
    <div
      className={`flex flex-col bg-ink text-fg ${
        screen.view
          ? "h-[100dvh] overflow-hidden"
          : "min-h-[100dvh] overflow-x-hidden shell:h-[100dvh] shell:overflow-hidden"
      }`}
    >
      <input
        ref={videoInputRef}
        type="file"
        accept="video/mp4,video/*"
        onChange={onFile(source.pickVideoFile)}
        className="hidden"
      />
      <input
        ref={jsonInputRef}
        type="file"
        accept=".json,application/json"
        onChange={onFile((file) => void source.pickJsonFile(file))}
        className="hidden"
      />

      <div hidden={screen.view !== null}>
        <AppHeader
          title={title}
          subtitle={subtitle}
          songs={source.songs}
          songId={headerSong?.id ?? null}
          onSelectSong={(id) => {
            const entry = source.songs.find((s) => s.id === id);
            if (entry) void source.selectSong(entry);
          }}
          onLoadVideo={() => videoInputRef.current?.click()}
          onLoadJson={() => jsonInputRef.current?.click()}
          onDemo={source.resetDemo}
          onDownload={source.downloadJson}
          onSplitView={() => showScreen("split")}
        />
      </div>

      {source.loadError && (
        <div role="alert" className="flex max-h-24 flex-wrap items-center justify-between gap-x-3 overflow-y-auto border-b border-line px-4 py-1 text-sm text-fg">
          <span className="min-w-0 py-2">{source.loadError}</span>
          {source.videoSource.kind === "youtube" && isPlayerErrorMessage(source.loadError) && (
            <a
              href={`https://www.youtube.com/watch?v=${source.videoSource.id}&t=${Math.floor(playback.currentTime)}s`}
              target="_blank"
              rel="noreferrer"
              className="btn btn-quiet ml-auto shrink-0 underline"
            >
              Open on YouTube
            </a>
          )}
          <button
            type="button"
            onClick={() => source.setLoadError(null)}
            className="btn btn-quiet shrink-0 underline"
          >
            Dismiss
          </button>
        </div>
      )}

      <main
        className={
          screen.view ? "min-h-0 flex-1" : "p-3 shell:min-h-0 shell:flex-1 shell:p-4 shell:[container-type:size]"
        }
      >
        <div className="viewer-grid" {...screen.rootProps}>
          {screen.view && (
            <ScreenBar view={screen.view} members={members} onShow={showScreen} onClose={screen.close} />
          )}
          <div
            className="viewer-video"
            data-inset={isInset || undefined}
            hidden={isInset && source.videoSource.kind === "none"}
          >
            <VideoStage
              source={source.videoSource}
              loading={source.loading}
              doc={doc}
              dancers={dancers}
              memberById={memberById}
              focusMemberId={focusMemberId}
              selectedTrackId={selectedTrackId}
              mirror={mirror}
              showOverlay={showOverlay && !isInset}
              stalled={playback.stalled}
              followPath={videoFollows ? camPath : null}
              getTime={playback.getTime}
              clockHandlers={playback.clockHandlers}
              onClock={playback.bindClock}
              onError={source.setLoadError}
              onTogglePlay={togglePlay}
              onSelectTrack={setSelectedTrackId}
              onPickVideoFile={() => videoInputRef.current?.click()}
              tools={
                <VideoTools
                  showOverlay={showOverlay}
                  onToggleOverlay={() => setShowOverlay((v) => !v)}
                  onBigScreen={() => showScreen(panelTab === "cam" ? "cam" : "video")}
                />
              }
            />
            {screen.view === "split" && <span className="tile-tag">Video</span>}
            {screen.view === "cam" && camMember && (
              <span role="status" className="tile-tag">
                {camPath
                  ? `Member Cam: ${camMember.short_name}`
                  : `No tracked footage of ${camMember.short_name}. Pick another member.`}
              </span>
            )}
          </div>

          <TransportBar
            loading={source.loading}
            audio={doc.audio}
            isPlaying={playback.isPlaying}
            currentTime={currentTime}
            duration={playback.duration}
            range={playback.range}
            playbackRate={playback.playbackRate}
            volume={playback.volume}
            muted={playback.muted}
            mirror={mirror}
            metronomeEnabled={playback.metronomeEnabled}
            loopMode={playback.loopMode}
            loopRange={playback.loopRange}
            onTogglePlay={togglePlay}
            onSeek={playback.seek}
            onSelectSegment={playback.selectSegment}
            onToggleLoopBar={playback.toggleLoopBar}
            onToggleLoopSection={playback.toggleLoopSection}
            onNudgeBar={playback.nudgeBar}
            onToggleMetronome={playback.toggleMetronome}
            onChangeRate={playback.setPlaybackRate}
            onChangeVolume={playback.changeVolume}
            onToggleMute={playback.toggleMute}
            onToggleMirror={() => setMirror((v) => !v)}
          />

          <SidePanel
            tab={panelTab}
            screen={screen.view}
            onTabChange={setPanelTab}
            onBigScreen={showScreen}
            render={(tab, active) =>
              tab === "formation" ? (
                <StageRadar
                  doc={doc}
                  stageBounds={stageBounds}
                  dancers={dancers}
                  trailsByTrack={trailsByTrack}
                  memberById={memberById}
                  focusMemberId={focusMemberId}
                  selectedTrackId={selectedTrackId}
                  mirror={mirror}
                  loading={source.loading}
                  onSelectTrack={setSelectedTrackId}
                  className="h-full"
                />
              ) : tab === "3d" ? (
                <Stage3D
                  doc={doc}
                  stageBounds={stageBounds}
                  dancers={dancers}
                  timeSec={poseTime}
                  trailsByTrack={trailsByTrack}
                  memberById={memberById}
                  focusMemberId={focusMemberId}
                  selectedTrackId={selectedTrackId}
                  mirror={mirror}
                  active={active}
                  onSelectTrack={setSelectedTrackId}
                  className="h-full"
                />
              ) : screen.view === "split" ? (
                <>
                  <MemberCamTile
                    leader={playback.clock}
                    playing={playback.isPlaying}
                    rate={playback.playbackRate}
                    source={source.videoSource}
                    doc={doc}
                    member={camMember}
                    path={camPath}
                    memberById={memberById}
                    selectedTrackId={selectedTrackId}
                    mirror={mirror}
                    showOverlay={showOverlay}
                    onTogglePlay={togglePlay}
                    onSelectTrack={setSelectedTrackId}
                  />
                  <span className="tile-tag">Member Cam{camMember ? `: ${camMember.short_name}` : ""}</span>
                </>
              ) : (
                <MemberFollowPanel
                  member={memberById.get(focusMemberId ?? "") ?? null}
                  hasFootage={camPath !== null}
                  follow={follow}
                  onToggleFollow={() => setFollow((v) => !v)}
                >
                  {active && (
                    <StageRadar
                      doc={doc}
                      stageBounds={stageBounds}
                      dancers={dancers}
                      trailsByTrack={trailsByTrack}
                      memberById={memberById}
                      focusMemberId={focusMemberId}
                      selectedTrackId={selectedTrackId}
                      mirror={mirror}
                      loading={source.loading}
                      onSelectTrack={setSelectedTrackId}
                      className="h-full"
                    />
                  )}
                </MemberFollowPanel>
              )
            }
            members={members}
            footer={
              source.origin === "local" && (
                <TrackAssignBar
                  loading={source.loading}
                  doc={doc}
                  roster={roster}
                  trackIds={trackIds}
                  activeTrackIds={dancers.map((d) => d.track_id)}
                  selectedTrackId={selectedTrackId}
                  onSelectTrack={setSelectedTrackId}
                  onAssignMember={source.assignTrack}
                />
              )
            }
          />
        </div>
      </main>
    </div>
  );
}

export default App;
