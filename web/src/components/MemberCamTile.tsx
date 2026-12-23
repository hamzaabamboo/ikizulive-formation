import { useEffect, useMemo, useRef, useState } from "react";
import type { FormationDocument, Member } from "@shared/schema/formation.ts";
import type { VideoSource } from "../hooks/useFormationSource";
import type { CropPath } from "../lib/cropPath";
import { createFollower } from "../lib/followClock";
import { interpolateDancersAtTime } from "../lib/formationLookup";
import type { VideoClock } from "../lib/videoClock";
import { VideoStage } from "./VideoStage";

interface MemberCamTileProps {
  leader: VideoClock | null;
  playing: boolean;
  rate: number;
  source: VideoSource;
  doc: FormationDocument;
  member: Member | null;
  path: CropPath | null;
  memberById: Map<string, Member>;
  selectedTrackId: number | null;
  mirror: boolean;
  showOverlay: boolean;
  onTogglePlay: () => void;
  onSelectTrack: (trackId: number | null) => void;
}

const COVER_AFTER_MS = 1500;
const SILENT_HANDLERS = { onPlayingChange: () => {}, onEnded: () => {}, onDuration: () => {} };

export function MemberCamTile({
  leader,
  playing,
  rate,
  source,
  doc,
  member,
  path,
  memberById,
  selectedTrackId,
  mirror,
  showOverlay,
  onTogglePlay,
  onSelectTrack,
}: MemberCamTileProps) {
  const [clock, setClock] = useState<VideoClock | null>(null);
  const [time, setTime] = useState(0);
  const [stalled, setStalled] = useState(true);
  const [started, setStarted] = useState(false);
  const [stopped, setStopped] = useState(false);
  const wantRef = useRef({ playing, rate });
  wantRef.current = { playing, rate };

  useEffect(() => {
    setStarted(false);
    if (!leader || !clock) return;
    clock.setMuted(true);
    const follow = createFollower(clock);
    let raf = 0;
    let footageAt = -Infinity;
    const tick = (wall: number) => {
      raf = requestAnimationFrame(tick);
      follow({ time: leader.now(), stalled: leader.stalled(), ...wantRef.current }, wall);
      const waiting = clock.stalled();
      setTime(clock.frameTime?.() ?? clock.now());
      setStalled(waiting);
      if (!waiting) footageAt = wall;
      setStarted(wall - footageAt < COVER_AFTER_MS);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [clock, leader]);

  const dancers = useMemo(() => interpolateDancersAtTime(doc, time), [doc, time]);
  const notice = !member
    ? "Pick a member to follow."
    : !path
      ? `No tracked footage of ${member.short_name}. Pick another member.`
      : source.kind === "none"
        ? "Member Cam needs a video."
        : stopped
          ? "YouTube stopped this view. Load a local .mp4 from the Files menu to keep Member Cam."
          : !started
            ? playing
              ? "Starting Member Cam"
              : "Press Play to start Member Cam."
            : null;

  return (
    <div className="screen-video h-full">
      {source.kind !== "none" && !stopped && (
        <VideoStage
          source={source}
          loading={false}
          doc={doc}
          dancers={dancers}
          memberById={memberById}
          focusMemberId={member?.id ?? null}
          selectedTrackId={selectedTrackId}
          mirror={mirror}
          showOverlay={showOverlay}
          stalled={stalled}
          followPath={path}
          getTime={() => clock?.frameTime?.() ?? clock?.now() ?? 0}
          clockHandlers={SILENT_HANDLERS}
          onClock={setClock}
          onError={() => setStopped(true)}
          onTogglePlay={onTogglePlay}
          onSelectTrack={onSelectTrack}
        />
      )}
      {notice && (
        <p role="status" className="absolute inset-0 z-10 flex items-center justify-center bg-ink px-6 text-center text-sm text-soft">
          {notice}
        </p>
      )}
    </div>
  );
}
