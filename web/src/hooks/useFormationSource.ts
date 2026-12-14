import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormationDocument } from "@shared/schema/formation.ts";
import { createDemoFormationDocument } from "../lib/demoFormation";
import { applyTrackAssignment, debounceOcclusion } from "../lib/formationLookup";
import {
  expandCompactSong,
  fetchManifest,
  fetchSong,
  isCompactSong,
  type SongManifestEntry,
} from "../lib/songLoader";

export type VideoSource =
  | { kind: "none" }
  | { kind: "youtube"; id: string }
  | { kind: "file"; url: string };

export type DocumentOrigin = "song" | "local" | "demo";

interface SourceCallbacks {
  onDocumentReplaced: (kind: "song" | "json" | "demo") => void;
  onVideoReplaced: () => void;
}

function isFormationDocument(value: unknown): value is FormationDocument {
  if (!value || typeof value !== "object") return false;
  const v = value as Partial<FormationDocument>;
  return (
    Array.isArray(v.frames) &&
    typeof v.stage === "object" &&
    v.stage !== null &&
    typeof v.video === "object" &&
    v.video !== null
  );
}

export function useFormationSource(callbacks: SourceCallbacks) {
  const [doc, setDoc] = useState<FormationDocument>(() => createDemoFormationDocument());
  const [origin, setOrigin] = useState<DocumentOrigin>("demo");
  const [songs, setSongs] = useState<SongManifestEntry[]>([]);
  const [songId, setSongId] = useState<string | null>(null);
  const [pendingSongId, setPendingSongId] = useState<string | null>(null);
  const [videoSource, setVideoSource] = useState<VideoSource>({ kind: "none" });
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const callbacksRef = useRef(callbacks);
  callbacksRef.current = callbacks;
  const blobUrlRef = useRef<string | null>(null);
  const loadTokenRef = useRef(0);

  const releaseBlob = useCallback(() => {
    if (blobUrlRef.current) {
      URL.revokeObjectURL(blobUrlRef.current);
      blobUrlRef.current = null;
    }
  }, []);

  const selectSong = useCallback(
    async (entry: SongManifestEntry) => {
      const token = ++loadTokenRef.current;
      setLoading(true);
      setPendingSongId(entry.id);
      setLoadError(null);
      try {
        const loaded = debounceOcclusion(await fetchSong(entry));
        if (token !== loadTokenRef.current) return;
        releaseBlob();
        setDoc(loaded);
        setOrigin("song");
        setSongId(entry.id);
        setVideoSource({ kind: "youtube", id: entry.youtubeId });
        callbacksRef.current.onDocumentReplaced("song");
      } catch (err) {
        if (token === loadTokenRef.current) {
          setLoadError(
            `Could not load "${entry.title}"${err instanceof Error ? ` (${err.message})` : ""}. Check the connection and pick the song again.`,
          );
        }
      } finally {
        if (token === loadTokenRef.current) {
          setLoading(false);
          setPendingSongId(null);
        }
      }
    },
    [releaseBlob],
  );

  useEffect(() => {
    let cancelled = false;
    fetchManifest()
      .then((manifest) => {
        if (cancelled) return;
        setSongs(manifest);
        if (manifest.length > 0) void selectSong(manifest[0]);
        else {
          setLoading(false);
          callbacksRef.current.onDocumentReplaced("demo");
        }
      })
      .catch(() => {
        if (cancelled) return;
        setLoading(false);
        callbacksRef.current.onDocumentReplaced("demo");
      });
    return () => {
      cancelled = true;
      releaseBlob();
    };
  }, [releaseBlob, selectSong]);

  const pickVideoFile = useCallback(
    (file: File) => {
      releaseBlob();
      const url = URL.createObjectURL(file);
      blobUrlRef.current = url;
      setVideoSource({ kind: "file", url });
      setLoadError(null);
      callbacksRef.current.onVideoReplaced();
    },
    [releaseBlob],
  );

  const pickJsonFile = useCallback(async (file: File) => {
    try {
      const parsed: unknown = JSON.parse(await file.text());
      const next = isCompactSong(parsed)
        ? expandCompactSong(parsed)
        : isFormationDocument(parsed)
          ? parsed
          : null;
      if (!next) {
        setLoadError("Invalid formation JSON: missing frames, stage, or video metadata.");
        return;
      }
      loadTokenRef.current++;
      setPendingSongId(null);
      setLoading(false);
      setDoc(debounceOcclusion(next));
      setOrigin("local");
      setSongId(null);
      setLoadError(null);
      callbacksRef.current.onDocumentReplaced("json");
    } catch {
      setLoadError("Could not parse formation JSON file.");
    }
  }, []);

  const resetDemo = useCallback(() => {
    loadTokenRef.current++;
    setPendingSongId(null);
    releaseBlob();
    setVideoSource({ kind: "none" });
    setDoc(createDemoFormationDocument());
    setOrigin("demo");
    setSongId(null);
    setLoading(false);
    setLoadError(null);
    callbacksRef.current.onDocumentReplaced("demo");
  }, [releaseBlob]);

  const downloadJson = useCallback(() => {
    const blob = new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const baseName = doc.video.filename ? doc.video.filename.replace(/\.[^.]+$/, "") : "formation";
    a.href = url;
    a.download = `${baseName}.formation.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [doc]);

  const assignTrack = useCallback((trackId: number, memberId: string | null) => {
    setDoc((prev) => applyTrackAssignment(prev, trackId, memberId));
  }, []);

  const song = useMemo(() => songs.find((s) => s.id === songId) ?? null, [songId, songs]);
  const pendingSong = useMemo(() => songs.find((s) => s.id === pendingSongId) ?? null, [pendingSongId, songs]);

  return {
    doc,
    origin,
    songs,
    song,
    pendingSong,
    videoSource,
    loading,
    loadError,
    setLoadError,
    selectSong,
    pickVideoFile,
    pickJsonFile,
    resetDemo,
    downloadJson,
    assignTrack,
  };
}
