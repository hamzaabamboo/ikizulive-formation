# Ikizulive Dance Formation Analysis & Practice System

End-to-end fixed-camera (定点カメラVer.) dance formation analysis and practice tool for Ikizulive (イキヅライブ！ / いきづらい部！).

## Architecture

- `shared/` — Canonical `formation.json` TypeScript & Pydantic contract + 10-member Ikizulive preset roster.
- `pipeline/` — Python `uv` CV & audio analysis pipeline (yt-dlp, ffmpeg, YOLO11-pose + BoT-SORT-ReID, planar homography, Savitzky-Golay smoothing, librosa beat/8-count grid, conflict detector, MP4 PiP exporter).
- `web/` — Vite + React + TypeScript + Tailwind interactive formation radar, synced video player, 8-count timeline, HITL tracklet resolver, Practice Mode + MediaPipe webcam pose matcher, and client-side PiP export.
