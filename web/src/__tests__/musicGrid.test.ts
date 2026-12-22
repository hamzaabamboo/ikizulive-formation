import { describe, expect, it } from "vitest";
import { createDemoFormationDocument } from "../lib/demoFormation";
import {
  getEightCountRange,
  getMusicGridState,
  getSegmentStyle,
  shiftEightCountRange,
} from "../lib/musicGrid";

describe("musicGrid", () => {
  it("computes bar, 8-count, downbeat, and section on demo doc", () => {
    const doc = createDemoFormationDocument();
    const dur = doc.video.duration_sec;

    const s0 = getMusicGridState(doc.audio, 0.02, dur);
    expect(s0.barNumber).toBe(1);
    expect(s0.countIn8).toBe(1);
    expect(s0.isDownbeat).toBe(true);
    expect(s0.currentSegment?.label).toBe("intro");
    expect(s0.bpm).toBe(160);

    const s5 = getMusicGridState(doc.audio, 1.52, dur);
    expect(s5.barNumber).toBe(1);
    expect(s5.countIn8).toBe(5);
    expect(s5.isDownbeat).toBe(false);

    const sChorus = getMusicGridState(doc.audio, 12.02, dur);
    expect(sChorus.barNumber).toBe(5);
    expect(sChorus.countIn8).toBe(1);
    expect(sChorus.isDownbeat).toBe(true);
    expect(sChorus.currentSegment?.label).toBe("chorus");
  });

  it("gets and shifts 8-count loop ranges cleanly", () => {
    const doc = createDemoFormationDocument();
    const dur = doc.video.duration_sec;

    const r1 = getEightCountRange(doc.audio, 1.0, dur);
    expect(r1.start).toBeCloseTo(0);
    expect(r1.end).toBeCloseTo(3);

    const r2 = shiftEightCountRange(doc.audio, r1, 1, dur);
    expect(r2.start).toBeCloseTo(3);
    expect(r2.end).toBeCloseTo(6);

    const rBack = shiftEightCountRange(doc.audio, r1, -1, dur);
    expect(rBack.start).toBeCloseTo(0);
  });

  it("only loops whole bars inside the played part", () => {
    const doc = createDemoFormationDocument();
    const dur = doc.video.duration_sec;
    const range = { start: 2.9, end: 14 };

    const first = getEightCountRange(doc.audio, 2.95, dur, range);
    expect(first.start).toBeCloseTo(3);
    expect(first.end).toBeCloseTo(6);
    expect(shiftEightCountRange(doc.audio, first, -1, dur, range)).toEqual(first);

    const last = getEightCountRange(doc.audio, 13.5, dur, range);
    expect(last.start).toBeCloseTo(9);
    expect(last.end).toBeCloseTo(12);
    expect(shiftEightCountRange(doc.audio, last, 1, dur, range)).toEqual(last);
  });

  it("maps section labels to distinct styles", () => {
    expect(getSegmentStyle("pre-chorus").accent).not.toBe(
      getSegmentStyle("chorus").accent,
    );
    expect(getSegmentStyle("intro").accent).not.toBe(
      getSegmentStyle("verse").accent,
    );
    expect(getSegmentStyle("unknown_part").accent).toBe("#94a3b8");
  });
});
