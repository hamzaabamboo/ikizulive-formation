import type * as THREE from "three";
import { BONE } from "./body";
import { SKIN, bow, catEars, chest, clip, dress, fringe, gem, hair, head, onHead, star, tail } from "./parts";
import { setShade, type ShapeBuilder } from "./shapes";

export interface Character {
  tail: THREE.Vector3;
  build: (b: ShapeBuilder) => void;
}

setShade(SKIN, "#eba48f");
const HIDDEN = onHead(1, 0.7);
const SIDE = onHead(1.2, 0.75, 1.04);
const HIGH = onHead(-2.6, 0.7, 1.02);
const POINTED = [1.55, 1.24, 1.4, 1.18, 1.36, 1.22, 1.55];
const BLUNT = [1.5, 1.27, 1.25, 1.24, 1.25, 1.27, 1.5];

export const CHARACTERS: Record<string, Character> = {
  polka: {
    tail: SIDE,
    build: (b) => {
      const color = "#ff9f5e";
      head(b, "#7c2a26");
      hair(b, color, 0.34);
      fringe(b, color, POINTED);
      tail(b, SIDE, [[0.06, 0.03, 0], [0.09, -0.07, 0], [0.07, -0.22, 0]], 0.036, color);
      gem(b, SIDE, 0.024, "#e0567f");
      dress(b, { top: "#fff3df", cuff: "#8a7355", shorts: "#7fb6f0", shoe: "#ead9bf" });
      bow(b, chest(0.18), 0.05, "#ffd84f", BONE.CHEST);
    },
  },
  mai: {
    tail: HIDDEN,
    build: (b) => {
      const color = "#4d3c70";
      head(b, "#167a8c");
      hair(b, color, 0.11, 1.12);
      fringe(b, color, [1.55, 1.48, 1.36, 1.28, 1.22, 1.28, 1.5]);
      clip(b, -1.05, 1.2, 0.055, 1.3, "#c9f3ee");
      dress(b, { top: "#e6defc", belt: "#2f477f", skirt: { color: "#4568b4", length: 0.5, wide: 0.21 }, shoe: "#2b2436" });
      bow(b, chest(0.2), 0.036, "#35a0e6", BONE.CHEST);
    },
  },
  akira: {
    tail: HIGH,
    build: (b) => {
      const color = "#8d4159";
      head(b, "#7d9420");
      hair(b, color, 0.03);
      fringe(b, color, [1.55, 1.24, 1.16, 1.22, 1.34, 1.46, 1.7]);
      tail(b, HIGH, [[0.03, 0.06, -0.05], [0.07, -0.02, -0.08], [0.08, -0.26, -0.07]], 0.052, color);
      gem(b, HIGH, 0.026, "#a82fa6");
      clip(b, -0.62, 0.88, 0.05, 0.7, "#ffe66b");
      clip(b, -0.62, 0.88, 0.05, -0.7, "#ffe66b");
      dress(b, { top: "#fbfbf5", cuff: "#b4ee5c", belt: "#b4ee5c", shorts: "#43334f", shoe: "#e3a6ee", sleeveTo: 0.7, loose: 0.05 });
      bow(b, chest(0.225, 0.075), 0.055, "#b4ee5c", BONE.CHEST);
    },
  },
  hanabi: {
    tail: HIDDEN,
    build: (b) => {
      const color = "#2b2e6b";
      head(b, "#127a92");
      hair(b, color, 0.58, 1.05, 0);
      fringe(b, color, BLUNT);
      bow(b, onHead(0.85, 0.78, 1.1), 0.05, "#ffdf4a", BONE.HEAD, 0.6);
      dress(b, { top: "#fffaf0", cuff: "#ff9cb3", loose: 0.07, belt: "#30305f", skirt: { color: "#ff9cb3", length: 0.56, wide: 0.165, hem: "#fff0e6" }, leg: "#2c2540", legTo: 1, shoe: "#2c2540" });
      bow(b, chest(0.2), 0.036, "#ee3f5c", BONE.CHEST);
    },
  },
  miracle: {
    tail: HIDDEN,
    build: (b) => {
      const color = "#ff9fb8";
      head(b, "#17719a");
      hair(b, color, 0.32, 1.4, 0.04);
      fringe(b, color, [1.6, 1.28, 1.34, 1.18, 1.3, 1.26, 1.6]);
      star(b, 0.75, 0.85, 0.042, "#ffd23f");
      dress(b, { top: "#fff6ef", loose: 0.055, skirt: { color: "#6b423d", length: 0.27, wide: 0.19, hem: "#ffb6c9" }, leg: "#ffffff", legTo: 0.15, shoe: "#ffc2d0" });
      gem(b, chest(0.235, 0.06), 0.022, "#e5395a", BONE.CHEST);
    },
  },
  noriko: {
    tail: SIDE,
    build: (b) => {
      const color = "#8775a8";
      head(b, "#7f2d3e");
      hair(b, color, 0.32);
      fringe(b, color, BLUNT);
      for (const s of [-1, 1]) {
        const root = onHead(s * 1.2, 0.75, 1.04);
        tail(b, root, [[0.05, 0, 0], [0.075, -0.12, 0], [0.06, -0.34, 0]], 0.034, color);
        bow(b, root, 0.036, "#ffeefa", BONE.HEAD, s * 0.5);
      }
      dress(b, { top: "#f3eafb", belt: "#553b75", skirt: { color: "#5d4084", length: 0.6, wide: 0.215, hem: "#b79be0" }, leg: "#4b4360", legTo: 1, shoe: "#2a2036" });
      bow(b, chest(0.2), 0.045, "#35224d", BONE.CHEST);
    },
  },
  yukuri: {
    tail: HIDDEN,
    build: (b) => {
      const color = "#b78d68";
      head(b, "#0f7358");
      hair(b, color, 0.06, 1.05, 0.018);
      fringe(b, color, [1.55, 1.3, 1.44, 1.22, 1.46, 1.26, 1.55]);
      dress(b, { top: "#9fdcf8", belt: "#8b5f45", loose: 0.05, skirt: { color: "#ffeedb", length: 0.3, wide: 0.185, hem: "#e9c7a8" }, leg: "#a87456", legTo: 0.45, boot: true, shoe: "#a87456" });
      gem(b, chest(0.2, 0.062), 0.034, "#fffdf6", BONE.CHEST);
    },
  },
  aurora: {
    tail: HIDDEN,
    build: (b) => {
      const color = "#ffe08a";
      setShade(color, "#e8a955");
      head(b, "#5a45b4");
      hair(b, color, 0.55, 1.35, 0.05);
      fringe(b, color, [1.75, 1.58, 1.4, 1.16, 0.95, 1.22, 1.6]);
      dress(b, { top: "#fff3e3", cuff: "#ffe0c2", belt: SKIN, skirt: { color: "#ff5f98", length: 0.27, wide: 0.2, hem: "#ffe6ee" }, leg: "#f57aa4", legTo: 0.29, boot: true, shoe: "#f57aa4" });
    },
  },
  midori: {
    tail: SIDE,
    build: (b) => {
      const color = "#1d9a7e";
      setShade(color, "#126a60");
      head(b, "#96601a");
      hair(b, color, 0.2);
      fringe(b, color, BLUNT);
      for (const s of [-1, 1]) tail(b, onHead(s * 1.2, 0.75, 1.04), [[0.05, 0.01, 0], [0.07, -0.1, 0], [0.05, -0.27, 0]], 0.031, color);
      dress(b, { top: "#86e2a2", cuff: "#fffdf6", skirt: { color: "#86e2a2", length: 0.4, wide: 0.215, hem: "#eafbe0" }, leg: "#523239", legTo: 1, shoe: "#5b4e63" });
      bow(b, chest(0.205), 0.042, "#f0465e", BONE.CHEST);
    },
  },
  shion: {
    tail: HIDDEN,
    build: (b) => {
      const color = "#b0737f";
      head(b, "#5d2f8c");
      hair(b, color, 0.11, 1.05, 0);
      fringe(b, color, BLUNT);
      catEars(b, "#fff8f8", "#ffa9bf");
      dress(b, { top: "#fff5ee", cuff: "#ffcbd5", loose: 0.055, skirt: { color: "#aee6f8", length: 0.28, wide: 0.19 }, leg: "#2a2c52", legTo: 0.58, shoe: "#fff0f0" });
      gem(b, chest(0.17, 0.085), 0.024, "#f0504a", BONE.CHEST);
    },
  },
};

export const NEUTRAL: Character = {
  tail: HIDDEN,
  build: (b) => {
    head(b, "#4a5160");
    hair(b, "#5b6375", 0.1);
    fringe(b, "#5b6375", POINTED);
    dress(b, { top: "#dfe4ee", skirt: { color: "#8791a6", length: 0.28, wide: 0.18 }, shoe: "#4a5160" });
  },
};
