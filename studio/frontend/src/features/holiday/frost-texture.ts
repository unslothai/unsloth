// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Ink = "light" | "dark";
type Corner = "bl" | "tr";

const TILES: Record<Corner, { w: number; h: number; grains: number }> = {
  tr: { w: 260, h: 100, grains: 5200 },
  bl: { w: 220, h: 95, grains: 3600 },
};
const SCALE = 2;
const INK: Record<Ink, string> = {
  dark: "225 240 255",
  light: "90 140 185",
};
const LEVELS = 6;

const cache = new Map<Ink, Promise<Record<Corner, string>>>();

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function needle(
  p: Path2D,
  x: number,
  y: number,
  ang: number,
  len: number,
  rand: () => number,
): void {
  p.moveTo(x, y);
  p.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
  if (len > 5 && rand() < 0.35) {
    const bx = x + Math.cos(ang) * len * 0.5;
    const by = y + Math.sin(ang) * len * 0.5;
    for (const side of [-1, 1]) {
      const b = ang + side * 1.05;
      p.moveTo(bx, by);
      p.lineTo(bx + Math.cos(b) * len * 0.35, by + Math.sin(b) * len * 0.35);
    }
  }
}

function paintTile(corner: Corner, ink: Ink): HTMLCanvasElement {
  const { w, h, grains } = TILES[corner];
  const canvas = document.createElement("canvas");
  canvas.width = w * SCALE;
  canvas.height = h * SCALE;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return canvas;
  }
  ctx.scale(SCALE, SCALE);
  ctx.lineCap = "round";
  const rand = rng(corner === "tr" ? 19 : 7);
  const rgb = INK[ink];
  const [ox, oy] = corner === "tr" ? [w, 0] : [0, h];

  const needles = Array.from({ length: LEVELS }, () => new Path2D());
  const specks = Array.from({ length: LEVELS }, () => new Path2D());
  for (let i = 0; i < grains; i++) {
    const a = rand() * Math.PI * 2;
    const r = rand() ** 1.8;
    const x = ox + Math.cos(a) * w * r;
    const y = oy + Math.sin(a) * h * r;
    if (x < 0 || x > w || y < 0 || y > h) {
      continue;
    }
    const fade = 1 - r;
    const level = Math.min(LEVELS - 1, Math.floor(fade * rand() * LEVELS));
    if (rand() < 0.45) {
      const ang = Math.atan2(y - oy, x - ox) + (rand() - 0.5) * 1.6;
      needle(needles[level], x, y, ang, 1.2 + rand() * 5 * fade, rand);
    } else {
      const z = 0.5 + rand() * 1.1;
      specks[level].rect(x, y, z, z);
    }
  }
  ctx.lineWidth = 0.6;
  for (let i = 0; i < LEVELS; i++) {
    const alpha = (0.08 + (0.32 * (i + 0.5)) / LEVELS).toFixed(3);
    ctx.strokeStyle = `rgb(${rgb} / ${alpha})`;
    ctx.stroke(needles[i]);
    ctx.fillStyle = `rgb(${rgb} / ${(Number(alpha) * 0.9).toFixed(3)})`;
    ctx.fill(specks[i]);
  }
  const haze = ctx.createRadialGradient(ox, oy, 0, ox, oy, h * 1.7);
  haze.addColorStop(0, `rgb(${rgb} / ${ink === "light" ? 0.1 : 0.07})`);
  haze.addColorStop(1, `rgb(${rgb} / 0)`);
  ctx.fillStyle = haze;
  ctx.fillRect(0, 0, w, h);
  return canvas;
}

function toUrl(canvas: HTMLCanvasElement): Promise<string> {
  return new Promise((resolve) => {
    canvas.toBlob((blob) =>
      resolve(blob ? URL.createObjectURL(blob) : canvas.toDataURL()),
    );
  });
}

/** Runs `fn` when the main thread is idle (Safari has no requestIdleCallback). */
function whenIdle(fn: () => void): void {
  if (typeof requestIdleCallback === "function") {
    requestIdleCallback(fn, { timeout: 1500 });
  } else {
    setTimeout(fn, 200);
  }
}

function paint(ink: Ink): Promise<Record<Corner, string>> {
  let done = cache.get(ink);
  if (!done) {
    const tile = (c: Corner) =>
      new Promise<HTMLCanvasElement>((resolve) =>
        whenIdle(() => resolve(paintTile(c, ink))),
      ).then(toUrl);
    done = (async () => {
      const tr = await tile("tr");
      const bl = await tile("bl");
      return { bl, tr };
    })();
    cache.set(ink, done);
  }
  return done;
}

let applied: Ink | null = null;

export function applyFrost(ink: Ink): void {
  applied = ink;
  paint(ink).then((urls) => {
    if (applied !== ink) {
      return;
    }
    const style = document.documentElement.style;
    style.setProperty("--holiday-frost-bl", `url("${urls.bl}")`);
    style.setProperty("--holiday-frost-tr", `url("${urls.tr}")`);
  });
}
