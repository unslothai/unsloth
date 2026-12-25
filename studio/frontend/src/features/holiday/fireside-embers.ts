// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type Ctx2D, surface2D } from "./canvas-2d.ts";
import { holidayFrameMs, onHolidayFrame } from "./frame-clock.ts";
import { holidayTime } from "./hold.ts";

/** Per-frame drag tuned at 30 frames a second, scaled to `dt` so a slower clock does not let embers fly farther. */
export function emberDrag30(dt: number): [number, number, number] {
  const frames = dt * 30;
  return [0.96 ** frames, 0.995 ** frames, 0.97 ** frames];
}

export type Embers = { destroy: () => void };

type Ember = {
  x: number;
  y: number;
  vx: number;
  vy: number;
  age: number;
  life: number;
  size: number;
  sway: number;
  phase: number;
  spark: boolean;
};

const MAX_DPR = 1.5;
const RATE = 4;
const MAX = 34;

const FLAME_RATE = 110;
const FLAME_MAX = 170;
const FLAME_STOPS: [number, number, number][] = [
  [255, 246, 214],
  [255, 214, 120],
  [255, 160, 52],
  [246, 104, 26],
  [196, 52, 14],
  [110, 26, 10],
];
const SPRITE = 64;

type Flame = {
  x: number;
  y: number;
  vy: number;
  age: number;
  life: number;
  r: number;
  seed: number;
};

const rand = (a: number, b: number) => a + Math.random() * (b - a);

function sprites(): HTMLCanvasElement[] {
  return FLAME_STOPS.map(([r, g, b]) => {
    const c = document.createElement("canvas");
    c.width = SPRITE;
    c.height = SPRITE;
    const x = c.getContext("2d");
    if (x) {
      const grad = x.createRadialGradient(
        SPRITE / 2,
        SPRITE / 2,
        0,
        SPRITE / 2,
        SPRITE / 2,
        SPRITE / 2,
      );
      grad.addColorStop(0, `rgba(${r},${g},${b},1)`);
      grad.addColorStop(0.4, `rgba(${r},${g},${b},0.55)`);
      grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
      x.fillStyle = grad;
      x.fillRect(0, 0, SPRITE, SPRITE);
    }
    return c;
  });
}

function bedX(w: number): number {
  const left = w * 0.3;
  const right = w - 6;
  const t = (Math.random() + Math.random() + Math.random()) / 3;
  return left + (right - left) * (0.25 + t * 0.75);
}

function color(t: number): [number, number, number] {
  if (t < 0.25) {
    const k = t / 0.25;
    return [255, 244 - k * 50, 200 - k * 150];
  }
  if (t < 0.65) {
    const k = (t - 0.25) / 0.4;
    return [255, 194 - k * 94, 50 - k * 30];
  }
  const k = (t - 0.65) / 0.35;
  return [255 - k * 90, 100 - k * 70, 20];
}

function ember(w: number, h: number, spark: boolean, x?: number): Ember {
  return {
    x: x ?? (Math.random() < 0.7 ? w - rand(8, Math.min(70, w)) : rand(0, w)),
    y: h - rand(0, 14),
    vx: spark ? rand(-60, 60) : rand(-6, 6),
    vy: spark ? rand(-150, -80) : rand(-60, -30),
    age: 0,
    life: spark ? rand(0.35, 0.8) : rand(5, 9),
    size: spark ? rand(0.6, 1.1) : rand(0.8, 2),
    sway: rand(4, 14),
    phase: rand(0, Math.PI * 2),
    spark,
  };
}

const AMBIENT_DENSITY = 1 / 70000;
const AMBIENT_MAX = 22;

function drifter(w: number, h: number, seed: boolean): Ember {
  return {
    x: rand(0, w),
    y: seed ? rand(h * 0.2, h) : h + rand(0, 20),
    vx: rand(-5, 5),
    vy: rand(-34, -14),
    age: 0,
    life: rand(9, 18),
    size: rand(0.7, 1.7),
    sway: rand(8, 22),
    phase: rand(0, Math.PI * 2),
    spark: false,
  };
}

// The sidebar fire's fade to the top, as [height from the bottom edge (0..1), alpha] stops: the stops of the mask on
// .holiday-fireside-glow in index.css. The canvas fades its own sprites by it: a CSS mask over the animated canvas
// made the software compositor redraw a masked offscreen surface on every frame.
export const FIRESIDE_FADE: readonly [number, number][] = [
  [0, 1],
  [0.22, 0.85],
  [0.48, 0.5],
  [0.72, 0.2],
  [1, 0],
];

/** The alpha of a [position, alpha] gradient at `up` (0 at the bottom edge, 1 at the top), linear between stops. */
export function fadeAlpha(
  fade: readonly [number, number][],
  up: number,
): number {
  const at = Math.min(1, Math.max(0, up));
  for (let i = 1; i < fade.length; i++) {
    if (at <= fade[i][0]) {
      const [a0, v0] = fade[i - 1];
      const [a1, v1] = fade[i];
      return a1 > a0 ? v0 + ((v1 - v0) * (at - a0)) / (a1 - a0) : v1;
    }
  }
  return fade[fade.length - 1][1];
}

const DOT_SHADES = 64;
const DOT_SIZE_STEP = Math.log(1.05);

/** Draws a dot at `x`, `y` in canvas pixels, `radius` in canvas pixels, in the colour of `age` (0 to 1). */
export type DotPainter = (
  x: number,
  y: number,
  radius: number,
  age: number,
  alpha: number,
) => void;

/**
 * Dots with the one-pixel soft edge of `arc()` + `fill()` and the same area. Filling a path makes Chromium keep a
 * multisampled copy of the whole canvas and its depth buffer (162 MB on a 2880x1800 window); filling a rectangle
 * does not. The gradients are kept and scaled by up to 2.5 %: one made per dot and frame is memory the browser frees
 * late (36 MB more after 24 seconds). Sets the transform and `globalAlpha`; the caller puts them back.
 */
export function dotPainter(ctx: Ctx2D): DotPainter {
  const dots = new Map<number, { end: number; light: number; fill: CanvasGradient }>();
  return (x, y, radius, age, alpha) => {
    const shade = Math.min(DOT_SHADES - 1, Math.floor(age * DOT_SHADES));
    const step = Math.round(Math.log(radius) / DOT_SIZE_STEP);
    const size = Math.exp(step * DOT_SIZE_STEP);
    const key = step * DOT_SHADES + shade;
    let dot = dots.get(key);
    if (!dot) {
      const middle = Math.sqrt(Math.max(1 / 4, size * size - 1 / 12));
      const end = middle + 1 / 2;
      const fill = ctx.createRadialGradient(0, 0, middle - 1 / 2, 0, 0, end);
      const [r, g, b] = color((shade + 0.5) / DOT_SHADES);
      fill.addColorStop(0, `rgb(${r | 0},${g | 0},${b | 0})`);
      fill.addColorStop(1, `rgba(${r | 0},${g | 0},${b | 0},0)`);
      // Too small for a one-pixel edge: dimmed to the light of its area, as a filled circle is (zoomed-out pages).
      dot = { end, light: Math.min(1, 3 * size * size), fill };
      dots.set(key, dot);
    }
    const scale = radius / size;
    ctx.setTransform(scale, 0, 0, scale, x, y);
    ctx.globalAlpha = alpha * dot.light;
    ctx.fillStyle = dot.fill;
    ctx.fillRect(-dot.end, -dot.end, dot.end * 2, dot.end * 2);
  };
}

export function createEmbers(
  host: HTMLElement,
  {
    ambient = false,
    fade = null,
  }: { ambient?: boolean; fade?: readonly [number, number][] | null } = {},
): Embers | null {
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  canvas.style.cssText = "display:block;width:100%;height:100%";
  host.appendChild(canvas);
  const surface = surface2D(canvas);
  if (!surface) {
    canvas.remove();
    return null;
  }
  const { ctx, buffer } = surface;
  let w = 0;
  let h = 0;
  let dpr = 1;
  const resize = () => {
    dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    w = host.clientWidth;
    h = host.clientHeight;
    buffer.width = Math.round(w * dpr);
    buffer.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  resize();
  const observer = new ResizeObserver(() => {
    resize();
    // Resizing clears the canvas after this frame's draw: without another one, a sidebar or window being resized
    // shows no embers, and a held clock leaves it empty.
    lastDraw = Number.NEGATIVE_INFINITY;
    frame(holidayTime());
  });
  observer.observe(host);

  // Each sprite's alpha takes the fade at its height (fadeAlpha), as the mask over this canvas did per pixel.
  const fadeAt = (y: number): number =>
    fade && h > 0 ? fadeAlpha(fade, (h - y) / h) : 1;
  const stamps = sprites();
  const paintDot = dotPainter(ctx);
  let flames: Flame[] = [];
  let flameCarry = 0;
  let embers: Ember[] = [];
  let carry = 0;
  let nextCrack = rand(1.5, 4);
  let seeded = false;
  let last = holidayTime();
  let lastDraw = Number.NEGATIVE_INFINITY;

  const frame = (now: number) => {
    if (now - lastDraw < holidayFrameMs() - 1) {
      return;
    }
    lastDraw = now;
    // A frame can carry a stamp from just before `last`; a negative alpha would be ignored, not drawn as none.
    const dt = Math.min(Math.max(0, now - last) / 1000, 0.1);
    last = now;

    if (ambient) {
      const cap = Math.min(
        AMBIENT_MAX,
        Math.max(6, Math.round(w * h * AMBIENT_DENSITY)),
      );
      if (embers.length === 0 && !seeded) {
        seeded = true;
        for (let i = 0; i < cap; i++) {
          const e = drifter(w, h, true);
          e.age = rand(0, e.life * 0.6);
          embers.push(e);
        }
      }
      carry += (cap / 12) * dt;
      while (carry >= 1 && embers.length < cap) {
        embers.push(drifter(w, h, false));
        carry -= 1;
      }
      carry = Math.min(carry, 1);
    } else {
      carry += RATE * dt;
      while (carry >= 1 && embers.length < MAX) {
        embers.push(ember(w, h, false));
        carry -= 1;
      }
      carry = Math.min(carry, 1);
    }
    nextCrack -= dt;
    if (!ambient && nextCrack <= 0) {
      const x = w - rand(10, Math.min(60, w));
      for (let i = 0, n = Math.round(rand(5, 10)); i < n; i++) {
        embers.push(ember(w, h, true, x + rand(-4, 4)));
      }
      nextCrack = rand(2.5, 6);
    }

    ctx.clearRect(0, 0, w, h);
    const dark = document.documentElement.classList.contains("dark");

    flameCarry += ambient ? 0 : FLAME_RATE * dt;
    while (flameCarry >= 1 && flames.length < FLAME_MAX) {
      const r = rand(9, 17);
      flames.push({
        x: bedX(w),
        y: h + r * 0.35,
        vy: rand(-62, -38),
        age: 0,
        life: rand(0.55, 1.05),
        r,
        seed: rand(0, 100),
      });
      flameCarry -= 1;
    }
    flameCarry = Math.min(flameCarry, 1);
    ctx.globalCompositeOperation = dark ? "lighter" : "multiply";
    const time = now / 1000;
    flames = flames.filter((f) => {
      f.age += dt;
      if (f.age >= f.life) {
        return false;
      }
      const t = f.age / f.life;
      f.y += f.vy * dt * (1 + t * 0.6);
      const lick =
        Math.sin(time * 7 + f.seed) * 2.2 +
        Math.sin(time * 13 + f.seed * 1.7) * 1.1;
      const size = f.r * (1 - t * 0.85);
      const stop = Math.min(
        FLAME_STOPS.length - 1,
        Math.floor(t * FLAME_STOPS.length),
      );
      ctx.globalAlpha =
        (dark ? 0.32 : 0.3) *
        Math.min(1, f.age * 10) *
        (1 - t) ** 0.8 *
        fadeAt(f.y);
      ctx.drawImage(
        stamps[stop],
        f.x + lick * t - size,
        f.y - size * 1.25,
        size * 2,
        size * 2.5,
      );
      return true;
    });
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = dark ? "lighter" : "source-over";
    const [sparkDrag, emberDrag, sideDrag] = emberDrag30(dt);
    embers = embers.filter((e) => {
      e.age += dt;
      if (e.age >= e.life) {
        return false;
      }
      e.vy *= e.spark ? sparkDrag : emberDrag;
      e.vx *= sideDrag;
      e.x += (e.vx + Math.sin(e.age * 2.2 + e.phase) * e.sway * 0.6) * dt;
      e.y += e.vy * dt;
      const t = e.age / e.life;
      const flicker = 0.75 + 0.25 * Math.sin(e.age * 18 + e.phase);
      const a =
        Math.min(1, e.age * 6) * (1 - t) ** 1.3 * flicker * fadeAt(e.y);
      const size = e.size * dpr;
      paintDot(e.x * dpr, e.y * dpr, size * 3.2, t, a * 0.22);
      paintDot(e.x * dpr, e.y * dpr, size, t, a);
      return e.y > -10;
    });
    ctx.globalAlpha = 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  const stop = onHolidayFrame(frame);

  return {
    destroy: () => {
      stop();
      observer.disconnect();
      canvas.remove();
    },
  };
}
