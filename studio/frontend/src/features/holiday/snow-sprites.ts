// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Sparse snow for software-composited Chromium. A window-wide canvas for about ten 10 px flakes made the compositor
// copy, blend and redraw the whole window for every step. Here each flake is a layer of its own size and the
// compositor moves it, so a step redraws only the box around the flakes and the page itself has no frame at all.

import { STEP_MS, stepEdge } from "./compositor-steps.ts";
import { holidayHeld, holidayTime, onHolidayHold } from "./hold.ts";

export type SnowSprite = {
  size: number;
  alpha: number;
  /** Centre of the flake, in px, `t` seconds in. */
  path: (t: number, w: number, h: number) => [number, number];
};

/** Steps per animation (20 s); it is rebuilt from the current step before it ends. */
export const RUN_STEPS = 300;
const REBUILD_EARLY_STEPS = 15;

// A canvas redraws a flake at its exact place, so its few pixels change with every fraction of a pixel it moves.
// A moved picture would lose that and blur. So the picture is a sheet of the flake drawn at each 1/8 px offset: the
// flake moves by whole bitmap pixels and the sheet slides to the offset left over.
export const PHASES = 8;
const MARGIN = 1;

/** Bitmap pixels per side of one drawing on the sheet: the flake, a pixel of offset and a clear edge. */
function cellPx(size: number, px: number): number {
  return Math.ceil(size * px) + 1 + 2 * MARGIN;
}

/** The whole bitmap pixel and the 1/8 offset that place a flake's edge at `at` px. */
export function snap(at: number, px: number): [number, number] {
  const eighths = Math.round(at * px * PHASES);
  const whole = Math.floor(eighths / PHASES);
  return [whole, eighths - whole * PHASES];
}

/** One keyframe per step, from `from` seconds on, so nothing is interpolated: where the flake is and which drawing. */
export function flight(
  sprite: SnowSprite,
  from: number,
  w: number,
  h: number,
  px: number,
): { place: Keyframe[]; drawing: Keyframe[] } {
  const place: Keyframe[] = [];
  const drawing: Keyframe[] = [];
  const cell = cellPx(sprite.size, px);
  const move = (x: number, y: number) => ({
    transform: `translate(${x / px}px, ${y / px}px)`,
  });
  for (let i = 0; i <= RUN_STEPS; i++) {
    const [x, y] = sprite.path(from + (i * STEP_MS) / 1000, w, h);
    const [left, col] = snap(x - sprite.size / 2, px);
    const [top, row] = snap(y - sprite.size / 2, px);
    place.push(move(left - MARGIN, top - MARGIN));
    drawing.push(move(-col * cell, -row * cell));
  }
  return { place, drawing };
}

function sheet(img: HTMLCanvasElement, s: SnowSprite, px: number): string {
  const cell = cellPx(s.size, px);
  const c = document.createElement("canvas");
  c.width = c.height = cell * PHASES;
  const ctx = c.getContext("2d");
  if (!ctx) {
    return "none";
  }
  ctx.globalAlpha = s.alpha;
  for (let row = 0; row < PHASES; row++) {
    for (let col = 0; col < PHASES; col++) {
      ctx.drawImage(
        img,
        col * cell + MARGIN + col / PHASES,
        row * cell + MARGIN + row / PHASES,
        s.size * px,
        s.size * px,
      );
    }
  }
  return `url(${c.toDataURL()})`;
}

export type SnowSprites = {
  paint: (img: HTMLCanvasElement) => void;
  destroy: () => void;
};

const LAYER = "position:absolute;left:0;top:0;will-change:transform";

export function createSnowSprites(
  host: HTMLElement,
  sprites: SnowSprite[],
  start: number,
  maxDpr: number,
): SnowSprites {
  const field = document.createElement("div");
  field.setAttribute("aria-hidden", "true");
  field.style.cssText = "position:absolute;inset:0;overflow:clip";
  const els = sprites.map(() => {
    const frame = document.createElement("div");
    const art = document.createElement("div");
    frame.style.cssText = `${LAYER};overflow:clip`;
    art.style.cssText = `${LAYER};background-size:100% 100%`;
    frame.appendChild(art);
    field.appendChild(frame);
    return { frame, art };
  });
  host.appendChild(field);

  let running: Animation[] = [];
  let timer: ReturnType<typeof setTimeout> | undefined;
  let flake: HTMLCanvasElement | null = null;
  let px = 0;

  const paint = () => {
    px = Math.min(window.devicePixelRatio || 1, maxDpr);
    for (const [i, { frame, art }] of els.entries()) {
      const cell = cellPx(sprites[i].size, px) / px;
      frame.style.width = frame.style.height = `${cell}px`;
      art.style.width = art.style.height = `${cell * PHASES}px`;
      art.style.backgroundImage = flake ? sheet(flake, sprites[i], px) : "none";
    }
  };
  const land = () => {
    clearTimeout(timer);
    timer = undefined;
    for (const a of running) {
      a.cancel();
    }
    running = [];
  };
  const fly = () => {
    if (document.hidden) {
      return;
    }
    land();
    const w = field.clientWidth;
    const h = field.clientHeight;
    if (w === 0 || h === 0) {
      return;
    }
    const edge = stepEdge(Number(document.timeline.currentTime));
    const run = (el: HTMLElement, keyframes: Keyframe[]) => {
      const a = el.animate(keyframes, {
        duration: RUN_STEPS * STEP_MS,
        easing: `steps(${RUN_STEPS})`,
        fill: "both",
      });
      a.startTime = edge;
      if (holidayHeld()) {
        a.pause();
      }
      running.push(a);
    };
    for (const [i, { frame, art }] of els.entries()) {
      const { place, drawing } = flight(
        sprites[i],
        (holidayTime(edge) - start) / 1000,
        w,
        h,
        px,
      );
      run(frame, place);
      run(art, drawing);
    }
    if (holidayHeld()) {
      return;
    }
    timer = setTimeout(fly, (RUN_STEPS - REBUILD_EARLY_STEPS) * STEP_MS);
  };
  const ro = new ResizeObserver(() => {
    if (Math.min(window.devicePixelRatio || 1, maxDpr) !== px) {
      paint();
    }
    fly();
  });
  ro.observe(field);
  document.addEventListener("visibilitychange", fly);
  const stopHolding = onHolidayHold((held) => {
    if (!held) {
      fly();
      return;
    }
    clearTimeout(timer);
    timer = undefined;
    for (const a of running) {
      a.pause();
    }
  });

  return {
    paint(img) {
      flake = img;
      paint();
    },
    destroy() {
      stopHolding();
      land();
      ro.disconnect();
      document.removeEventListener("visibilitychange", fly);
      field.remove();
    },
  };
}
