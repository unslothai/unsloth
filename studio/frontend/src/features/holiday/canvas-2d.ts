// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { softwareCompositing } from "../chat-background/software-compositing.ts";

// Where the CPU draws the page, Chromium re-uploads every <canvas> on each main-frame commit, drawn or not: with the
// window-wide snow or ember canvas up, every frame of the page (an animation's follow-up frame, a pending reply's
// spinner, typing) copied its whole bitmap. A canvas handed to an OffscreenCanvas sends a frame only when it is drawn.
// With a GPU the canvas is a texture and is not copied, while the hand-off keeps several more window-sized ones
// (about 90 MB on a 2880x1800 window), so there the canvas is drawn on directly.

export type Ctx2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

/** Where a canvas engine sets its pixel size and draws: the canvas itself, or the OffscreenCanvas it hands off to. */
export type Surface2D = {
  ctx: Ctx2D;
  buffer: { width: number; height: number };
  offscreen: boolean;
};

const BLINK_UA = /Chrom(e|ium)\//;

export function isBlink(userAgent: string): boolean {
  return BLINK_UA.test(userAgent);
}

export function blinkOffscreen(
  userAgent: string,
  hasTransfer: boolean,
  hasOffscreen2D: boolean,
): boolean {
  // WebKit (Safari, WebKitGTK, WKWebView) composites canvases differently; only Blink has the per-commit copy.
  return hasTransfer && hasOffscreen2D && isBlink(userAgent);
}

// A canvas transfers once; a later engine on the same element (an effect re-run, StrictMode's double mount) must
// reuse that surface, since the transferred element itself can no longer give a context.
const surfaces = new WeakMap<HTMLCanvasElement, Surface2D>();

export function surface2D(canvas: HTMLCanvasElement): Surface2D | null {
  const known = surfaces.get(canvas);
  if (known) {
    return known;
  }
  const surface = createSurface2D(canvas);
  if (surface) {
    surfaces.set(canvas, surface);
  }
  return surface;
}

function createSurface2D(canvas: HTMLCanvasElement): Surface2D | null {
  // softwareCompositing() last: it creates a WebGL context, which WebKit and Firefox need not do here.
  const offscreen =
    blinkOffscreen(
      typeof navigator === "undefined" ? "" : navigator.userAgent,
      typeof canvas.transferControlToOffscreen === "function",
      typeof OffscreenCanvasRenderingContext2D !== "undefined",
    ) && softwareCompositing();
  if (offscreen) {
    try {
      const buffer = canvas.transferControlToOffscreen();
      const ctx = buffer.getContext("2d");
      if (ctx) {
        return { ctx, buffer, offscreen: true };
      }
    } catch {
      // A canvas that already has a context cannot be transferred: draw on it directly.
    }
  }
  let ctx: CanvasRenderingContext2D | null = null;
  try {
    ctx = canvas.getContext("2d");
  } catch {
    // Transferred elsewhere: no 2D context on this element.
  }
  return ctx ? { ctx, buffer: canvas, offscreen: false } : null;
}
