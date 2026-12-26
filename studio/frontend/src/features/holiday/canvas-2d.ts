// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { softwareCompositing } from "../chat-background/software-compositing.ts";

export type Ctx2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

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
  return hasTransfer && hasOffscreen2D && isBlink(userAgent);
}

// A canvas transfers only once, so a later engine must reuse its surface.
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
  // softwareCompositing() last: it creates a WebGL context.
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
