// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Still pictures of drawings, made through a canvas.

import { drawingAddress, type LiveColorSet, styledDrawing } from "./drawing-style.ts";
import type { Drawing } from "./drawing-svg.ts";

/** Resolves once the image can be shown or drawn without a wait. */
export function loadPicture(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("The browser can't show this image."));
    image.src = src;
  });
}

/** Copies what the image shows right now. */
export function copyPicture(
  image: HTMLImageElement,
  width: number,
  height: number,
  canvas = document.createElement("canvas"),
): HTMLCanvasElement {
  canvas.width = Math.max(1, Math.round(width));
  canvas.height = Math.max(1, Math.round(height));
  canvas.getContext("2d")?.drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas;
}

let readable: boolean | undefined;

/** Browsers that hide what sets a reader apart, such as LibreWolf, return noise instead of the picture. */
function canvasIsReadable(): boolean {
  if (readable === undefined) {
    const canvas = document.createElement("canvas");
    canvas.width = 4;
    canvas.height = 4;
    const context = canvas.getContext("2d");
    if (!context) return false;
    context.fillStyle = "#204060";
    context.fillRect(0, 0, 4, 4);
    const { data } = context.getImageData(0, 0, 4, 4);
    readable = data.every((value, i) => Math.abs(value - [0x20, 0x40, 0x60, 0xff][i % 4]) < 8);
  }
  return readable;
}

/**
 * The still version as a PNG of this width, for a `file` on white. Where the canvas can't be read, it
 * is the still version itself, which moves on from there.
 */
export async function stillPicture(
  drawing: Drawing,
  colors: LiveColorSet,
  width: number,
  { file, font }: Omit<NonNullable<Parameters<typeof styledDrawing>[2]>, "still"> = {},
): Promise<string> {
  const address = drawingAddress(styledDrawing(drawing, colors, { still: true, file, font }));
  const image = await loadPicture(address);
  const [, , boxWidth, boxHeight] = drawing.viewBox;
  try {
    if (canvasIsReadable()) return copyPicture(image, width, (width * boxHeight) / boxWidth).toDataURL();
  } catch {
    // WebKit keeps a canvas to itself once a foreignObject was drawn on it.
  }
  return address;
}
