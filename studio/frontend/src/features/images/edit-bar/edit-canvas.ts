// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MAX_UPLOAD_IMAGE_SIDE, blobToDataUrl, fitWithinMaxSide } from "@/lib/image-fit";
import {
  type Box,
  ERASE_COLOR,
  ERASE_SPREAD,
  type KeyColor,
  type Pin,
  type Stroke,
  cutFlat,
  cutKey,
  isLoop,
  keepClear,
  linesUp,
  patchIn,
} from "./edit-geometry";

/** The server caps one picture at 32 MB; WebP keeps transparency. */
const MAX_PNG_CHARS = 30 * 1024 * 1024;

function context(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("This browser could not open the picture for editing.");
  return ctx;
}

function blankCanvas(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

async function loadPicture(url: string): Promise<HTMLImageElement> {
  const image = new Image();
  image.src = url;
  await image.decode();
  return image;
}

export async function openPicture(blob: Blob): Promise<HTMLCanvasElement> {
  const image = await loadPicture(await blobToDataUrl(blob));
  const { naturalWidth: width, naturalHeight: height } = image;
  if (!width || !height) throw new Error("This picture has no size of its own, so it can't be edited.");
  const size = fitWithinMaxSide(width, height, MAX_UPLOAD_IMAGE_SIDE) ?? { width, height };
  const canvas = blankCanvas(size.width, size.height);
  const ctx = context(canvas);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, 0, 0, size.width, size.height);
  return canvas;
}

export function toDataUrl(canvas: HTMLCanvasElement): string {
  const png = canvas.toDataURL("image/png");
  return png.length > MAX_PNG_CHARS ? canvas.toDataURL("image/webp", 0.95) : png;
}

function copyOf(picture: HTMLCanvasElement): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = blankCanvas(picture.width, picture.height);
  const ctx = context(canvas);
  ctx.drawImage(picture, 0, 0);
  return [canvas, ctx];
}

/** A transparent part would reach the model black. */
export function onWhite(picture: HTMLCanvasElement): HTMLCanvasElement {
  const canvas = blankCanvas(picture.width, picture.height);
  const ctx = context(canvas);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(picture, 0, 0);
  return canvas;
}

function drawStrokes(ctx: CanvasRenderingContext2D, strokes: readonly Stroke[]): void {
  const { width, height } = ctx.canvas;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const { color, width: share, points } of strokes) {
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2, share * Math.min(width, height));
    ctx.beginPath();
    points.forEach(({ x, y }, at) => (at ? ctx.lineTo(x * width, y * height) : ctx.moveTo(x * width, y * height)));
    // A zero-length line draws nothing in some browsers.
    if (points.length === 1) ctx.lineTo(points[0].x * width + 0.01, points[0].y * height);
    ctx.stroke();
  }
}

export const PIN_COLOR = ERASE_COLOR;

function drawPins(ctx: CanvasRenderingContext2D, pins: readonly Pin[]): void {
  const { width, height } = ctx.canvas;
  const radius = Math.max(12, Math.min(width, height) * 0.026);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `600 ${radius * 1.25}px sans-serif`;
  for (const { id, at } of pins) {
    const [x, y] = [at.x * width, at.y * height];
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = PIN_COLOR;
    ctx.fill();
    ctx.lineWidth = radius * 0.16;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
    ctx.fillStyle = "#fff";
    ctx.fillText(String(id), x, y + radius * 0.06);
  }
}

export function withMarks(
  picture: HTMLCanvasElement,
  strokes: readonly Stroke[],
  pins: readonly Pin[] = [],
): HTMLCanvasElement {
  const [canvas, ctx] = copyOf(picture);
  drawStrokes(ctx, strokes);
  drawPins(ctx, pins);
  return canvas;
}

function paintStrokes(ctx: CanvasRenderingContext2D, strokes: readonly Stroke[], color: string, spread: number): void {
  const { width, height } = ctx.canvas;
  drawStrokes(ctx, strokes.map((stroke) => ({ ...stroke, color, width: stroke.width * spread })));
  ctx.fillStyle = color;
  for (const { points } of strokes.filter(isLoop)) {
    ctx.beginPath();
    for (const { x, y } of points) ctx.lineTo(x * width, y * height);
    ctx.fill();
  }
}

export function paintedOver(picture: HTMLCanvasElement, strokes: readonly Stroke[], key: KeyColor): HTMLCanvasElement {
  const [canvas, ctx] = copyOf(picture);
  paintStrokes(ctx, strokes, `rgb(${key.rgb.join(" ")})`, ERASE_SPREAD);
  return canvas;
}

/** Drawn small and enlarged: Safari has no canvas blur filter. */
function areaOf(picture: HTMLCanvasElement, strokes: readonly Stroke[], spread: number): Uint8ClampedArray {
  const scale = Math.min(1, 320 / Math.max(picture.width, picture.height));
  const small = blankCanvas(Math.max(1, Math.round(picture.width * scale)), Math.max(1, Math.round(picture.height * scale)));
  paintStrokes(context(small), strokes, "#000", spread);
  const canvas = blankCanvas(picture.width, picture.height);
  const ctx = context(canvas);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
  return pixels(canvas).data;
}

export function erasedFrom(
  picture: HTMLCanvasElement,
  edited: HTMLCanvasElement,
  strokes: readonly Stroke[],
): HTMLCanvasElement {
  const canvas = onWhite(picture);
  const made = blankCanvas(picture.width, picture.height);
  const madeCtx = context(made);
  madeCtx.imageSmoothingQuality = "high";
  madeCtx.drawImage(edited, 0, 0, made.width, made.height);
  const own = pixels(canvas);
  const cover = areaOf(picture, strokes, ERASE_SPREAD * 1.15);
  const ring = areaOf(picture, strokes, ERASE_SPREAD * 2);
  if (!patchIn(own.data, pixels(made).data, cover, ring)) return edited;
  keepClear(own.data, pixelsOf(picture), cover);
  context(canvas).putImageData(own, 0, 0);
  return canvas;
}

export function cropped(picture: HTMLCanvasElement, box: Box): HTMLCanvasElement {
  const canvas = blankCanvas(box.width, box.height);
  context(canvas).drawImage(picture, -box.left, -box.top);
  return canvas;
}

export function grown(picture: HTMLCanvasElement, box: Box): HTMLCanvasElement {
  const scale = Math.min(1, MAX_UPLOAD_IMAGE_SIDE / Math.max(box.width, box.height));
  const canvas = blankCanvas(Math.round(box.width * scale), Math.round(box.height * scale));
  const ctx = context(canvas);
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(picture, box.left * scale, box.top * scale, picture.width * scale, picture.height * scale);
  return canvas;
}

const pixels = (canvas: HTMLCanvasElement) => context(canvas).getImageData(0, 0, canvas.width, canvas.height);

export function pixelsOf(picture: HTMLCanvasElement): Uint8ClampedArray {
  return pixels(picture).data;
}

export function hasTransparency(picture: HTMLCanvasElement): boolean {
  const { data } = pixels(picture);
  let clear = 0;
  for (let i = 3; i < data.length; i += 4) if (data[i] < 16) clear += 1;
  return clear > data.length / 4 / 100;
}

export function cutFlatBackground(picture: HTMLCanvasElement): HTMLCanvasElement | null {
  const [canvas, ctx] = copyOf(picture);
  const image = pixels(canvas);
  if (!cutFlat(image.data, image.width, image.height)) return null;
  ctx.putImageData(image, 0, 0);
  return canvas;
}

export function cutKeyBackground(
  picture: HTMLCanvasElement,
  edited: HTMLCanvasElement,
  key: KeyColor,
): HTMLCanvasElement | null {
  const { width, height } = edited;
  const [canvas, ctx] = copyOf(edited);
  const cut = pixels(canvas);
  if (!cutKey(cut.data, width, height, key)) return null;
  ctx.putImageData(cut, 0, 0);

  const small = blankCanvas(width, height);
  const smallCtx = context(small);
  smallCtx.imageSmoothingQuality = "high";
  smallCtx.drawImage(picture, 0, 0, width, height);
  if (!linesUp(cut.data, pixels(small).data)) return canvas;

  const full = blankCanvas(picture.width, picture.height);
  const fullCtx = context(full);
  fullCtx.imageSmoothingQuality = "high";
  fullCtx.drawImage(canvas, 0, 0, full.width, full.height);
  const out = pixels(full);
  const { data: own } = pixels(picture);
  // Edges keep the model's colours: the original's still hold the old background.
  for (let i = 0; i < out.data.length; i += 4) {
    if (out.data[i + 3] < 252) continue;
    out.data[i] = own[i];
    out.data[i + 1] = own[i + 1];
    out.data[i + 2] = own[i + 2];
  }
  fullCtx.putImageData(out, 0, 0);
  return full;
}
