// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { pause } from "@/components/file-viewer/file-text";
import { MAX_UPLOAD_IMAGE_SIDE, blobToDataUrl, fitWithinMaxSide } from "@/lib/image-fit";
import {
  type Box,
  ERASE_COLOR,
  ERASE_SPREAD,
  type KeyColor,
  type Pin,
  type Point,
  type Stroke,
  clearArea,
  cropBox,
  cutFlat,
  cutKey,
  grownArea,
  hasShape,
  inkLuma,
  isLoop,
  keepClear,
  lightInk,
  linesUp,
  patchIn,
  sideNotDrawn,
  FILL,
} from "./edit-geometry";

/** The server caps a picture sent to a model at 32 MB. */
const MAX_SENT_CHARS = 30 * 1024 * 1024;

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

async function loadSized(blob: Blob): Promise<HTMLImageElement> {
  const image = await loadPicture(await blobToDataUrl(blob));
  if (!image.naturalWidth || !image.naturalHeight)
    throw new Error("This picture has no size of its own, so it can't be edited.");
  return image;
}

function drawPart(image: HTMLImageElement, { left, top, width, height }: Box): HTMLCanvasElement {
  const size = fitWithinMaxSide(width, height, MAX_UPLOAD_IMAGE_SIDE) ?? { width, height };
  const canvas = blankCanvas(size.width, size.height);
  const ctx = context(canvas);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, left, top, width, height, 0, 0, size.width, size.height);
  return canvas;
}

export async function openPicture(blob: Blob): Promise<HTMLCanvasElement> {
  const image = await loadSized(blob);
  return drawPart(image, { left: 0, top: 0, width: image.naturalWidth, height: image.naturalHeight });
}

export async function croppedPicture(blob: Blob, ratio: number, center: Point): Promise<HTMLCanvasElement | null> {
  const image = await loadSized(blob);
  const { naturalWidth: width, naturalHeight: height } = image;
  return hasShape(width, height, ratio) ? null : drawPart(image, cropBox(width, height, ratio, center));
}

export const toBlob = (canvas: HTMLCanvasElement, type: string, quality = 0.92): Promise<Blob> =>
  new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("This browser could not save the picture."))), type, quality),
  );

/** The same bytes as `toDataURL`, which stops the page until a large picture is encoded. */
const encoded = async (canvas: HTMLCanvasElement, type: string, quality?: number): Promise<string> =>
  blobToDataUrl(await toBlob(canvas, type, quality));

export const toPng = (canvas: HTMLCanvasElement): Promise<string> => encoded(canvas, "image/png");

/** For a model: a very large picture goes lossy, as JPEG where the browser writes no WebP (Safari). */
export async function toDataUrl(canvas: HTMLCanvasElement): Promise<string> {
  const png = await toPng(canvas);
  if (png.length <= MAX_SENT_CHARS) return png;
  const webp = await encoded(canvas, "image/webp", 0.95);
  return webp.startsWith("data:image/webp") ? webp : encoded(onWhite(canvas), "image/jpeg", 0.95);
}

export async function originalUrl(blob: Blob, picture: HTMLCanvasElement): Promise<string> {
  const kept = /^image\/(png|jpeg|webp|gif|bmp)$/.test(blob.type) && blob.size < (MAX_SENT_CHARS * 3) / 4;
  return kept ? blobToDataUrl(blob) : toDataUrl(picture);
}

function resized(picture: HTMLCanvasElement | HTMLImageElement, to: { width: number; height: number }): HTMLCanvasElement {
  const canvas = blankCanvas(to.width, to.height);
  const ctx = context(canvas);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(picture, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function copyOf(picture: HTMLCanvasElement): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = blankCanvas(picture.width, picture.height);
  const ctx = context(canvas);
  ctx.drawImage(picture, 0, 0);
  return [canvas, ctx];
}

/** On black where that shows a light logo. */
export const flattened = (picture: HTMLCanvasElement): HTMLCanvasElement =>
  onBackdrop(picture, lightInk(pixelsOf(resized(picture, probeSize(picture)))) ? "#000" : "#fff");

/** A white logo; a light product photo still shows on white. */
export const vanishesOnWhite = (picture: HTMLCanvasElement | HTMLImageElement): boolean =>
  inkLuma(pixelsOf(resized(picture, probeSize(picture)))) > 235;

const probeSize = ({ width, height }: { width: number; height: number }) =>
  fitWithinMaxSide(width, height, 256) ?? { width, height };

export const onWhite = (picture: HTMLCanvasElement): HTMLCanvasElement => onBackdrop(picture, "#fff");

function onBackdrop(picture: HTMLCanvasElement, color: string): HTMLCanvasElement {
  const canvas = blankCanvas(picture.width, picture.height);
  const ctx = context(canvas);
  ctx.fillStyle = color;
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

export function clearedFrom(picture: HTMLCanvasElement, strokes: readonly Stroke[]): HTMLCanvasElement | null {
  if (!hasTransparency(picture)) return null;
  const canvas = blankCanvas(picture.width, picture.height);
  const own = pixels(picture);
  if (!clearArea(own.data, areaOf(picture, strokes, ERASE_SPREAD * 1.15), areaOf(picture, strokes, ERASE_SPREAD * 2))) return null;
  context(canvas).putImageData(own, 0, 0);
  return canvas;
}

export interface Finished {
  picture: HTMLCanvasElement;
  redrawn: boolean;
}

// The three last steps take seconds on a large picture: each pause lets the page answer in between.
export async function erasedFrom(
  picture: HTMLCanvasElement,
  edited: HTMLCanvasElement,
  strokes: readonly Stroke[],
): Promise<Finished> {
  const canvas = flattened(picture);
  const own = pixels(canvas);
  await pause();
  const made = pixelsOf(resized(edited, picture));
  await pause();
  const seen = pixelsOf(resized(resized(canvas, edited), picture));
  await pause();
  const cover = areaOf(picture, strokes, ERASE_SPREAD * 1.15);
  await pause();
  const ring = areaOf(picture, strokes, ERASE_SPREAD * 2);
  await pause();
  if (!patchIn(own.data, made, cover, ring, picture.width, seen)) return { picture: edited, redrawn: true };
  await pause();
  keepClear(own.data, pixelsOf(picture), cover);
  context(canvas).putImageData(own, 0, 0);
  return { picture: canvas, redrawn: false };
}

const grownScale = (box: Box): number => Math.min(1, MAX_UPLOAD_IMAGE_SIDE / Math.max(box.width, box.height));

export function grown(picture: HTMLCanvasElement, box: Box): HTMLCanvasElement {
  const scale = grownScale(box);
  const canvas = blankCanvas(Math.round(box.width * scale), Math.round(box.height * scale));
  const ctx = context(canvas);
  ctx.fillStyle = `rgb(${FILL} ${FILL} ${FILL})`;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(picture, box.left * scale, box.top * scale, picture.width * scale, picture.height * scale);
  return canvas;
}

export async function extendedFrom(
  picture: HTMLCanvasElement,
  edited: HTMLCanvasElement,
  box: Box,
): Promise<Finished | null> {
  const canvas = grown(flattened(picture), box);
  const { width, height } = canvas;
  const scale = grownScale(box);
  const [left, top] = [Math.round(box.left * scale), Math.round(box.top * scale)];
  const inner = {
    left,
    top,
    width: Math.min(width - left, Math.round(picture.width * scale)),
    height: Math.min(height - top, Math.round(picture.height * scale)),
  };
  const { cover, ring } = grownArea(width, height, inner);
  await pause();
  const own = pixels(canvas);
  await pause();
  const made = pixelsOf(resized(edited, canvas));
  if (sideNotDrawn(made, own.data, width, height, inner)) return null;
  await pause();
  const seen = pixelsOf(resized(resized(canvas, edited), canvas));
  await pause();
  if (!patchIn(own.data, made, cover, ring, width, seen)) return { picture: edited, redrawn: true };
  context(canvas).putImageData(own, 0, 0);
  return { picture: canvas, redrawn: false };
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

export async function cutKeyBackground(
  picture: HTMLCanvasElement,
  edited: HTMLCanvasElement,
  key: KeyColor,
): Promise<Finished | null> {
  const { width, height } = edited;
  const [canvas, ctx] = copyOf(edited);
  const cut = pixels(canvas);
  if (!cutKey(cut.data, width, height, key)) return null;
  ctx.putImageData(cut, 0, 0);
  await pause();

  const small = blankCanvas(width, height);
  const smallCtx = context(small);
  smallCtx.imageSmoothingQuality = "high";
  smallCtx.drawImage(picture, 0, 0, width, height);
  if (!linesUp(cut.data, pixels(small).data)) return { picture: canvas, redrawn: true };
  await pause();

  const full = blankCanvas(picture.width, picture.height);
  const fullCtx = context(full);
  fullCtx.imageSmoothingQuality = "high";
  fullCtx.drawImage(canvas, 0, 0, full.width, full.height);
  const out = pixels(full);
  await pause();
  const { data: own } = pixels(picture);
  // Edges keep the model's colours: the original's still hold the old background.
  for (let i = 0; i < out.data.length; i += 4) {
    if (out.data[i + 3] < 252) continue;
    out.data[i] = own[i];
    out.data[i + 1] = own[i + 1];
    out.data[i + 2] = own[i + 2];
  }
  fullCtx.putImageData(out, 0, 0);
  return { picture: full, redrawn: false };
}
