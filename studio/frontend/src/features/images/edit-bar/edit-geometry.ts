// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface Point {
  x: number;
  y: number;
}

export interface Stroke {
  color: string;
  width: number;
  points: Point[];
}

export interface Pin {
  id: number;
  at: Point;
  text: string;
}

export interface Box {
  left: number;
  top: number;
  width: number;
  height: number;
}

export const SHAPES = [
  { id: "1:1", ratio: 1 },
  { id: "4:3", ratio: 4 / 3 },
  { id: "3:4", ratio: 3 / 4 },
  { id: "3:2", ratio: 3 / 2 },
  { id: "2:3", ratio: 2 / 3 },
  { id: "16:9", ratio: 16 / 9 },
  { id: "9:16", ratio: 9 / 16 },
] as const;
export type ShapeId = (typeof SHAPES)[number]["id"];

export const shapeRatio = (id: ShapeId): number => SHAPES.find((shape) => shape.id === id)?.ratio ?? 1;

export function hasShape(width: number, height: number, ratio: number): boolean {
  return Math.abs(width - height * ratio) <= 1 || Math.abs(height - width / ratio) <= 1;
}

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

export function cropBox(width: number, height: number, ratio: number, center: Point): Box {
  const wide = width / height > ratio;
  const w = wide ? Math.max(1, Math.round(height * ratio)) : width;
  const h = wide ? height : Math.max(1, Math.round(width / ratio));
  return {
    left: clamp(Math.round(center.x * width - w / 2), 0, width - w),
    top: clamp(Math.round(center.y * height - h / 2), 0, height - h),
    width: w,
    height: h,
  };
}

export function grownBox(width: number, height: number, ratio: number): Box {
  const wide = width / height > ratio;
  const w = wide ? width : Math.max(width, Math.round(height * ratio));
  const h = wide ? Math.max(height, Math.round(width / ratio)) : height;
  return { left: Math.round((w - width) / 2), top: Math.round((h - height) / 2), width: w, height: h };
}

type Rgb = readonly [number, number, number];

export const KEY_COLORS = [
  { name: "green (#00FF00)", rgb: [0, 255, 0] as Rgb, strength: (r: number, g: number, b: number) => g - Math.max(r, b) },
  { name: "magenta (#FF00FF)", rgb: [255, 0, 255] as Rgb, strength: (r: number, g: number, b: number) => Math.min(r, b) - g },
  { name: "blue (#0000FF)", rgb: [0, 0, 255] as Rgb, strength: (r: number, g: number, b: number) => b - Math.max(r, g) },
] as const;
export type KeyColor = (typeof KEY_COLORS)[number];

export function keyColorFor(data: Uint8ClampedArray): KeyColor {
  const held = KEY_COLORS.map(() => 0);
  const step = Math.max(1, Math.floor(data.length / 4 / 20_000)) * 4;
  for (let i = 0; i < data.length; i += step) {
    for (const [at, key] of KEY_COLORS.entries()) {
      held[at] += Math.max(0, key.strength(data[i], data[i + 1], data[i + 2]));
    }
  }
  return KEY_COLORS[held.indexOf(Math.min(...held))];
}

function borderIndexes(width: number, height: number): number[] {
  const out: number[] = [];
  for (let x = 0; x < width; x++) out.push(x, (height - 1) * width + x);
  for (let y = 1; y < height - 1; y++) out.push(y * width, y * width + width - 1);
  return out;
}

const median = (values: number[]): number => values.sort((a, b) => a - b)[values.length >> 1] ?? 0;

export function cutKey(data: Uint8ClampedArray, width: number, height: number, key: KeyColor): boolean {
  const border = borderIndexes(width, height).map((at) =>
    key.strength(data[at * 4], data[at * 4 + 1], data[at * 4 + 2]),
  );
  const backdrop = border.filter((strength) => strength > 60);
  if (backdrop.length < border.length * 0.15) return false;
  const full = median(backdrop);
  const [kr, kg, kb] = key.rgb;
  for (let i = 0; i < data.length; i += 4) {
    const strength = key.strength(data[i], data[i + 1], data[i + 2]);
    if (strength <= 0) continue;
    const cover = 1 - clamp((strength / full - 0.1) / 0.75, 0, 1);
    if (cover === 1) continue;
    if (kr) data[i] -= strength;
    if (kg) data[i + 1] -= strength;
    if (kb) data[i + 2] -= strength;
    data[i + 3] = Math.round(data[i + 3] * cover);
  }
  return true;
}

const FLAT_NEAR = 14;
const FLAT_FAR = 64;

export function cutFlat(data: Uint8ClampedArray, width: number, height: number): boolean {
  const border = borderIndexes(width, height);
  const channel = (offset: number) => median(border.map((at) => data[at * 4 + offset]));
  const [r, g, b] = [channel(0), channel(1), channel(2)];
  const away = (at: number) =>
    Math.max(Math.abs(data[at * 4] - r), Math.abs(data[at * 4 + 1] - g), Math.abs(data[at * 4 + 2] - b));
  if (border.filter((at) => away(at) <= FLAT_NEAR).length < border.length * 0.94) return false;
  const seen = new Uint8Array(width * height);
  const queue: number[] = [];
  const visit = (at: number) => {
    if (seen[at] || away(at) >= FLAT_FAR) return;
    seen[at] = 1;
    queue.push(at);
  };
  border.forEach(visit);
  while (queue.length > 0) {
    const at = queue.pop() as number;
    const i = at * 4;
    const distance = away(at);
    if (distance <= FLAT_NEAR) {
      const x = at % width;
      if (x > 0) visit(at - 1);
      if (x < width - 1) visit(at + 1);
      if (at >= width) visit(at - width);
      if (at < width * (height - 1)) visit(at + width);
      data[i + 3] = 0;
      continue;
    }
    const cover = (distance - FLAT_NEAR) / (FLAT_FAR - FLAT_NEAR);
    data[i] = (data[i] - r * (1 - cover)) / cover;
    data[i + 1] = (data[i + 1] - g * (1 - cover)) / cover;
    data[i + 2] = (data[i + 2] - b * (1 - cover)) / cover;
    data[i + 3] = Math.round(data[i + 3] * cover);
  }
  return true;
}

export function linesUp(edited: Uint8ClampedArray, original: Uint8ClampedArray): boolean {
  let total = 0;
  let count = 0;
  for (let i = 0; i < edited.length; i += 4) {
    if (edited[i + 3] < 250) continue;
    total +=
      Math.abs(edited[i] - original[i]) +
      Math.abs(edited[i + 1] - original[i + 1]) +
      Math.abs(edited[i + 2] - original[i + 2]);
    count += 3;
  }
  return count > 0 && total / count < 14;
}

const ringAt = (cover: Uint8ClampedArray, ring: Uint8ClampedArray) => (i: number) => ring[i + 3] > 200 && cover[i + 3] === 0;

/** Cuts the area out when what lies around it is mostly clear: a model could only fill it with a solid patch. */
export function clearArea(data: Uint8ClampedArray, cover: Uint8ClampedArray, ring: Uint8ClampedArray): boolean {
  const around = ringAt(cover, ring);
  let alpha = 0;
  let count = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (!around(i)) continue;
    alpha += data[i + 3];
    count += 1;
  }
  if (count === 0 || alpha / count >= 128) return false;
  for (let i = 3; i < data.length; i += 4) data[i] = Math.round(data[i] * (1 - cover[i] / 255));
  return true;
}

/** `seen` is the picture as coarse as the model's: fine grain alone must not count as a difference. */
export function patchIn(
  own: Uint8ClampedArray,
  made: Uint8ClampedArray,
  cover: Uint8ClampedArray,
  ring: Uint8ClampedArray,
  seen = own,
): boolean {
  const shift = [0, 0, 0];
  let count = 0;
  const around = ringAt(cover, ring);
  for (let i = 0; i < own.length; i += 4) {
    if (!around(i)) continue;
    for (let c = 0; c < 3; c++) shift[c] += seen[i + c] - made[i + c];
    count += 1;
  }
  if (count > 0) for (let c = 0; c < 3; c++) shift[c] /= count;
  let off = 0;
  for (let i = 0; count > 0 && i < own.length; i += 4) {
    if (around(i)) for (let c = 0; c < 3; c++) off += Math.abs(seen[i + c] - made[i + c] - shift[c]) / 3;
  }
  if (count > 0 && off / count > 26) return false;
  for (let i = 0; i < own.length; i += 4) {
    const share = cover[i + 3] / 255;
    if (share === 0) continue;
    for (let c = 0; c < 3; c++) own[i + c] += (made[i + c] + shift[c] - own[i + c]) * share;
  }
  return true;
}

export function keepClear(patched: Uint8ClampedArray, source: Uint8ClampedArray, cover: Uint8ClampedArray): void {
  for (let i = 0; i < source.length; i += 4) {
    if (source[i + 3] === 255) continue;
    if (cover[i + 3] === 0) for (let c = 0; c < 3; c++) patched[i + c] = source[i + c];
    patched[i + 3] = source[i + 3];
  }
}

const KEEP = "Keep everything else in the picture exactly the same.";

export function describePrompt(text: string, marks: { drawn: boolean; pins: readonly Pin[] }): string {
  const notes = marks.pins.filter((pin) => pin.text.trim());
  const asked = [
    text.trim(),
    ...notes.map((pin) => (notes.length + (text.trim() ? 1 : 0) > 1 ? `At pin ${pin.id}: ${pin.text.trim()}` : pin.text.trim())),
  ].filter(Boolean);
  if (!marks.drawn && notes.length === 0) return asked.join("\n");
  const shown = [
    marks.drawn && "The hand-drawn marks show where to make the change.",
    notes.length > 0 && "Each numbered pin points at the spot its note is about.",
  ].filter(Boolean);
  return `${asked.join("\n")}\n\n${shown.join(" ")} They are notes, not part of the picture: leave them out. ${KEEP}`;
}

export const ERASE_COLOR = "#ff2020";
/** Gaps between strokes make the model draw the thing back. */
export const ERASE_SPREAD = 1.3;

export function isLoop({ points }: Stroke): boolean {
  let length = 0;
  for (let i = 1; i < points.length; i++) length += Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
  const [first, last] = [points[0], points[points.length - 1]];
  return length > 0.25 && Math.hypot(last.x - first.x, last.y - first.y) < length * 0.15;
}

export function erasePrompt(key: KeyColor): string {
  const color = key.name.split(" ")[0];
  return `Fill the flat ${color} areas with the background that would be there, continuing the surrounding scene naturally. Whatever was there is gone: do not draw it again, and add nothing new. Leave no ${color}. Keep the rest of the picture exactly the same.`;
}

export function cutoutPrompt(key: KeyColor): string {
  return `Replace the whole background with one flat, solid, pure ${key.name} color. Keep the main subject exactly as it is, with no shadow, outline or glow on the background.`;
}

export function extendPrompt(): string {
  return "Fill the flat gray areas along the edges by continuing the scene naturally into them, with no visible seam, border or frame. Leave no gray areas. Keep the original part of the picture exactly the same.";
}
