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

const TONE_CELLS = 128;
/** A larger difference is a thing that was moved or removed, not the model's tone. */
const TONE_FAR = 24;

const middle = (counts: Uint32Array, half: number): number => {
  let at = 0;
  for (let seen = counts[0]; seen < half; seen += counts[at]) at += 1;
  return at - 255;
};

/** How far the model's tones are off around the area, place by place, carried evenly across it. A model shifts the
 * colours of a sky by a few steps, and differently from side to side: one shift for all of it leaves an outline. */
function toneShift(
  seen: Uint8ClampedArray,
  made: Uint8ClampedArray,
  around: Uint32Array,
  width: number,
  height: number,
): (x: number, y: number, out: number[]) => void {
  const cell = Math.max(1, Math.ceil(Math.max(width, height) / TONE_CELLS));
  const [w, h] = [Math.ceil(width / cell), Math.ceil(height / cell)];
  const counts = [0, 1, 2].map(() => new Uint32Array(511));
  for (const i of around) for (let c = 0; c < 3; c++) counts[c][seen[i + c] - made[i + c] + 255] += 1;
  const usual = counts.map((count) => (around.length > 0 ? middle(count, around.length / 2) : 0));
  const sums = new Float32Array(w * h * 4);
  for (const i of around) {
    const [r, g, b] = [seen[i] - made[i], seen[i + 1] - made[i + 1], seen[i + 2] - made[i + 2]];
    if (Math.max(Math.abs(r - usual[0]), Math.abs(g - usual[1]), Math.abs(b - usual[2])) > TONE_FAR) continue;
    const pixel = i >> 2;
    const at = (Math.floor(Math.floor(pixel / width) / cell) * w + Math.floor((pixel % width) / cell)) * 4;
    sums[at] += r;
    sums[at + 1] += g;
    sums[at + 2] += b;
    sums[at + 3] += 1;
  }
  const least = (cell * cell) / 8;
  const grid = spread(sums, w, h, least, usual);
  return (x, y, out) => {
    const fx = clamp((x + 0.5) / cell - 0.5, 0, w - 1);
    const fy = clamp((y + 0.5) / cell - 0.5, 0, h - 1);
    const [left, top] = [Math.floor(fx), Math.floor(fy)];
    const [dx, dy] = [fx - left, fy - top];
    const at = (top * w + left) * 3;
    const right = left < w - 1 ? 3 : 0;
    const down = top < h - 1 ? w * 3 : 0;
    for (let c = 0; c < 3; c++) {
      const a = grid[at + c] * (1 - dx) + grid[at + right + c] * dx;
      out[c] = a * (1 - dy) + (grid[at + down + c] * (1 - dx) + grid[at + down + right + c] * dx) * dy;
    }
  };
}

/** Fills the cells nothing was measured in from their neighbours, coarse to fine. */
function spread(sums: Float32Array, w: number, h: number, least: number, usual: readonly number[]): Float32Array {
  const out = new Float32Array(w * h * 3);
  if (w === 1 && h === 1) {
    for (let c = 0; c < 3; c++) out[c] = sums[3] > 0 ? sums[c] / sums[3] : usual[c];
    return out;
  }
  const [cw, ch] = [Math.ceil(w / 2), Math.ceil(h / 2)];
  const coarse = new Float32Array(cw * ch * 4);
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i += 4) {
      const at = ((y >> 1) * cw + (x >> 1)) * 4;
      const share = sums[i + 3] > least ? least / sums[i + 3] : 1;
      for (let c = 0; c < 4; c++) coarse[at + c] += sums[i + c] * share;
    }
  }
  const below = spread(coarse, cw, ch, least, usual);
  const open: number[] = [];
  for (let at = 0; at < w * h; at++) {
    const x = at % w;
    const from = ((Math.floor(at / w) >> 1) * cw + (x >> 1)) * 3;
    const count = sums[at * 4 + 3];
    const sure = Math.min(1, count / least);
    if (sure < 1) open.push(at);
    for (let c = 0; c < 3; c++) out[at * 3 + c] = (count > 0 ? (sums[at * 4 + c] / count) * sure : 0) + below[from + c] * (1 - sure);
  }
  for (let round = 0; round < 24; round++) {
    for (const at of open) {
      const x = at % w;
      const next = [x > 0 ? at - 1 : at, x < w - 1 ? at + 1 : at, at >= w ? at - w : at, at < w * (h - 1) ? at + w : at];
      const sure = sums[at * 4 + 3] / least;
      for (let c = 0; c < 3; c++) {
        const mean = (out[next[0] * 3 + c] + out[next[1] * 3 + c] + out[next[2] * 3 + c] + out[next[3] * 3 + c]) / 4;
        out[at * 3 + c] = sure > 0 ? (sums[at * 4 + c] / sums[at * 4 + 3]) * sure + mean * (1 - sure) : mean;
      }
    }
  }
  return out;
}

/** `seen` is the picture as coarse as the model's: fine grain alone must not count as a difference. */
export function patchIn(
  own: Uint8ClampedArray,
  made: Uint8ClampedArray,
  cover: Uint8ClampedArray,
  ring: Uint8ClampedArray,
  width: number,
  seen = own,
): boolean {
  const isAround = ringAt(cover, ring);
  let count = 0;
  for (let i = 0; i < own.length; i += 4) if (isAround(i)) count += 1;
  const around = new Uint32Array(count);
  for (let i = 0, at = 0; i < own.length; i += 4) if (isAround(i)) around[at++] = i;
  const shift = [0, 0, 0];
  for (const i of around) for (let c = 0; c < 3; c++) shift[c] += (seen[i + c] - made[i + c]) / count;
  let off = 0;
  for (const i of around) for (let c = 0; c < 3; c++) off += Math.abs(seen[i + c] - made[i + c] - shift[c]) / 3;
  if (count > 0 && off / count > 26) return false;
  const shiftAt = toneShift(seen, made, around, width, own.length / 4 / width);
  for (let i = 0; i < own.length; i += 4) {
    const share = cover[i + 3] / 255;
    if (share === 0) continue;
    shiftAt((i >> 2) % width, Math.floor((i >> 2) / width), shift);
    for (let c = 0; c < 3; c++) own[i + c] += (made[i + c] + shift[c] - own[i + c]) * share;
  }
  return true;
}

/** What is new around a picture that got a larger canvas, and the band inside its edges to match the tones by. The
 * first pixels inside run over into the new part, so that no line stands where the two meet. */
export function grownArea(
  width: number,
  height: number,
  inner: Box,
): { cover: Uint8ClampedArray; ring: Uint8ClampedArray } {
  const cover = new Uint8ClampedArray(width * height * 4);
  const ring = new Uint8ClampedArray(width * height * 4);
  const short = Math.min(inner.width, inner.height);
  const soft = Math.max(2, Math.round(short * 0.01));
  const band = soft + Math.max(4, Math.round(short * 0.06));
  const [right, bottom] = [inner.left + inner.width, inner.top + inner.height];
  const stride = width * 4;
  let previous = -1;
  for (let y = 0; y < height; y++) {
    const dy = clamp(
      Math.min(inner.top > 0 ? y - inner.top + 1 : Infinity, bottom < height ? bottom - y : Infinity),
      0, band + 1,
    );
    const start = y * stride;
    if (dy === previous) {
      cover.copyWithin(start, start - stride, start);
      ring.copyWithin(start, start - stride, start);
      continue;
    }
    previous = dy;
    for (let x = 0, i = start + 3; x < width; x++, i += 4) {
      const inside = Math.min(dy, inner.left > 0 ? x - inner.left + 1 : Infinity, right < width ? right - x : Infinity);
      cover[i] = inside <= 0 ? 255 : inside > soft ? 0 : Math.round(255 * (1 - inside / (soft + 1)));
      ring[i] = inside > 0 && inside <= band ? 255 : 0;
    }
  }
  return { cover, ring };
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

export const FILL = 128;
const FILL_NEAR = 12;
const LEFT_OVER = 0.6;
const PLAIN = 0.5;

const fillShare = (data: Uint8ClampedArray, width: number, { left, top, width: w, height: h }: Box): number => {
  let filled = 0;
  for (let y = top; y < top + h; y++) {
    for (let i = (y * width + left) * 4, end = i + w * 4; i < end; i += 4) {
      if (Math.max(Math.abs(data[i] - FILL), Math.abs(data[i + 1] - FILL), Math.abs(data[i + 2] - FILL)) <= FILL_NEAR) filled += 1;
    }
  }
  return w * h > 0 ? filled / (w * h) : 0;
};

/** The model handed a new side back in the fill colour. Not so where the picture itself is that gray at this side. */
export function sideNotDrawn(
  made: Uint8ClampedArray,
  own: Uint8ClampedArray,
  width: number,
  height: number,
  inner: Box,
): boolean {
  const right = inner.left + inner.width;
  const bottom = inner.top + inner.height;
  const [bw, bh] = [Math.max(1, Math.round(inner.width / 12)), Math.max(1, Math.round(inner.height / 12))];
  const sides: [Box, Box][] = [
    [{ left: 0, top: 0, width: inner.left, height }, { ...inner, width: bw }],
    [{ left: right, top: 0, width: width - right, height }, { ...inner, left: right - bw, width: bw }],
    [{ left: 0, top: 0, width, height: inner.top }, { ...inner, height: bh }],
    [{ left: 0, top: bottom, width, height: height - bottom }, { ...inner, top: bottom - bh, height: bh }],
  ];
  return sides.some(([side, next]) => fillShare(made, width, side) > LEFT_OVER && fillShare(own, width, next) < PLAIN);
}

export function extendPrompt(): string {
  return "Fill the flat gray areas along the edges by continuing the scene naturally into them, with no visible seam, border or frame. Leave no gray areas. Keep the original part of the picture exactly the same.";
}
