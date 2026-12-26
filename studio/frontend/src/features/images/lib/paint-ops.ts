// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export interface PaintPoint {
  x: number;
  y: number;
}

export interface PaintRect extends PaintPoint {
  width: number;
  height: number;
}

export type PaintOp<Bitmap = unknown> =
  | { kind: "stroke"; erase: boolean; color: string; radius: number; points: PaintPoint[] }
  | { kind: "rect"; color: string; rect: PaintRect; line: number }
  | { kind: "bitmap"; bitmap: Bitmap; replace: boolean; empty: boolean; colors?: string[] }
  | { kind: "clear" };

export interface PaintHistory<Bitmap = unknown> {
  done: PaintOp<Bitmap>[];
  undone: PaintOp<Bitmap>[];
}

export function emptyHistory<Bitmap>(): PaintHistory<Bitmap> {
  return { done: [], undone: [] };
}

/** One click on another picture is not the end of the painting: coming back to the same one finds it again. */
export function paintForSource<M extends { image: string; history: PaintHistory }>(
  now: M | null,
  left: M | null,
  image: string | null,
): { now: M | null; left: M | null } {
  const kept = now?.history.done.length ? now : left;
  return { now: kept !== null && kept.image === image ? kept : null, left: kept };
}

export function pushOp<B>(history: PaintHistory<B>, op: PaintOp<B>): PaintHistory<B> {
  return { done: [...history.done, op], undone: [] };
}

export function undoOp<B>({ done, undone }: PaintHistory<B>): PaintHistory<B> {
  const last = done.at(-1);
  return last ? { done: done.slice(0, -1), undone: [...undone, last] } : { done, undone };
}

export function redoOp<B>({ done, undone }: PaintHistory<B>): PaintHistory<B> {
  const next = undone.at(-1);
  return next ? { done: [...done, next], undone: undone.slice(0, -1) } : { done, undone };
}

function lastIndex<T>(items: readonly T[], match: (item: T) => boolean): number {
  for (let i = items.length - 1; i >= 0; i--) if (match(items[i])) return i;
  return -1;
}

export function visibleOps<B>(done: readonly PaintOp<B>[]): PaintOp<B>[] {
  const from = lastIndex(done, (op) => op.kind === "clear" || (op.kind === "bitmap" && op.replace));
  return from < 0 ? [...done] : done.slice(done[from].kind === "clear" ? from + 1 : from);
}

export function paintState(done: readonly PaintOp[]): "blank" | "painted" | "check" {
  const ops = visibleOps(done);
  const adds = (op: PaintOp) =>
    op.kind === "rect" || (op.kind === "stroke" && !op.erase) || (op.kind === "bitmap" && !op.empty);
  const erased = lastIndex(ops, (op) => op.kind === "stroke" && op.erase);
  if (!ops.some(adds)) return "blank";
  return erased < 0 || ops.slice(erased + 1).some(adds) ? "painted" : "check";
}

export function paintColors(done: readonly PaintOp[]): string[] {
  const used = visibleOps(done).flatMap((op) => {
    if (op.kind === "bitmap") return op.colors ?? [];
    return op.kind === "rect" || (op.kind === "stroke" && !op.erase) ? [op.color] : [];
  });
  return [...new Set(used)];
}

export function colorsInLayer(layer: Uint8ClampedArray, palette: readonly string[]): string[] {
  const left = new Map(palette.map((hex) => [Number.parseInt(hex.slice(1), 16), hex]));
  const found: string[] = [];
  for (let i = 0; i < layer.length && left.size > 0; i += 4) {
    if (layer[i + 3] !== 255) continue;
    const rgb = (layer[i] << 16) | (layer[i + 1] << 8) | layer[i + 2];
    const hex = left.get(rgb);
    if (hex === undefined) continue;
    found.push(hex);
    left.delete(rgb);
  }
  return found;
}

export function draggedRect(a: PaintPoint, b: PaintPoint, width: number, height: number): PaintRect | null {
  const within = (value: number, top: number) => Math.min(top, Math.max(0, value));
  const left = within(Math.min(a.x, b.x), width);
  const top = within(Math.min(a.y, b.y), height);
  const rect = {
    x: left,
    y: top,
    width: within(Math.max(a.x, b.x), width) - left,
    height: within(Math.max(a.y, b.y), height) - top,
  };
  return rect.width >= 2 && rect.height >= 2 ? rect : null;
}

export function brushRadius(pct: number, width: number, height: number, thin: boolean): number {
  const base = Math.min(width, height) || 1024;
  return Math.max(thin ? 1.5 : 2, ((thin ? pct / 4 : pct) / 100) * base);
}
