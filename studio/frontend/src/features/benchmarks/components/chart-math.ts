// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Geometry shared by the Benchmarks charts. No React here, so the layout is unit tested.

/** Width of an exported chart. On screen a chart is drawn at its card's own width instead, so its
 * text stays the size it says. */
export const W = 1000;
/** Side margin of an exported chart, in line with its title. On screen the card pads it. */
export const EXPORT_PAD = 24;
export const TOP = 10;
export const AXIS_H = 48;
export const FOOT_LINE = 17;
export const FONT = "Inter Variable, ui-sans-serif, system-ui, sans-serif";
export const GROUP_H = 32;
/** The first heading starts this much higher: no rows above it to stand clear of. */
export const HEAD_LIFT = 14;
const BAR_FONT = 12.5;

/** SVG text never wraps: break long footer lines on their " · " joins, about 160 chars at 11px. */
const FOOT_CHARS = 160;
export function wrapFooter(lines: string[]): string[] {
  const out: string[] = [];
  for (const line of lines) {
    let cur = "";
    for (const part of line.split(" · ")) {
      const next = cur ? `${cur} · ${part}` : part;
      if (cur && next.length > FOOT_CHARS) {
        out.push(cur);
        cur = part;
      } else cur = next;
    }
    if (cur) out.push(cur);
  }
  return out;
}

export function niceMax(max: number): number {
  if (max <= 0) return 1;
  const base = 10 ** Math.floor(Math.log10(max));
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10])
    if (m * base >= max * 1.08) return m * base;
  return 10 * base;
}

export function ticks(max: number): number[] {
  return Array.from({ length: 6 }, (_, i) =>
    Number(((i * max) / 5).toFixed(6)),
  );
}

export function tickText(t: number): string {
  return Number.isInteger(t) ? String(t) : t.toFixed(1);
}

/** Every other tick once they would sit closer than their labels are wide. */
export function shownTicks(max: number, plotW: number): number[] {
  const all = ticks(max);
  return plotW / 5 < 44 ? all.filter((_, i) => i % 2 === 0) : all;
}

/** The label and value columns take what their text needs, so the bars get the rest. Labels give
 * way first: a clipped one still has its full name on hover. */
export function barColumns(
  width: number,
  labelW: number,
  valueW: number,
): { left: number; right: number } {
  const right = Math.ceil(valueW) + 20;
  const left = Math.min(Math.ceil(labelW) + 14, Math.round(width * 0.4));
  return { left: Math.max(left, 48), right: Math.min(right, Math.round(width * 0.4)) };
}

export function barPath(
  x0: number,
  x1: number,
  y: number,
  h: number,
  r: number,
): string {
  const rr = Math.min(r, Math.max(0, x1 - x0), h / 2);
  return `M${x0},${y} H${x1 - rr} a${rr},${rr} 0 0 1 ${rr},${rr} V${y + h - rr} a${rr},${rr} 0 0 1 -${rr},${rr} H${x0} Z`;
}

export function barDensity(count: number): {
  rowH: number;
  barH: number;
  fontSize: number;
} {
  return {
    rowH: count > 14 ? 26 : count > 9 ? 31 : 36,
    barH: count > 14 ? 15 : count > 9 ? 18 : 20,
    fontSize: count > 14 ? 12 : BAR_FONT,
  };
}

/** Too narrow for a label column: each name and value goes on a line above its bar instead. */
export const STACK_BELOW = 440;
const STACKED = { rowH: 42, barH: 10, fontSize: BAR_FONT };

export interface BarLayout {
  stacked: boolean;
  rowH: number;
  barH: number;
  /** From a row's top to its bar's. */
  barDy: number;
  fontSize: number;
  headTops: (number | null)[];
  rowTops: number[][];
  pendingTops: number[];
  bottom: number;
  plotH: number;
}

export function layoutBars(
  groups: { labelled: boolean; rows: number }[],
  pending: number,
  width = W,
): BarLayout {
  const count = groups.reduce((n, g) => n + g.rows, 0) + pending;
  const stacked = width < STACK_BELOW;
  const { rowH, barH, fontSize } = stacked ? STACKED : barDensity(count);
  let y = groups[0]?.labelled ? TOP - HEAD_LIFT : TOP;
  const headTops: (number | null)[] = [];
  const rowTops: number[][] = [];
  for (const g of groups) {
    headTops.push(g.labelled ? y : null);
    if (g.labelled) y += GROUP_H;
    rowTops.push(Array.from({ length: g.rows }, (_, i) => y + i * rowH));
    y += g.rows * rowH;
  }
  const pendingTops = Array.from({ length: pending }, (_, i) => y + i * rowH);
  const bottom = y + pending * rowH;
  return {
    stacked,
    rowH,
    barH,
    barDy: stacked ? 23 : (rowH - barH) / 2,
    fontSize,
    headTops,
    rowTops,
    pendingTops,
    bottom,
    plotH: bottom + AXIS_H,
  };
}

export function clampWhisker(
  low: number | null | undefined,
  high: number | null | undefined,
  max: number,
): [number, number] | null {
  if (low == null || high == null) return null;
  const lo = Math.min(max, Math.max(0, low));
  const hi = Math.min(max, Math.max(0, high));
  return hi > lo ? [lo, hi] : null;
}
