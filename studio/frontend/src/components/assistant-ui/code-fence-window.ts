// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type LineWindow = { first: number; last: number };

export const EMPTY_LINE_WINDOW: LineWindow = { first: -1, last: -1 };

export const WINDOW_CAP_LINES = 240;

// Keep in step with `REACH_MARGIN`.
export const OVERSCAN_VIEWPORTS = 1;

export const HYSTERESIS_VIEWPORTS = 0.5;

export type WindowGeometry = {
  lineCount: number;
  lineHeight: number;
  contentTop: number;
  viewportTop: number;
  viewportHeight: number;
  previous: LineWindow | null;
  cap?: number;
};

const clamp = (value: number, low: number, high: number): number =>
  value < low ? low : value > high ? high : value;

const visibleRange = (geometry: WindowGeometry): LineWindow => {
  const { lineCount, lineHeight, contentTop, viewportTop, viewportHeight } = geometry;
  const top = (viewportTop - contentTop) / lineHeight;
  const bottom = (viewportTop + viewportHeight - contentTop) / lineHeight;
  return {
    first: clamp(Math.floor(top), 0, lineCount - 1),
    last: clamp(Math.ceil(bottom) - 1, 0, lineCount - 1),
  };
};

export const selectLineWindow = (geometry: WindowGeometry): LineWindow | null => {
  const cap = geometry.cap ?? WINDOW_CAP_LINES;
  const { lineCount, lineHeight, viewportHeight } = geometry;
  if (lineCount <= cap) return null;
  if (!(lineHeight > 0) || !(viewportHeight > 0)) return null;
  if (!Number.isFinite(geometry.contentTop) || !Number.isFinite(geometry.viewportTop)) {
    return null;
  }

  const visible = visibleRange(geometry);
  const linesPerViewport = Math.ceil(viewportHeight / lineHeight);

  // Visible range, or every scroll moves it.
  const slack = Math.ceil(linesPerViewport * HYSTERESIS_VIEWPORTS);
  const previous = geometry.previous;
  if (
    previous !== null
    && previous !== EMPTY_LINE_WINDOW
    && previous.first <= Math.max(0, visible.first - slack)
    && previous.last >= Math.min(lineCount - 1, visible.last + slack)
  ) {
    return previous;
  }

  const overscan = linesPerViewport * OVERSCAN_VIEWPORTS;
  let first = clamp(visible.first - overscan, 0, lineCount - 1);
  let last = clamp(visible.last + overscan, 0, lineCount - 1);

  // The cap binds the window itself; shrink from the END so lines ahead outlive ones passed.
  if (last - first + 1 > cap) {
    last = first + cap - 1;
    if (last < visible.last) {
      last = clamp(visible.last, 0, lineCount - 1);
      first = Math.max(0, last - cap + 1);
    }
  }

  return { first, last };
};

export const lineIsWindowed = (window: LineWindow | null, index: number): boolean =>
  window === null || (index >= window.first && index <= window.last);

export type LinePin = { readonly index: number; readonly windowed: boolean };
export type LinePins = readonly LinePin[];

const pinOf = (pins: LinePins | null, index: number): boolean | undefined => {
  if (pins === null) return undefined;
  for (const pin of pins) if (pin.index === index) return pin.windowed;
  return undefined;
};

export const lineRendered = (
  window: LineWindow | null,
  pins: LinePins | null,
  index: number,
): boolean => pinOf(pins, index) ?? lineIsWindowed(window, index);

export const samePins = (a: LinePins | null, b: LinePins | null): boolean => {
  if (a === b) return true;
  if (a === null || b === null || a.length !== b.length) return false;
  return a.every((pin, at) => pin.index === b[at].index && pin.windowed === b[at].windowed);
};

export const pinBoundaryLines = (
  boundaries: readonly number[],
  window: LineWindow | null,
  previous: LinePins | null,
): LinePins | null => {
  const pins: LinePin[] = [];
  for (const index of [...new Set(boundaries)].sort((x, y) => x - y))
    pins.push({ index, windowed: pinOf(previous, index) ?? lineIsWindowed(window, index) });
  return pins.length === 0 ? null : pins;
};

type LineToken = { content: string };

export const isBlankLine = (line: readonly LineToken[]): boolean =>
  line.length === 0 || (line.length === 1 && line[0].content === "");

/** A source slice would gain a char: Shiki drops CR. */
export const plainLineText = (line: readonly LineToken[]): string => {
  let text = "";
  for (const token of line) text += token.content;
  return text;
};
