// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const RAIL_PAGE = 20;

export interface RailWindow {
  from: number;
  to: number;
}

export function windowAround(at: number, total: number): RailWindow {
  const from = Math.max(0, Math.min(at - RAIL_PAGE / 2, total - RAIL_PAGE));
  return { from, to: Math.min(total, from + RAIL_PAGE) };
}

export function windowHolding(window: RailWindow, at: number, total: number): RailWindow {
  const to = Math.min(window.to, total);
  if (window.from < to && at < to && (at < 0 || at >= window.from)) return to === window.to ? window : { ...window, to };
  return windowAround(Math.max(0, at), total);
}

export function widened(window: RailWindow, end: "before" | "after", total: number): RailWindow {
  return end === "before"
    ? { from: Math.max(0, window.from - RAIL_PAGE), to: window.to }
    : { from: window.from, to: Math.min(total, window.to + RAIL_PAGE) };
}
