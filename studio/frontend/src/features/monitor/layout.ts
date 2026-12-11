// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

/** Columns a card spans on the widest (four column) grid. */
export type WidgetSpan = 1 | 2 | 3 | 4;
export type WidgetSize = { span?: WidgetSpan; height?: number };

export const MIN_SPAN: WidgetSpan = 1;
export const MAX_SPAN: WidgetSpan = 4;

export function clampSpan(value: number): WidgetSpan {
  return Math.max(
    MIN_SPAN,
    Math.min(MAX_SPAN, Math.round(value)),
  ) as WidgetSpan;
}

/** Unknown cards (a new GPU, Detailed-only cards) land after their default predecessor. */
export function arrangeWidgets(
  defaults: readonly string[],
  saved: readonly string[],
): string[] {
  const present = new Set(defaults);
  const result = [...new Set(saved)].filter((id) => present.has(id));
  const placed = new Set(result);
  defaults.forEach((id, index) => {
    if (placed.has(id)) {
      return;
    }
    let at = 0;
    for (let back = index - 1; back >= 0; back--) {
      const found = result.indexOf(defaults[back]);
      if (found >= 0) {
        at = found + 1;
        break;
      }
    }
    result.splice(at, 0, id);
    placed.add(id);
  });
  return result;
}

export function moveWidget(
  order: readonly string[],
  id: string,
  target: string,
): string[] {
  const from = order.indexOf(id);
  const to = order.indexOf(target);
  if (from < 0 || to < 0 || from === to) {
    return [...order];
  }
  const next = [...order];
  next.splice(from, 1);
  next.splice(to, 0, id);
  return next;
}

/** Cards this view does not show stay after the saved card they followed, not at the end. */
export function mergeOrder(
  saved: readonly string[],
  arranged: readonly string[],
): string[] {
  const shown = new Set(arranged);
  const result = [...arranged];
  let at = 0;
  for (const id of new Set(saved)) {
    if (shown.has(id)) {
      at = result.indexOf(id) + 1;
    } else {
      result.splice(at, 0, id);
      at += 1;
    }
  }
  return result;
}

type MonitorLayoutState = {
  order: string[];
  hidden: string[];
  sizes: Record<string, WidgetSize>;
  setOrder: (order: string[]) => void;
  setSize: (id: string, size: WidgetSize | null) => void;
  setHidden: (id: string, hidden: boolean) => void;
  reset: () => void;
};

export const useMonitorLayoutStore = create<MonitorLayoutState>()(
  persist(
    (set) => ({
      order: [],
      hidden: [],
      sizes: {},
      setOrder: (order) => set({ order }),
      setSize: (id, size) =>
        set((state) => {
          const sizes = { ...state.sizes };
          if (size && (size.span != null || size.height != null)) {
            sizes[id] = size;
          } else {
            delete sizes[id];
          }
          return { sizes };
        }),
      setHidden: (id, hidden) =>
        set((state) => ({
          hidden: hidden
            ? [...new Set([...state.hidden, id])]
            : state.hidden.filter((other) => other !== id),
        })),
      reset: () => set({ order: [], hidden: [], sizes: {} }),
    }),
    { name: "unsloth_monitor_layout", version: 1 },
  ),
);
