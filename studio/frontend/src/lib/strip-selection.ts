// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface StripSelection {
  on: boolean;
  ids: ReadonlySet<string>;
  anchor: string | null;
}

export const NO_SELECTION: StripSelection = { on: false, ids: new Set(), anchor: null };

export function toggled(selection: StripSelection, id: string): StripSelection {
  const ids = new Set(selection.ids);
  if (!ids.delete(id)) ids.add(id);
  return { on: true, ids, anchor: id };
}

export function extended(
  selection: StripSelection,
  id: string,
  order: readonly string[],
  shown: string | null,
): StripSelection {
  const from = order.indexOf(selection.anchor ?? shown ?? id);
  const to = order.indexOf(id);
  if (from < 0 || to < 0) return toggled(selection, id);
  const between = order.slice(Math.min(from, to), Math.max(from, to) + 1);
  return { on: true, ids: new Set([...selection.ids, ...between]), anchor: order[from] };
}

export function kept(selection: StripSelection, order: readonly string[]): StripSelection {
  if (selection.ids.size === 0) return selection;
  const present = new Set(order);
  const ids = new Set([...selection.ids].filter((id) => present.has(id)));
  return ids.size === selection.ids.size ? selection : { ...selection, ids };
}

export function neighbour(order: readonly string[], current: string | null, delta: 1 | -1): string | null {
  const at = current === null ? -1 : order.indexOf(current);
  if (at < 0) return order[0] ?? null;
  return order[at + delta] ?? null;
}
