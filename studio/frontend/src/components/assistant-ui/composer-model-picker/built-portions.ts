// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";

const PORTION = 40;
/** Built beyond the rows in sight. */
const MARGIN = 20;
export const portionOf = (index: number) => Math.floor(index / PORTION);

/** The portions of the list whose rows have their buttons. */
export const BuiltPortions = createContext<ReadonlySet<number>>(new Set());

/** `built` with every portion within `MARGIN` rows of the rows `from` to `to`. */
export function withRows(
  built: ReadonlySet<number>,
  from: number,
  to: number,
  rows: number,
): ReadonlySet<number> {
  const next = new Set(built);
  const last = portionOf(Math.min(rows - 1, to + MARGIN));
  for (let at = portionOf(Math.max(0, from - MARGIN)); at <= last; at++) {
    next.add(at);
  }
  return next.size === built.size ? built : next;
}
