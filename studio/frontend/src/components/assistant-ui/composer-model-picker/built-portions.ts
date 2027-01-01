// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";

const PORTION = 40;
const MARGIN = 20;
export const portionOf = (index: number) => Math.floor(index / PORTION);

export const BuiltPortions = createContext<ReadonlySet<number>>(new Set());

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
