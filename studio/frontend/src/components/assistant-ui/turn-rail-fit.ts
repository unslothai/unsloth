// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const RAIL_INSET_PX = 48;
const RAIL_FADE_PX = 24;

/** Tallest rail around a centre with this much space above and below it. */
export function railMaxHeight(above: number, below: number): number {
  const half = Math.max(0, Math.min(above, below));
  // A fixed inset would leave no rail in a short panel, so there it takes a quarter.
  const inset = Math.min(RAIL_INSET_PX, half / 4);
  return Math.floor((half - inset) * 2);
}

/** Fade at a rail end with `hidden` px scrolled past it, short enough to keep a line readable in a short rail. */
export function railFade(hidden: number, railHeight: number): number {
  return Math.min(Math.max(hidden, 0), RAIL_FADE_PX, railHeight / 4);
}
