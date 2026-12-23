// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Optional accent colours for projects/folders (#23321). Values are plain
// #rrggbb hex (validated again server-side); unset renders the neutral row.

export const PROJECT_COLORS = [
  "#e5484d",
  "#f76b15",
  "#ffb224",
  "#46a758",
  "#0090ff",
  "#8e4ec6",
  "#e93d82",
  "#12a594",
] as const;

export type ProjectColor = (typeof PROJECT_COLORS)[number];

const HEX6 = /^#[0-9a-fA-F]{6}$/;

export function isProjectColor(value: unknown): value is string {
  return typeof value === "string" && HEX6.test(value);
}

/** Normalise user/storage input to a lowercase hex accent, or null for none. */
export function normalizeProjectColor(value: unknown): string | null {
  return isProjectColor(value) ? value.toLowerCase() : null;
}
