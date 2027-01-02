// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ClassValue, clsx } from "clsx";
import { extendTailwindMerge } from "tailwind-merge";

// Else twMerge drops text-ui-* as a color.
const isUiToken = (value: string) => /^ui-\d+(p5)?$/.test(value);

const twMerge = extendTailwindMerge({
  extend: {
    classGroups: {
      "font-size": [{ text: [isUiToken] }],
      leading: [{ leading: [isUiToken] }],
      h: [{ h: ["control"] }],
      size: [{ size: ["control"] }],
      "min-h": [{ "min-h": ["menu-row"] }],
    },
  },
});

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

// Whether `n` in `unit`s prints as 1000.0 at one decimal, so it belongs to the next unit.
const roundsToNextUnit = (n: number, unit: number): boolean =>
  Number((n / unit).toFixed(1)) >= 1000;

export function formatCompact(n: number): string {
  if (n >= 1_000_000_000 || roundsToNextUnit(n, 1_000_000)) {
    return `${(n / 1_000_000_000).toFixed(1)}B`;
  }
  if (n >= 1_000_000 || roundsToNextUnit(n, 1_000)) {
    return `${(n / 1_000_000).toFixed(1)}M`;
  }
  if (n >= 1_000) {
    return `${(n / 1_000).toFixed(1)}K`;
  }
  return String(n);
}
