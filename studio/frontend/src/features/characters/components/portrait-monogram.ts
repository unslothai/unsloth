// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTitle } from "../prompt/speakers";

const HUES = [12, 28, 160, 190, 215, 250, 280, 330];

function nameHash(name: string): number {
  let hash = 0;
  for (const char of name) hash = (hash * 31 + (char.codePointAt(0) ?? 0)) >>> 0;
  return hash;
}

/** A stable hue per name, so an avatar-less character keeps its color everywhere. */
export function nameHue(name: string): number {
  return HUES[nameHash(name) % HUES.length];
}

// Peach, blush, lavender, periwinkle, sky, mint, sage, butter.
const PASTELS: readonly [string, string][] = [
  ["#ffe3d3", "#ffc2ad"],
  ["#ffe0ea", "#f7bcd6"],
  ["#ece4ff", "#cfc0ff"],
  ["#e2e8ff", "#bccbff"],
  ["#d9f0ff", "#aedaf7"],
  ["#d8f7eb", "#a9e6cf"],
  ["#e8f3dc", "#c4dfae"],
  ["#fff4cf", "#ffdf9a"],
];

/** An assistant's tile without a picture: a soft gradient, stable per name. */
export function assistantPastel(name: string): string {
  const [from, to] = PASTELS[nameHash(name) % PASTELS.length];
  return `linear-gradient(150deg, ${from}, ${to})`;
}

export function initials(name: string): string {
  // "Inspector Theo Lindqvist" is TL, not IL.
  const all = name.trim().split(/\s+/).filter(Boolean);
  const start = all.findIndex((word) => !isTitle(word));
  const words = start > 0 ? all.slice(start) : all;
  if (words.length === 0) return "?";
  const first = [...words[0]][0] ?? "";
  const second = words.length > 1 ? ([...words[words.length - 1]][0] ?? "") : "";
  return (first + second).toUpperCase();
}
