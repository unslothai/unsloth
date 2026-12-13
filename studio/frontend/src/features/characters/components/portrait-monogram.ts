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

// Muted and deep enough for white text: terracotta, rose, teal, plum, indigo, amber, sage, graphite, ocean.
const ASSISTANT_COLORS = [
  "#c4573e",
  "#c0436b",
  "#237a77",
  "#7d4e9e",
  "#5157c9",
  "#a86c1d",
  "#4b7f55",
  "#4a5568",
  "#2f6aa8",
];

/** An assistant's tile color without a picture, stable per name. */
export function assistantColor(name: string): string {
  return ASSISTANT_COLORS[nameHash(name) % ASSISTANT_COLORS.length];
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
