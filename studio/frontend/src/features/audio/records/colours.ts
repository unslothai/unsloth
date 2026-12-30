// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export const COLOURS = [
  ["#ffd08a", "#fd8962", "#f7668c", "#b86ada"],
  ["#a9ecf5", "#56a5fa", "#7a86f8", "#b48af5"],
  ["#ffb79a", "#fc709b", "#d672dc", "#8f7df5"],
  ["#c9ec8e", "#4cbd95", "#3fb0c9", "#5a93ee"],
  ["#fbe583", "#f7b755", "#fa8a62", "#f0698a"],
  ["#8fd6fb", "#7c8bf9", "#a77ef4", "#e486dc"],
  ["#d3e0e8", "#8591a7", "#7fa3a6", "#8f8bb8"],
  ["#ffb877", "#e6705c", "#d9608f", "#8f66cf"],
  ["#b5f0c8", "#6dc1ce", "#5f9fee", "#8689f2"],
  ["#ffb3cf", "#af80fa", "#7f8ffa", "#6cc3f3"],
  ["#f3e57f", "#a5ca5b", "#52bd86", "#3fb0b5"],
  ["#fbd7a4", "#da9478", "#cf7d95", "#a27cba"],
] as const;

export const SPEAKER_COLORS = [
  "#c8401f",
  "#1d5fb4",
  "#1c8a5c",
  "#8a4bc9",
  "#c07a00",
  "#c2357f",
  "#2a8a96",
  "#5b6270",
] as const;

export const speakerColour = (at: number) =>
  `color-mix(in oklab, ${SPEAKER_COLORS[at % SPEAKER_COLORS.length]} 66%, var(--foreground))`;

export function hashOf(text: string): number {
  let hash = 2166136261;
  for (let i = 0; i < text.length; i += 1)
    hash = Math.imul(hash ^ text.charCodeAt(i), 16777619);
  return hash >>> 0;
}

// The hash gives these two, close together in the voice list, the same colours.
const PICKED = new Map([["Anna", 4], ["Bill Boerst", 8]]);

export const colourFor = (name: string): number =>
  PICKED.get(name) ?? hashOf(name) % COLOURS.length;
