// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export const COLOURS = [
  ["#ffe1b7", "#fd8962", "#7042d1"],
  ["#e0f7ff", "#56a5fa", "#2649b8"],
  ["#ffdae8", "#fc709b", "#6d36b3"],
  ["#e2fde0", "#4cbd95", "#255f75"],
  ["#fff7c4", "#f7b755", "#c74f38"],
  ["#e8eaff", "#7c8bf9", "#30398e"],
  ["#e7ecf5", "#8591a7", "#222837"],
  ["#ffe4d5", "#e6705c", "#672858"],
  ["#ebfffb", "#6dc1ce", "#3860a5"],
  ["#ffe2fb", "#af80fa", "#3f3490"],
  ["#f5ffd8", "#a5ca5b", "#337052"],
  ["#ffebdb", "#da9478", "#4e3344"],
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
