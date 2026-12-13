// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Which editor a remembered section belongs to; each keeps one small map, not one per card. */
export type SectionScope = "character" | "assistant";

const KEYS: Record<SectionScope, string> = {
  character: "unsloth_character_editor_sections",
  assistant: "unsloth_assistant_editor_sections",
};

function read(scope: SectionScope): Record<string, boolean> {
  try {
    const value: unknown = JSON.parse(window.localStorage.getItem(KEYS[scope]) ?? "{}");
    return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, boolean>) : {};
  } catch {
    return {};
  }
}

/** The open state the user last left this section in, or undefined if they never toggled it. */
export function rememberedSectionOpen(scope: SectionScope, id: string): boolean | undefined {
  const value = read(scope)[id];
  return typeof value === "boolean" ? value : undefined;
}

export function rememberSectionOpen(scope: SectionScope, id: string, open: boolean): void {
  try {
    window.localStorage.setItem(KEYS[scope], JSON.stringify({ ...read(scope), [id]: open }));
  } catch {
  }
}
