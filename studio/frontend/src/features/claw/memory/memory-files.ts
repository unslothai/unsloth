// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import type { TranslationKey } from "@/i18n";

const KEYS: Record<string, string> = {
  "USER.md": "user",
  "MEMORY.md": "memory",
  "IDENTITY.md": "identity",
  "SOUL.md": "soul",
  "AGENTS.md": "agents",
  "TOOLS.md": "tools",
  "HEARTBEAT.md": "heartbeat",
};

/** What the agent learns as it goes; the other files set how it behaves. */
export const LEARNED_FILES = ["USER.md", "MEMORY.md"];

/** Files that open with "Label: value" lines, shown as fields. */
export const FIELD_FILES = ["USER.md", "IDENTITY.md"];

const ORDER = Object.keys(KEYS);

/** Learned files first, and only the ones this window has words for. */
export function orderedMemoryFiles<T extends { name: string }>(files: T[]): T[] {
  return files
    .filter((file) => file.name in KEYS)
    .sort((a, b) => ORDER.indexOf(a.name) - ORDER.indexOf(b.name));
}

export const memoryTitleKey = (name: string) => `claw.memory.titles.${KEYS[name]}` as TranslationKey;
export const memoryDescriptionKey = (name: string) => `claw.memory.descriptions.${KEYS[name]}` as TranslationKey;
