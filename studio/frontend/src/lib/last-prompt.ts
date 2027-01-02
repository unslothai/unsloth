// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Account switch clears it
const PREFIX = "unsloth_last_prompt:";

export function readLastPrompt(key: string, neverSaved = ""): string {
  try {
    return localStorage.getItem(PREFIX + key) ?? neverSaved;
  } catch {
    return neverSaved;
  }
}

export function saveLastPrompt(key: string, prompt: string): void {
  try {
    localStorage.setItem(PREFIX + key, prompt);
  } catch {
    // ok
  }
}
