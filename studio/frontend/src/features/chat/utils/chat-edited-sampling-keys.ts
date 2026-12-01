// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const STORAGE_KEY = "unsloth_chat_edited_sampling_keys";

/** Sliders moved in each chat: its saved values cannot tell them from a writer's. Read fresh:
 *  another tab may have written since. */
function editedSamplingKeysByChat(): Record<string, unknown> {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}");
    return stored !== null && typeof stored === "object" && !Array.isArray(stored)
      ? (stored as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

export function chatEditedSamplingKeys(threadId: string): Set<string> {
  const keys = editedSamplingKeysByChat()[threadId];
  return new Set(Array.isArray(keys) ? keys.filter((key) => typeof key === "string") : []);
}

export function setChatEditedSamplingKeys(threadId: string, keys: ReadonlySet<string>): void {
  const byChat = editedSamplingKeysByChat();
  if (keys.size > 0) byChat[threadId] = [...keys];
  else if (threadId in byChat) delete byChat[threadId];
  else return;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(byChat));
  } catch {
    // Without storage the Think toggle compares values instead.
  }
}

/** A fork copies the chat's saved sampling, so it takes over which of those values were edits. */
export function copyChatEditedSamplingKeys(fromThreadId: string, toThreadId: string): void {
  setChatEditedSamplingKeys(toThreadId, chatEditedSamplingKeys(fromThreadId));
}
