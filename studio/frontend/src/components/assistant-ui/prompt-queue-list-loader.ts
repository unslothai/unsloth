// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PromptQueueList as QueueList } from "./prompt-queue-list";

let loadedList: typeof QueueList | null = null;
let loading: Promise<{ default: typeof QueueList }> | null = null;

/** The prompt queue list's code, loaded once (React.lazy's loader). */
export function loadPromptQueueList(): Promise<{ default: typeof QueueList }> {
  loading ??= import("./prompt-queue-list").then(
    (module) => {
      loadedList = module.PromptQueueList;
      return { default: module.PromptQueueList };
    },
    (error: unknown) => {
      loading = null;
      throw error;
    },
  );
  return loading;
}

/** The list once its code is here, to render without suspending; null before. */
export function loadedPromptQueueList(): typeof QueueList | null {
  return loadedList;
}

/**
 * Loads the list before its first use (called while a reply runs, when a prompt can be queued),
 * so the queue appears at its height at once: its loading row first moved the conversation twice.
 */
export function preloadPromptQueueList(): void {
  loadPromptQueueList().catch(() => undefined);
}
