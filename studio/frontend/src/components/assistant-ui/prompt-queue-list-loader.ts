// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PromptQueueList as QueueList } from "./prompt-queue-list";

let loadedList: typeof QueueList | null = null;
let loading: Promise<{ default: typeof QueueList }> | null = null;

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

export function loadedPromptQueueList(): typeof QueueList | null {
  return loadedList;
}

export function preloadPromptQueueList(): void {
  loadPromptQueueList().catch(() => undefined);
}
