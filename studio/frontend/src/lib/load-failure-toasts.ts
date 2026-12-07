// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

// Sonner keeps counting behind another window, so the 5 s default expired unread (#21169).
export const LOAD_FAILURE_TOAST_DURATION = 30_000;

const shown = new Set<string | number>();

export function trackLoadFailureToast<T extends string | number>(id: T): T {
  shown.add(id);
  return id;
}

// A model that loads makes earlier load failures stale.
export function dismissLoadFailureToasts(): void {
  for (const id of shown) {
    toast.dismiss(id);
  }
  shown.clear();
}
