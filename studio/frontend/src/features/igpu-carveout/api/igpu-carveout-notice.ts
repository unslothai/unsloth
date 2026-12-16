// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Dismissal lives on the backend: the origin port changes, so localStorage would re-notice.

import { authFetch } from "@/features/auth";

import { type IgpuCarveoutNoticeState, parseCarveoutNoticeState } from "../types";

/** Never throws or retries: a failure costs at most one repeat of the notice. */
export async function dismissCarveoutNotice(currentGb: number | null): Promise<boolean> {
  try {
    const response = await authFetch(
      "/api/settings/igpu-carveout-notice/dismiss",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ current_gb: currentGb }),
      },
      { retryNetworkErrors: false },
    );
    return response.ok;
  } catch {
    return false;
  }
}

/** null when unreadable, so Settings shows nothing rather than a guess. */
export async function fetchCarveoutNotice(): Promise<IgpuCarveoutNoticeState | null> {
  try {
    const response = await authFetch("/api/settings/igpu-carveout-notice");
    if (!response.ok) return null;
    return parseCarveoutNoticeState(await response.json());
  } catch {
    return null;
  }
}

/** Undoes "Don't show again". False on any failure, so the caller can say it did not take. */
export async function restoreCarveoutNotice(): Promise<boolean> {
  try {
    const response = await authFetch("/api/settings/igpu-carveout-notice/dismiss", {
      method: "DELETE",
    });
    return response.ok;
  } catch {
    return false;
  }
}
