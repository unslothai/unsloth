// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The origin port changes, so localStorage would re-notice.

import { authFetch } from "@/features/auth";

import { type IgpuCarveoutNoticeState, parseCarveoutNoticeState } from "../types";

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

export async function fetchCarveoutNotice(): Promise<IgpuCarveoutNoticeState | null> {
  try {
    const response = await authFetch("/api/settings/igpu-carveout-notice");
    if (!response.ok) return null;
    return parseCarveoutNoticeState(await response.json());
  } catch {
    return null;
  }
}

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
