// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, hasAuthToken } from "@/features/auth";
import {
  accountTransitionPending,
  browserAccountKey,
  BROWSER_ACCOUNT_FENCE_KEY,
} from "@/lib/account-transition";

// A peer can still deliver progress or pagehide after another tab starts signing in.
// Pin the owner for this page, including callbacks that outlive the Benchmarks route.
function currentOwner(): string | null {
  try {
    return browserAccountKey();
  } catch {
    return null;
  }
}
const owner = currentOwner();

export function benchmarkAccountActive(): boolean {
  try {
    return owner !== null && !accountTransitionPending() && hasAuthToken() &&
      !window.localStorage.getItem(BROWSER_ACCOUNT_FENCE_KEY) && currentOwner() === owner;
  } catch {
    return false;
  }
}

export function requireBenchmarkAccount(): void {
  if (!benchmarkAccountActive()) throw new Error("The benchmark account changed.");
}

// Never hydrate the old unscoped key. During the purge before the fence, the old
// marker can still be visible, so a late write must only ever target the old key.
export const benchmarkStorage = {
  getItem: (key: string) =>
    benchmarkAccountActive() ? window.localStorage.getItem(key + ":" + owner) : null,
  setItem(key: string, value: string) {
    if (benchmarkAccountActive()) window.localStorage.setItem(key + ":" + owner, value);
  },
  removeItem(key: string) {
    if (benchmarkAccountActive()) window.localStorage.removeItem(key + ":" + owner);
  },
};

export const benchmarkFetch: typeof authFetch = async (input, init, options) => {
  requireBenchmarkAccount();
  const response = await authFetch(input, init, {
    ...options,
    beforeRetry() {
      requireBenchmarkAccount();
      options?.beforeRetry?.();
    },
  });
  requireBenchmarkAccount();
  return response;
};
