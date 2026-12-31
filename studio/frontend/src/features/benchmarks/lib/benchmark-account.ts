// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, hasAuthToken } from "@/features/auth";
import {
  accountTransitionPending,
  browserAccountKey,
  BROWSER_ACCOUNT_FENCE_KEY,
  BROWSER_ACCOUNT_KEY,
  sameBrowserAccount,
} from "@/lib/account-transition";

// A peer can still deliver progress or pagehide after another tab starts signing in.
// Pin the owner for this page, including callbacks that outlive the Benchmarks route.
function currentOwner() {
  try {
    const marker = window.localStorage.getItem(BROWSER_ACCOUNT_KEY);
    const snapshot = { getItem: () => marker };
    return { key: browserAccountKey(snapshot), snapshot, marker };
  } catch {
    return null;
  }
}
let owner = currentOwner();

export function benchmarkAccountActive(): boolean {
  try {
    const current = currentOwner();
    if (!owner || !current || !hasAuthToken() || accountTransitionPending(true) ||
      window.localStorage.getItem(BROWSER_ACCOUNT_FENCE_KEY)) return false;
    if (current.key === owner.key) return true;
    // A legacy username may acquire its immutable ID without a page reload.
    // Bind to that ID, so a later account with the same name stays separate.
    if (owner.marker !== owner.key || !sameBrowserAccount(owner.marker, current.snapshot))
      return false;
    owner = current;
    return true;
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
    benchmarkAccountActive() ? window.localStorage.getItem(key + ":" + owner!.key) : null,
  setItem(key: string, value: string) {
    if (benchmarkAccountActive()) window.localStorage.setItem(key + ":" + owner!.key, value);
  },
  removeItem(key: string) {
    if (benchmarkAccountActive()) window.localStorage.removeItem(key + ":" + owner!.key);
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
