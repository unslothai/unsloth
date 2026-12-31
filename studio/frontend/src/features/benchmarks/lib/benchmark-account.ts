// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, hasAuthToken } from "@/features/auth";
import {
  accountTransitionPending,
  browserAccountKey,
  continuesBrowserAccount,
  BROWSER_ACCOUNT_KEY,
  BROWSER_ACCOUNT_FENCE_KEY,
} from "@/lib/account-transition";

// A peer can still deliver progress or pagehide after another tab starts signing in.
// Pin the owner for this page, including callbacks that outlive the Benchmarks route.
function marker(): string | null | undefined {
  try {
    return window.localStorage.getItem(BROWSER_ACCOUNT_KEY);
  } catch {
    return undefined;
  }
}
let owner = marker();

function activeOwner(): string | null {
  try {
    if (owner === undefined || accountTransitionPending(true) || !hasAuthToken() ||
      window.localStorage.getItem(BROWSER_ACCOUNT_FENCE_KEY)) return null;
    const current = marker();
    if (current === undefined || !continuesBrowserAccount(owner, current)) return null;
    // Pin the upgraded ID and use that same read for storage, even if a peer is signing in.
    owner = current;
    return browserAccountKey({ getItem: () => current });
  } catch {
    return null;
  }
}

export function benchmarkAccountActive(): boolean {
  return activeOwner() !== null;
}

export function requireBenchmarkAccount(): void {
  if (!benchmarkAccountActive()) throw new Error("The benchmark account changed.");
}

// Never hydrate the old unscoped key. During the purge before the fence, the old
// marker can still be visible, so a late write must only ever target the old key.
export const benchmarkStorage = {
  getItem(key: string) {
    const id = activeOwner();
    return id === null ? null : window.localStorage.getItem(key + ":" + id);
  },
  setItem(key: string, value: string) {
    const id = activeOwner();
    if (id !== null) window.localStorage.setItem(key + ":" + id, value);
  },
  removeItem(key: string) {
    const id = activeOwner();
    if (id !== null) window.localStorage.removeItem(key + ":" + id);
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
