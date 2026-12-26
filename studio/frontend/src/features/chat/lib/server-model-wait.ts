// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Shared, or a mid-wait refresh ends it early.

import {
  disposableTimeoutSignal,
  pollSignal,
  type PollSignal,
} from "@/features/hub/lib/abort-signals";

let outstanding = 0;

export function serverModelWaitOutstanding(): boolean {
  return outstanding > 0;
}

export function beginServerModelWait(signal?: AbortSignal): () => void {
  outstanding += 1;
  let held = true;
  const release = () => {
    if (!held) return;
    held = false;
    outstanding -= 1;
    signal?.removeEventListener("abort", release);
  };
  signal?.addEventListener("abort", release, { once: true });
  return release;
}

export const STATUS_POLL_TIMEOUT_MS = 30_000;

export function statusPollSignal(parent?: AbortSignal): PollSignal {
  return parent
    ? pollSignal(parent, STATUS_POLL_TIMEOUT_MS)
    : disposableTimeoutSignal(STATUS_POLL_TIMEOUT_MS);
}
