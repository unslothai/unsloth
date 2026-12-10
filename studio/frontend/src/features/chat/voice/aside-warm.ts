// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A second warm-up for the same voice joins the running one: two at once synthesized every aside twice.
export function createWarmJoin(): (
  key: string,
  warm: () => Promise<void>,
) => Promise<void> {
  let running: { key: string; promise: Promise<void> } | null = null;
  return (key, warm) => {
    if (running?.key === key) return running.promise;
    const entry: { key: string; promise: Promise<void> } = {
      key,
      promise: warm().finally(() => {
        if (running === entry) running = null;
      }),
    };
    running = entry;
    return entry.promise;
  };
}
