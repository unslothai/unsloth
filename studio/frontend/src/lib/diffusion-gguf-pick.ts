// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface PickGuard {
  claim(): number;
  release(): void;
  cancel(): void;
  holds(token: number): boolean;
  isLatest(token: number): boolean;
}

export function createPickGuard(): PickGuard {
  let latest = 0;
  let owner = 0;
  return {
    claim: () => {
      latest += 1;
      owner = latest;
      return latest;
    },
    release: () => {
      owner = 0;
    },
    cancel: () => {
      latest += 1;
      owner = 0;
    },
    holds: (token) => token !== 0 && token === owner,
    isLatest: (token) => token !== 0 && token === latest,
  };
}

export interface GgufRepoPickHandlers {
  resolve(): Promise<string | null>;
  isCurrent(): boolean;
  onAmbiguous(): void;
  onResolved(filename: string): void;
  onNotStarted(): void;
  load(filename: string): Promise<boolean>;
}

export async function runGgufRepoPick(
  handlers: GgufRepoPickHandlers,
): Promise<boolean> {
  const filename = await handlers.resolve();
  if (!handlers.isCurrent()) return false;
  if (!filename) {
    handlers.onAmbiguous();
    handlers.onNotStarted();
    return false;
  }
  handlers.onResolved(filename);
  const started = await handlers.load(filename);
  // quantRevert is one slot: only the label's own pick may revert.
  if (!started && handlers.isCurrent()) handlers.onNotStarted();
  return started;
}
