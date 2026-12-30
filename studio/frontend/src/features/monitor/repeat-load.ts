// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const RETRY_MS = 5_000;

export interface RepeatLoad {
  load: () => void;
  stop: () => void;
}

/** `repeatMs` null loads again only when asked. */
export function repeatLoad<T>({
  fetch,
  onLoaded,
  repeatMs,
  once,
  hidden,
}: {
  fetch: () => Promise<T>;
  onLoaded: (value: T) => void;
  repeatMs: number | null;
  once: boolean;
  hidden: () => boolean;
}): RepeatLoad {
  let stopped = false;
  let done = false;
  let turn = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const run = async (): Promise<void> => {
    clearTimeout(timer);
    if (stopped || hidden() || (once && done)) {
      return;
    }
    turn += 1;
    const mine = turn;
    let wait = once ? null : repeatMs;
    try {
      const value = await fetch();
      if (stopped || mine !== turn) {
        return;
      }
      done = true;
      onLoaded(value);
    } catch {
      wait = RETRY_MS;
    }
    if (!stopped && mine === turn && wait !== null) {
      timer = setTimeout(() => void run(), wait);
    }
  };
  return {
    load: () => void run(),
    stop: () => {
      stopped = true;
      clearTimeout(timer);
    },
  };
}
