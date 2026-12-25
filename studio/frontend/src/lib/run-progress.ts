// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLayoutEffect, useState } from "react";

/** The progress of a running image or video job, kept outside the page's own state: a step redraws the
 *  parts that show it, not the whole page. */
export interface RunProgress<T> {
  get(): T | null;
  set(next: T | null | ((previous: T | null) => T | null)): void;
  subscribe(listener: () => void): () => void;
}

export function createRunProgress<T extends object>(): RunProgress<T> {
  let current: T | null = null;
  const listeners = new Set<() => void>();
  return {
    get: () => current,
    set(next) {
      const value = typeof next === "function" ? next(current) : next;
      if (Object.is(value, current)) return;
      current = value;
      for (const listener of listeners) listener();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

/** `read` must be stable and return a primitive or the progress itself. Plain state, not
 *  useSyncExternalStore: that renders apart from a setBusy in the same tick, one frame of a half-ended run. */
export function useRunProgress<T, R extends object | string | number | boolean | null>(
  progress: RunProgress<T>,
  read: (current: T | null) => R,
): R {
  const [value, setValue] = useState<R>(() => read(progress.get()));
  useLayoutEffect(() => {
    const pull = () => setValue(read(progress.get()));
    pull();
    return progress.subscribe(pull);
  }, [progress, read]);
  return value;
}
