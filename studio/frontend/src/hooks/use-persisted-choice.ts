// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useState } from "react";

/** Saved GPU pick: callers must check it against live GPUs; a vanished card would 400. */
export function usePersistedChoice(
  key: string,
  fallback: string,
): [string, (next: string) => void] {
  const [value, setValueState] = useState(() => {
    try {
      return localStorage.getItem(key) ?? fallback;
    } catch {
      return fallback;
    }
  });
  const setValue = useCallback(
    (next: string) => {
      setValueState(next);
      try {
        if (next === fallback) {
          localStorage.removeItem(key);
        } else {
          localStorage.setItem(key, next);
        }
      } catch {
        // no storage
      }
    },
    [key, fallback],
  );
  return [value, setValue];
}
