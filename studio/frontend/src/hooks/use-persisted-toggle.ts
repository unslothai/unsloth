// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useState } from "react";

/** Without a saved choice, `fallback` decides and follows its changes. */
export function usePersistedToggle(
  key: string,
  fallback = false,
): [boolean, (next: boolean) => void, (next: boolean | null) => void] {
  const read = useCallback((): boolean | null => {
    try {
      const saved = localStorage.getItem(key);
      return saved === null ? null : saved === "true";
    } catch {
      return null;
    }
  }, [key]);
  const [chosen, setChosen] = useState<boolean | null>(read);
  const showOn = useCallback((next: boolean | null) => setChosen(next ?? read()), [read]);
  const setOn = useCallback(
    (next: boolean) => {
      setChosen(next === fallback ? null : next);
      try {
        if (next === fallback) {
          localStorage.removeItem(key);
        } else {
          localStorage.setItem(key, String(next));
        }
      } catch {
        // storage unavailable
      }
    },
    [key, fallback],
  );
  return [chosen ?? fallback, setOn, showOn];
}
