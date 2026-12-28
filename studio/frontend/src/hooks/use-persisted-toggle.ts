// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useState } from "react";

export function usePersistedToggle(
  key: string,
): [boolean, (next: boolean) => void, (next: boolean | null) => void] {
  const read = useCallback(() => {
    try {
      return localStorage.getItem(key) === "true";
    } catch {
      return false;
    }
  }, [key]);
  const [on, setOnState] = useState(read);
  // Shows a value without saving it; null shows the saved one again.
  const showOn = useCallback((next: boolean | null) => setOnState(next ?? read()), [read]);
  const setOn = useCallback(
    (next: boolean) => {
      setOnState(next);
      try {
        if (next) {
          localStorage.setItem(key, "true");
        } else {
          localStorage.removeItem(key);
        }
      } catch {
        // storage unavailable
      }
    },
    [key],
  );
  return [on, setOn, showOn];
}
