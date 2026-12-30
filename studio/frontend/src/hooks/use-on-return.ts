// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";

/** Runs when the user comes back to this window: another window or device may have changed the server since. */
export function useOnReturn(active: boolean, run: () => void): void {
  useEffect(() => {
    if (!active) return;
    const back = () => {
      if (document.visibilityState === "visible") run();
    };
    window.addEventListener("focus", back);
    document.addEventListener("visibilitychange", back);
    return () => {
      window.removeEventListener("focus", back);
      document.removeEventListener("visibilitychange", back);
    };
  }, [active, run]);
}
