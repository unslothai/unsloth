// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import { holdHoliday } from "./hold.ts";

const COVERED_EVENT = "main-window-covered";

export function followWindowCover(): () => void {
  if (!(isTauri && /Windows/.test(navigator.userAgent))) {
    return () => undefined;
  }
  let stopped = false;
  let heard = false;
  let unlisten: (() => void) | undefined;
  const follow = async () => {
    const [{ listen }, { invoke }] = await Promise.all([
      import("@tauri-apps/api/event"),
      import("@tauri-apps/api/core"),
    ]);
    const off = await listen<boolean>(COVERED_EVENT, ({ payload }) => {
      heard = true;
      if (!stopped) {
        holdHoliday(payload);
      }
    });
    if (stopped) {
      off();
      return;
    }
    unlisten = off;
    // An event arriving first is newer than this answer.
    const covered = await invoke<boolean>("main_window_covered");
    if (!(stopped || heard)) {
      holdHoliday(covered);
    }
  };
  follow().catch(() => undefined);
  return () => {
    stopped = true;
    unlisten?.();
    holdHoliday(false);
  };
}
