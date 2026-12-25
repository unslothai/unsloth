// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import { holdHoliday } from "./hold.ts";

/** Sent by src-tauri/src/window_visibility.rs, only on Windows: the other webviews hide a covered page themselves. */
const COVERED_EVENT = "main-window-covered";

/** Hold the decorations still while other windows cover all of the desktop app's window. */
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
    // A page that loads while covered missed the event; one that comes before the answer is newer than it.
    const covered = await invoke<boolean>("main_window_covered");
    if (!(stopped || heard)) {
      holdHoliday(covered);
    }
  };
  // Without an answer the decorations just keep moving.
  follow().catch(() => undefined);
  return () => {
    stopped = true;
    unlisten?.();
    holdHoliday(false);
  };
}
