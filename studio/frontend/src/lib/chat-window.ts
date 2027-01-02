// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "./api-base";

export async function openChatWindow(href: string): Promise<void> {
  if (isTauri) {
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("open_chat_window", { path: href });
    return;
  }
  // Without noopener the new window starts from a copy of this one's side panel.
  window.open(href, "_blank", "popup,noopener,width=1040,height=780");
}
