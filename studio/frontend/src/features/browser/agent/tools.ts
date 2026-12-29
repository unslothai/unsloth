// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isMobileViewport } from "@/hooks/use-mobile";
import { isTauri } from "@/lib/api-base";
import { browserPanelAvailable } from "../panel-availability";
import { useBrowserAgentStore } from "./agent-store";

/** Turns offering these must stream in this tab. */
export const BROWSER_AGENT_TOOLS = [
  "browser_navigate",
  "browser_snapshot",
  "browser_find",
  "browser_click",
  "browser_move_mouse",
  "browser_drag",
  "browser_type",
  "browser_select",
  "browser_scroll",
  "browser_press_key",
  "browser_tabs",
  "browser_read_file",
  "browser_edit_file",
] as const;

export const BROWSER_SCREENSHOT_TOOL = "browser_screenshot";

export const BROWSER_HISTORY_TOOL = "browser_history";

export const BROWSER_SCRIPT_TOOL = "browser_evaluate";

// These chats keep the tools off the chat page: a changed tool list makes the model read the whole chat again.
// Without native pages a page action there fails and tells the model to ask the user to come back to the chat.
const offeredChats = new Set<string>();

export function noteBrowserToolsOffered(threadId: string): void {
  offeredChats.add(threadId);
}

export function browserAgentToolsForTurn(threadId?: string | null): string[] {
  const { enabled, historyAccess, scriptAccess } = useBrowserAgentStore.getState();
  const kept = !!threadId && offeredChats.has(threadId) && !isMobileViewport();
  if (!enabled || !(kept || browserPanelAvailable())) return [];
  return [
    ...BROWSER_AGENT_TOOLS,
    ...(isTauri ? [BROWSER_SCREENSHOT_TOOL] : []),
    ...(historyAccess === "never" ? [] : [BROWSER_HISTORY_TOOL]),
    ...(scriptAccess === "never" ? [] : [BROWSER_SCRIPT_TOOL]),
  ];
}
