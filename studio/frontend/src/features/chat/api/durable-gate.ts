// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Must equal the list in features/browser/agent/tools.ts (import cycle). */
export const BROWSER_EXECUTED_TOOLS: ReadonlySet<string> = new Set<string>([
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
  "browser_evaluate",
  "browser_screenshot",
  "browser_history",
  "browser_tabs",
  "browser_read_file",
  "browser_edit_file",
]);

export function turnRequiresLegacyStream(requestPayload: unknown): boolean {
  const enabled = (requestPayload as { enabled_tools?: unknown } | undefined)?.enabled_tools;
  return Array.isArray(enabled) && enabled.some((name) => BROWSER_EXECUTED_TOOLS.has(String(name)));
}

export type DurableRunCandidate = {
  externalKeyInBrowser?: boolean;
  modelIsAudio?: boolean;
  loadedIsDiffusion?: boolean;
  turnCarriesMedia?: boolean;
  continuation?: unknown;
  threadId?: string | null;
  incognito?: boolean;
  assistantMessageId?: string | null;
  hasUserMessage?: boolean;
};

export function isDurableRunCandidate(input: DurableRunCandidate): boolean {
  return Boolean(
    !input.externalKeyInBrowser &&
      input.modelIsAudio !== true &&
      input.loadedIsDiffusion !== true &&
      input.turnCarriesMedia !== true &&
      !input.continuation &&
      input.threadId &&
      !input.incognito &&
      input.assistantMessageId &&
      input.hasUserMessage,
  );
}
