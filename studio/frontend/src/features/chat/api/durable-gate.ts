// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Must match features/browser/agent/tools.ts (import cycle). */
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

type SentMessage = { tool_calls?: { function?: { arguments?: unknown } }[] };
type SentChat = { messages?: readonly unknown[] };

/** Below this a second upload costs nothing, and the refusal may be about a setting that can change. */
const LONG_ARGUMENTS = 1_000_000;

function argumentChars(request: SentChat): number {
  let chars = 0;
  for (const message of (request.messages ?? []) as readonly (SentMessage | null)[]) {
    for (const call of message?.tool_calls ?? []) {
      if (typeof call.function?.arguments === "string") chars += call.function.arguments.length;
    }
  }
  return chars;
}

/** Per long chat, how many characters of tool arguments the server last refused to store. */
const refusedChars = new Map<string, number>();

/** A long chat holds more tool arguments than the server searches, and still does once it has grown. */
export function noteRequestNotStored(threadId: string, request: SentChat): void {
  const chars = argumentChars(request);
  if (chars >= LONG_ARGUMENTS) refusedChars.set(threadId, chars);
}

/** Asking anyway uploads the whole chat twice. */
export function requestWasNotStored(threadId: string, request: SentChat): boolean {
  const refused = refusedChars.get(threadId);
  if (refused === undefined) return false;
  if (argumentChars(request) >= refused) return true;
  refusedChars.delete(threadId);
  return false;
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
