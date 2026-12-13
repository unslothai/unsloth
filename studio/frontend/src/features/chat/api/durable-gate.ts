// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * Browser-executed tools need this tab alive, so a turn using one stays on the subscriber-owned
 * stream; server-run tools stream durably. Spelled out to avoid a barrel-cycle import of
 * features/browser/agent/tools.ts; tests/browser-agent-gate.test.ts keeps them equal.
 */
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

/**
 * Keys on `enabled_tools`, the resolved server-executed tool list. `requestPayload.tools` is absent
 * locally and is a server-executed catalog on passthrough, so keying on it was wrong both ways.
 */
export function turnRequiresLegacyStream(requestPayload: unknown): boolean {
  const enabled = (requestPayload as { enabled_tools?: unknown } | undefined)?.enabled_tools;
  return Array.isArray(enabled) && enabled.some((name) => BROWSER_EXECUTED_TOOLS.has(String(name)));
}

/**
 * Whether a legacy-stream turn may detach from its tab on disconnect. Only a turn whose tools
 * all run server-side may outlive the tab: a browser-executed turn waits on this tab to act
 * (up to the 600 s tool timeout), so detaching would strand it with no executor. Keyed on the
 * same `turnRequiresLegacyStream` predicate that forced the legacy path for browser tools.
 */
export function legacyTurnMayDetachOnDisconnect(requestPayload: unknown): boolean {
  return !turnRequiresLegacyStream(requestPayload);
}

/** Plain values the adapter already resolved, so the gate is a truth table. */
export type DurableRunCandidate = {
  /** A connection turn whose key or headers live only in this browser: a run persists its request, so it cannot carry them. */
  externalKeyInBrowser?: boolean;
  /** The resolved model is an audio model - it runs on its own legacy path regardless of the gate. */
  modelIsAudio?: boolean;
  /** A diffusion model is loaded: that path has no durable run to join. */
  loadedIsDiffusion?: boolean;
  /** Media in this turn's own message only; such turns stay on the subscriber-owned stream. */
  turnCarriesMedia?: boolean;
  /** The seeded partial is autosaved first and admission 409s a placeholder with content. */
  continuation?: unknown;
  /** The thread the run belongs to. No thread id means nowhere to reattach to, so nothing to make durable. */
  threadId?: string | null;
  /** That thread is incognito: its runs are not persisted, so a run has no stored history to resume from. */
  incognito?: boolean;
  /** The assistant message the run writes into. Without one there is no row for a follower to reattach to. */
  assistantMessageId?: string | null;
  hasUserMessage?: boolean;
};

/** The adapter's durability conjunction, extracted unchanged so it can be tested as a truth table. */
export function isDurableRunCandidate(input: DurableRunCandidate): boolean {
  return Boolean(
    !input.externalKeyInBrowser &&
      input.modelIsAudio !== true &&
      input.loadedIsDiffusion !== true &&
      // Turn-scoped, not thread-scoped: a stale blob from an earlier turn must not refuse this one.
      input.turnCarriesMedia !== true &&
      !input.continuation &&
      input.threadId &&
      !input.incognito &&
      input.assistantMessageId &&
      input.hasUserMessage,
  );
}
