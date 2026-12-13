// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A sweep reloads chat's server row after row, and chat adopts every load it sees: a status read
// mid-reload reports no tool support, and chat turns every tool pill off. A benchmark must leave
// chat's settings exactly as it found them, so these are held for the whole sweep and its restore.

/** Chat's own switches plus the model capabilities they are gated on (the sweep restores the same model). */
export const HELD_CHAT_KEYS = [
  "toolsEnabled",
  "codeToolsEnabled",
  "codeToolsDeclinedUnderFullAccess",
  "imageToolsEnabled",
  "mcpEnabledForChat",
  "webFetchToolsEnabled",
  "deepResearchEnabled",
  "ragEnabled",
  "reasoningEnabled",
  "reasoningEffort",
  "preserveThinking",
  "permissionMode",
  "bypassPermissions",
  "autoCompactEnabled",
  "supportsTools",
  "supportsReasoning",
  // What buildLocalTokenCountReasoning reads alongside the switches: a mid-reload status rewrites these too.
  "reasoningStyle",
  "reasoningAlwaysOn",
  "reasoningEffortLevels",
  "supportsReasoningOff",
  "supportsPreserveThinking",
] as const;

export interface StoreLike<S> {
  getState(): S;
  setState(partial: Partial<S>): void;
  subscribe(listener: (state: S) => void): () => void;
}

/** Holds `keys` at their current values until `release`, putting back any that drift meanwhile. */
export function holdChatSettings<S extends object>(
  store: StoreLike<S>,
  keys: readonly string[] = HELD_CHAT_KEYS,
): { release: () => void } {
  const state = store.getState() as Record<string, unknown>;
  const held: Record<string, unknown> = {};
  for (const k of keys) if (k in state) held[k] = state[k];
  const drift = (s: Record<string, unknown>) => {
    const back: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(held)) if (!Object.is(s[k], v)) back[k] = v;
    return back;
  };
  let reverting = false;
  const unsubscribe = store.subscribe((s) => {
    if (reverting) return;
    const back = drift(s as Record<string, unknown>);
    if (!Object.keys(back).length) return;
    reverting = true;
    try {
      store.setState(back as Partial<S>);
    } finally {
      reverting = false;
    }
  });
  return {
    release: () => {
      unsubscribe();
      const back = drift(store.getState() as Record<string, unknown>);
      if (Object.keys(back).length) store.setState(back as Partial<S>);
    },
  };
}
