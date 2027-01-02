// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Chat adopts every load a sweep makes, and a mid-reload status turns its tool pills off, so its
// settings are held for the whole sweep and its restore.

// Model reloads reset tool switches. Permission choices, grants and explicit refusals belong to Chat.
const TOOL_SWITCHES = [
  "toolsEnabled",
  "codeToolsEnabled",
  "imageToolsEnabled",
  "mcpEnabledForChat",
  "webFetchToolsEnabled",
  "deepResearchEnabled",
  "ragEnabled",
] as const;

export const HELD_CHAT_KEYS = [
  ...TOOL_SWITCHES,
  "reasoningEnabled",
  "reasoningEffort",
  "preserveThinking",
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

export function holdChatSettings<S extends object>(
  store: StoreLike<S>,
  active: () => boolean = () => true,
): { release: () => void } {
  const state = store.getState() as Record<string, unknown>;
  const held: Record<string, unknown> = {};
  for (const k of HELD_CHAT_KEYS) if (k in state) held[k] = state[k];
  let epoch = state.queuedSettingsEpoch;
  const drift = (s: Record<string, unknown>) => {
    // Chat's tool setters advance this epoch. The status poll writes the switches directly.
    if (s.activeThreadId !== state.activeThreadId) {
      for (const key of TOOL_SWITCHES) delete held[key];
    } else if (s.queuedSettingsEpoch !== epoch) {
      for (const key of TOOL_SWITCHES) if (key in held) held[key] = s[key];
      epoch = s.queuedSettingsEpoch;
    }
    const back: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(held)) if (!Object.is(s[k], v)) back[k] = v;
    return back;
  };
  let reverting = false;
  const unsubscribe = store.subscribe((s) => {
    if (reverting || !active()) return;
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
      if (!active()) return;
      const back = drift(store.getState() as Record<string, unknown>);
      if (Object.keys(back).length) store.setState(back as Partial<S>);
    },
  };
}
