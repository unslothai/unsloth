// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { type ReasoningOption, shouldConfirmReasoningChange } from "./reasoning-prefix";

export const useReasoningPrefixGuardStore = create<{
  pending: { tokens: number; apply: () => void } | null;
}>(() => ({ pending: null }));

/** Runs apply now, or holds it for the confirm dialog when it would re-read a long chat. */
export function guardReasoningChange(
  next: Partial<ReasoningOption>,
  apply: () => void,
): void {
  const s = useChatRuntimeStore.getState();
  const from = { enabled: s.reasoningEnabled, effort: s.reasoningEffort };
  const usage = s.contextUsage;
  const tokens =
    usage?.recountedTokens ?? usage?.contextTokens ?? usage?.totalTokens ?? 0;
  if (!shouldConfirmReasoningChange(s.reasoningPrefixGroups, from, { ...from, ...next }, tokens)) {
    apply();
    return;
  }
  // Deferred so a closing menu does not take the dialog's focus trap with it.
  setTimeout(() => useReasoningPrefixGuardStore.setState({ pending: { tokens, apply } }), 0);
}
