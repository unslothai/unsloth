// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { clampReasoningEffortToLevels } from "@/features/chat/provider-capabilities";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { type ReasoningOption, shouldConfirmReasoningChange } from "./reasoning-prefix";

export const useReasoningPrefixGuardStore = create<{
  pending: { tokens: number; subject: "thinking" | "effort"; apply: () => void } | null;
}>(() => ({ pending: null }));

export function guardReasoningChange(
  next: Partial<ReasoningOption>,
  apply: () => void,
): void {
  const s = useChatRuntimeStore.getState();
  const effort =
    s.reasoningEffortLevels.length > 0
      ? clampReasoningEffortToLevels(s.reasoningEffort, s.reasoningEffortLevels, s.reasoningEffortDefault)
      : s.reasoningEffort;
  const lockedOn = s.supportsReasoning && (s.reasoningAlwaysOn || !s.supportsReasoningOff);
  // A locked-on model with thinking stored off is sent no effort, so it runs at the launch default.
  const from =
    s.reasoningEnabled || !lockedOn
      ? { enabled: s.reasoningEnabled, effort }
      : { enabled: true, effort: s.reasoningEffortDefault ?? effort };
  const usage = s.contextUsage;
  const tokens =
    usage?.recountedTokens ?? usage?.contextTokens ?? usage?.totalTokens ?? 0;
  const to = { ...from, ...next };
  if (!shouldConfirmReasoningChange(s.reasoningPrefixGroups, from, to, tokens)) {
    apply();
    return;
  }
  const scope = (st: typeof s) => `${st.activeThreadId}\u0000${st.params.checkpoint}`;
  const origin = scope(s);
  const applyInScope = () => {
    if (scope(useChatRuntimeStore.getState()) === origin) apply();
  };
  // Deferred so a closing menu does not take the dialog's focus trap with it.
  const subject = to.enabled === from.enabled ? "effort" : "thinking";
  setTimeout(
    () =>
      useReasoningPrefixGuardStore.setState({ pending: { tokens, subject, apply: applyInScope } }),
    0,
  );
}
