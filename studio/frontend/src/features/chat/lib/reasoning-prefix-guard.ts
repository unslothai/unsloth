// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { clampReasoningEffortToLevels } from "../provider-capabilities";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  REASONING_PREFIX_WARN_TOKENS,
  type ReasoningOption,
  shouldConfirmReasoningChange,
} from "./reasoning-prefix";

export const useReasoningPrefixGuardStore = create<{
  pending: {
    tokens: number;
    subject: "thinking" | "effort";
    origin: string;
    apply: () => void;
  } | null;
}>(() => ({ pending: null }));

type RuntimeState = ReturnType<typeof useChatRuntimeStore.getState>;

export const reasoningScope = (st: RuntimeState): string =>
  [st.activeThreadId, st.params.checkpoint, st.activeGgufVariant].join("\u0000");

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
  // Launch default unknown: the effort in force cannot be compared, so ask rather than guess.
  const unknownFrom =
    lockedOn && !s.reasoningEnabled && s.reasoningEffortDefault == null && s.reasoningPrefixGroups != null;
  const ask = unknownFrom
    ? tokens >= REASONING_PREFIX_WARN_TOKENS
    : shouldConfirmReasoningChange(s.reasoningPrefixGroups, from, to, tokens);
  if (!ask) {
    apply();
    return;
  }
  const origin = reasoningScope(s);
  const applyInScope = () => {
    if (reasoningScope(useChatRuntimeStore.getState()) === origin) apply();
  };
  // Deferred so a closing menu does not take the dialog's focus trap with it.
  const subject = to.enabled === from.enabled ? "effort" : "thinking";
  setTimeout(
    () =>
      reasoningScope(useChatRuntimeStore.getState()) === origin &&
      useReasoningPrefixGuardStore.setState({
        pending: { tokens, subject, origin, apply: applyInScope },
      }),
    0,
  );
}
