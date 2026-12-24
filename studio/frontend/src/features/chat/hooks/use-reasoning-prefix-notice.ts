// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAuiState } from "@assistant-ui/react";
import { useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { useComposerReasoning } from "@/components/assistant-ui/composer-model-picker/use-composer-reasoning";
import { readReasoningCache } from "../api/chat-api";
import { isExternalModelId } from "../external-providers";
import {
  type ReasoningReplyUsage,
  reasoningPrefixNotice,
  stoppedReplyUsage,
} from "../lib/reasoning-prefix";
import { messageModelStamp } from "../model-switch";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { modelReadsSamplingSeed } from "../types/runtime";

export function useReasoningPrefixNotice() {
  const messages = useAuiState(({ thread }) => thread.messages);
  const last = messages.at(-1);
  const picker = useComposerReasoning();
  const { model, variant, groups, defaultEffort, useDefault, eligible, meter } =
    useChatRuntimeStore(
      useShallow((s) => ({
        model: s.params.checkpoint,
        variant: s.activeGgufVariant,
        groups: s.reasoningPrefixGroups,
        defaultEffort: s.reasoningEffortDefault,
        meter:
          s.contextUsage?.modelId === s.params.checkpoint
            ? s.contextUsage?.totalTokens
            : undefined,
        useDefault:
          !s.reasoningEnabled && s.reasoningStyle === "reasoning_effort",
        // Fixed seeds disable first-pass prompt reuse in llama.cpp.
        eligible:
          !s.modelLoading &&
          s.supportsReasoning &&
          !isExternalModelId(s.params.checkpoint) &&
          !(
            s.loadedIsGguf &&
            s.params.seed != null &&
            s.params.seed >>> 0 !== 0xffffffff &&
            modelReadsSamplingSeed(
              s.models.find((m) => m.id === s.params.checkpoint),
              s.loadedEngine,
            )
          ),
      })),
    );
  const stamp = last?.role === "assistant" ? messageModelStamp(last) : null;
  const custom = last?.metadata.custom;
  const usage =
    (custom?.contextUsage as ReasoningReplyUsage | undefined) ??
    stoppedReplyUsage(custom?.reasoningKey, meter);
  const nextEffort = useDefault ? defaultEffort : picker.value;
  const change =
    eligible &&
    model &&
    stamp?.modelId === model &&
    // A stopped reply restored from the server names no variant.
    (stamp.ggufVariant ?? variant) === variant &&
    nextEffort
      ? reasoningPrefixNotice(
          groups,
          usage,
          {
            enabled: picker.enabled,
            effort: nextEffort,
            preserve: picker.preserve,
          },
          defaultEffort,
          messages,
        )
      : null;

  const reference = change?.reference;
  const [snapshot, setSnapshot] = useState<{
    reference: string;
    tokens: number | null;
  } | null>(null);
  useEffect(() => {
    if (!reference || !model) return;
    const controller = new AbortController();
    // If the backend is unreachable, still surface the template-based estimate.
    const deadline = setTimeout(() => {
      setSnapshot({ reference, tokens: null });
      controller.abort();
    }, 900);
    const publish = (tokens: number | null) => {
      clearTimeout(deadline);
      if (!controller.signal.aborted) setSnapshot({ reference, tokens });
    };
    // Coalesce slider movement. Do not delay the setting change, focus, or Send.
    const timer = setTimeout(() => {
      void readReasoningCache(model, reference, controller.signal).then(
        publish,
        () => publish(null),
      );
    }, 100);
    return () => {
      controller.abort();
      clearTimeout(timer);
      clearTimeout(deadline);
      setSnapshot(null);
    };
  }, [model, reference]);

  if (
    !change ||
    (reference && (snapshot?.reference !== reference || snapshot.tokens === 0))
  )
    return null;
  return {
    from: change.from,
    to: change.to,
    whole: change.whole,
    // Counted from the chat. A slot length alone cannot forecast how many
    // tokens the scheduler will reuse for the new prompt.
    tokens: change.tokens,
    restore: () => picker.restore(change.from, change.preserve),
  };
}
