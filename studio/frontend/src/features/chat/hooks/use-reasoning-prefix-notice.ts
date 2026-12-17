// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAuiState } from "@assistant-ui/react";
import { useShallow } from "zustand/react/shallow";
import { useComposerReasoning } from "@/components/assistant-ui/composer-model-picker/use-composer-reasoning";
import { isExternalModelId } from "../external-providers";
import {
  type ReasoningReplyUsage,
  reasoningPrefixNotice,
} from "../lib/reasoning-prefix";
import { messageModelStamp } from "../model-switch";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { modelReadsSamplingSeed } from "../types/runtime";

export function useReasoningPrefixNotice() {
  const last = useAuiState(({ thread }) => thread.messages.at(-1));
  const picker = useComposerReasoning();
  const { model, variant, groups, defaultEffort, useDefault, eligible } =
    useChatRuntimeStore(
      useShallow((s) => ({
        model: s.params.checkpoint,
        variant: s.activeGgufVariant,
        groups: s.reasoningPrefixGroups,
        defaultEffort: s.reasoningEffortDefault,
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
  const usage = last?.metadata.custom?.contextUsage as
    | ReasoningReplyUsage
    | undefined;
  const nextEffort = useDefault ? defaultEffort : picker.value;
  const change =
    eligible &&
    model &&
    stamp?.modelId === model &&
    (stamp.ggufVariant ?? null) === (variant ?? null) &&
    nextEffort
      ? reasoningPrefixNotice(
          groups,
          usage,
          { enabled: picker.enabled, effort: nextEffort },
          defaultEffort,
        )
      : null;

  if (!change) return null;
  return {
    from: change.from,
    to: change.to,
    tokens: change.tokens,
    restore: () => {
      if (change.from === "on" || change.from === "off")
        picker.setEnabled(change.from === "on");
      else picker.setValue(change.from);
    },
  };
}
