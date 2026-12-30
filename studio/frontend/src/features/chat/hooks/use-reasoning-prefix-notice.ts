// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ThreadMessage, useAuiState } from "@assistant-ui/react";
import { useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { useComposerReasoning } from "@/components/assistant-ui/composer-model-picker/use-composer-reasoning";
import {
  buildLocalTokenCountExtras,
  buildLocalTokenCountHistory,
  buildLocalTokenCountReasoning,
  hasUncountableChatAudio,
  hasUncountableChatVideo,
  messagesContainImage,
} from "../api/chat-adapter";
import { countChatInputTokens } from "../api/chat-api";
import {
  REASONING_REPROCESS_NOTICE_TOKENS,
  type ReasoningChoice,
  preserveToRestore,
  reasoningChoice,
} from "../lib/reasoning-prefix";
import { messageModelStamp } from "../model-switch";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { modelReadsSamplingSeed } from "../types/runtime";
import { currentContextUsageReasoningKey } from "../utils/refresh-context-usage";

async function countReprocessedTokens(
  messages: readonly ThreadMessage[],
  previous: ReasoningChoice["fields"],
  signal: AbortSignal,
): Promise<number> {
  if (
    messagesContainImage(messages) ||
    hasUncountableChatAudio(messages, false) ||
    hasUncountableChatVideo(messages)
  ) {
    return 0;
  }
  const { activeThreadId, params } = useChatRuntimeStore.getState();
  const threadId = activeThreadId ?? undefined;
  const reasoning = buildLocalTokenCountReasoning();
  const { rolling, ...history } = await buildLocalTokenCountHistory(messages, threadId);
  const extras = await buildLocalTokenCountExtras(threadId, history.messages, rolling);
  if (signal.aborted) return 0;
  const counted = await countChatInputTokens({
    model: params.checkpoint,
    ...history,
    ...reasoning,
    ...extras,
    previous_reasoning: previous,
  });
  return counted.model === params.checkpoint ? (counted.reprocess_tokens ?? 0) : 0;
}

export function useReasoningPrefixNotice() {
  const messages = useAuiState(({ thread }) => thread.messages);
  const last = messages.at(-1);
  const picker = useComposerReasoning();
  const { model, variant, style, defaultEffort, currentKey, eligible } =
    useChatRuntimeStore(
      useShallow((s) => ({
        model: s.params.checkpoint,
        variant: s.activeGgufVariant,
        style: s.reasoningStyle,
        defaultEffort: s.reasoningEffortDefault,
        currentKey: currentContextUsageReasoningKey(s),
        eligible:
          !s.modelLoading &&
          s.loadedIsGguf === true &&
          !Object.values(s.runningByThreadId).some(Boolean) &&
          // Fixed seeds disable first-pass prompt reuse in llama.cpp.
          !(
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
  const usage = custom?.contextUsage as { reasoningKey?: unknown } | undefined;
  const previousKey = usage?.reasoningKey ?? custom?.reasoningKey;
  const changed =
    eligible &&
    currentKey !== undefined &&
    typeof previousKey === "string" &&
    previousKey !== currentKey &&
    stamp?.modelId === model &&
    // A stopped reply restored from the server names no variant.
    (stamp.ggufVariant ?? variant) === variant;

  const [counted, setCounted] = useState<{
    messages: readonly ThreadMessage[];
    from: ReasoningChoice;
    to: ReasoningChoice;
    tokens: number;
  } | null>(null);
  useEffect(() => {
    const from = changed && reasoningChoice(previousKey, style, defaultEffort);
    const to = changed && reasoningChoice(currentKey, style, defaultEffort);
    if (!from || !to) {
      setCounted(null);
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void countReprocessedTokens(messages, from.fields, controller.signal)
        .catch(() => 0)
        .then((tokens) => {
          if (!controller.signal.aborted) setCounted({ messages, from, to, tokens });
        });
    }, 150);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [changed, previousKey, currentKey, style, defaultEffort, messages]);

  if (
    !changed ||
    counted?.messages !== messages ||
    counted.tokens < REASONING_REPROCESS_NOTICE_TOKENS
  ) {
    return { changed, notice: null };
  }
  const { from, to, tokens } = counted;
  return {
    changed,
    notice: {
      from: from.option,
      to: to.option,
      tokens,
      restore: () => picker.restore(from.option, preserveToRestore(from, to)),
    },
  };
}
