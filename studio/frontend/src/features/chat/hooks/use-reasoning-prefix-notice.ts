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
  reasoningChoice,
} from "../lib/reasoning-prefix";
import { messageModelStamp } from "../model-switch";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { modelReadsSamplingSeed } from "../types/runtime";
import { currentContextUsageReasoningKey } from "../utils/refresh-context-usage";

/** Extra tokens the next turn reads under the current settings, counted by the server from the real prompt. */
async function countReprocessedTokens(
  messages: readonly ThreadMessage[],
  previous: ReasoningChoice["fields"],
  signal: AbortSignal,
): Promise<number> {
  // The server cannot render these, as for the context meter.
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
  const extras = await buildLocalTokenCountExtras(threadId, history.messages, rolling, messages);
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

/** Compares with the request behind the last reply: the context meter follows the settings instead. */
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
          // The server does not count while any chat generates.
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
    // Coalesce slider movement. The previous answer stays up until this one replaces it.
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
      restore: () => picker.restore(from.option, from.preserve),
    },
  };
}
