// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { branchSignature } from "../utils/refresh-context-usage";
import type { ThreadMessage } from "@assistant-ui/react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  buildLocalTokenCountExtras,
  buildLocalTokenCountHistory,
  buildLocalTokenCountReasoning,
  hasUncountableChatAudio,
  hasUncountableChatVideo,
  messagesContainImage,
} from "./chat-adapter";
import { type ChatCountTokensResponse, countChatInputTokens } from "./chat-api";

/** The header recount's payload, split. Null when the model or branch moved while counting. */
export async function countContext(
  branch: readonly ThreadMessage[],
  threadId: string | undefined,
  readBranch: () => readonly ThreadMessage[],
): Promise<(ChatCountTokensResponse & { replayOnly?: true }) | null> {
  const start = useChatRuntimeStore.getState();
  const refusal = uncountable(branch, start.loadedIsGguf);
  if (refusal) throw new Error(refusal);
  const checkpoint = start.params.checkpoint;
  const signature = branchSignature(branch);
  const { rolling, ...history } = await buildLocalTokenCountHistory(branch, threadId);
  const extras = await buildLocalTokenCountExtras(threadId, history.messages, rolling, branch);
  const counted = await countChatInputTokens({
    model: checkpoint,
    ...history,
    ...buildLocalTokenCountReasoning(),
    ...extras,
    breakdown: true,
  });
  if (counted.model != null && counted.model !== checkpoint) return null;
  const now = useChatRuntimeStore.getState();
  if (
    now.params.checkpoint !== checkpoint ||
    now.queuedSettingsEpoch !== start.queuedSettingsEpoch ||
    branchSignature(readBranch()) !== signature
  ) {
    return null;
  }
  if (
    now.activeThreadId === (threadId ?? null) &&
    now.contextUsage === start.contextUsage &&
    !Object.values(now.runningByThreadId).some(Boolean)
  ) {
    const usage = now.contextUsage;
    if (
      usage &&
      !usage.estimated &&
      (!usage.modelId || usage.modelId === checkpoint)
    ) {
      // Replaying a compacted reply can include tools evicted within that reply.
      const window = counted.context_length || now.loadedContextLength;
      if (
        window && counted.input_tokens > window &&
        usage.contextTokens != null && branch.at(-1)?.metadata?.custom?.contextTruncation
      ) return { ...counted, replayOnly: true };
      now.setContextUsage({ ...usage, recountedTokens: counted.input_tokens });
    } else {
      now.setContextUsage({
        promptTokens: counted.input_tokens,
        completionTokens: 0,
        totalTokens: counted.input_tokens,
        cachedTokens: 0,
      });
    }
  }
  return counted;
}

// Declined like refreshContextUsage: media is not priced, and only GGUF counts the fitted prompt.
function uncountable(
  branch: readonly ThreadMessage[],
  loadedIsGguf: boolean | null,
): string | null {
  if (messagesContainImage(branch)) {
    return "Cannot count tokens for messages containing images.";
  }
  // A clip still in the composer is not part of the chat being counted.
  if (hasUncountableChatAudio(branch, false)) {
    return "Cannot count tokens for messages containing audio.";
  }
  if (hasUncountableChatVideo(branch)) {
    return "Cannot count tokens for messages containing video.";
  }
  if (
    !loadedIsGguf &&
    branch.some((message) => message.metadata?.custom?.contextTruncation)
  ) {
    return "Cannot count tokens for a compacted chat on this model.";
  }
  return null;
}
