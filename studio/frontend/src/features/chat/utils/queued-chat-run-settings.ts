// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { RecommendedSamplingKey } from "../presets/preset-policy";
import type { InheritedParams, useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { ThreadRecord } from "../types";
import { useCreateImageStore } from "../stores/create-image-store.ts";
import { THREAD_SCOPED_PARAM_KEYS } from "./thread-scoped-settings.ts";

const QUEUED_SETTING_KEYS = [
  "activeGgufVariant",
  "supportsTools",
  "supportsReasoning",
  "reasoningAlwaysOn",
  "reasoningStyle",
  "supportsReasoningOff",
  "reasoningEffortLevels",
  "reasoningEffortDefault",
  "supportsPreserveThinking",
  "codexFastMode",
  "reasoningEnabled",
  "reasoningEffort",
  "preserveThinking",
  "toolsEnabled",
  "codeToolsEnabled",
  "codeToolsDeclinedUnderFullAccess",
  "mcpEnabledForChat",
  "mcpChatServerIds",
  "confirmToolCalls",
  "bypassPermissions",
  "permissionMode",
  "chatFullAccessPreviousMode",
  "sandboxLevel",
  "webFetchToolsEnabled",
  "deepResearchEnabled",
  "pillsUnderResearch",
  "researchWebsitePolicy",
  "researchMcpSources",
  "researchModelTimeoutSeconds",
  "ragEnabled",
  "ragSource",
  "ragMode",
  "ragTopK",
  "ragAutoInject",
  "ragAutoInjectMinScore",
  "loadedContextLength",
  "loadedIsGguf",
  "loadedIsMlx",
  "loadedEngine",
  "autoHealToolCalls",
  "nudgeToolCalls",
  "deduplicateToolCalls",
  "maxToolCallsPerMessage",
  "toolCallTimeout",
  "autoCompactEnabled",
  "autoCompactPercent",
  "autoCompactPercentByModel",
  "liveRepliesEnabled",
  "chatAutoCompactPercent",
  "chatAutoCompactThreadId",
  "keepRunningWhenTabClosed",
  "activePresetSource",
  "presetEditedKeys",
] as const;

type ChatRuntimeState = ReturnType<typeof useChatRuntimeStore.getState>;

export type QueuedChatRunSettings = Pick<
  ChatRuntimeState,
  (typeof QUEUED_SETTING_KEYS)[number]
> & {
  params: ChatRuntimeState["params"];
  chatOwnedSamplingKeys?: RecommendedSamplingKey[];
  // Not set by the chat itself when it was queued during a load.
  inheritedParamKeys?: ("maxTokens" | (typeof THREAD_SCOPED_PARAM_KEYS)[number])[];
  inheritedParams?: InheritedParams;
  // The chat's Thinking, for speakers lacking the chat model's limits.
  chatThinking?: boolean;
  // A model pick made after this time outranks the turn's model.
  modelIntent?: number;
  createImageEnabled?: boolean;
};

type PendingSettings = {
  id: number;
  threadIds: Set<string>;
  settings: QueuedChatRunSettings;
};

let nextPendingSettingsId = 1;
const pendingSettings: PendingSettings[] = [];

export function snapshotQueuedChatRunSettings(
  state: ChatRuntimeState,
  options?: {
    deferModelResolution?: boolean;
    chatOwnedSamplingKeys?: RecommendedSamplingKey[];
    chatOwned?: { params: Partial<ChatRuntimeState["params"]>; inheritedParams?: InheritedParams };
    chatThinking?: boolean;
    modelIntent?: number;
  },
): QueuedChatRunSettings {
  const snapshot = {
    params: { ...state.params },
  } as QueuedChatRunSettings;
  for (const key of QUEUED_SETTING_KEYS) {
    Object.assign(snapshot, { [key]: state[key] });
  }
  snapshot.createImageEnabled = useCreateImageStore.getState().enabled;
  if (options?.chatOwnedSamplingKeys) {
    snapshot.chatOwnedSamplingKeys = [...options.chatOwnedSamplingKeys];
  }
  if (options?.chatThinking !== undefined) {
    snapshot.chatThinking = options.chatThinking;
  }
  if (options?.modelIntent !== undefined) {
    snapshot.modelIntent = options.modelIntent;
  }
  if (options?.deferModelResolution) {
    const { chatOwned, chatOwnedSamplingKeys = [] } = options;
    if (chatOwned) {
      snapshot.inheritedParams = chatOwned.inheritedParams;
      snapshot.inheritedParamKeys = [
        ...THREAD_SCOPED_PARAM_KEYS.filter((key) => chatOwned.params[key] === undefined),
        ...(chatOwnedSamplingKeys.includes("maxTokens") ? [] : ["maxTokens" as const]),
      ];
    }
    snapshot.params.checkpoint = "";
    snapshot.activeGgufVariant = null;
  }
  return snapshot;
}

export function resolveDeferredQueuedModelSettings(
  settings: QueuedChatRunSettings,
  resolved: Pick<ChatRuntimeState, "params" | "supportsTools">,
): QueuedChatRunSettings {
  return {
    ...settings,
    params: {
      ...settings.params,
      checkpoint: resolved.params.checkpoint,
    },
    supportsTools: resolved.supportsTools,
  };
}

export function shouldPersistRunModel(
  storedThread:
    | Partial<Pick<ThreadRecord, "modelId" | "modelGgufVariant" | "pairId" | "modelType">>
    | null
    | undefined,
  modelId: string,
  modelGgufVariant: string | null,
): boolean {
  if (!storedThread || !modelId) return false;
  if (
    storedThread.pairId &&
    storedThread.modelType !== "model1" &&
    storedThread.modelType !== "model2"
  ) return false;
  if (storedThread.modelId !== modelId) return true;
  return (
    modelGgufVariant != null &&
    modelGgufVariant !== (storedThread.modelGgufVariant ?? null)
  );
}

export function registerQueuedChatRunSettings(
  threadIds: string[],
  settings: QueuedChatRunSettings,
): number {
  const id = nextPendingSettingsId++;
  pendingSettings.push({
    id,
    threadIds: new Set(threadIds),
    settings,
  });
  return id;
}

export function addQueuedChatRunSettingsThreadIds(
  id: number,
  threadIds: string[],
): void {
  const entry = pendingSettings.find((candidate) => candidate.id === id);
  if (!entry) {
    return;
  }
  for (const threadId of threadIds) {
    if (threadId) {
      entry.threadIds.add(threadId);
    }
  }
}

export function discardQueuedChatRunSettings(id: number): void {
  const index = pendingSettings.findIndex((entry) => entry.id === id);
  if (index >= 0) {
    pendingSettings.splice(index, 1);
  }
}

export function discardQueuedChatRunSettingsForThread(
  threadId?: string | null,
): void {
  if (!threadId) {
    return;
  }
  for (let index = pendingSettings.length - 1; index >= 0; index -= 1) {
    if (pendingSettings[index].threadIds.has(threadId)) {
      pendingSettings.splice(index, 1);
    }
  }
}

export function consumeQueuedChatRunSettings(
  threadId?: string | null,
): QueuedChatRunSettings | null {
  const index = threadId
    ? pendingSettings.findIndex((entry) => entry.threadIds.has(threadId))
    : -1;
  // Never consume another chat's snapshot: queued chats can start concurrently.
  if (index < 0) {
    return null;
  }
  // Tool calls re-invoke the adapter; the queue discards this when idle.
  return pendingSettings[index].settings;
}
