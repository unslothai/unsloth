// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { codeToolCanRun } from "../api/code-tool-placement";
import {
  type ExternalProviderConfig,
  providerModelSupportsStudioTools,
} from "../external-providers";
import {
  type ExternalReasoningCapabilities,
  kimiSearchExcludesThinking,
  providerHostsCodeExecution,
  providerSupportsBuiltinCodeExecution,
  providerSupportsBuiltinImageGeneration,
  providerSupportsBuiltinWebFetch,
  providerSupportsBuiltinWebSearch,
} from "../provider-capabilities";
import {
  CHAT_CODE_TOOLS_ENABLED_KEY,
  CHAT_TOOLS_ENABLED_KEY,
  CHAT_WEB_FETCH_TOOLS_ENABLED_KEY,
  loadOptionalBool,
  rememberedModelPill,
  resolveToolsEnabledOnLoad,
  threadScopedOverride,
  useChatRuntimeStore,
} from "../stores/chat-runtime-store";

type ChatRuntimeState = ReturnType<typeof useChatRuntimeStore.getState>;

function savedPill(
  key: "toolsEnabled" | "codeToolsEnabled" | "webFetchToolsEnabled",
  storageKey: string,
  checkpoint: string,
): boolean | null {
  return (
    threadScopedOverride(key) ??
    rememberedModelPill(key, checkpoint) ??
    loadOptionalBool(storageKey)
  );
}

export function externalModelCapabilities({
  checkpoint,
  provider,
  modelId,
  reasoning,
  keepsChoices,
}: {
  checkpoint: string;
  provider: ExternalProviderConfig | null | undefined;
  modelId: string | undefined;
  reasoning: ExternalReasoningCapabilities;
  keepsChoices: boolean;
}) {
  const providerType = provider?.providerType;
  const baseUrl = provider?.baseUrl;
  const apiType = provider?.apiType;
  const supportsBuiltinWebSearch = providerSupportsBuiltinWebSearch(
    providerType,
    modelId,
    baseUrl,
  );
  const supportsBuiltinCodeExecution = providerSupportsBuiltinCodeExecution(
    providerType,
    modelId,
    baseUrl,
    apiType,
  );
  const supportsBuiltinWebFetch = providerSupportsBuiltinWebFetch(providerType);

  const supportsTools =
    providerModelSupportsStudioTools(providerType, modelId) === true;

  const isFreshKimiPick =
    !keepsChoices && kimiSearchExcludesThinking(providerType, modelId);

  const { reasoningEnabled } = useChatRuntimeStore.getState();
  const chatThinking = keepsChoices
    ? (threadScopedOverride("reasoningEnabled") ?? reasoningEnabled)
    : reasoningEnabled;
  const searchOnByDefault =
    supportsBuiltinWebSearch &&
    (providerType === "anthropic" || providerType === "openai");
  const canSearch = supportsBuiltinWebSearch || supportsTools;
  const canRunCode = codeToolCanRun({
    hostedCodeExecutionForThisTurn: supportsBuiltinCodeExecution,
    providerHostsCodeExecution: providerHostsCodeExecution(
      providerType,
      baseUrl,
      apiType,
    ),
    supportsStudioTools: supportsTools,
  });
  return {
    supportsReasoning: reasoning.supportsReasoning,
    reasoningAlwaysOn: reasoning.reasoningAlwaysOn,
    reasoningStyle: reasoning.reasoningStyle,
    supportsReasoningOff: reasoning.supportsReasoningOff,
    reasoningEffortLevels: reasoning.reasoningEffortLevels,
    reasoningEffortDefault: reasoning.fallbackEffort ?? null,
    reasoningEnabled:
      (reasoning.supportsReasoning &&
        (!reasoning.supportsReasoningOff || isFreshKimiPick)) ||
      chatThinking,
    supportsTools,
    deepResearchEnabled: resolveToolsEnabledOnLoad(supportsTools, checkpoint)
      .deepResearchEnabled,
    supportsBuiltinWebSearch,
    supportsBuiltinCodeExecution,
    supportsBuiltinImageGeneration: providerSupportsBuiltinImageGeneration(
      providerType,
      modelId,
      baseUrl,
      apiType,
    ),
    supportsBuiltinWebFetch,
    toolsEnabled:
      canSearch &&
      !isFreshKimiPick &&
      (savedPill("toolsEnabled", CHAT_TOOLS_ENABLED_KEY, checkpoint) ??
        searchOnByDefault),
    codeToolsEnabled:
      canRunCode &&
      (savedPill("codeToolsEnabled", CHAT_CODE_TOOLS_ENABLED_KEY, checkpoint) ??
        false),
    // Default Fetch off (Anthropic bills per fetch); deliberate opt-in.
    webFetchToolsEnabled:
      supportsBuiltinWebFetch &&
      (savedPill(
        "webFetchToolsEnabled",
        CHAT_WEB_FETCH_TOOLS_ENABLED_KEY,
        checkpoint,
      ) ??
        false),
  } satisfies Partial<ChatRuntimeState>;
}

// A cancelled load can clear the selection. Only the surviving pick has live choices.
export function withNewerChoices(
  patch: Partial<ChatRuntimeState>,
  live: ChatRuntimeState,
  checkpoint: string,
): Partial<ChatRuntimeState> {
  if (live.params.checkpoint !== checkpoint) return patch;
  return {
    ...patch,
    toolsEnabled: live.pillsUnderResearch?.toolsEnabled ?? live.toolsEnabled,
    codeToolsEnabled:
      live.pillsUnderResearch?.codeToolsEnabled ?? live.codeToolsEnabled,
    webFetchToolsEnabled: live.webFetchToolsEnabled,
    deepResearchEnabled: live.deepResearchEnabled,
    reasoningEnabled: live.reasoningEnabled,
    reasoningEffort: live.reasoningEffort,
    preserveThinking: live.preserveThinking,
  };
}
