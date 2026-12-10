// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { loadedContextFields } from "@/features/model-picker/model-config/per-model-config";
import { codeToolCanRun } from "../api/code-tool-placement";
import {
  parseExternalModelId,
  providerModelSupportsStudioTools,
  type ExternalProviderConfig,
} from "../external-providers";
import {
  getExternalMaxOutputTokens,
  getExternalReasoningCapabilities,
  providerHostsCodeExecution,
  providerSupportsBuiltinCodeExecution,
  providerSupportsBuiltinImageGeneration,
  providerSupportsBuiltinWebFetch,
  providerSupportsBuiltinWebSearch,
  providerSupportsPreserveThinking,
  resolveExternalReasoningEffort,
} from "../provider-capabilities";
import { resolvePreserveThinkingOnLoad, type useChatRuntimeStore } from "../stores/chat-runtime-store";

type ChatRuntimeStore = ReturnType<typeof useChatRuntimeStore.getState>;

/** One run's settings as if the chat had this connection model picked (chat-page's external pick writes
 *  the same fields to the store). A character bound to its own model speaks through it this way: only the
 *  run sees it, so the chat's selected model, and whatever is loaded locally, stay as they are. */
export function withBoundModel<T extends ChatRuntimeStore>(
  run: T,
  checkpoint: string,
  provider: ExternalProviderConfig | null,
): T {
  const modelId = parseExternalModelId(checkpoint)?.modelId;
  const providerType = provider?.providerType;
  const caps = getExternalReasoningCapabilities(providerType, modelId, {
    isReasoningProvider: provider?.isReasoningModel === true,
    baseUrl: provider?.baseUrl ?? null,
    apiType: provider?.apiType,
    reasoningConfig: provider?.reasoningConfig,
  });
  const supportsStudioTools = providerModelSupportsStudioTools(providerType, modelId) === true;
  const supportsBuiltinWebSearch = providerSupportsBuiltinWebSearch(providerType, modelId, provider?.baseUrl);
  const supportsBuiltinCodeExecution = providerSupportsBuiltinCodeExecution(
    providerType,
    modelId,
    provider?.baseUrl,
    provider?.apiType,
  );
  const supportsBuiltinImageGeneration = providerSupportsBuiltinImageGeneration(
    providerType,
    modelId,
    provider?.baseUrl,
    provider?.apiType,
  );
  const supportsBuiltinWebFetch = providerSupportsBuiltinWebFetch(providerType);
  const canRunCode = codeToolCanRun({
    hostedCodeExecutionForThisTurn: supportsBuiltinCodeExecution,
    providerHostsCodeExecution: providerHostsCodeExecution(providerType, provider?.baseUrl, provider?.apiType),
    supportsStudioTools,
  });
  const supportsPreserveThinking = providerSupportsPreserveThinking(providerType);
  const maxTokens = provider
    ? Math.min(run.params.maxTokens, getExternalMaxOutputTokens(providerType, modelId, provider.maxOutputTokens))
    : run.params.maxTokens;
  // The chat's toggles stay the user's; each is masked by what this model can do.
  const patch: Partial<ChatRuntimeStore> = {
    params: { ...run.params, checkpoint, maxTokens },
    modelLoading: false,
    activeModelIsLocal: false,
    activeGgufVariant: null,
    ...loadedContextFields(null),
    activeNativePathToken: null,
    activeNativePathExpiresAtMs: null,
    supportsReasoning: caps.supportsReasoning,
    reasoningAlwaysOn: caps.reasoningAlwaysOn,
    reasoningStyle: caps.reasoningStyle,
    supportsReasoningOff: caps.supportsReasoningOff,
    reasoningEffortLevels: caps.reasoningEffortLevels,
    reasoningEffortDefault: null,
    reasoningEffort: resolveExternalReasoningEffort({
      caps,
      providerType,
      apiType: provider?.apiType,
      current: run.reasoningEffort,
      pinned: null,
      restore: true,
    }),
    reasoningEnabled:
      caps.supportsReasoning && !caps.supportsReasoningOff ? true : run.reasoningEnabled,
    supportsPreserveThinking,
    preserveThinking: resolvePreserveThinkingOnLoad({ supports_preserve_thinking: supportsPreserveThinking }),
    supportsTools: supportsStudioTools,
    supportsBuiltinWebSearch,
    supportsBuiltinCodeExecution,
    supportsBuiltinImageGeneration,
    supportsBuiltinWebFetch,
    toolsEnabled: (supportsBuiltinWebSearch || supportsStudioTools) && run.toolsEnabled,
    codeToolsEnabled: canRunCode && run.codeToolsEnabled,
    imageToolsEnabled: (supportsBuiltinImageGeneration || supportsStudioTools) && run.imageToolsEnabled,
    webFetchToolsEnabled: supportsBuiltinWebFetch && run.webFetchToolsEnabled,
  };
  return { ...run, ...patch };
}
