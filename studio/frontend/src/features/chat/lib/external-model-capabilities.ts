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
  providerSupportsPreserveThinking,
} from "../provider-capabilities";
import {
  CHAT_CODE_TOOLS_ENABLED_KEY,
  CHAT_TOOLS_ENABLED_KEY,
  CHAT_WEB_FETCH_TOOLS_ENABLED_KEY,
  loadOptionalBool,
  rememberedModelPill,
  resolvePreserveThinkingOnLoad,
  resolveToolsEnabledOnLoad,
  threadScopedOverride,
  type useChatRuntimeStore,
} from "../stores/chat-runtime-store";

type ChatRuntimeState = ReturnType<typeof useChatRuntimeStore.getState>;

// Open chat's pills, then New chat's remembered ones; else a model switch reverts to global.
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

/**
 * What a connected model can do, and the pills and Thinking a chat on it gets. The model picker and
 * the checkpoint effect both apply this, so a new per-model setting cannot reach only one of them.
 * The effort level stays with the callers: a pick takes the model's default, a resync keeps the chat's.
 */
export function externalModelCapabilities({
  checkpoint,
  provider,
  modelId,
  reasoning,
  keepsChoices,
  reasoningEnabled,
}: {
  checkpoint: string;
  provider: ExternalProviderConfig | null | undefined;
  modelId: string | undefined;
  reasoning: ExternalReasoningCapabilities;
  /** The chat was already on this model, so it keeps its own choices over a fresh pick's defaults. */
  keepsChoices: boolean;
  reasoningEnabled: boolean;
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
  // Unsloth runs Search and Code itself for any capable provider, so a self-hosted connection has no
  // hosted flag to key off; keying on those alone dropped the saved preference.
  const supportsTools =
    providerModelSupportsStudioTools(providerType, modelId) === true;
  const supportsPreserveThinking =
    providerSupportsPreserveThinking(providerType);
  // Kimi's k2.6/k2.5 default to thinking enabled server-side, so the Think pill comes up clicked. Search stays
  // off; the composer's mutual-exclusion handlers flip the two. Per https://platform.kimi.ai/docs/models.
  const isFreshKimiPick =
    !keepsChoices && kimiSearchExcludesThinking(providerType, modelId);
  // The chat's saved Thinking: the outgoing model may have constrained the live flag.
  const chatThinking = keepsChoices
    ? (threadScopedOverride("reasoningEnabled") ?? reasoningEnabled)
    : reasoningEnabled;
  // Web search on by default only for Anthropic and OpenAI, both with structured citations.
  // OpenRouter and Kimi work on opt-in but are less reliable.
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
    supportsPreserveThinking,
    preserveThinking: resolvePreserveThinkingOnLoad({
      supports_preserve_thinking: supportsPreserveThinking,
    }),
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

/**
 * A pick that stopped a local load is applied again once that load has ended, in case it cleared the
 * model. If the pick stood, what the user set on the composer meanwhile is newer than the patch.
 */
export function withNewerChoices(
  patch: Partial<ChatRuntimeState>,
  live: ChatRuntimeState,
  checkpoint: string,
): Partial<ChatRuntimeState> {
  if (live.params.checkpoint !== checkpoint) return patch;
  return {
    ...patch,
    toolsEnabled: live.toolsEnabled,
    codeToolsEnabled: live.codeToolsEnabled,
    webFetchToolsEnabled: live.webFetchToolsEnabled,
    deepResearchEnabled: live.deepResearchEnabled,
    reasoningEnabled: live.reasoningEnabled,
    reasoningEffort: live.reasoningEffort,
    preserveThinking: live.preserveThinking,
  };
}
