// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- The characters barrel reaches back into @/features/chat (an import cycle).
import {
  characterOutbound,
  prepareCharacterCountRun,
  prepareCharacterRun,
  resolveCharacterTurn,
  type CharacterRun,
} from "@/features/characters/chat-runtime";
import { restoreDisplacedChatModel, speakerModelRun } from "@/features/characters/speaker-model-run";
import { assistantMcpServerIds } from "@/features/characters/assistant-mcp";
import type { ModelStamp } from "../model-switch";
import { estimateTokenCount } from "@/lib/estimate-tokens";
import { ASK_USER_TOOL_NAME, askUserSkipped } from "../utils/ask-user";
import { useChatPreferencesStore } from "../stores/chat-preferences-store";
import { hasChatFullAccess, withChatFullAccess } from "../utils/chat-full-access";
import { notifyChatImageToolSettled } from "./chat-image-tool-events";

import { attachedMediaUnavailableReason } from "../lib/attached-media-gate";
import { readGenerationProgress } from "../lib/generation-progress";
import { connectionModelLabel } from "../claude-agent";
import { externalModelLabel } from "../lib/external-model-label";
import { minPSamplingPayload } from "../lib/min-p-policy";
import {
  createMinPRecoveryGuard,
  invalidateMinPRecoveries,
  shouldOfferMinPRecovery,
} from "../lib/min-p-recovery";
import {
  type ImageDisclosure,
  modelVisibleMessage,
  toolOnlyImages,
} from "./mcp-image";
import {
  engineLaunchFieldsFromParams,
  nonStackEngineFields,
} from "../lib/engine-launch-fields";
import { llamaServerLoadFields } from "../lib/load-request";
import {
  clearedServerTuningState,
  committedMlxServerTuningState,
  committedServerTuningState,
} from "../lib/server-tuning-fields";
import { authFetch, getAuthSessionEpoch, getAuthToken, refreshSession } from "@/features/auth";
import { translate } from "@/i18n";
import { applyRememberedToolApproval } from "../tool-approval";
import { isNpuModelId } from "@/features/npu";
import { type MessageWithFiles, addNamedLines } from "../named-lines";
import { withSandboxAttachmentPaths } from "../sandbox-attachments";
import { prepareHfTokenForUse } from "@/features/hf-auth";
import { DOWNLOAD_KIND } from "@/features/hub/download-manager/constants";
import {
  downloadManager,
  jobKeyOf,
  selectActiveJob,
  subscribeJobListeners,
  useDownloadManagerStore,
} from "@/features/hub/download-manager/download-manager-controller";
import {
  type LocalModelInfo,
  listLocalModels,
} from "@/features/hub/inventory/api";
import { isHiddenModelId } from "@/features/hub/lib/hidden-models";
// eslint-disable-next-line no-restricted-imports -- Avoid the hub barrel's React and download-manager exports.
import {
  modelDisplayName,
  pinnedCheckpoint,
  servedCheckpoint,
} from "@/features/hub/lib/model-identity";
import { isTranslationHeldSlot, isTranslationOnlyRepo } from "@/lib/translation-models";
import { isOtherCacheSnapshot } from "@/features/model-picker/inventory/local-cache-snapshot";
import {
  type PerModelConfig,
  isServedByLlamaCpp,
  resumesThought,
  isServedByMlx,
  loadedContextFields,
  resolveInitialConfig,
} from "@/features/model-picker/model-config/per-model-config";
import { loadManagedLlamaFlags } from "@/features/model-picker/api/llama-flags";
import { fetchLoadExtraArgs, resolvePickConfig } from "@/features/model-picker/api/model-overrides";
import {
  dropShadowedExtraArgs,
  sanitizeStoredExtraArgs,
} from "@/features/model-picker/model-config/llama-extra-args";
import { fetchDeviceType, usePlatformStore } from "@/config/env";
import { resolveSpeculativeType } from "@/lib/speculative-modes";

import { settleProjectApps } from "./project-apps";
import { settleChatSkills } from "./project-skills";

const skillsForTools = async (projectId: string | null, messages: Parameters<typeof userTexts>[0]) => {
  const skills = await settleChatSkills(projectId, userTexts(messages).join("\n"));
  return useSkillsSwitchStore.getState().on === false ? [] : skills;
};

function messageText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) =>
      part && typeof part === "object" && typeof (part as { text?: unknown }).text === "string"
        ? (part as { text: string }).text
        : "",
    )
    .join(" ");
}

function userTexts(
  messages: readonly { role?: string; content?: unknown }[],
): string[] {
  return messages
    .filter((message) => message?.role === "user")
    .map((message) => messageText(message.content));
}
import { endBrowserAgentRun } from "@/features/browser/agent/agent-store";
import { browserAgentToolsForTurn, noteBrowserToolsOffered } from "@/features/browser/agent/tools";
import { type SideChatMessage, sentTokens, sideChatTurns, withLongerFiles } from "../lib/side-chat";
import { taskListTools } from "../lib/task-list";
import { computerUseAsk } from "@/features/computer-use/summary";
import { kbRagScope } from "../utils/rag-source";
import { sandboxPathsFrom } from "../utils/sandbox-paths";
import { computerUseToolsForTurn } from "@/features/computer-use/tools";
import { threadOfChatKey } from "@/features/browser/editor-preview-tab";
import { shownBrowserChat } from "@/features/browser/panel-availability";
import { threadOfChat } from "../side-chat-return";
import { projectHasSources } from "@/features/rag/api/rag-api";
import { takeTemporaryChatDraft } from "../utils/temporary-chat-draft";
import {
  IMAGE_SENTINEL_TOOLS,
  PICTURE_CHAT_TOOLS,
  SANDBOX_FILE_TOOLS,
  SANDBOX_RUN_TOOLS,
  editedSandboxReceiptPath,
  extractCreatedFiles,
  folderSession,
  isSandboxFileList,
  isSandboxToolResult,
  type SandboxFile,
  sandboxSessionIdFor,
  withRowAfterMove,
} from "@/components/assistant-ui/sandbox-files";
import { noteUnansweredApproval } from "@/components/assistant-ui/tool-arg-text";
import { apiUrl } from "@/lib/api-base";
import {
  type McpUiToolResult,
  extractMcpUiEnvelope,
  isMcpUiToolResult,
  mcpUiReplayImages,
} from "../mcp-apps/mcp-ui";
import { isMcpToolName } from "../utils/mcp-tool-name";
import { parseNetworkRequest } from "../utils/network-request";
import { messageAllowing } from "../utils/typed-sites";
import { userMessageIdRequestField } from "../utils/rewind";
import {
  type McpImage,
  planMcpImageBound,
  mcpImagesEnvelope,
  isImageToolName,
  splitMcpImages,
} from "./mcp-images";
import {
  answerTextFromParts,
  extractSearchImages,
  imageTitleNamesSubject,
  isSearchImageEntry,
  isSearchImagesToolResult,
  missingListSubjects,
  SEARCH_IMAGE_TOOL,
  searchResultText,
  stripSearchImageTokens,
  type SearchImageEntry,
  type SearchImagesToolResult,
} from "../search-images/search-images";
import {
  STRATA_CATALOG_REPO,
  engineForModel,
  loadPathForEngine,
  templateOverrideForEngine,
} from "@/lib/managed-engine";
import { parseParamCountB } from "@/lib/model-size";
import { createLoadingToastIcon, toast } from "@/lib/toast";
import { notifyPromptQueueRunFailed } from "../utils/prompt-queue-boundary";
import { systemPromptClock } from "../utils/system-prompt-clock";
import {
  providerCompactionConnectionKey,
  providerCompactionForTarget,
  providerCompactionPart,
} from "../utils/provider-compaction";
import {
  adoptPreStreamRunReservation,
  findPreStreamRunReservation,
  pickerOfPreStreamRun,
  preStreamRunThreadIdsForAdapter,
  releasePreStreamRunForThreadIds,
  releasePreStreamRunReservation,
} from "../utils/pre-stream-run-reservation";
import { readThreadCreationClaim } from "../utils/chat-thread-creation-claim";
import { boundedMcpServerIds, withRunThreadScopedSettings } from "../utils/thread-scoped-settings";
import { contextUsageMarkers, threadBranchRecords } from "../utils/saved-context-usage";
import { contextUsageReasoningKey } from "../utils/context-usage-reasoning";
import {
  apiCompactionRequestFields,
  autoCompactPercentForModel,
  cloudCompactionTrigger,
  effectiveAutoCompactPercent,
  ggufCompactionRequestFields,
  localCompactionTrigger,
} from "../utils/auto-compaction";
import { tabCloseRunFields } from "../utils/keep-running-when-tab-closed";
import { requestHoldsPaste, splitInlinePastes } from "../utils/pasted-text";
import {
  chatAutoCompactPercent,
  localAutoCompactPercent,
  localCompactionFields,
  modelAutoCompactPercent,
  localSamplingFields,
} from "../utils/local-request-fields";
import { resolveModelCatalogEntry } from "../model-catalog";
import { prepareComparePaneRun } from "../compare-run-ownership";
import {
  lengthIncompleteReason,
  lengthStopCause,
  windowEvidenceCount,
} from "./generation-length";
import {
  studioToolHistoryRequestFields,
  type ToolHistoryMessage,
} from "../utils/studio-tool-history";
import {
  newDeepResearchHandoff,
  readDeepResearchToolEvent,
} from "../utils/deep-research-handoff";
import {
  consumeQueuedChatRunSettings,
  snapshotQueuedChatRunSettings,
} from "../utils/queued-chat-run-settings";
import { persistChatModelSelection, unsentChatId } from "../utils/chat-model-selection-persistence";
import { afterModelWait, awaitsLocalPick, keepsConnectedModel, runtimeForPick, unsavedChat, type LocalPick } from "../utils/local-pick";
import {
  mergeQueuedModelCapabilities,
  type QueuedModelCapabilities,
} from "../utils/queued-model-capabilities";
import type { MessageTiming, ToolCallMessagePart } from "@assistant-ui/core";
import {
  addPass,
  type PriorPassTiming,
  withPriorServerTimings,
  withPriorTiming,
} from "../utils/continued-timing";
import {
  consumeServerTimingChunk,
  createStreamTimingState,
  resolveStreamServerTimings,
  type StreamTimingChunk,
} from "../utils/server-timings";
import type { ChatModelAdapter, ChatModelRunResult } from "@assistant-ui/react";
import { parsePartialJsonObject } from "assistant-stream/utils";
import {
  CLAUDE_AGENT_PROVIDER_TYPE,
  type ExternalProviderConfig,
  externalModelTakesVideo,
  savedConnectionFields,
  isExternalModelId,
  isPromptCacheTtl,
  loadExternalProviders,
  parseExternalModelId,
  providerModelSupportsStudioTools,
  providerModelSupportsVision,
  providerModelTakesMcpImages,
  supportsProviderPromptCacheTtl,
  supportsProviderPromptCaching,
  toExternalBackendProviderType,
  isGeminiApiProviderType,
  REMOTE_UNSLOTH_PROVIDER_TYPE,
} from "../external-providers";

import {
  localToolExchangeIndexes,
  addCodexReasoning,
  codexLocalToolRoundId,
  codexReasoningForToolCalls,
  readCodexReasoning,
  readOpenAIResponsesReasoning,
  shouldReplayAssistantReasoning,
  startsNewCodexToolRound,
  type CodexReasoningLedger,
} from "../codex-reasoning";
import { type ClaudeSteps, claudeParents, claudeStepFor, withClaudeStep } from "../claude-steps";
import {
  toolModelNoteTarget,
  toolModelSuffixExtraContent,
  withToolModelSuffix,
} from "../tool-model-suffix";
import {
  type GeminiContinuationReplay,
  type GeminiContinuationReplayTurn,
  type GeminiAnswerReplayPart,
  type GeminiThoughtReplayPart,
  type PositionedGeminiAnswerReplayPart,
  type PositionedGeminiThoughtReplayPart,
  appendGeminiAnswerReplayPart,
  appendGeminiThoughtReplayPart,
  geminiAnswerReplayParts,
  geminiContinuationReplayEntries,
  geminiThoughtReplayParts,
  pinGeminiAnswerReplayParts,
  pinGeminiTextThoughtSignature,
  pinGeminiThoughtReplayParts,
  readGeminiContinuationReplay,
  withGeminiAnswerReplayParts,
  withGeminiThoughtReplayParts,
} from "../gemini-thought-replay";

import {
  createBoundaryScan,
  mergedToolCallArgumentsText,
  splitTopLevelJsonObjects,
  streamedToolCallArguments,
  toolCallArgumentsText,
  toolCallReplayArguments,
} from "../tool-call-arguments";
import {
  bindStreamedToolCallCard,
  findStreamedToolCallPartIndex,
  mintStreamedToolCallId,
  resolveToolCallPartId,
} from "../tool-call-id";

import { buildResearchInferenceRequest } from "../research-inference-request";
import { customReasoningRequestFields } from "../custom-reasoning";
import { pickFriendlyContainerName } from "../lib/friendly-names";
import {
  buildExternalRoutingFields,
  type ExternalRoutingUnavailableReason,
  resolveExternalRouting,
} from "../utils/chat-title";
import {
  committedReasoningBudget,
  engineParamsFrom,
  loadedModelState,
  reasoningCapsFromLoad,
  resolveInferenceCheckpointId,
  tryAdoptServerActiveModel,
} from "../lib/apply-inference-status-to-store";
import { isDisplacedChatSelection } from "../lib/displaced-chat-model";
import { isIdleUnloadedStatus, isSpeechOnlyStatus } from "../lib/speech-only-status";
import {
  beginServerModelWait,
  statusPollSignal,
} from "../lib/server-model-wait";
import { pollSignal, withAbort } from "@/features/hub/lib/abort-signals";
import {
  readIdleUnloadArmed,
  syncInferenceStatusToStore,
  syncModelCapabilities,
} from "../hooks/use-chat-model-runtime";
import { unmarkedFolder } from "../hooks/use-chat-projects";
import {
  clampReasoningEffortToLevels,
  reasoningEffortOnLoad,
  reasoningIsOn,
  researchReasoningRequested,
  thinkingIsOff,
  externalMaxOutputTokensNeedsConnectionCap,
  externalStopWindow,
  externalRequestMaxTokens,
  getPublishedExternalMaxOutputTokens,
  getGroundedExternalMaxOutputTokens,
  getExternalReasoningCapabilities,
  providerModelReplaysReasoning,
  providerSupportsPreserveThinking,
  getProviderCapabilities,
  limitSamplingTemperature,
  providerHostsCodeExecution,
  providerSupportsBuiltinCodeExecution,
  providerSupportsBuiltinImageGeneration,
  providerSupportsBuiltinWebFetch,
  providerSupportsBuiltinWebSearch,
  providerSupportsFastMode,
} from "../provider-capabilities";
import { selectCodeToolNames } from "./code-tool-placement";
import { connectAppTool } from "../utils/connect-app";
import { skillToolNames } from "./skill-tools";
import { useSkillsSwitchStore } from "../stores/skills-switch-store";
import { noteMcpToolUse } from "../stores/plus-menu-prefs-store";
import { type PaidPicture, paidPictureFrom } from "../paid-picture";
import { useCreateImageStore } from "../stores/create-image-store";
import {
  connectedGeneratorForTurn,
  createImageGeneratorForTurn,
  createImageModelReady,
  localCreateImageSwapAllowed,
} from "../create-image-ready";
import {
  createImageTurnTools,
  ensureUnslothToolsServer,
  withLocalCreateImage,
} from "../create-image-mode";
import {
  createMcpServer,
  listMcpServers,
  updateMcpServer,
} from "./mcp-servers-api";
import { useGlobalSystemPromptStore } from "../stores/global-system-prompt-store";
import { ragScopeContextLength } from "./rag-context-length";
import {
  type PendingImageEditReference,
  type RagAutoInject,
  GPU_LAYERS_AUTO,
  reconcilePersistedGpuIds,
  resolveSpeculativeSettingsForLoad,
  localPreserveThinkingField,
  resolvePreserveThinkingOnLoad,
  resolveToolsEnabledOnLoad,
  saveSpeculativeType,
  awaitThreadScopedPairing,
  awaitPendingQwenDefaultsMigration,
  flushPendingChatSettings,
  codeToolsOn,
  withChatOwnedSettings,
  loadedModelParams,
  withDeepResearchSpent,
  withLoadedModelOverrides,
  withModelMemory,
  localMediaToolsForTurn,
  chatOwnedSamplingKeys,
  noteLoadedModelReasoningMode,
  openChatTokens,
  chatOwnsReasoningEffort,
  reasoningEffortSaved,
  useChatRuntimeStore,
} from "../stores/chat-runtime-store";
import {
  RECOMMENDED_SAMPLING_KEYS,
  type RecommendedSamplingKey,
  loadedContextForParams,
  localMaxTokensCeiling,
  mergeBackendRecommendedInference,
  recommendedValuesForPick,
  unreportedWindowMaxTokens,
  resolveFitMaxSeqLength,
  resolveExplicitCtxPin,
  retainedContextPin,
  replayMaxTokensCap,
} from "../presets/preset-policy";
import { resolveQwenThinkingParams } from "../utils/qwen-sampling-table";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the model-picker index pulls in chat.
import {
  localReasoningEffort,
  pinnedReasoningEnabled,
  reasoningDefaultOnLoad,
  resolveReasoningEnabledOnLoad,
} from "@/features/model-picker/components/model-selector/reasoning-enabled-pin";
import { reconcileTensorSplit } from "@/hooks/gpu-tensor-split";
import { ensureGpuDeviceCache } from "@/hooks/use-gpu-info";
import { useExternalProvidersStore } from "../stores/external-providers-store";
import { takeThreadCompactionRequest } from "../stores/compact-request-store";
import { withComparePaneReasoning } from "../stores/compare-reasoning-store";
import { withChatMaxTokens, withCompareSettings } from "../stores/compare-settings-store";
import { withComparePaneQwenSampling } from "../utils/qwen-params";
import {
  shouldPreserveFullOutput,
  toolOutputKey,
  SIDE_CHAT_TOOL_SCOPE,
  toolPaneScope,
  toolThreadScope,
} from "../tool-output-scope";
import type { ModelType, ThreadRecord } from "../types";
import { isMultimodalResponse } from "../types/api";
import type {
  CpuFallbackReason,
  MmprojFallbackReason,
  GgufVariantDetail,
  InferenceStatusResponse,
  LoadModelRequest,
  LoadModelResponse,
  OpenAIChatChunk,
  OpenAIChatCompletionsRequest,
  OpenAIChatMessage,
  OpenAIMessageContent,
  OpenAIReasoningContentPart,
  ProviderCompactionContentPart,
} from "../types/api";
import { type InferenceParams, modelReadsSamplingSeed } from "../types/runtime";
import { loadFallbackNotice } from "../utils/mmproj-fallback";
import {
  getSettledReply,
  getStoredChatThread,
  getStoredChatThreadReadResult,
  getStoredChatProject,
  isThreadIncognito,
  noteStoppedByUser,
  listStoredChatThreads,
  listStoredChatMessages,
  saveStoredChatMessage,
  updateStoredChatThread,
} from "../utils/chat-history-storage";
import {
  readLastLocalModelLoad,
  recordLastLocalModelLoad,
  type LastLocalModelKind,
  type LastLocalModelLoad,
} from "../utils/last-local-model-load";
import {
  failureLabelFor,
  rememberedMissNote,
  sameVariant,
  withRememberedMiss,
} from "../utils/auto-load-remembered";
import { createRetryableSharedRead } from "../utils/retryable-shared-read";
import {
  createImageGateRunOwner,
  getImageInputUnavailableReason,
} from "../utils/image-input-support";
import {
  appendCompactionMarker,
  COMPACTION_FAILURE_TEXT,
  COMPACTION_NOTICE_LABEL,
  COMPACTION_NOTICE_TEXT,
  type CompactionFailureReason,
  type CompactionMarker,
  compactionAnchorToolCallId,
  compactionNoticeKind,
  historyCannotHelp,
  latestTurnIsTheProblem,
  latestTurnOwnTokens,
  mergeContextTruncation,
  promptWasShortened,
} from "../utils/context-truncation";
import {
  createThinkTagTracker,
  deltaReasoningText,
  extractDeltaText,
  markLiteralThinkTags,
  parseAssistantContent,
} from "../utils/parse-assistant-content";
import { audioPlayerTag, replayTextWithoutClips } from "../utils/audio-player-tag";
import { createSegmentedAssistantText } from "../utils/incremental-assistant-content";
import {
  createTrailingPlaceholderWatch,
  stripTrailingTemplatePlaceholder,
} from "../utils/trailing-template-placeholder";
import {
  MAX_HELD_CHARS,
  TRAILING_PUBLISH,
  createStreamPublishGate,
  withTrailingPublish,
} from "../utils/stream-pacing";
import { createToolOutputBuffer } from "../utils/tool-output-buffer";
import {
  countReasoningGroups,
  createReasoningDurationTracker,
  lastReasoningGroupTextLength,
} from "../utils/reasoning-duration";
import { canSpeakReplyDirectly, readReplyAloud } from "../voice/spoken-reply";
import { resolveLoadMaxSeqLength } from "../presets/preset-policy";
import type { CachedGgufRepo, CachedModelRepo } from "./chat-api";
import {
  budgetImpliesTruncation,
  CONTINUE_INSTRUCTION,
  carriedThought,
  continuationSeed,
  createContinuationMerger,
  hasRenderableContent,
  incompleteLabel,
  incompleteReasonAfterError,
  type IncompleteReason,
  isRestart,
  noteRunStartedThisSession,
  readIncompleteInfo,
  resolveIncompleteReason,
  readContinuationRequest,
  rejectsAssistantPrefill,
  resumesExactly,
} from "../utils/continuation";
import {
  claimLiveGenerationRun,
  forgetServerActiveGenerationRun,
  generationChunkCountsTowardTiming,
  generationChunkHasSubstantiveDelta,
  generationChunksWereDropped,
  generationIsSettled,
  releaseLiveGenerationRun,
  requestParsesThinkTags,
  usageCacheWriteTokens,
  usageRateDetails,
} from "../utils/chat-generation-recovery";
import {
  generateAudio,
  GenerationLengthError,
  createReasoningOnlyLengthCheck,
  offersKvCacheHint,
  fetchGgufStagedMetadata,
  getChatAgentsMd,
  getInferenceStatus,
  listCachedGguf,
  listCachedModels,
  listCachedStrataModels,
  listGgufVariants,
  LoadModelError,
  loadModel,
  newResumableStreamId,
  endingAtTokenLimit,
  streamChatCompletions,
  StreamInterruptedError,
  validateModel,
  resolveNetworkRequest,
} from "./chat-api";
import {
  type AgentsMdRecord,
  agentsMdEditCount,
  composeChatInstructions,
  EMPTY_AGENTS_MD,
  waitForProjectInstructions,
} from "../utils/agents-md";
import { holdTemporaryChat } from "../utils/temporary-chat-end";
import {
  createOpenAIContainer,
  listOpenAIContainers,
} from "./openai-containers";
import { runLoadedDecision } from "./decision-api";
import { formatDecisionResult } from "../lib/decision-result";
import {
  decisionQuestionReady,
  decisionQuestionToWire,
  useDecisionConfigStore,
} from "../stores/decision-config-store";
import { isProviderKeyRotationError, listProviderConfigs } from "./providers-api";
import { watchSandboxCheck } from "./sandbox-capability";
import {
  beginExternalResearchFollow,
  ingestResearchUpdate,
  terminalResearchStatuses,
  useResearchRunStore,
  watchResearchRun,
} from "../stores/research-run-store";
import {
  documentCitationToSource,
  isSafeNavigableSourceUrl,
  parseSourcesFromResult,
} from "../utils/document-citation-source";
import { mergeGoogleNativeParts } from "../utils/google-native-parts";
import { cancelResearchHandoff, cancelResearchRun, createResearchRun } from "./research-api";
import type { CreateResearchRunInput, ResearchMessageMetadata } from "../types/research";
import {
  askChatGenerationSupport,
  cancelChatGenerationRun,
  ChatGenerationStalledError,
  chatGenerationStopPlan,
  isLegacyFallbackChatGenerationAdmissionError,
  isRequestNotStoredError,
  type ChatGenerationRun,
  type ChatGenerationStatus,
  createChatGenerationRunUntilAbort,
  explicitStopSignal,
  followChatGenerationRun,
  supportsChatGenerationRuns,
} from "./chat-generation-api";
import {
  isDurableRunCandidate,
  noteRequestNotStored,
  requestIsNotStored,
  turnRequiresLegacyStream,
} from "./durable-gate";
import {
  forgetPageBoundReply,
  stopRepliesWaitingOnThisPage,
  trackPageBoundReply,
} from "../utils/page-bound-replies";
import {
  evictedSlotsFrom,
  resyncEvicted,
  toastEvicted,
} from "@/lib/evicted-toast";
import {
  type OffloadCounts,
  expertSpillNote,
  offloadCountsFrom,
  offloadWarning,
} from "../lib/partial-offload";

function askUserTool(interactive = true): string[] {
  return interactive && useChatPreferencesStore.getState().followUpQuestions ? [ASK_USER_TOOL_NAME] : [];
}

// The tool stays listed: without it the server would read the whole chat again.
function noQuestionsField(
  messages: Parameters<typeof userTexts>[0],
  queued: boolean,
  interactive: boolean,
): { no_questions?: "skipped" | "queued" } {
  if (!askUserTool(interactive).length) return {};
  const last = [...messages].reverse().find((message) => message.role === "user");
  if (last && askUserSkipped(messageText(last.content), translate("askUser.skipMessage"))) return { no_questions: "skipped" };
  return queued ? { no_questions: "queued" } : {};
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", (event) => {
    // A persisted page can come back and answer.
    if (!event.persisted) stopRepliesWaitingOnThisPage(useChatRuntimeStore.getState().toolConfirmations);
  });
}

function resumableLegacyStream(runId: string): { id: string; stop: () => void } {
  const id = newResumableStreamId();
  let refreshed = false;
  const stop = async (attempt = 0): Promise<void> => {
    try {
      // Plain fetch: a 401 must not log the user out mid-stop.
      const token = getAuthToken();
      const response = await fetch(apiUrl(`/v1/chat/completions/resume/${id}`), {
        method: "DELETE",
        headers: token ? { Authorization: `Bearer ${token}` } : {},
        keepalive: true,
      });
      if (response.status === 401 && !refreshed) {
        refreshed = true;
        if (await refreshSession()) return stop(attempt);
      }
      if (response.status < 500) return;
    } catch {
      // Offline: retry below.
    }
    if (attempt < 20) setTimeout(() => void stop(attempt + 1), Math.min(1_000 * 2 ** attempt, 30_000));
  };
  trackPageBoundReply(runId, () => void stop());
  return { id, stop: () => void stop() };
}

function reportEvicted(loadResp: unknown): void {
  const slots = evictedSlotsFrom(loadResp);
  toastEvicted(slots);
  resyncEvicted(slots, "chat");
}

// Small models (<=9B) answer from memory, so "auto" forces retrieval for them.
const AUTOINJECT_AUTO_MAX_SIZE_B = 9;

const EXTERNAL_ROUTING_REFUSALS: Record<
  ExternalRoutingUnavailableReason,
  { title: string; description: string; error: string }
> = {
  "connection-missing": {
    title: "Provider not found.",
    description: "Open Settings → Model providers and add it again.",
    error: "Provider not found.",
  },
  "missing-api-key": {
    title: "Missing API key for selected provider.",
    description: "Open Settings → Model providers and set the API key again.",
    error: "Missing provider API key.",
  },
};

class ChatGenerationTerminalError extends Error {
  readonly generationStatus: "cancelled" | "failed";

  constructor(generationStatus: "cancelled" | "failed", message: string) {
    super(message);
    this.name = "ChatGenerationTerminalError";
    this.generationStatus = generationStatus;
  }
}

type ThreadRecordReader = () => Promise<ThreadRecord | undefined>;

function resolveAutoInject(mode: RagAutoInject, checkpoint: string): boolean {
  if (mode === "on") return true;
  if (mode === "off") return false;
  const size = parseParamCountB(checkpoint);
  return size === null || size <= AUTOINJECT_AUTO_MAX_SIZE_B;
}

interface ServerUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  // context_tokens: Studio tool loops' context after the turn; total_tokens re-counts earlier completions.
  context_tokens?: number;
  prior_tool_prompts?: { input: number; cached: number };
  prompt_tokens_details?: {
    cached_tokens?: number;
    cache_write_tokens?: number;
  };
  cache_creation_input_tokens?: number;
  cache_read_input_tokens?: number;
}

interface ServerTimings {
  prompt_n: number;
  cache_n: number;
  prompt_ms: number;
  prompt_per_token_ms: number;
  prompt_per_second: number;
  predicted_n: number;
  predicted_ms: number;
  predicted_per_token_ms: number;
  predicted_per_second: number;
  diffusion?: boolean;
  diffusion_blocks?: number;
  diffusion_steps?: number;
  diffusion_canvas?: number;
  diffusion_prompt_n?: number;
  diffusion_prompt_prepare_ms?: number;
  diffusion_decode_ms?: number;
  diffusion_wall_ms?: number;
  diffusion_effective_tok_s?: number;
  diffusion_parallel_tok_s?: number;
  diffusion_output_tok_s?: number;
  diffusion_steps_per_second?: number;
}

interface ResponseDetailsMetadata {
  modelId: string;
  modelLabel: string;
  responseModelId: string;
  providerId?: string;
  providerName: string;
  providerType: string;
  startedAt: number;
  finishedAt: number;
  durationMs: number;
  sessionId?: string;
  folder?: number;
  cancelId: string;
  toolCalls: string[];
  tools: {
    search: boolean;
    fetch: boolean;
    code: boolean;
    images: boolean;
    mcp: boolean;
    docs: boolean;
    artifacts: boolean;
    confirmToolCalls: boolean;
    bypassPermissions: boolean;
    permissionMode?: string;
  };
}

type RunMessages = Parameters<ChatModelAdapter["run"]>[0]["messages"];

/** The newest user message: a decision turn evaluates only this message, never earlier turns. */
function lastUserMessage(messages: RunMessages): RunMessage | undefined {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role === "user") return message;
  }
  return undefined;
}

/** The newest user message's images as data URLs: /v1/systemone takes base64 data URLs. */
function userMessageImageDataUrls(message: RunMessage | undefined): string[] {
  if (!message) return [];
  const visible = modelVisibleMessage(message);
  if (!visible) return [];
  const parts = [
    ...(visible.content ?? []),
    ...("attachments" in visible
      ? (visible.attachments ?? []).flatMap(
          (attachment) => attachment.content ?? [],
        )
      : []),
  ];
  const urls: string[] = [];
  for (const part of parts) {
    if (part.type !== "image" || !("image" in part)) continue;
    const image = part.image;
    if (typeof image !== "string" || !image) continue;
    urls.push(
      image.startsWith("data:") ? image : `data:image/png;base64,${image}`,
    );
  }
  return urls;
}

/** The text of the newest user message: the state a decision model decides on. */
function userMessageText(message: RunMessage | undefined): string {
  if (!message) return "";
  return (message.content ?? [])
    .filter((part) => part.type === "text")
    .map((part) => (part as { text?: string }).text ?? "")
    .join("\n")
    .trim();
}
type RunMessage = RunMessages[number];

type OpenAIStreamAdapterOptions = {
  modelType?: ModelType;
  pairId?: string;
  toolScope?: string;
  side?: {
    context: () => SideChatMessage[];
    messages: () => readonly MessageWithFiles[];
    chat: () => string;
  };
};

export const sentAudioNames = new Map<string, string>();

// Mirrors backend _SERVER_SIDE_BUILTIN_TOOL_NAMES.
const SERVER_SIDE_BUILTIN_TOOL_NAMES = new Set<string>([
  "web_search",
  "web_fetch",
  "code_execution",
  "image_generation",
]);

function isServerSideBuiltinToolPart(
  toolNameLower: string,
  _argsObj: Record<string, unknown> | null,
  hasServerToolMarker: boolean,
  hasNativePart: boolean,
): boolean {
  if (!SERVER_SIDE_BUILTIN_TOOL_NAMES.has(toolNameLower)) return false;
  if (hasServerToolMarker) return true;
  return hasNativePart;
}

const FIRST_THREAD_SAVE_TIMEOUT_MS = 250;
const rollingContextNoticeThreads = new Set<string>();

type SaveRunningReply = (threadId: string) => Promise<void> | undefined;

type ThreadAutosaveHandle = {
  registerFirstSave(threadId: string, promise: Promise<void>): Promise<void>;
  awaitFirstSave(threadId: string | undefined): Promise<void>;
  registerReplySave(save: SaveRunningReply): () => void;
  saveReply(threadId: string | undefined): Promise<void>;
};

const pendingFirstThreadSaves = new Map<string, Promise<void>>();
const replySavers = new Set<SaveRunningReply>();

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseLiveToolArgs(
  raw: string,
): { args: Record<string, unknown>; argsText: string } | null {
  let candidate = raw.trimStart();
  if (!candidate.startsWith("{")) {
    const brace = candidate.indexOf("{");
    if (brace < 0) return null;
    candidate = candidate.slice(brace);
  }
  const parsed = parsePartialJsonObject(candidate) as
    | Record<string, unknown>
    | undefined;
  if (!parsed || typeof parsed !== "object") return null;
  const inner = parsed.arguments ?? parsed.parameters;
  if (typeof parsed.name === "string" && inner !== undefined) {
    if (typeof inner === "string") {
      const innerParsed = parsePartialJsonObject(inner) as
        | Record<string, unknown>
        | undefined;
      if (innerParsed && typeof innerParsed === "object") {
        return { args: innerParsed, argsText: inner };
      }
      return null;
    }
    if (inner && typeof inner === "object" && !Array.isArray(inner)) {
      return {
        args: inner as Record<string, unknown>,
        argsText: JSON.stringify(inner),
      };
    }
    return null;
  }
  return { args: parsed, argsText: candidate };
}

function parseSystemVariablesMap(raw: string): Record<string, unknown> {
  if (!raw.trim()) {
    return {};
  }
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
  }
  return {};
}

function hasOwn(object: object, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(object, key);
}

function getNestedValue(
  values: Record<string, unknown>,
  path: string,
): unknown | undefined {
  const parts = path
    .split(".")
    .map((part) => part.trim())
    .filter(Boolean);
  if (parts.length === 0) {
    return undefined;
  }
  let current: unknown = values;
  for (const part of parts) {
    if (!current || typeof current !== "object" || Array.isArray(current)) {
      return undefined;
    }
    if (!hasOwn(current, part)) {
      return undefined;
    }
    current = (current as Record<string, unknown>)[part];
  }
  return current;
}

function padDatePart(value: number): string {
  return String(value).padStart(2, "0");
}

function formatLocalDate(now: Date): string {
  return [
    now.getFullYear(),
    padDatePart(now.getMonth() + 1),
    padDatePart(now.getDate()),
  ].join("-");
}

function formatLocalTime(now: Date): string {
  return [
    padDatePart(now.getHours()),
    padDatePart(now.getMinutes()),
    padDatePart(now.getSeconds()),
  ].join(":");
}

function formatTimezoneOffset(now: Date): string {
  const offsetMinutes = -now.getTimezoneOffset();
  const sign = offsetMinutes >= 0 ? "+" : "-";
  const abs = Math.abs(offsetMinutes);
  const hours = Math.floor(abs / 60);
  const minutes = abs % 60;
  return `${sign}${padDatePart(hours)}:${padDatePart(minutes)}`;
}

function stringifyTemplateValue(value: unknown): string {
  if (value == null) {
    return "";
  }
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function resolveGlobalSystemPrompt(now: Date): string {
  const { systemPrompt, systemVariables } = useGlobalSystemPromptStore.getState();
  return resolveSystemPromptVariables(systemPrompt, systemVariables, now);
}

function resolveSystemPromptVariables(
  prompt: string,
  customVariablesRaw: string,
  now: Date,
): string {
  if (!prompt) {
    return prompt;
  }
  const localDate = formatLocalDate(now);
  const localTime = formatLocalTime(now);
  const systemVariables: Record<string, string> = {
    $date: localDate,
    $time: localTime,
    $now: `${localDate}T${localTime}${formatTimezoneOffset(now)}`,
  };
  const customVariables = parseSystemVariablesMap(customVariablesRaw);
  return prompt.replaceAll(
    /{{\s*([a-zA-Z_$][a-zA-Z0-9_$.-]*)\s*}}/g,
    (full, keyRaw) => {
      const key = String(keyRaw).trim();
      if (hasOwn(systemVariables, key)) {
        return systemVariables[key] ?? full;
      }
      const resolved = getNestedValue(customVariables, key);
      if (resolved === undefined) {
        return full;
      }
      return stringifyTemplateValue(resolved);
    },
  );
}

export const ThreadAutosaveHandle: ThreadAutosaveHandle = {
  registerFirstSave(threadId, promise) {
    const trackedPromise = promise.catch(() => {});
    const cleanupPromise = trackedPromise.finally(() => {
      if (pendingFirstThreadSaves.get(threadId) === cleanupPromise) {
        pendingFirstThreadSaves.delete(threadId);
      }
    });
    pendingFirstThreadSaves.set(threadId, cleanupPromise);
    return cleanupPromise;
  },

  async awaitFirstSave(threadId) {
    if (!threadId) {
      return;
    }
    const pending = pendingFirstThreadSaves.get(threadId);
    if (!pending) {
      return;
    }
    await Promise.race([pending, wait(FIRST_THREAD_SAVE_TIMEOUT_MS)]);
  },

  registerReplySave(save) {
    replySavers.add(save);
    return () => {
      replySavers.delete(save);
    };
  },

  async saveReply(threadId) {
    if (!threadId) {
      return;
    }
    await Promise.all([...replySavers].map((save) => save(threadId)));
  },
};

export function useThreadAutosaveHandle(): ThreadAutosaveHandle {
  return ThreadAutosaveHandle;
}

/** Match errors meaning the KV cache filled: llama-server's "exceeds the available context
 *  size" and _friendly_error's "Message too long". Substrings, since both have drifted. */
export function isContextLimitError(message: string): boolean {
  if (!message) return false;
  const m = message.toLowerCase();
  return (
    m.includes("context size") ||
    m.includes("context shift") ||
    m.includes("exceeds the available context") ||
    m.includes("message too long") ||
    m.includes("context window") ||
    (m.includes("n_ctx") && (m.includes("exceed") || m.includes("full")))
  );
}

async function updateStoredChatThreadEventually(
  threadId: string,
  patch: Parameters<typeof updateStoredChatThread>[1],
): Promise<void> {
  for (let attempt = 0; attempt < 10; attempt++) {
    const updated = await updateStoredChatThread(threadId, patch).catch(
      () => undefined,
    );
    if (updated) return;
    await wait(50);
  }
}

function buildTiming(
  streamStartTime: number,
  totalChunks: number,
  firstTokenTime?: number,
  totalStreamTime?: number,
  tokenCount?: number,
  toolCallCount = 0,
  tokensPerSecondOverride?: number,
): MessageTiming {
  return {
    streamStartTime,
    firstTokenTime,
    totalStreamTime,
    tokenCount,
    tokensPerSecond:
      tokensPerSecondOverride ??
      (typeof totalStreamTime === "number" &&
      totalStreamTime > 0 &&
      typeof tokenCount === "number"
        ? tokenCount / (totalStreamTime / 1000)
        : undefined),
    totalChunks,
    toolCallCount,
  };
}

function collectTextParts(message: RunMessage): string[] {
  message = modelVisibleMessage(message);
  const textParts = message.content
    .filter((part) => part.type === "text")
    .map((part) => part.text);

  if ("attachments" in message && (message.attachments?.length ?? 0) > 0) {
    for (const attachment of message.attachments ?? []) {
      for (const part of attachment.content ?? []) {
        if (part.type === "text") {
          textParts.push(part.text);
        }
      }
    }
  }

  return textParts.filter(Boolean);
}

function collectImageParts(
  message: RunMessage,
): Array<{ type: "image_url"; image_url: { url: string } }> {
  message = modelVisibleMessage(message);
  const parts: Array<{ type: "image_url"; image_url: { url: string } }> = [];
  const pushImagePart = (part: { type: string }) => {
    if (part.type !== "image" || !("image" in part)) {
      return;
    }
    const src = (part as { image: string }).image;
    if (!src) {
      return;
    }
    parts.push({
      type: "image_url",
      image_url: {
        url: /^(?:data:|https?:\/\/)/i.test(src)
          ? src
          : `data:image/png;base64,${src}`,
      },
    });
  };

  for (const part of message.content ?? []) {
    pushImagePart(part);
  }

  if ("attachments" in message && (message.attachments?.length ?? 0) > 0) {
    for (const attachment of message.attachments ?? []) {
      for (const part of attachment.content ?? []) {
        pushImagePart(part);
      }
    }
  }

  return parts;
}

function normalizeOpenAIReasoningItem(
  value: unknown,
): OpenAIReasoningContentPart | null {
  if (!value || typeof value !== "object") {
    return null;
  }
  const item = value as Record<string, unknown>;
  if (item.type !== "reasoning" || typeof item.id !== "string" || !item.id) {
    return null;
  }
  const summary = Array.isArray(item.summary)
    ? item.summary.flatMap((part) => {
        if (!part || typeof part !== "object") {
          return [];
        }
        const summaryPart = part as Record<string, unknown>;
        return summaryPart.type === "summary_text" &&
          typeof summaryPart.text === "string"
          ? [{ type: "summary_text" as const, text: summaryPart.text }]
          : [];
      })
    : [];
  const normalized: OpenAIReasoningContentPart = {
    type: "reasoning",
    id: item.id,
    summary,
  };
  if (
    item.status === "in_progress" ||
    item.status === "completed" ||
    item.status === "incomplete"
  ) {
    normalized.status = item.status;
  }
  return normalized;
}

function toOpenAIImageEditReferenceMessage(
  reference: PendingImageEditReference,
): OpenAIChatMessage | null {
  if (!reference.openaiImageGenerationCallId) {
    return null;
  }
  const content: Exclude<OpenAIMessageContent, string> = [];
  const reasoningItem = normalizeOpenAIReasoningItem(
    reference.openaiReasoningItem,
  );
  if (reasoningItem) {
    content.push(reasoningItem);
  }
  content.push({
    type: "image_generation_call",
    id: reference.openaiImageGenerationCallId,
    ...(reference.openaiResponseId
      ? { response_id: reference.openaiResponseId }
      : {}),
  });
  return { role: "assistant", content };
}

function messageImportedFrom(message: RunMessage): unknown {
  return (message as { metadata?: { custom?: Record<string, unknown> } }).metadata?.custom
    ?.importedFrom;
}

// Use metadata, not spoofable text.
function isAnthropicRefusalMessage(message: RunMessage): boolean {
  if (message.role !== "assistant") return false;
  const metadata = (message as { metadata?: unknown }).metadata as
    | { custom?: Record<string, unknown> }
    | undefined;
  return metadata?.custom?.anthropicRefusal === true;
}

type SerializedMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: OpenAIMessageContent | null;
  reasoning_content?: string;
  tool_calls?: Array<{
    id: string;
    type: "function";
    function: { name: string; arguments: string };
    extra_content?: unknown;
  }>;
  tool_call_id?: string;
  name?: string;
  extra_content?: unknown;
};

type SerializedToolCall = NonNullable<SerializedMessage["tool_calls"]>[number];
type SerializedToolResult = {
  role: "tool";
  content: string;
  tool_call_id: string;
  name?: string;
  extra_content?: { studio_model_suffix: string };
};

type ToolPartReplayMetadata = {
  argsObj: Record<string, unknown> | null;
  argsGoogle: Record<string, unknown> | null;
  hasNativePart: boolean;
  isServerSideBuiltin: boolean;
};

function getToolPartReplayMetadata(
  tc: ToolCallMessagePart,
): ToolPartReplayMetadata {
  const toolNameLower = (tc.toolName ?? "").toLowerCase();
  const argsObj =
    tc.args && typeof tc.args === "object"
      ? (tc.args as Record<string, unknown>)
      : null;
  const argsGoogle =
    argsObj && typeof argsObj.google === "object" && argsObj.google !== null
      ? (argsObj.google as Record<string, unknown>)
      : null;
  const hasNativePart = Boolean(
    argsGoogle &&
      typeof argsGoogle.native_part === "object" &&
      argsGoogle.native_part !== null,
  );
  const hasServerToolMarker = Boolean(
    argsObj && (argsObj as Record<string, unknown>)._server_tool === true,
  );
  return {
    argsObj,
    argsGoogle,
    hasNativePart,
    isServerSideBuiltin: isServerSideBuiltinToolPart(
      toolNameLower,
      argsObj,
      hasServerToolMarker,
      hasNativePart,
    ),
  };
}

type ToolReplayProvenance = {
  source?: string;
  [key: string]: unknown;
};

function getToolReplayProvenance(
  part: ToolCallMessagePart,
): ToolReplayProvenance | null {
  const provenance = (part as { provenance?: unknown }).provenance;
  if (
    !provenance ||
    typeof provenance !== "object" ||
    Array.isArray(provenance)
  ) {
    return null;
  }
  return provenance as ToolReplayProvenance;
}

function hasToolReplayResult(part: ToolCallMessagePart): boolean {
  const result = (part as { result?: unknown }).result;
  return result !== undefined && result !== null;
}

function shouldFlushCompletedLocalToolPair(part: ToolCallMessagePart): boolean {
  const provenance = getToolReplayProvenance(part);
  if (provenance?.source !== "local") {
    return false;
  }
  if (getToolPartReplayMetadata(part).isServerSideBuiltin) {
    return false;
  }
  return hasToolReplayResult(part);
}

function serializeAssistantToolCallPart(
  part: ToolCallMessagePart,
): SerializedToolCall | null {
  const tc = part as ToolCallMessagePart & {
    argsText?: string;
    extra_content?: unknown;
  };
  const { argsGoogle, hasNativePart, isServerSideBuiltin } =
    getToolPartReplayMetadata(tc);

  if (isServerSideBuiltin && !hasNativePart) {
    return null;
  }

  const argumentsStr = toolCallReplayArguments(tc.argsText, tc.args);
  const entry: SerializedToolCall = {
    id: tc.toolCallId,
    type: "function" as const,
    function: {
      name: tc.toolName ?? "",
      arguments: argumentsStr,
    },
  };
  if (tc.extra_content !== undefined) {
    entry.extra_content = tc.extra_content;
  } else if (argsGoogle) {
    entry.extra_content = { google: argsGoogle };
  }
  return entry;
}

export interface McpImageToolResult {
  text: string;
  images: { data: string; mimeType: string }[];
}

export function toolResultModelText(
  result: unknown,
  toolName?: string,
): unknown {
  if (
    isMcpUiToolResult(result, toolName) ||
    isMcpImageToolResult(result) ||
    isSearchImagesToolResult(result) ||
    isSandboxWrapper(result, toolName)
  ) {
    return result.text;
  }
  return result;
}

/** Unwrap only our wrapper, or other MCP results lose fields. */
function isSandboxWrapper(
  result: unknown,
  toolName?: string,
): result is { text: string; sessionId: string } {
  if (toolName !== undefined && !SANDBOX_FILE_TOOLS.has(toolName)) return false;
  return isSandboxToolResult(result);
}

export function isBareMcpImageWrapper(val: unknown): boolean {
  if (!isMcpImageToolResult(val)) return false;
  const keys = Object.keys(val as object).filter((key) => key !== "text" && key !== "images");
  return keys.length === 0;
}

export function isMcpImageToolResult(val: unknown): val is McpImageToolResult {
  if (typeof val !== "object" || val === null) {
    return false;
  }
  const v = val as {
    text?: unknown;
    images?: unknown;
    sessionId?: unknown;
    ui?: unknown;
  };
  return (
    typeof v.text === "string" &&
    v.sessionId === undefined &&
    v.ui === undefined &&
    Array.isArray(v.images) &&
    v.images.length > 0 &&
    v.images.every(
      (img: unknown) =>
        typeof img === "object" &&
        img !== null &&
        typeof (img as { data?: unknown }).data === "string" &&
        typeof (img as { mimeType?: unknown }).mimeType === "string",
    )
  );
}

function serializeToolResultPart(
  part: ToolCallMessagePart,
  importedFrom?: unknown,
): SerializedToolResult | null {
  const tc = part as ToolCallMessagePart;
  const result = (tc as { result?: unknown }).result;
  const { isServerSideBuiltin } = getToolPartReplayMetadata(tc);

  if (isServerSideBuiltin) {
    return null;
  }
  if (result === undefined || result === null) return null;

  let content: string;
  if (typeof result === "string") {
    // Backend rejects empty role="tool" content.
    content = result.length > 0 ? result : JSON.stringify({ result: "" });
  } else if (
    isMcpUiToolResult(result, tc.toolName ?? "") ||
    // Unwrap only the exact wrapper shape, or base64 replays as prompt text.
    (isMcpImageToolResult(result) &&
      (isImageToolName(tc.toolName) || isBareMcpImageWrapper(result))) ||
    isSearchImagesToolResult(result) ||
    isSandboxWrapper(result, tc.toolName ?? "")
  ) {
    const replayText = isSearchImagesToolResult(result)
      ? stripSearchImageTokens(result.text)
      : result.text;
    content = replayText.length > 0 ? replayText : JSON.stringify({ result: "" });
    // A client tool's {text, images} must not become image input.
    if (isMcpImageToolResult(result) && isImageToolName(tc.toolName, importedFrom)) {
      content += mcpImagesEnvelope(result.images);
    } else if (isMcpToolName(tc.toolName)) {
      const uiImages = mcpUiReplayImages(result, tc.toolName ?? "");
      if (uiImages.length > 0) content += mcpImagesEnvelope(uiImages);
    }
  } else {
    try {
      content = JSON.stringify(result);
    } catch {
      content = String(result);
    }
  }

  return {
    role: "tool" as const,
    content,
    tool_call_id: tc.toolCallId,
    ...(tc.toolName ? { name: tc.toolName } : {}),
    ...toolModelSuffixExtraContent(getToolReplayProvenance(tc)),
  };
}

function canReplayToolCallWithoutRoleTool(part: ToolCallMessagePart): boolean {
  return getToolPartReplayMetadata(part).isServerSideBuiltin;
}

function toolCallPartSurvivesOpenAIReplay(part: ToolCallMessagePart): boolean {
  if (!serializeAssistantToolCallPart(part)) return false;
  if (
    !serializeToolResultPart(part) &&
    !canReplayToolCallWithoutRoleTool(part)
  ) {
    return false;
  }
  return true;
}

function studioToolHistoryRequestFieldsAfterReplay(
  messages: readonly ToolHistoryMessage[],
): { studio_tool_history?: true } {
  return studioToolHistoryRequestFields(messages, {
    toolCallSurvives: (part) =>
      toolCallPartSurvivesOpenAIReplay(part as unknown as ToolCallMessagePart),
  });
}

function sanitizeAssistantReplayText(text: string): string {
  return replayTextWithoutClips(stripSearchImageTokens(text));
}

function buildReplayContent(
  textContent: string,
  imageParts: Array<{ type: "image_url"; image_url: { url: string } }>,
): OpenAIMessageContent {
  if (imageParts.length === 0) return textContent;
  // Anthropic rejects whitespace-only text.
  return textContent.trim()
    ? [{ type: "text", text: textContent }, ...imageParts]
    : [...imageParts];
}

function collectAssistantTextThoughtSignature(
  message: RunMessage,
): string | undefined {
  if (!Array.isArray(message.content)) return undefined;
  for (let i = message.content.length - 1; i >= 0; i -= 1) {
    const part = message.content[i] as { type?: string } & Record<
      string,
      unknown
    >;
    if (part?.type !== "text") continue;
    const sig = part._google_thought_signature;
    if (typeof sig === "string" && sig) return sig;
  }
  return undefined;
}

function setAssistantCodexReasoning(
  message: SerializedMessage,
  reasoning: unknown[] | undefined,
): void {
  if (!reasoning) return;
  const extra =
    message.extra_content &&
    typeof message.extra_content === "object" &&
    !Array.isArray(message.extra_content)
      ? (message.extra_content as Record<string, unknown>)
      : {};
  message.extra_content = { ...extra, openai_codex_reasoning: reasoning };
}

function setAssistantOpenAIResponsesReasoning(
  message: SerializedMessage,
  reasoning: unknown[] | undefined,
): void {
  if (!reasoning) return;
  const extra =
    message.extra_content &&
    typeof message.extra_content === "object" &&
    !Array.isArray(message.extra_content)
      ? (message.extra_content as Record<string, unknown>)
      : {};
  message.extra_content = { ...extra, openai_responses_reasoning: reasoning };
}

function providerCompactionAssistant(
  messages: SerializedMessage[],
  afterToolCalls: number,
): SerializedMessage | undefined {
  const boundary =
    Number.isInteger(afterToolCalls) && afterToolCalls >= 0
      ? afterToolCalls
      : 0;
  let precedingToolCalls = 0;
  let lastAssistant: SerializedMessage | undefined;
  for (const message of messages) {
    if (message.role !== "assistant") continue;
    lastAssistant = message;
    if (precedingToolCalls >= boundary) return message;
    precedingToolCalls += message.tool_calls?.length ?? 0;
  }
  return lastAssistant;
}

function withProviderCompaction(
  message: RunMessage,
  serialized: SerializedMessage[],
  target: {
    providerType: string | undefined;
    modelId: string | undefined;
    connectionKey: string | undefined;
  },
): SerializedMessage[] {
  const custom = (
    message as { metadata?: { custom?: Record<string, unknown> } }
  ).metadata?.custom;
  const compaction = providerCompactionForTarget(
    custom,
    target.providerType,
    target.modelId,
    target.connectionKey,
  );
  const assistant = providerCompactionAssistant(
    serialized,
    typeof custom?.providerCompactionAfterToolCalls === "number"
      ? custom.providerCompactionAfterToolCalls
      : 0,
  );
  if (!compaction || !assistant) return serialized;
  const content = assistant.content;
  assistant.content = [
    compaction,
    ...(typeof content === "string"
      ? content
        ? [{ type: "text" as const, text: content }]
        : []
      : (content ?? [])),
  ];
  return serialized;
}

function attachAssistantThoughtSignature(
  messages: SerializedMessage[],
  thoughtSignature: string | undefined,
): void {
  if (!thoughtSignature) return;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i];
    if (message.role !== "assistant") continue;
    const extra =
      message.extra_content &&
      typeof message.extra_content === "object" &&
      !Array.isArray(message.extra_content)
        ? (message.extra_content as Record<string, unknown>)
        : {};
    const google =
      extra.google &&
      typeof extra.google === "object" &&
      !Array.isArray(extra.google)
        ? (extra.google as Record<string, unknown>)
        : {};
    message.extra_content = {
      ...extra,
      google: { ...google, thought_signature: thoughtSignature },
    };
    return;
  }
}

function serializeGeminiContinuationTurns(
  turns: GeminiContinuationReplayTurn[],
  includeTrailingInstruction: boolean,
): SerializedMessage[] {
  const messages: SerializedMessage[] = [];
  for (const entry of geminiContinuationReplayEntries(
    turns,
    includeTrailingInstruction,
  )) {
    if (entry.role === "user") {
      messages.push({ role: "user", content: CONTINUE_INSTRUCTION });
      continue;
    }
    const { turn } = entry;
    const assistant: SerializedMessage = {
      role: "assistant",
      content: turn.text,
      ...(turn.thoughtParts?.length || turn.answerParts?.length
        ? {
            extra_content: withGeminiAnswerReplayParts(
              withGeminiThoughtReplayParts(undefined, turn.thoughtParts ?? []),
              turn.answerParts ?? [],
            ),
          }
        : {}),
    };
    attachAssistantThoughtSignature([assistant], turn.thoughtSignature);
    messages.push(assistant);
  }
  return messages;
}

function stripGeminiContinuationVisiblePrefix(
  messages: SerializedMessage[],
  visiblePrefix: string,
): void {
  if (!visiblePrefix) return;
  const assistant = messages.find((message) => message.role === "assistant");
  if (!assistant) return;
  if (typeof assistant.content === "string") {
    if (assistant.content.startsWith(visiblePrefix)) {
      assistant.content = assistant.content.slice(visiblePrefix.length);
    }
    return;
  }
  if (!Array.isArray(assistant.content)) return;
  const content = assistant.content as Array<Record<string, unknown>>;
  const text = content
    .filter((part) => part.type === "text" && typeof part.text === "string")
    .map((part) => part.text as string)
    .join("");
  if (!text.startsWith(visiblePrefix)) return;
  let remaining = visiblePrefix.length;
  assistant.content = content.flatMap((part) => {
    if (remaining === 0 || part.type !== "text" || typeof part.text !== "string") {
      return [part];
    }
    const drop = Math.min(remaining, part.text.length);
    remaining -= drop;
    const trimmed = part.text.slice(drop);
    return trimmed ? [{ ...part, text: trimmed }] : [];
  }) as OpenAIMessageContent;
}

function expandGeminiContinuationReplay(
  message: RunMessage,
  serialized: SerializedMessage[],
): SerializedMessage[] {
  const replay = readGeminiContinuationReplay(
    (message as { metadata?: unknown }).metadata,
  );
  if (!replay) return serialized;
  if (replay.stripVisiblePrefix) {
    stripGeminiContinuationVisiblePrefix(serialized, replay.visiblePrefix);
  }
  return [
    ...serializeGeminiContinuationTurns(replay.turns, true),
    ...serialized,
  ];
}

function serializeAssistantReplayMessages(
  message: RunMessage,
  includeReasoningContent = false,
  replayClaude = false,
): SerializedMessage[] {
  if (isAnthropicRefusalMessage(message)) {
    return [];
  }

  const imageParts = collectImageParts(message);

  const codexReasoning = readCodexReasoning(
    (message as { metadata?: unknown }).metadata,
  );
  const openAIResponsesReasoning = readOpenAIResponsesReasoning(
    (message as { metadata?: unknown }).metadata,
  );
  const messages: SerializedMessage[] = [];
  const pendingTextParts: string[] = [];
  const pendingReasoningParts: string[] = [];
  let pendingToolCalls: SerializedToolCall[] = [];
  let pendingToolResults: SerializedToolResult[] = [];
  let pendingGeminiThoughtParts: GeminiThoughtReplayPart[] = [];
  let pendingGeminiAnswerParts: GeminiAnswerReplayPart[] = [];
  let imagePartsPending = imageParts.length > 0;

  let pendingLocalToolRoundId: number | null = null;

  const flushAssistantAndToolResults = (force = false): void => {
    const textContent = sanitizeAssistantReplayText(
      pendingTextParts.join("\n"),
    );
    const includeImageParts = imagePartsPending ? imageParts : [];
    const hasContent = textContent.length > 0 || includeImageParts.length > 0;
    const hasToolCalls = pendingToolCalls.length > 0;
    const hasGeminiThoughtParts = pendingGeminiThoughtParts.length > 0;
    const hasGeminiAnswerParts = pendingGeminiAnswerParts.length > 0;
    const reasoningContent = pendingReasoningParts.join("\n");
    const incomplete =
      message.status?.type === "incomplete" ||
      readIncompleteInfo((message as { metadata?: unknown }).metadata) !== null;
    const hasReasoningContent = shouldReplayAssistantReasoning({
      enabled: includeReasoningContent,
      reasoningContent,
      hasContent,
      hasToolCalls,
      incomplete,
    });

    if (
      !force &&
      !hasContent &&
      !hasToolCalls &&
      !hasReasoningContent &&
      !hasGeminiThoughtParts &&
      !hasGeminiAnswerParts
    ) {
      return;
    }

    const assistantMessage: SerializedMessage = {
      role: "assistant",
      content: hasContent
        ? buildReplayContent(textContent, includeImageParts)
        : "",
    };
    if (hasToolCalls) {
      assistantMessage.tool_calls = pendingToolCalls;
      // OpenAI requires content null on tool_calls-only turns.
      if (!hasContent) {
        assistantMessage.content = null;
      }
    }
    if (hasReasoningContent) {
      assistantMessage.reasoning_content = reasoningContent;
    }
    if (hasGeminiThoughtParts) {
      assistantMessage.extra_content = withGeminiThoughtReplayParts(
        assistantMessage.extra_content,
        pendingGeminiThoughtParts,
      );
    }
    if (hasGeminiAnswerParts) {
      assistantMessage.extra_content = withGeminiAnswerReplayParts(
        assistantMessage.extra_content,
        pendingGeminiAnswerParts,
      );
    }

    if (hasToolCalls) {
      const callIds = pendingToolCalls.map((call) => call.id);
      setAssistantCodexReasoning(
        assistantMessage,
        codexReasoningForToolCalls(codexReasoning, callIds),
      );
      setAssistantOpenAIResponsesReasoning(
        assistantMessage,
        codexReasoningForToolCalls(openAIResponsesReasoning, callIds),
      );
      const claudeStep = replayClaude && claudeStepFor(
        (message as { metadata?: unknown }).metadata,
        callIds,
      );
      if (claudeStep) {
        if (!Array.isArray(claudeStep)) {
          if (claudeStep.partial) {
            messages.push(
              { role: "assistant", content: claudeStep.partial },
              { role: "user", content: CONTINUE_INSTRUCTION },
            );
          }
          for (const { text, blocks, prompt } of claudeStep.nudges ?? []) {
            messages.push(
              { role: "assistant", content: text, extra_content: { anthropic: { content: blocks } } },
              { role: "user", content: prompt },
            );
          }
          assistantMessage.content = claudeStep.blocks
            .filter((block) => block.type === "text")
            .map((block) => block.text).join("") || null;
        }
        assistantMessage.extra_content = {
          ...(assistantMessage.extra_content as object | undefined),
          anthropic: { content: Array.isArray(claudeStep) ? claudeStep : claudeStep.blocks },
        };
      }
    }

    messages.push(assistantMessage);
    if (pendingToolResults.length > 0) {
      messages.push(...pendingToolResults);
    }

    pendingTextParts.length = 0;
    pendingReasoningParts.length = 0;
    pendingToolCalls = [];
    pendingToolResults = [];
    pendingGeminiThoughtParts = [];
    pendingGeminiAnswerParts = [];
    imagePartsPending = false;

    pendingLocalToolRoundId = null;
  };

  for (const part of message.content ?? []) {
    if (part.type === "reasoning") {
      if (pendingToolCalls.length > 0) {
        flushAssistantAndToolResults();
      }
      pendingGeminiThoughtParts.push(...geminiThoughtReplayParts(part));
      pendingReasoningParts.push(part.text);
      continue;
    }

    if (part.type === "text") {
      if (pendingToolCalls.length > 0) {
        flushAssistantAndToolResults();
      }
      pendingGeminiThoughtParts.push(...geminiThoughtReplayParts(part));
      pendingGeminiAnswerParts.push(...geminiAnswerReplayParts(part));
      pendingTextParts.push(part.text);
      continue;
    }

    if (part.type === "tool-call") {
      const toolPart = part as ToolCallMessagePart;
      // The preload card is UI evidence, not a model function call.
      if (toolPart.toolName === "studio_load_skill") continue;
      const toolCall = serializeAssistantToolCallPart(toolPart);
      if (!toolCall) continue;

      const toolResult = serializeToolResultPart(toolPart, messageImportedFrom(message));
      if (!toolResult && !canReplayToolCallWithoutRoleTool(toolPart)) {
        continue;
      }

      const provenance = getToolReplayProvenance(toolPart);
      const localRoundId = codexLocalToolRoundId(provenance);
      if (
        pendingToolCalls.length > 0 &&
        startsNewCodexToolRound(pendingLocalToolRoundId, localRoundId)
      ) {
        flushAssistantAndToolResults();
      }
      if (localRoundId !== null) pendingLocalToolRoundId = localRoundId;
      const flushLocalPair =
        localRoundId === null && shouldFlushCompletedLocalToolPair(toolPart);
      if (flushLocalPair && pendingToolCalls.length > 0) {
        flushAssistantAndToolResults();
      }

      pendingToolCalls.push(toolCall);
      if (toolResult) {
        pendingToolResults.push(toolResult);
      }

      if (flushLocalPair) {
        flushAssistantAndToolResults();
      }
    }
  }

  flushAssistantAndToolResults(messages.length === 0);
  attachAssistantThoughtSignature(
    messages,
    collectAssistantTextThoughtSignature(message),
  );

  const finalAssistant = [...messages]
    .reverse()
    .find((candidate) => candidate.role === "assistant");
  if (finalAssistant) {
    setAssistantCodexReasoning(finalAssistant, codexReasoning?.final);
  }
  return messages;
}

/** Strict templates (Qwen3.5) reject a second system turn. */
function prependSystemPrompt<T extends { role: string; content: unknown }>(
  messages: T[],
  text: string,
): void {
  const first = messages[0];
  if (first?.role === "system" && typeof first.content === "string") {
    messages[0] = { ...first, content: `${text}\n\n${first.content}` };
    return;
  }
  messages.unshift({ role: "system", content: text } as T);
}

function toOpenAIMessages(
  message: RunMessage,
  includeReasoningContent = false,
  expandGeminiContinuations = false,
  replayClaude = false,
): SerializedMessage[] {
  message = modelVisibleMessage(message);
  if (
    message.role !== "system" &&
    message.role !== "user" &&
    message.role !== "assistant"
  ) {
    return [];
  }

  if (message.role === "assistant") {
    const serialized = fillStoppedAssistantReplay(
      message,
      serializeAssistantReplayMessages(message, includeReasoningContent, replayClaude),
    );
    return expandGeminiContinuations
      ? expandGeminiContinuationReplay(message, serialized)
      : serialized;
  }

  const textContent = collectTextParts(message).join("\n");
  const imageParts = collectImageParts(message);
  return [
    {
      role: message.role,
      content: buildReplayContent(textContent, imageParts),
    },
  ];
}

/** Tool calls do not count: a dropped uncarryable call would merge two user turns. */
function assistantTurnCarriesPayload(message: RunMessage): boolean {
  for (const part of message.content ?? []) {
    if (part.type === "text" && part.text.trim().length > 0) return true;
  }
  if (collectImageParts(message).length > 0) return true;
  return "attachments" in message && (message.attachments?.length ?? 0) > 0;
}

/** The backend drops whitespace-only assistant turns. */
function hasReplayContent(content: OpenAIMessageContent | null): boolean {
  if (typeof content === "string") return content.trim().length > 0;
  return Boolean(content);
}

/** status is session-only: read the saved marker too. */
function assistantTurnEndedEarly(message: RunMessage): boolean {
  return (
    message.status?.type === "incomplete" ||
    readIncompleteInfo((message as { metadata?: unknown }).metadata) !== null ||
    isUnfinishedResearch(message)
  );
}

function isUnfinishedResearch(message: RunMessage): boolean {
  const custom = message.metadata?.custom as ResearchMessageMetadata | undefined;
  const status = custom?.researchRun?.status ?? custom?.researchStatus;
  return status !== undefined && status !== "completed" && status !== "failed";
}

/** #10428: only `cancelled` in status is a deliberate Stop. */
function stoppedAssistantReplayText(message: RunMessage): string {
  const info = readIncompleteInfo(
    (message as { metadata?: unknown }).metadata,
  );
  const status = message.status;
  const fromStatus: IncompleteReason =
    status?.type !== "incomplete" || status.reason === "cancelled"
      ? "cancelled"
      : status.reason === "length"
        ? "length"
        : "interrupted";
  return incompleteLabel(info?.reason ?? fromStatus);
}

function fillStoppedAssistantReplay(
  message: RunMessage,
  serialized: SerializedMessage[],
): SerializedMessage[] {
  if (!assistantTurnEndedEarly(message)) {
    return serialized;
  }
  if (serialized.length === 0) {
    // Only a refusal serialises to nothing; filling it puts a stop label back on a dropped turn.
    return serialized;
  }
  const [only, ...rest] = serialized;
  if (rest.length !== 0 || only?.role !== "assistant") {
    return serialized;
  }
  if (
    hasReplayContent(only.content) ||
    only.tool_calls ||
    only.reasoning_content
  ) {
    return serialized;
  }
  return [{ ...only, content: stoppedAssistantReplayText(message) }];
}

function isAbandonedAssistantTurn(
  message: RunMessage,
  includeReasoningContent: boolean,
): boolean {
  if (message.role !== "assistant") return false;
  if (assistantTurnCarriesPayload(message)) return false;
  if (
    !assistantTurnEndedEarly(message) &&
    (message.content ?? []).some((part) => part.type === "reasoning")
  ) {
    return false;
  }
  const [only, ...rest] = toOpenAIMessages(message, includeReasoningContent);
  return (
    rest.length === 0 &&
    only?.role === "assistant" &&
    !hasReplayContent(only.content) &&
    !only.tool_calls &&
    !only.reasoning_content
  );
}

function pruneOutboundHistory(
  messages: RunMessages,
  includeReasoningContent: boolean,
): RunMessage[] {
  const history = [...messages];
  const abandoned = history.map((message) =>
    isAbandonedAssistantTurn(message, includeReasoningContent),
  );
  // A trailing abandoned turn keeps its prompt.
  let lastSurviving = -1;
  for (let index = history.length - 1; index >= 0; index -= 1) {
    if (!abandoned[index] && !isAnthropicRefusalMessage(history[index])) {
      lastSurviving = index;
      break;
    }
  }

  const surviving: RunMessage[] = [];
  for (let index = 0; index < history.length; index += 1) {
    const message = history[index];
    const refused = isAnthropicRefusalMessage(message);
    if (refused || abandoned[index]) {
      if (refused || index < lastSurviving) {
        const last = surviving.at(-1);
        if (last && last.role === "user") surviving.pop();
      }
      continue;
    }
    surviving.push(message);
  }
  return surviving;
}

function extractImageBase64(input: string): string | undefined {
  if (!input) {
    return undefined;
  }
  if (input.startsWith("data:")) {
    const commaIndex = input.indexOf(",");
    return commaIndex >= 0 ? input.slice(commaIndex + 1) : undefined;
  }
  return input;
}

function findLatestUserImageBase64(messages: RunMessages): string | undefined {
  messages = messages.map(modelVisibleMessage);
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i];
    if (!message || message.role !== "user") {
      continue;
    }

    for (const part of message.content ?? []) {
      if (part.type === "image" && "image" in part) {
        const encoded = extractImageBase64(part.image);
        if (encoded) return encoded;
      }
    }

    if ("attachments" in message && (message.attachments?.length ?? 0) > 0) {
      for (const attachment of message.attachments ?? []) {
        for (const part of attachment.content ?? []) {
          if (part.type !== "image") {
            continue;
          }
          const encoded = extractImageBase64(part.image);
          if (encoded) {
            return encoded;
          }
        }
      }
    }
  }

  return undefined;
}

// Replaces array entries, never message objects, so the saved chat can return to vision.
function omitEarlierImages(messages: RunMessage[]): boolean {
  let end = messages.length - 1;
  while (end >= 0 && messages[end]?.role !== "user") end -= 1;
  while (end > 0 && messages[end - 1]?.role !== "assistant") end -= 1;
  let omitted = false;
  const keep = (part: { type: string }) => {
    if (part.type !== "image") return true;
    omitted = true;
    return false;
  };
  for (let i = 0; i < end; i += 1) {
    const message = messages[i]!;
    const content = message.content.filter(keep);
    messages[i] = {
      ...message,
      // Dropping an empty assistant would abut two user turns.
      content:
        content.length || !message.content.length
          ? content
          : [{ type: "text", text: "[image omitted: this model cannot view images]" }],
      ...("attachments" in message && message.attachments
        ? {
            attachments: message.attachments.map((attachment) => ({
              ...attachment,
              content: attachment.content?.filter(keep),
            })),
          }
        : {}),
    } as RunMessage;
  }
  return omitted;
}

function hasImagePart(messages: RunMessages): boolean {
  const image = (part: { type: string }) => part.type === "image";
  return messages.some((raw) => {
    const message = modelVisibleMessage(raw);
    return message.content.some(image) ||
      ("attachments" in message && message.attachments?.some((a) => a.content?.some(image)));
  });
}

function firstLonePicture(messages: RunMessages, model: string): RunMessage | undefined {
  if (!/gemma-?4/i.test(model)) return undefined;
  const first = messages.find(
    (message) =>
      hasImagePart([message]) ||
      message.content.some((part) => part.type === "tool-call" && isMcpImageToolResult(part.result)),
  );
  if (first?.role !== "user" || collectImageParts(first).length !== 1) return undefined;
  const pictureOnly = (first.attachments ?? []).every(({ content }) => content?.some(({ type }) => type === "image"));
  return pictureOnly ? first : undefined;
}

function extractAudioPartBase64(
  part: { type: string } | null | undefined,
): string | undefined {
  if (!part || part.type !== "audio" || !("audio" in part)) return undefined;
  const audioPart = (
    part as unknown as {
      type: "audio";
      audio: string | { data: string; format: string };
    }
  ).audio;
  const raw = typeof audioPart === "string" ? audioPart : audioPart?.data;
  if (!raw) return undefined;
  return raw.startsWith("data:") ? raw.split(",")[1] : raw;
}

// collectImageParts would copy the base64.
export function messagesContainImage(messages: RunMessages): boolean {
  messages = messages.map(modelVisibleMessage);
  const isImage = (part: { type: string }) =>
    part.type === "image" &&
    "image" in part &&
    Boolean((part as { image: string }).image);
  for (const message of messages) {
    for (const part of message.content ?? []) {
      if (isImage(part)) return true;
    }
    if ("attachments" in message) {
      for (const attachment of message.attachments ?? []) {
        for (const part of attachment.content ?? []) {
          if (isImage(part)) return true;
        }
      }
    }
  }
  return false;
}

function isPrivateMediaPart(part: { type: string }): boolean {
  if (part.type === "audio") return true;
  return (
    part.type === "file" &&
    /^video\//i.test((part as { mimeType?: string }).mimeType ?? "")
  );
}

export function messagesUsePrivateContent(messages: RunMessages): boolean {
  // Tool-only images are hidden from the model, not public.
  if (
    messagesContainImage(messages) ||
    messages.some((message) => toolOnlyImages(message).length > 0)
  ) {
    return true;
  }
  return messages.some((message) => {
    if (
      (message.content ?? []).some(
        (part) =>
          (part.type === "tool-call" &&
            (part as { toolName?: string }).toolName === "search_knowledge_base") ||
          isPrivateMediaPart(part),
      )
    ) {
      return true;
    }
    if (!("attachments" in message)) return false;
    return (message.attachments ?? []).some((attachment) =>
      (attachment.content ?? []).some(
        (part) => part.type === "text" || isPrivateMediaPart(part),
      ),
    );
  });
}

function userAudioClips(message: RunMessage): string[] {
  message = modelVisibleMessage(message);
  const clips: string[] = [];
  for (const part of message.content ?? []) {
    const base64 = extractAudioPartBase64(part);
    if (base64) clips.push(base64);
  }
  if ("attachments" in message) {
    for (const attachment of message.attachments ?? []) {
      for (const part of attachment.content ?? []) {
        const base64 = extractAudioPartBase64(part);
        if (base64) clips.push(base64);
      }
    }
  }
  return clips;
}

function latestUserAudioClips(messages: RunMessages): string[] {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role === "user") return userAudioClips(message);
  }
  return [];
}

function previousAudioTurn(messages: RunMessages, includePendingAudio: boolean) {
  if (findLatestUserAudioBase64(messages, includePendingAudio)) return undefined;
  let skippedCurrent = false;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role !== "user") continue;
    if (!skippedCurrent) {
      skippedCurrent = true;
      continue;
    }
    const clips = userAudioClips(message);
    if (clips.length) return { id: message.id, clips };
  }
  return undefined;
}

export function findLatestUserAudioBase64(
  messages: RunMessages,
  includePendingAudio = true,
): string | undefined {
  const [first] = latestUserAudioClips(messages);
  if (first) return first;

  const pendingAudio = includePendingAudio
    ? useChatRuntimeStore.getState().pendingAudioBase64
    : null;
  return pendingAudio ?? undefined;
}

export function hasUncountableChatAudio(
  messages: RunMessages,
  includePendingAudio = true,
): boolean {
  if (findLatestUserAudioBase64(messages, includePendingAudio)) return true;
  const state = useChatRuntimeStore.getState();
  const checkpoint = state.params.checkpoint;
  const model = state.models?.find((entry) => entry.id === checkpoint);
  if (
    !(
      isServedByLlamaCpp({
        loadedIsGguf: state.loadedIsGguf,
        activeGgufVariant: state.activeGgufVariant,
        activeNativePathToken: state.activeNativePathToken,
        checkpoint,
      }) ||
      (!isExternalModelId(checkpoint) && state.loadedIsMlx === true && model?.chatAudio === true)
    ) ||
    !model?.hasAudioInput
  ) return false;
  return previousAudioTurn(pruneOutboundHistory(messages, true), false) !== undefined;
}

/** Undefined when empty so text turns stay durable. */
export function findLatestUserExtraAudioBase64(
  messages: RunMessages,
): string[] | undefined {
  const extra = latestUserAudioClips(messages).slice(1);
  return extra.length > 0 ? extra : undefined;
}

function extractVideoPartBase64(
  part: { type: string } | null | undefined,
): string | undefined {
  if (!part || part.type !== "file") return undefined;
  const filePart = part as unknown as { data?: string; mimeType?: string };
  if (!filePart.data || !/^video\//i.test(filePart.mimeType ?? ""))
    return undefined;
  return filePart.data.startsWith("data:")
    ? filePart.data.split(",")[1]
    : filePart.data;
}

export function findLatestUserVideoBase64(
  messages: RunMessages,
): string | undefined {
  messages = messages.map(modelVisibleMessage);
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i];
    if (!message || message.role !== "user") continue;
    for (const part of message.content ?? []) {
      const base64 = extractVideoPartBase64(part);
      if (base64) return base64;
    }
    if ("attachments" in message) {
      for (const attachment of message.attachments ?? []) {
        for (const part of attachment.content ?? []) {
          const base64 = extractVideoPartBase64(part);
          if (base64) return base64;
        }
      }
    }
    break;
  }
  return undefined;
}

function previousVideoTurn(
  messages: RunMessages,
  external?: { checkpoint: string; provider: ExternalProviderConfig },
) {
  if (external) {
    const { provider } = external;
    const type = provider.backendProviderType ?? provider.providerType;
    if (
      !["custom", "vllm", "llama_cpp", "ollama"].includes(type) ||
      provider.apiType === "responses" ||
      provider.decisionsOnly
    ) return undefined;
  }
  let latest = true;
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (message?.role !== "user") continue;
    const visible = modelVisibleMessage(message);
    const parts = [
      ...(visible.content ?? []),
      ...("attachments" in visible
        ? (visible.attachments ?? []).flatMap((attachment) => attachment.content ?? [])
        : []),
    ];
    for (const part of parts) {
      const base64 = extractVideoPartBase64(part);
      if (base64) {
        if (latest) return undefined;
        if (external) {
          // A mismatched reply stamp must end the search, not fall back to an older clip.
          const reply = messages[i + 1];
          const stamp = reply?.role === "assistant"
            ? reply.metadata?.custom?.modelStamp as ModelStamp | undefined
            : undefined;
          const { id, baseUrl, apiType } = external.provider;
          if (
            stamp?.modelId !== external.checkpoint ||
            !stamp.videoConnectionKey ||
            stamp.videoConnectionKey !== providerCompactionConnectionKey(id, baseUrl, apiType)
          ) return undefined;
        }
        const { mimeType } = part as unknown as { mimeType: string };
        return { id: message.id, url: `data:${mimeType};base64,${base64}` };
      }
    }
    latest = false;
  }
  return undefined;
}

// The backend sends to the saved address, which may have changed since this page loaded.
async function unlessConnectionMoved<T>(
  replay: T | undefined,
  provider: ExternalProviderConfig,
): Promise<T | undefined> {
  if (!replay) return undefined;
  const saved = (await listProviderConfigs().catch(() => [])).find((row) => row.id === provider.id);
  if (!saved) return undefined;
  const { baseUrl, apiType } = savedConnectionFields(saved);
  return providerCompactionConnectionKey(saved.id, baseUrl, apiType) ===
    providerCompactionConnectionKey(provider.id, provider.baseUrl, provider.apiType)
    ? replay
    : undefined;
}

export function hasUncountableChatVideo(messages: RunMessages): boolean {
  if (findLatestUserVideoBase64(messages)) return true;
  const state = useChatRuntimeStore.getState();
  const checkpoint = state.params.checkpoint;
  if (isExternalModelId(checkpoint)) {
    const routing = resolveExternalRouting(checkpoint);
    return routing.kind === "external" && previousVideoTurn(
      pruneOutboundHistory(messages, true),
      { checkpoint, provider: routing.provider },
    ) !== undefined;
  }
  if (
    !isServedByLlamaCpp({
      loadedIsGguf: state.loadedIsGguf,
      activeGgufVariant: state.activeGgufVariant,
      activeNativePathToken: state.activeNativePathToken,
      checkpoint,
    }) ||
    !state.models?.find((model) => model.id === checkpoint)?.hasVideoInput
  ) return false;
  return previousVideoTurn(pruneOutboundHistory(messages, true)) !== undefined;
}

/**
 * MCP image bound applied to the run's tool results before serialization; bounding afterwards
 * stringified and re-parsed every image array on each send, for pictures the request would not
 * carry; a result with no picture becomes plain text.
 */
function boundMcpImageResults(
  messages: RunMessages,
  {
    readsImages,
    localMarkers,
    uncapped = false,
  }: { readsImages: boolean; localMarkers: boolean; uncapped?: boolean },
): RunMessages {
  type Carrier = { message: number; part: number; images: McpImage[] };
  // Reuse serializer's exchange split to avoid drift.
  const perExchange: Carrier[][] = [];
  messages.forEach((message, m) => {
    const parts = message.content;
    if (!Array.isArray(parts)) return;
    const toolParts: { index: number; part: ToolCallMessagePart }[] = [];
    parts.forEach((part, p) => {
      if (part.type === "tool-call") {
        toolParts.push({ index: p, part: part as ToolCallMessagePart });
      }
    });
    const exchanges = localToolExchangeIndexes(
      toolParts,
      ({ part }) => codexLocalToolRoundId(getToolReplayProvenance(part)),
      ({ part }) => shouldFlushCompletedLocalToolPair(part),
    );
    const byExchange = new Map<number, Carrier[]>();
    toolParts.forEach(({ index, part }, k) => {
      const tc = part as { toolName?: string; result?: unknown };
      if (!isMcpImageToolResult(tc.result) || !isImageToolName(tc.toolName, messageImportedFrom(message))) return;
      const carrier = { message: m, part: index, images: tc.result.images };
      const batch = byExchange.get(exchanges[k]) ?? [];
      batch.push(carrier);
      byExchange.set(exchanges[k], batch);
    });
    for (const key of [...byExchange.keys()].sort((a, b) => a - b)) {
      perExchange.push(byExchange.get(key)!);
    }
  });
  if (perExchange.length === 0) return messages;
  const batches = localMarkers
    ? perExchange
    : perExchange.flatMap((batch) => batch.map((carrier) => [carrier]));
  const plan = readsImages
    ? planMcpImageBound(
        batches.map((batch) => batch.map((carrier) => carrier.images)),
        {
          localMarkers,
          exchanges: perExchange.map((batch) => batch.map((carrier) => carrier.images)),
          uncapped,
        },
      )
    : batches.map((batch) => batch.map((): McpImage[] => []));
  const edits = new Map<number, Map<number, McpImage[]>>();
  batches.forEach((batch, b) =>
    batch.forEach((carrier, r) => {
      const kept = plan[b][r];
      if (kept.length === carrier.images.length) return;
      const forMessage = edits.get(carrier.message) ?? new Map<number, McpImage[]>();
      forMessage.set(carrier.part, kept);
      edits.set(carrier.message, forMessage);
    }),
  );
  if (edits.size === 0) return messages;
  return messages.map((message, m) => {
    const forMessage = edits.get(m);
    if (!forMessage || !Array.isArray(message.content)) return message;
    const content = message.content.map((part, p) => {
      const kept = forMessage.get(p);
      if (!kept) return part;
      const result = (part as { result: McpImageToolResult }).result;
      return {
        ...part,
        result: kept.length > 0 ? { ...result, images: kept } : result.text,
      };
    });
    return { ...message, content } as typeof message;
  }) as RunMessages;
}

/** #18231: auto-compacting llama.cpp keeps all tool pictures. */
function compactingLlamaCppChat(
  state: Pick<
    ChatRuntimeState,
    | "loadedIsGguf"
    | "activeGgufVariant"
    | "activeNativePathToken"
    | "params"
    | "autoCompactEnabled"
  >,
): boolean {
  return (
    state.autoCompactEnabled &&
    isServedByLlamaCpp({
      loadedIsGguf: state.loadedIsGguf,
      activeGgufVariant: state.activeGgufVariant,
      activeNativePathToken: state.activeNativePathToken,
      checkpoint: state.params.checkpoint,
    })
  );
}

/** The SELECTED model's vision flag wins (a queued send may target another model); loaded state
 *  only when unknown. Not loadedIsMultimodal alone: audio-only models set it. */
function localTargetReadsImages(
  state: Pick<ChatRuntimeState, "models" | "params" | "loadedIsMultimodal">,
): boolean {
  const activeModel = state.models.find(
    (model) => model.id === state.params.checkpoint,
  );
  if (typeof activeModel?.isVision === "boolean") return activeModel.isVision;
  return state.loadedIsMultimodal !== false;
}

export async function buildLocalTokenCountHistory(
  rawMessages: RunMessages,
  threadId: string | undefined,
): Promise<{
  messages: OpenAIChatMessage[];
  studio_tool_history?: true;
  rolling: boolean;
}> {
  const runtimeState = useChatRuntimeStore.getState();
  const { params } = runtimeState;
  const activeModel = runtimeState.models.find(
    (model) => model.id === runtimeState.params.checkpoint,
  );
  // Backend limits cannot bound the upload body.
  const messages = boundMcpImageResults(rawMessages, {
    readsImages: localTargetReadsImages(runtimeState),
    localMarkers: activeModel?.isGguf === false,
    uncapped: compactingLlamaCppChat(runtimeState),
  });
  const survivingMessages = pruneOutboundHistory(messages, true);
  addNamedLines(survivingMessages);
  if (!localTargetReadsImages(runtimeState)) omitEarlierImages(survivingMessages);
  const characterRun = await prepareCharacterCountRun(rawMessages, threadId, survivingMessages);
  const outboundMessages = characterOutbound(characterRun, survivingMessages)
    .flatMap((message) => toOpenAIMessages(message, true))
    .filter((message): message is NonNullable<typeof message> =>
      Boolean(message),
    );
  const combinedSystemPrompt = characterRun
    ? await withProjectInstructions(threadId, characterRun.system, undefined, { agentsMd: true })
    : await localCountChatInstructions(threadId, params);
  if (combinedSystemPrompt) {
    prependSystemPrompt(outboundMessages, combinedSystemPrompt);
  }

  return {
    messages: outboundMessages as OpenAIChatMessage[],
    ...studioToolHistoryRequestFieldsAfterReplay(
      survivingMessages as unknown as ToolHistoryMessage[],
    ),
    rolling: characterRun != null,
  };
}

async function localCountChatInstructions(
  threadId: string | undefined,
  params: { systemPrompt?: unknown; systemVariables?: unknown },
): Promise<string> {
  const clock = systemPromptClock(threadId);
  const safeSystemPrompt =
    typeof params.systemPrompt === "string"
      ? resolveSystemPromptVariables(
          params.systemPrompt,
          typeof params.systemVariables === "string"
            ? params.systemVariables
            : "",
          clock,
        )
      : "";
  return withProjectInstructions(threadId, safeSystemPrompt, undefined, { agentsMd: true, clock });
}

/** llama-server falls back to --chat-template-kwargs for omitted reasoning keys. */
export function buildLocalTokenCountReasoning(
  state = useChatRuntimeStore.getState(),
): Record<string, unknown> {
  const {
    supportsReasoning,
    reasoningStyle,
    reasoningEnabled,
    reasoningEffort,
    reasoningEffortLevels,
    reasoningEffortDefault,
  } = state;
  const localReasoningEffort = clampReasoningEffortToLevels(
    reasoningEffort,
    reasoningEffortLevels,
    reasoningEffortDefault,
  );
  return {
    ...(supportsReasoning
      ? reasoningStyle === "enable_thinking_effort"
        ? reasoningEnabled
          ? { enable_thinking: true, reasoning_effort: localReasoningEffort }
          : { enable_thinking: false }
        : reasoningStyle === "reasoning_effort"
          ? reasoningIsOn(state)
            ? { reasoning_effort: localReasoningEffort }
            : {}
          : { enable_thinking: reasoningEnabled }
      : {}),
    ...localPreserveThinkingField(state),
  };
}

// Never for a temporary chat: discarding it deletes nothing, so its tasks would outlive their card.
function offersBackgroundTasks(threadId: string | null | undefined): boolean {
  return !!threadId && !isThreadIncognito(threadId);
}

export async function buildLocalTokenCountExtras(
  threadId: string | undefined,
  messages: readonly { role?: string; content?: unknown }[] = [],
  rolling = false,
): Promise<Record<string, unknown>> {
  const state = withChatMaxTokens(useChatRuntimeStore.getState(), threadId);
  const {
    supportsTools,
    toolsEnabled,
    mcpEnabledForChat,
    ragEnabled,
    ragSource,
    ragMode,
    ragTopK,
    autoHealToolCalls,
    bypassPermissions,
    deepResearchEnabled,
    permissionMode,
    sandboxLevel,
    maxToolCallsPerMessage,
    ragAutoInject,
    ragAutoInjectMinScore,
    residentCheckpoint,
  } = state;
  const codeToolsEnabled = codeToolsOn(state);
  // Send enable_tools false, or the launcher may enable tools.
  const threadField = {
    ...(threadId ? { thread_id: threadId } : {}),
    max_tokens: state.params.maxTokens,
    ...localCompactionFields(state, rolling, threadId),
  };
  if (!supportsTools) {
    return {
      enable_tools: false,
      bypass_permissions: bypassPermissions,
      sandbox_level: sandboxLevel,
      ...threadField,
    };
  }

  const ragProjectId = await resolveProjectId(threadId);
  const projectRagEnabled = ragProjectId
    ? await projectHasSources(ragProjectId)
    : false;
  const ragOn = ragEnabled || projectRagEnabled;
  const sessionId = sandboxSessionIdFor(threadId, ragProjectId);

  const skillTools = skillToolNames(
    await skillsForTools(ragProjectId, messages),
    codeToolsEnabled,
    userTexts(messages),
    toolsEnabled || mcpEnabledForChat || ragOn,
  );
  const browserTools = browserAgentToolsForTurn(threadId);
  const computerTools = computerUseToolsForTurn();
  const localMediaTools = localMediaToolsForTurn({
    ...state,
    createImageEnabled: useCreateImageStore.getState().enabled,
  });
  if (
    !toolsEnabled &&
    !codeToolsEnabled &&
    !mcpEnabledForChat &&
    !ragOn &&
    !deepResearchEnabled &&
    browserTools.length === 0 &&
    computerTools.length === 0 &&
    localMediaTools.length === 0 &&
    skillTools.length === 0
  ) {
    // Server defaults tools on: send false; --enable-tools still wins.
    return {
      enable_tools: false,
      bypass_permissions: bypassPermissions,
      sandbox_level: sandboxLevel,
      ...threadField,
    };
  }

  return {
    enable_tools: true,
    auto_heal_tool_calls: autoHealToolCalls,
    permission_mode: permissionMode,
    sandbox_level: sandboxLevel,
    max_tool_calls_per_message: maxToolCallsPerMessage,
    background_tool_calls: offersBackgroundTasks(threadId),
    bypass_permissions: bypassPermissions,
    enabled_tools: [
      ...(ragOn ? ["search_knowledge_base"] : []),
      ...(toolsEnabled ? ["web_search"] : []),
      ...(codeToolsEnabled ? ["python", "terminal", "edit_file", "view_image"] : []),
      ...skillTools,
      ...browserTools,
      ...computerTools,
      ...localMediaTools,
      ...taskListTools(codeToolsEnabled || browserTools.length > 0),
      ...askUserTool(),
      ...connectAppTool(codeToolsEnabled || toolsEnabled || mcpEnabledForChat),
    ],
    mcp_enabled: mcpEnabledForChat,
    ...mcpServerScope(threadId, state.mcpChatServerIds),
    ...(sessionId ? { session_id: sessionId } : {}),
    // Top level: archived threads add search_conversation regardless of RAG.
    ...threadField,
    // Armed research puts the deep_research schema in the prompt, so the count carries it.
    ...(deepResearchEnabled ? { deep_research_armed: true } : {}),
    ...(ragOn
      ? {
          rag_scope: {
            ...(ragEnabled && ragSource.type === "kb"
              ? kbRagScope(ragSource)
              : ragEnabled && threadId
                ? { thread_id: threadId }
                : {}),
            ...(projectRagEnabled && ragProjectId
              ? { project_id: ragProjectId }
              : {}),
            // New Chat has no ids; rag_scope {} is falsy in Python, so the count would drop the tool and nudge.
            default_top_k: ragTopK,
            mode: ragMode,
            autoinject: resolveAutoInject(ragAutoInject, residentCheckpoint ?? ""),
            autoinject_min_score: ragAutoInjectMinScore,
            ...(ragAutoInject === "off" ? { whole_doc: false } : {}),
          },
        }
      : {}),
  };
}

async function resolveUseAdapter(
  threadId: string | undefined,
  options: OpenAIStreamAdapterOptions = {},
  readThreadRecord?: ThreadRecordReader,
): Promise<boolean | undefined> {
  if (options.modelType === "model1" || options.modelType === "model2") {
    return undefined;
  }
  if (
    options.pairId &&
    (options.modelType === "base" || options.modelType === "lora")
  ) {
    return options.modelType === "lora";
  }
  if (!threadId) {
    return undefined;
  }
  try {
    const thread = await (readThreadRecord?.() ??
      getStoredChatThread(threadId));
    if (!thread?.pairId) {
      return undefined;
    }
    if (thread.modelType === "model1" || thread.modelType === "model2") {
      return undefined;
    }
    return thread.modelType === "lora";
  } catch {
    return undefined;
  }
}

async function resolveProjectInstructions(
  projectId: string | null,
  requireWorkspace = true,
): Promise<string> {
  if (!projectId) {
    return "";
  }

  const project = await getStoredChatProject(projectId, {
    requireWorkspace,
  }).catch((error) => {
    // An unavailable workspace must stop the send, not drop instructions.
    if (error instanceof LoadModelError && error.status === 503) throw error;
    return null;
  });
  if (!project || project.archived) {
    return "";
  }
  return project.instructions?.trim() ?? "";
}

const AGENTS_MD_TTL_MS = 2_000;
let globalAgentsMd: { at: number; edits: number; value: Promise<AgentsMdRecord> } | null = null;

function resolveAgentsMd(projectId: string | null): Promise<AgentsMdRecord> {
  // Project instructions can change on disk between the token count and the send.
  if (projectId) return getChatAgentsMd(projectId).catch(() => EMPTY_AGENTS_MD);
  const now = Date.now();
  const edits = agentsMdEditCount();
  const hit = globalAgentsMd;
  if (hit && hit.edits === edits && now - hit.at < AGENTS_MD_TTL_MS) {
    return hit.value;
  }
  const value = getChatAgentsMd(null).catch(() => EMPTY_AGENTS_MD);
  globalAgentsMd = { at: now, edits, value };
  return value;
}

export async function resolveChatInstructions(
  threadId: string | undefined,
  systemPrompt: unknown,
  systemVariables: unknown,
  readThreadRecord?: ThreadRecordReader,
  // Copies and exports never get AGENTS.md or the global prompt.
  opts?: { agentsMd?: boolean },
): Promise<string> {
  const clock = systemPromptClock(threadId);
  const safeSystemPrompt =
    typeof systemPrompt === "string"
      ? resolveSystemPromptVariables(
          systemPrompt,
          typeof systemVariables === "string" ? systemVariables : "",
          clock,
        )
      : "";
  return withProjectInstructions(threadId, safeSystemPrompt, readThreadRecord, { ...opts, clock });
}

export function mcpServerScope(
  threadId: string | null | undefined,
  selected?: string[],
  imageServer?: string | null,
  mcpPillOn = true,
): { mcp_server_ids?: string[] } {
  const assistant = assistantMcpServerIds(threadId);
  const scoped = mcpPillOn ? selected : [];
  const requested = scoped && imageServer ? [...scoped, imageServer] : scoped;
  const ids = assistant && requested ? requested.filter((id) => assistant.includes(id)) : requested ?? assistant;
  return ids ? { mcp_server_ids: boundedMcpServerIds(ids, imageServer) } : {};
}

function displayModelName(id: string | null | undefined): string | undefined {
  if (!id) return undefined;
  return id.split(/[\\/]/).filter(Boolean).pop() ?? id;
}

export function projectInstructionsFor(threadId: string, systemPrompt = ""): Promise<string> {
  return withProjectInstructions(threadId, systemPrompt, undefined, { agentsMd: true });
}

type InstructionParts = Omit<Parameters<typeof composeChatInstructions>[0], "systemPrompt">;

export function characterInstructionParts(threadId: string): Promise<InstructionParts> {
  return instructionParts(threadId, undefined, { agentsMd: true });
}

async function withProjectInstructions(
  threadId: string | undefined,
  systemPrompt: string,
  readThreadRecord?: ThreadRecordReader,
  opts?: { agentsMd?: boolean; clock?: Date },
): Promise<string> {
  return composeChatInstructions({
    ...(await instructionParts(threadId, readThreadRecord, opts)),
    systemPrompt,
  });
}

async function instructionParts(
  threadId: string | undefined,
  readThreadRecord?: ThreadRecordReader,
  opts?: { agentsMd?: boolean; clock?: Date },
): Promise<InstructionParts> {
  const projectId = await resolveProjectId(threadId, readThreadRecord);
  if (projectId && opts?.agentsMd) await waitForProjectInstructions(projectId);
  const [projectInstructions, agentsMd] = await Promise.all([
    // Copies and exports need saved instructions even if the folder is offline.
    resolveProjectInstructions(projectId, opts?.agentsMd === true),
    opts?.agentsMd ? resolveAgentsMd(projectId) : undefined,
  ]);
  if (!agentsMd) return { projectInstructions, globalSystemPrompt: "" };
  const clock = opts?.clock ?? systemPromptClock(threadId);
  return {
    agentsMd,
    projectInstructions: resolveSystemPromptVariables(
      agentsMd.projectInstructions ?? projectInstructions,
      "",
      clock,
    ).trim(),
    globalSystemPrompt: resolveGlobalSystemPrompt(clock),
  };
}

// Answered once per thread and reused, so sandbox, RAG scope and instructions never mix two projects.
const composerProjectByPendingThread = new Map<string, string | null>();

function rememberComposerProjectForRun(
  threadId: string,
  projectId: string | null,
): void {
  if (isThreadIncognito(threadId)) return;
  if (!composerProjectByPendingThread.has(threadId)) {
    composerProjectByPendingThread.set(threadId, projectId);
  }
}

const projectBySideThread = new Map<string, string | null>();

export async function resolveProjectId(
  threadId: string | undefined,
  readThreadRecord?: ThreadRecordReader,
  opts?: { rethrowReadFailure?: boolean; composerProjectId?: string | null },
): Promise<string | null> {
  // Read before awaiting: a send survives project navigation.
  const composerProjectId =
    opts?.composerProjectId !== undefined
      ? opts.composerProjectId
      : useChatRuntimeStore.getState().activeProjectId;
  if (threadId) {
    let thread: ThreadRecord | undefined;
    try {
      thread = await (readThreadRecord?.() ?? getStoredChatThread(threadId));
    } catch (error) {
      // A failed lookup is not proof the row is missing, so do not adopt the composer's project.
      if (opts?.rethrowReadFailure) throw error;
      return null;
    }
    if (thread) {
      composerProjectByPendingThread.delete(threadId);
      return thread.projectId ?? null;
    }
    // initialize() does not await the row write; incognito threads are never persisted.
    if (isThreadIncognito(threadId)) {
      return projectBySideThread.get(threadId) ?? null;
    }
    const pending = composerProjectByPendingThread.get(threadId);
    if (pending !== undefined) {
      return pending;
    }
    // The send records the project, not this lookup: a poll mid-navigation would pin the wrong one.
  }
  return composerProjectId ?? null;
}

async function rememberSideChatProject(
  threadId: string,
  chat: string,
  shownProjectId: string | null | undefined,
  claimedProjectId?: string | null,
): Promise<void> {
  const composerProjectId =
    shownProjectId !== undefined
      ? shownProjectId
      : projectBySideThread.has(threadId)
        ? projectBySideThread.get(threadId)
        : (claimedProjectId ?? null);
  projectBySideThread.set(
    threadId,
    await resolveProjectId(threadOfChatKey(chat) ?? undefined, undefined, { composerProjectId }),
  );
}

async function resolveSandboxSessionId(
  threadId: string | undefined,
  readThreadRecord?: ThreadRecordReader,
): Promise<string | undefined> {
  const projectId = await resolveProjectId(threadId, readThreadRecord);
  return sandboxSessionIdFor(threadId, projectId);
}

function waitForModelReady(abortSignal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const check = () => {
      if (abortSignal?.aborted) {
        // A Stop that is not an AbortError files as a failure (#10428).
        reject(abortSignal.reason ?? new DOMException("Aborted", "AbortError"));
        return;
      }
      const state = useChatRuntimeStore.getState();
      if (!(state.modelLoading || awaitsLocalPick(state))) {
        resolve();
        return;
      }
      setTimeout(check, 500);
    };
    check();
  });
}

// Retry reuses the user message, but New chat can restore its connected default.
const refusedMessageIntents = new Map<string, number>();

function refuseToSend(chatIds: (string | null | undefined)[], pick: LocalPick | null): never {
  const { activeThreadId, activeThreadEpoch, clearCheckpoint, params } = useChatRuntimeStore.getState();
  // Otherwise Retry would send it to the connected model.
  if (isExternalModelId(params.checkpoint) && chatIds.includes(activeThreadId ?? unsentChatId(activeThreadEpoch))) {
    clearCheckpoint({ persist: false, preserveChatRuns: true });
  }
  const reason = pick?.state === "failed" ? `${modelDisplayName(pick.id)} did not load` : "no local model is loaded";
  throw new Error(`Not sent: ${reason}. Pick a model, then press Retry.`);
}

async function localModelIsGone(
  { params: { checkpoint }, activeGgufVariant, activeNativePathToken, loadedModels, loras, modelLoading }: ChatRuntimeState,
  signal: AbortSignal,
): Promise<boolean> {
  if (!checkpoint || modelLoading || isExternalModelId(checkpoint)) return false;
  // The reload cannot find these again.
  if (activeNativePathToken || isNpuModelId(checkpoint) || loras.some((lora) => lora.id === checkpoint)) return false;
  if (isDisplacedChatSelection(checkpoint, activeGgufVariant)) return false;
  const limit = pollSignal(signal, 1_000);
  try {
    const status = await withAbort(
      getInferenceStatus(limit.signal, servedCheckpoint(loadedModels, checkpoint, activeGgufVariant)),
      limit.signal,
    );
    // `yours: false`: another account's model, which a message must not push out.
    if (status.loading?.length || status.yours === false) return false;
    if (
      status.active_model &&
      !isSpeechOnlyStatus(status) &&
      !isTranslationHeldSlot(status.active_model, checkpoint)
    ) {
      return false;
    }
    // After an idle unload the server loads the model again by itself.
    return !isIdleUnloadedStatus(status, await withAbort(readIdleUnloadArmed(), limit.signal));
  } catch {
    return false;
  } finally {
    limit.dispose();
  }
}

let lastReload: ReloadedModel | null = null;

const MAX_AUTO_LOAD_ATTEMPTS = 3;
// Preflight failures use no load attempt, so cap them too.
const MAX_AUTO_VALIDATE_FAILURES = 12;
const BIG_ENDIAN_GGUF_FILENAME_RE = /(^|[-_])be(?:[._-]|$)/gi;
const GGUF_KNOWN_QUANT_RE =
  /(UD-)?(MXFP[0-9]+(?:_[A-Z0-9]+)*|IQ[0-9]+_[A-Z]+(?:_[A-Z0-9]+)?|P?TQ[0-9]+_[0-9]+|Q[0-9]+_K_[A-Z]+|P?Q[0-9]+_(?:[0-9]+(?:_G[0-9]+)?|G[0-9]+)|Q[0-9]+_K|BF16|F16|F32)/i;

type AutoLoadCandidate = {
  id: string;
  loadId?: string | null;
  kind: LastLocalModelKind;
  ggufVariant: string | null;
  maxSeqLength: number;
  successLabel: string;
  label?: string;
  strataConfig?: PerModelConfig;
};

function autoLoadCandidateKey(
  kind: LastLocalModelKind,
  id: string,
  ggufVariant?: string | null,
): string {
  return `${kind}:${normalizeTarget(id)}:${(ggufVariant ?? "").toLowerCase()}`;
}

function hasBigEndianGgufMarker(
  filename: string,
  quant?: string | null,
): boolean {
  const normalized = filename.replace(/\\/g, "/").toLowerCase();
  const separatorIndex = normalized.lastIndexOf("/");
  const basename =
    separatorIndex >= 0 ? normalized.slice(separatorIndex + 1) : normalized;
  const parent = separatorIndex >= 0 ? normalized.slice(0, separatorIndex) : "";
  const stem = basename.replace(/\.[^.]*$/, "");
  const quantKey = quant?.trim().toLowerCase() || "";
  const quantIndex = quantKey ? stem.indexOf(quantKey) : -1;
  const quantInParentOnly =
    !!parent &&
    quantIndex < 0 &&
    ((!!quantKey && parent.includes(quantKey)) ||
      (!quantKey && GGUF_KNOWN_QUANT_RE.test(parent)));
  for (const match of stem.matchAll(BIG_ENDIAN_GGUF_FILENAME_RE)) {
    if (quantIndex >= 0 && quantIndex < (match.index ?? 0)) {
      return true;
    }
    const tail = stem
      .slice((match.index ?? 0) + match[0].length)
      .replace(/^[._-]+/, "");
    if (!tail || !GGUF_KNOWN_QUANT_RE.test(tail)) {
      return !quantInParentOnly;
    }
  }
  return false;
}

function isAutoLoadableGgufVariant(variant: GgufVariantDetail | null): boolean {
  if (!variant?.filename) {
    return false;
  }
  const filename = variant.filename.trim().toLowerCase();
  if (!filename) {
    return false;
  }
  return !hasBigEndianGgufMarker(filename, variant.quant);
}

type QueuedResolvedModelRuntime = {
  checkpoint: string;
  activeGgufVariant: string | null;
  supportsTools: boolean;
  supportsReasoning: boolean;
  reasoningAlwaysOn: boolean;
  reasoningStyle: ReturnType<typeof reasoningCapsFromLoad>["reasoningStyle"];
  supportsReasoningOff: boolean;
  reasoningEffortLevels: ReturnType<
    typeof reasoningCapsFromLoad
  >["reasoningEffortLevels"];
  reasoningEffortDefault: ReturnType<
    typeof reasoningCapsFromLoad
  >["reasoningEffortDefault"];
  supportsPreserveThinking: boolean;
  preserveThinking: boolean;
  loadedContextLength: number | null;
  loadedIsGguf: boolean | null;
  loadedIsMlx: boolean | null;
  loadedEngine: ChatRuntimeState["loadedEngine"];
  loadedIsMultimodal: boolean;
  modelCapabilities: QueuedModelCapabilities | null;
  sampling?: Partial<Pick<InferenceParams, RecommendedSamplingKey>>;
  samplingThreadId?: string | null;
  samplingReasoningEnabled: boolean;
  modelParams?: InferenceParams;
};

type ChatRuntimeState = ReturnType<typeof useChatRuntimeStore.getState>;

// A background auto-load must restore all visible-model fields.
const VISIBLE_MODEL_RUNTIME_KEYS = [
  "activeLoadId",
  "activeGgufVariant",
  "activeModelIsLocal",
  "loadedEngine",
  "loadedEnginePrecision",
  "loadedEngineParallelism",
  "loadedEngineLaunch",
  "loadedSampling",
  "loadedContextLength",
  "loadedContextEnforced",
  "loadedContextUnboundedWhenBatched",
  "loadedParallelSlots",
  "loadedEffectiveNBatch",
  "loadedEffectiveNUbatch",
  "maxContextLength",
  "nativeContextLength",
  "loadedIsGguf",
  "loadedIsMlx",
  "modelRequiresTrustRemoteCode",
  "supportsReasoning",
  "reasoningAlwaysOn",
  "reasoningEnabled",
  "reasoningStyle",
  "supportsReasoningOff",
  "reasoningEffortLevels",
  "reasoningEffortDefault",
  "supportsPreserveThinking",
  "preserveThinking",
  "supportsTools",
  "toolsEnabled",
  "codeToolsEnabled",
  "kvCacheDtype",
  "loadedKvCacheDtype",
  "loadedEffectiveKvCacheDtype",
  "nParallel",
  "loadedNParallel",
  "nBatch",
  "loadedNBatch",
  "nUbatch",
  "loadedNUbatch",
  "specDraftCacheDtype",
  "loadedSpecDraftCacheDtype",
  "loadMode",
  "loadedLoadMode",
  "ctxCheckpoints",
  "loadedCtxCheckpoints",
  "cacheRam",
  "loadedCacheRam",
  "engramPrecision",
  "loadedEngramPrecision",
  "tensorParallel",
  "loadedTensorParallel",
  "loadedDisableVision",
  "disableVision",
  "loadedVisionDisabledByUser",
  "loadedVisionNeedsGpu",
  "gpuMemoryMode",
  "loadedGpuMemoryMode",
  "loadedCpuFallback",
  "gpuLayers",
  "loadedGpuLayers",
  "nCpuMoe",
  "loadedNCpuMoe",
  "splitRatio",
  "loadedSplitRatio",
  "ggufLayerCount",
  "moeLayerCount",
  "selectedGpuIds",
  "selectedGpuIndexKind",
  "loadedGpuIds",
  "loadedGpuIndexKind",
  "customContextLength",
  "loadedCustomContextLength",
  "defaultChatTemplate",
  "chatTemplateOverride",
  "loadedChatTemplateOverride",
  "chatTemplateOverrideReason",
  "mlxKvQuant",
  "loadedMlxKvQuantRequested",
  "mlxKvQuantReason",
  "mlxKvQuantNote",
  "mlxInt8Prefill",
  "loadedMlxInt8PrefillRequested",
  "mlxAnePrefill",
  "loadedMlxAnePrefillRequested",
  "mlxFastVerify",
  "mlxPreserveDtype",
  "loadedMlxPreserveDtype",
  "loadedMlxFastVerifyRequested",
  "npuPowerMode",
  "npuPrefillChunkLen",
  "npuImgPreResize",
  "mlxPleOffload",
  "mlxExpertOffload",
  "loadedMlxPleOffloadRequested",
  "loadedMlxExpertOffloadRequested",
  "loadedMlxPleOffload",
  "loadedMlxExpertOffload",
  "mlxPleOffloadReason",
  "mlxExpertOffloadReason",
  "loadedMlxOffloadDiskBytes",
  "loadedNpuContextFit",
  "loadedContextBudget",
  "loadedIsMultimodal",
  "mmprojFallbackReason",
  "loadedIsDiffusion",
  "reasoningBudget",
  "loadedReasoningBudget",
  "loadedReasoningBudgetRequested",
  "reasoningBudgetMessage",
  "loadedReasoningBudgetMessage",
  "loadedReasoningBudgetMessageRequested",
  "speculativeType",
  "loadedSpeculativeType",
  "specFallbackReason",
  "loadedPlacement",
  "specDraftNMax",
  "loadedSpecDraftNMax",
  "specDraftModel",
  "loadedSpecDraftModel",
] as const satisfies readonly (keyof ChatRuntimeState)[];

type VisibleModelRuntimeState = Pick<
  ChatRuntimeState,
  (typeof VISIBLE_MODEL_RUNTIME_KEYS)[number]
>;

type VisibleModelStateSnapshot = {
  settings: ReturnType<typeof snapshotQueuedChatRunSettings>;
  runtime: VisibleModelRuntimeState;
};

function snapshotVisibleModelState(
  state: ChatRuntimeState,
): VisibleModelStateSnapshot {
  const runtime = {} as VisibleModelRuntimeState;
  for (const key of VISIBLE_MODEL_RUNTIME_KEYS) {
    Object.assign(runtime, { [key]: state[key] });
  }
  return {
    settings: snapshotQueuedChatRunSettings(state),
    runtime,
  };
}

function restoreVisibleModelState(snapshot: VisibleModelStateSnapshot): void {
  const liveUsage = useChatRuntimeStore.getState();
  liveUsage.setCheckpoint(snapshot.settings.params.checkpoint, undefined, {
    trackQueuedSettings: false,
    persist: false,
    pickedInChat: true,
  });
  useChatRuntimeStore.setState({
    ...snapshot.runtime,
    ...snapshot.settings,
    params: { ...snapshot.settings.params },
    // A provider run can finish during the load; keep newer totals.
    contextUsage: liveUsage.contextUsage,
    contextUsageByThreadId: liveUsage.contextUsageByThreadId,
  });
}

function queuedResolvedModelFromStore(
  state: ChatRuntimeState,
): QueuedResolvedModelRuntime {
  const activeModel = state.models.find(
    (model) => model.id === state.params.checkpoint,
  );
  const chatOwned = new Set<string>(chatOwnedSamplingKeys());
  return {
    checkpoint: state.params.checkpoint,
    activeGgufVariant: state.activeGgufVariant,
    supportsTools: state.supportsTools,
    supportsReasoning: state.supportsReasoning,
    reasoningAlwaysOn: state.reasoningAlwaysOn,
    reasoningStyle: state.reasoningStyle,
    supportsReasoningOff: state.supportsReasoningOff,
    reasoningEffortLevels: state.reasoningEffortLevels,
    reasoningEffortDefault: state.reasoningEffortDefault,
    supportsPreserveThinking: state.supportsPreserveThinking,
    preserveThinking: state.preserveThinking,
    loadedContextLength: state.loadedContextLength,
    loadedIsGguf: state.loadedIsGguf,
    loadedIsMlx: state.loadedIsMlx,
    loadedEngine: state.loadedEngine,
    loadedIsMultimodal: state.loadedIsMultimodal,
    // Only model-owned keys; user and chat values stay as queued.
    sampling:
      recommendedValuesForPick(
        Object.fromEntries(
          RECOMMENDED_SAMPLING_KEYS.filter((key) => !chatOwned.has(key)).map((key) => [
            key,
            state.params[key],
          ]),
        ) as Pick<InferenceParams, RecommendedSamplingKey>,
        state.activePresetSource,
        state.presetEditedKeys,
      ) ?? undefined,
    samplingThreadId: state.activeThreadId,
    samplingReasoningEnabled: state.reasoningAlwaysOn || state.reasoningEnabled,
    modelParams: loadedModelParams(state.params),
    modelCapabilities: activeModel
      ? {
          isVision: activeModel.isVision,
          isGguf: activeModel.isGguf,
          // The queued run mints its own summary for uncatalogued models, and the seed is gated on this.
          isMlx: activeModel.isMlx,
          isAudio: activeModel.isAudio,
          audioType: activeModel.audioType,
          hasAudioInput: activeModel.hasAudioInput,
          hasVideoInput: activeModel.hasVideoInput,
          speaks: activeModel.speaks,
          chatAudio: activeModel.chatAudio,
        }
      : null,
  };
}

type AutoLoadOptions = {
  skipAdoptServerModel?: boolean;
  preserveVisibleSettings?: boolean;
  captureResolvedRuntime?: (runtime: QueuedResolvedModelRuntime) => void;
  reloading?: ReloadedModel | null;
  abortSignal?: AbortSignal;
};

type ReloadedModel = LastLocalModelLoad & { reasoningEnabled: boolean };

function autoLoadReasoningEnabled(
  loadResp: LoadModelResponse | InferenceStatusResponse,
  modelId: string,
  loadPath = modelId,
  catalogId?: string,
  reloading?: ReloadedModel | null,
): boolean {
  const supportsReasoning = loadResp.supports_reasoning ?? false;
  return resolveReasoningEnabledOnLoad({
    reasoningAlwaysOn: loadResp.reasoning_always_on ?? false,
    supportsReasoning,
    supportsReasoningOff: reasoningCapsFromLoad(loadResp).supportsReasoningOff,
    pinned:
      pinnedReasoningEnabled(loadPath) ??
      pinnedReasoningEnabled(modelId) ??
      pinnedReasoningEnabled(catalogId),
    reloadingSameModel: [loadPath, modelId, catalogId].some(
      (id) => id && reloading && normalizeTarget(id) === normalizeTarget(reloading.id),
    ),
    previousEnabled: reloading?.reasoningEnabled ?? false,
    reasoningDefault: reasoningDefaultOnLoad(modelId, supportsReasoning),
  });
}

function autoLoadReasoningEffort(loadResp: LoadModelResponse, ...modelIds: string[]) {
  const live = useChatRuntimeStore.getState().reasoningEffort;
  const { reasoningStyle, reasoningEffortLevels, reasoningEffortDefault } =
    reasoningCapsFromLoad(loadResp);
  if (reasoningStyle === "enable_thinking" || chatOwnsReasoningEffort()) return live;
  return (
    localReasoningEffort(modelIds, reasoningEffortLevels, reasoningEffortDefault) ??
    reasoningEffortOnLoad(
      live,
      reasoningEffortLevels,
      reasoningEffortDefault,
      !reasoningEffortSaved(),
    )
  );
}

function withLoadRecommendedSampling(
  current: InferenceParams,
  loadResp: LoadModelResponse,
  modelId: string,
  reasoningEnabled: boolean,
): InferenceParams {
  const { activePresetSource, presetEditedKeys, activeGgufVariant } = useChatRuntimeStore.getState();
  return {
    ...mergeBackendRecommendedInference({
      current,
      response: loadResp,
      modelId,
      presetSource: activePresetSource,
      presetEditedKeys,
      loadedContextLength: loadedContextFields(loadResp).loadedContextLength,
    }),
    ...(loadResp.supports_reasoning
      ? recommendedValuesForPick(
          resolveQwenThinkingParams(modelId, reasoningEnabled, loadResp.gguf_variant ?? activeGgufVariant),
          activePresetSource,
          presetEditedKeys,
        )
      : null),
  };
}

function applyAutoLoadRuntimeState(
  options: AutoLoadOptions | undefined,
  apply: () => void,
) {
  const visibleState = options?.preserveVisibleSettings
    ? snapshotVisibleModelState(useChatRuntimeStore.getState())
    : null;
  try {
    apply();
    options?.captureResolvedRuntime?.(
      queuedResolvedModelFromStore(useChatRuntimeStore.getState()),
    );
  } finally {
    if (visibleState) {
      restoreVisibleModelState(visibleState);
    }
  }
}

function isChattableCachedRepo(repo: {
  repo_id?: string;
  partial?: boolean;
  task?: string | null;
  model_format?: string | null;
  capabilities?: { can_chat?: boolean } | null;
}): boolean {
  return (
    repo.partial !== true &&
    repo.capabilities?.can_chat !== false &&
    // Adapters fetch base weights from the Hub, and can_chat is true on file layout alone.
    repo.model_format !== "adapter" &&
    // Cached diffusion and speech repos report can_chat true.
    !NON_CHAT_TASKS.has(repo.task ?? "") &&
    // Translate models are tagged text-generation but would translate the prompt.
    !isTranslationOnlyRepo(repo.repo_id)
  );
}

const NON_CHAT_TASKS: ReadonlySet<string> = new Set([
  "text-to-image",
  "text-to-video",
  "image-diffusion-unsupported",
  "text-to-speech",
  "text-to-audio",
  "audio-to-audio",
  "automatic-speech-recognition",
  "speech-recognition-unsupported",
]);

// ollama is excluded: local_model_resolver.py skips its scanner.
const AUTO_LOAD_LOCAL_SOURCES: ReadonlySet<string> = new Set([
  "models_dir",
  "lmstudio",
  "omlx",
  "hermes",
  "custom",
]);

function isAutoLoadableLocalRow(
  row: LocalModelInfo,
  // Set when a cached lookup failed: the excluded hf_cache rows are then the only evidence of that cache.
  admitHfCache = false,
): boolean {
  return (
    (AUTO_LOAD_LOCAL_SOURCES.has(row.source) ||
      (row.source === "hf_cache" && (admitHfCache || isOtherCacheSnapshot(row)))) &&
    // Absent capabilities means unclassified, not "not chat": requiring true fell through to downloading the default.
    row.capabilities?.can_chat !== false &&
    row.partial !== true &&
    // Allowlist: an "unknown" or omitted format would admit pickles.
    (isGgufLocalRow(row) || row.model_format === "safetensors") &&
    !NON_CHAT_TASKS.has(row.task ?? "") &&
    !isTranslationOnlyRepo(row.model_id) &&
    runsOnThisPlatform(row) &&
    !isHiddenModelId(row.model_id, row.id, row.path)
  );
}

function isGgufLocalRow(row: LocalModelInfo): boolean {
  return (
    row.model_format === "gguf" || row.path.toLowerCase().endsWith(".gguf")
  );
}

function runsOnThisPlatform(row: LocalModelInfo): boolean {
  const platform = usePlatformStore.getState();
  // Fail open while chatOnly is unmeasured; validation refuses ineligible picks.
  if (platform.capabilitiesUnknown() || !platform.isChatOnly()) return true;
  if (isGgufLocalRow(row)) {
    return true;
  }
  // MLX loads plain checkpoints too, as on a full install.
  return platformServesMlx(platform);
}

function cachedModelRunsOnThisPlatform(): boolean {
  const platform = usePlatformStore.getState();
  if (platform.capabilitiesUnknown() || !platform.isChatOnly()) return true;
  return platformServesMlx(platform);
}

function platformServesMlx(
  platform: ReturnType<typeof usePlatformStore.getState>,
): boolean {
  return isServedByMlx(
    false,
    platform.deviceType,
    platform.chatOnlyReason,
    platform.mlxInference,
  );
}

type AutoLoadSource = {
  kind: LastLocalModelKind;
  id: string;
  loadId: string;
  repoId?: string;
  sizeBytes: number;
  maxSeqLength: number;
  listVariants: (() => Promise<GgufVariantDetail[]>) | null;
  strata?: { quant: string; config: PerModelConfig };
};

// NFC because macOS returns decomposed names.
function normalizeTarget(value: string): string {
  const target = value.trim().normalize("NFC");
  if (/^[A-Za-z]:[\\/]/.test(target) || target.startsWith("\\\\")) {
    const slashed = target.replace(/\\/g, "/");
    return /^\/\/wsl[$.]/i.test(slashed) ? slashed : slashed.toLowerCase();
  }
  return /^[/~]/.test(target) ? target : target.toLowerCase();
}

function autoLoadSourceKey(source: AutoLoadSource): string {
  return normalizeTarget(source.loadId);
}

function buildAutoLoadSources(
  ggufRepos: CachedGgufRepo[],
  modelRepos: CachedModelRepo[],
  localRows: LocalModelInfo[],
  safetensorsMaxSeqLength: number,
  signal?: AbortSignal,
): AutoLoadSource[] {
  const sources: AutoLoadSource[] = [];
  const variantsFor = (id: string, localPath: string) => {
    let variants: Promise<GgufVariantDetail[]> | undefined;
    return () =>
      (variants ??= listGgufVariants(id, undefined, {
        preferLocalCache: true,
        localPath,
        signal,
      }).then((response) => response.variants));
  };
  for (const repo of ggufRepos) {
    sources.push({
      kind: "gguf",
      id: repo.repo_id,
      loadId: repo.load_id || repo.repo_id,
      sizeBytes: repo.size_bytes,
      maxSeqLength: 0,
      listVariants: variantsFor(repo.repo_id, repo.load_id || repo.cache_path),
    });
  }
  for (const repo of modelRepos) {
    sources.push({
      kind: "model",
      id: repo.repo_id,
      loadId: repo.load_id || repo.repo_id,
      sizeBytes: repo.size_bytes,
      maxSeqLength: safetensorsMaxSeqLength,
      listVariants: null,
    });
  }
  for (const row of localRows) {
    const isGguf = isGgufLocalRow(row);
    const needsVariant = isGguf && row.capabilities?.requires_variant === true;
    sources.push({
      kind: isGguf ? "gguf" : "model",
      id: row.id,
      loadId: row.load_id || row.id,
      repoId:
        row.source === "hf_cache" && row.model_id ? row.model_id : undefined,
      sizeBytes: row.size_bytes ?? 0,
      maxSeqLength: isGguf ? 0 : safetensorsMaxSeqLength,
      listVariants: needsVariant ? variantsFor(row.path, row.path) : null,
    });
  }
  return sources;
}

function rememberedMatch(
  source: AutoLoadSource,
  remembered: { id: string; kind: LastLocalModelKind },
): "exact" | "repo" | null {
  if (source.kind !== remembered.kind) return null;
  const target = normalizeTarget(remembered.id);
  if (
    normalizeTarget(source.id) === target ||
    normalizeTarget(source.loadId) === target
  ) {
    return "exact";
  }
  return source.repoId !== undefined &&
    normalizeTarget(source.repoId) === target
    ? "repo"
    : null;
}

/** A repo-id match only replaces a missing exact row, never a failed one. */
function rememberedSources(
  sources: AutoLoadSource[],
  remembered: { id: string; kind: LastLocalModelKind } | null,
): Set<AutoLoadSource> {
  if (!remembered) return new Set();
  const exact = sources.filter(
    (source) => rememberedMatch(source, remembered) === "exact",
  );
  return new Set(
    exact.length > 0
      ? exact
      : sources.filter(
          (source) => rememberedMatch(source, remembered) === "repo",
        ),
  );
}

function orderAutoLoadSources(
  sources: AutoLoadSource[],
  remembered: { id: string; kind: LastLocalModelKind } | null,
): AutoLoadSource[] {
  const preferred = rememberedSources(sources, remembered);
  const rank = (source: AutoLoadSource): number => {
    if (preferred.has(source)) return 0;
    return source.kind === "gguf" ? 1 : 2;
  };
  const size = (source: AutoLoadSource): number =>
    source.sizeBytes > 0 ? source.sizeBytes : Number.MAX_SAFE_INTEGER;
  // Keep twins: a GGUF with no quant would lose its safetensors row.
  return [...sources].sort((a, b) => rank(a) - rank(b) || size(a) - size(b));
}

async function resolveAutoLoadCandidate(
  source: AutoLoadSource,
  rememberedVariant: string | null,
  isSkipped: (candidate: AutoLoadCandidate) => boolean,
  id: string = source.id,
): Promise<AutoLoadCandidate | null> {
  const label = source.repoId ?? id;
  const build = (ggufVariant: string | null): AutoLoadCandidate => ({
    id,
    loadId: source.loadId,
    kind: source.kind,
    ggufVariant,
    maxSeqLength: source.maxSeqLength,
    successLabel: ggufVariant
      ? `Loaded ${label} (${ggufVariant})`
      : `Loaded ${label}`,
    label,
  });
  if (source.strata) {
    const candidate = { ...build(source.strata.quant), strataConfig: source.strata.config };
    return isSkipped(candidate) ? null : candidate;
  }
  if (!source.listVariants) {
    const variants =
      source.kind === "model" && rememberedVariant
        ? [rememberedVariant, null]
        : [null];
    for (const variant of variants) {
      const candidate = build(variant);
      if (!isSkipped(candidate)) return candidate;
    }
    return null;
  }
  const downloaded = (await source.listVariants())
    .filter(
      (variant) =>
        variant.downloaded &&
        variant.partial !== true &&
        isAutoLoadableGgufVariant(variant),
    )
    .sort((a, b) => a.size_bytes - b.size_bytes);
  const wanted = rememberedVariant?.trim().toLowerCase();
  const ordered = wanted
    ? [
        ...downloaded.filter((v) => v.quant?.toLowerCase() === wanted),
        ...downloaded.filter((v) => v.quant?.toLowerCase() !== wanted),
      ]
    : downloaded;
  for (const variant of ordered) {
    const candidate = build(variant.quant);
    if (!isSkipped(candidate)) return candidate;
  }
  return null;
}

const DEFAULT_CHAT_MODEL_REPO = "unsloth/gemma-4-E2B-it-GGUF";
const DEFAULT_CHAT_MODEL_VARIANT = "UD-Q4_K_XL";
const DEFAULT_CHAT_MODEL_LABEL = "Gemma 4 E2B";

function formatDownloadBytes(bytes: number): string {
  if (!(bytes > 0)) return "";
  const gb = bytes / 1000 ** 3;
  return gb >= 1
    ? `${gb.toFixed(1)} GB`
    : `${Math.max(1, Math.round(bytes / 1000 ** 2))} MB`;
}

async function ensureDefaultModelDownloaded(
  hfToken: string | null,
  abortSignal: AbortSignal | undefined,
  setToast: (title: string, description: string, cancel?: () => void) => void,
): Promise<"ready" | "cancelled" | "failed"> {
  const variantKey = DEFAULT_CHAT_MODEL_VARIANT.toLowerCase();
  let expectedBytes = 0;
  try {
    const listing = await listGgufVariants(DEFAULT_CHAT_MODEL_REPO, undefined, {
      signal: abortSignal,
    });
    const variant = listing.variants.find(
      (entry) => entry.quant?.toLowerCase() === variantKey,
    );
    if (variant?.downloaded && variant.partial !== true) return "ready";
    expectedBytes = variant?.download_size_bytes || variant?.size_bytes || 0;
  } catch {
    // Sizing is cosmetic.
  }
  abortSignal?.throwIfAborted();

  // startJob sends the token raw; an expired one breaks public downloads.
  const prepared = await prepareHfTokenForUse(hfToken);
  abortSignal?.throwIfAborted();
  if (!prepared.proceed) return "cancelled";

  const request = {
    kind: DOWNLOAD_KIND.MODEL,
    repoId: DEFAULT_CHAT_MODEL_REPO,
    variant: DEFAULT_CHAT_MODEL_VARIANT,
    expectedBytes,
  };
  const jobKey = jobKeyOf(request.kind, request.repoId, request.variant);
  // cancel() no-ops before the job exists, so save the click to replay.
  let cancelRequested = false;
  let cancelInFlight = false;
  let cancelEverIssued = false;
  const issueCancel = (): boolean => {
    const active = selectActiveJob(
      useDownloadManagerStore.getState(),
      request.kind,
      request.repoId,
      request.variant,
    );
    if (!active) return false;
    if (cancelInFlight || active.state === "cancelling") return true;
    cancelInFlight = true;
    cancelEverIssued = true;
    void downloadManager.cancel(active.key).finally(() => {
      cancelInFlight = false;
    });
    return true;
  };
  const cancelDownload = (): void => {
    cancelRequested = true;
    issueCancel();
  };
  const totalLabel = formatDownloadBytes(expectedBytes);
  const description =
    `Unsloth couldn’t find an existing model. Unsloth is now getting ` +
    `${DEFAULT_CHAT_MODEL_LABEL} ready for use. You can stop the download or ` +
    `manage models later in the 'Model hub'`;
  setToast(
    `Getting ${DEFAULT_CHAT_MODEL_LABEL} ready`,
    description,
    cancelDownload,
  );

  const isOurVariant = (variant: string | null): boolean =>
    (variant ?? "").toLowerCase() === variantKey;

  return await new Promise<"ready" | "cancelled" | "failed">((resolve) => {
    let settled = false;
    const cleanups: Array<() => void> = [];
    const finish = (outcome: "ready" | "cancelled" | "failed"): void => {
      if (settled) return;
      settled = true;
      for (const cleanup of cleanups) cleanup();
      resolve(outcome);
    };

    cleanups.push(
      subscribeJobListeners(request.kind, request.repoId, {
        // A cancel can fail and the transfer finish; still don't load it.
        onComplete: (variant) =>
          isOurVariant(variant) &&
          finish(cancelRequested ? "cancelled" : "ready"),
        onCancelled: (variant) => isOurVariant(variant) && finish("cancelled"),
        onError: (variant) => isOurVariant(variant) && finish("failed"),
      }),
    );
    cleanups.push(
      useDownloadManagerStore.subscribe((state) => {
        const job = state.jobs[jobKey];
        if (!job) return;
        if (cancelRequested) {
          if (!cancelEverIssued) issueCancel();
          return;
        }
        if (job.state === "cancelling") return;
        const done = formatDownloadBytes(job.downloadedBytes);
        const total = formatDownloadBytes(job.expectedBytes) || totalLabel;
        if (!done || !total) return;
        setToast(
          `Getting ${DEFAULT_CHAT_MODEL_LABEL} ready (${done} of ${total})`,
          description,
          cancelDownload,
        );
      }),
    );
    // Stopping the send stops the wait, not the transfer.
    if (abortSignal) {
      const onAbort = () => finish("cancelled");
      abortSignal.addEventListener("abort", onAbort, { once: true });
      cleanups.push(() => abortSignal.removeEventListener("abort", onAbort));
    }

    void downloadManager.requestStart(request).then(
      (outcome) => {
        if (outcome === "started") {
          if (cancelRequested && !issueCancel()) finish("cancelled");
          return;
        }
        if (cancelRequested) {
          finish("cancelled");
          return;
        }
        finish("failed");
      },
      () => finish("failed"),
    );
  });
}

// Test harness slices helpers from here; keep them below MAX_AUTO_LOAD_ATTEMPTS.
const CLI_LOAD_ADOPT_MAX_MS = 600_000;

type ServerLoadBlocked = "still-loading" | "status-unavailable";

type SettledServerStatus =
  | { outcome: "settled"; status: InferenceStatusResponse }
  | { outcome: "stopped"; status?: undefined }
  | { outcome: ServerLoadBlocked; status?: undefined };

/** `loading` statuses name the outgoing model; never read residency off them. */
async function waitForSettledServerStatus(options: {
  abortSignal?: AbortSignal;
  stopEarly: () => boolean;
}): Promise<SettledServerStatus>;
async function waitForSettledServerStatus(options?: {
  abortSignal?: AbortSignal;
}): Promise<Exclude<SettledServerStatus, { outcome: "stopped" }>>;
async function waitForSettledServerStatus(options?: {
  abortSignal?: AbortSignal;
  stopEarly?: () => boolean;
}): Promise<SettledServerStatus> {
  const deadline = Date.now() + CLI_LOAD_ADOPT_MAX_MS;
  let failures = 0;
  let announced = false;
  const release = beginServerModelWait(options?.abortSignal);

  try {
    for (;;) {
      options?.abortSignal?.throwIfAborted();
      if (options?.stopEarly?.()) return { outcome: "stopped" };

      let status: InferenceStatusResponse | null = null;
      // Capped so a half-open read can't hold the loading lease past deadline.
      const poll = statusPollSignal(options?.abortSignal);
      try {
        status = await getInferenceStatus(poll.signal);
        failures = 0;
      } catch {
        options?.abortSignal?.throwIfAborted();
        if (++failures >= 2) return { outcome: "status-unavailable" };
      } finally {
        poll.dispose();
      }

      options?.abortSignal?.throwIfAborted();
      if (options?.stopEarly?.()) return { outcome: "stopped" };
      if (status && (status.loading?.length ?? 0) === 0) {
        return { outcome: "settled", status };
      }
      if (status && !announced) {
        toast.info("Waiting for model to finish loading…");
        announced = true;
      }
      if (Date.now() >= deadline) return { outcome: "still-loading" };
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  } finally {
    release();
  }
}

function reportBlockedServerLoad(outcome: ServerLoadBlocked): void {
  const stillLoading = outcome === "still-loading";
  toast.error(
    stillLoading ? "A model is still loading" : "Could not reach the model server",
    {
      description: stillLoading
        ? "Send again once it finishes, or pick a model in the top bar."
        : "Check that the server is running, then send again.",
    },
  );
}

type CliLoadAdoption = "adopted" | "server-idle" | ServerLoadBlocked;

async function adoptInFlightServerLoad(
  abortSignal?: AbortSignal,
): Promise<CliLoadAdoption> {
  const settled = await waitForSettledServerStatus({
    abortSignal,
    stopEarly: () => Boolean(useChatRuntimeStore.getState().params.checkpoint),
  });
  if (settled.outcome === "stopped") return "adopted";
  if (settled.outcome !== "settled") return settled.outcome;
  return (await tryAdoptServerActiveModel({
    allowWhileModelLoading: true,
    status: settled.status,
  }))
    ? "adopted"
    : "server-idle";
}

const AUTO_LOAD_VERDICT_WAIT_MS = 60_000;
const AUTO_LOAD_VERDICT_POLL_MS = 500;

async function awaitMeasuredVerdict(signal?: AbortSignal): Promise<void> {
  const deadline = Date.now() + AUTO_LOAD_VERDICT_WAIT_MS;
  // readHealth has no timeout or signal.
  const bounded = (read: () => Promise<unknown>) =>
    new Promise<"ok" | "failed" | "timeout">((resolve, reject) => {
      const timer = setTimeout(() => settle("timeout"), Math.max(0, deadline - Date.now()));
      const onAbort = () => {
        cleanup();
        reject(signal?.reason);
      };
      function cleanup() {
        clearTimeout(timer);
        signal?.removeEventListener("abort", onAbort);
      }
      function settle(outcome: "ok" | "failed" | "timeout") {
        cleanup();
        resolve(outcome);
      }
      signal?.addEventListener("abort", onAbort, { once: true });
      read().then(
        () => settle("ok"),
        () => settle("failed"),
      );
    });
  signal?.throwIfAborted();
  if ((await bounded(() => fetchDeviceType({ detectHardware: true }))) !== "ok") return;
  while (Date.now() < deadline) {
    signal?.throwIfAborted();
    const platform = usePlatformStore.getState();
    if (!platform.capabilitiesUnknown() || platform.detectionDeferred) return;
    await new Promise((resolve) => setTimeout(resolve, AUTO_LOAD_VERDICT_POLL_MS));
    signal?.throwIfAborted();
    if ((await bounded(() => fetchDeviceType({ force: true }))) !== "ok") return;
  }
}

async function autoLoadSmallestModel(options?: AutoLoadOptions): Promise<{
  loaded: boolean;
  blockedByTrustRemoteCode: boolean;
  /** True once a load failure is toasted; callers must not swap in generic advice. */
  loadFailureReported?: boolean;
}> {
  const pickedInChat =
    options?.preserveVisibleSettings === true || useChatRuntimeStore.getState().chatOwnsModel;
  options?.abortSignal?.throwIfAborted();
  if (!options?.skipAdoptServerModel) {
    const adoption = await adoptInFlightServerLoad(options?.abortSignal);
    options?.abortSignal?.throwIfAborted();
    if (adoption === "adopted") {
      return { loaded: true, blockedByTrustRemoteCode: false };
    }
    if (adoption !== "server-idle") {
      reportBlockedServerLoad(adoption);
      return {
        loaded: false,
        blockedByTrustRemoteCode: false,
        loadFailureReported: true,
      };
    }
  }

  const store = useChatRuntimeStore.getState();
  const hfToken = store.hfToken || null;
  const trustRemoteCode = store.params.trustRemoteCode ?? false;
  const specSettings = resolveSpeculativeSettingsForLoad();
  const lastLoaded = options?.reloading ?? (await readLastLocalModelLoad(options?.abortSignal));
  let autoLoadToastDismissed = false;
  const toastId = toast.message("Loading a model…", {
    description: lastLoaded
      ? "Loading last used model."
      : "Auto-selecting the smallest downloaded model.",
    duration: Number.POSITIVE_INFINITY,
    closeButton: true,
    icon: createLoadingToastIcon(),
    onDismiss: () => {
      autoLoadToastDismissed = true;
    },
  });
  const updateAutoLoadToast = (
    message: string,
    description: string,
    onCancel?: () => void,
  ): void => {
    if (autoLoadToastDismissed) return;
    toast.message(message, {
      id: toastId,
      description,
      duration: Number.POSITIVE_INFINITY,
      action: onCancel
        ? { label: "Cancel", onClick: () => onCancel() }
        : undefined,
    });
  };
  const showAutoLoadSuccess = (
    message: string,
    cpuFallbackReason?: CpuFallbackReason | null,
    mmprojFallbackReason?: MmprojFallbackReason | null,
    offloadCounts?: OffloadCounts,
    missedNote?: string | null,
  ): void => {
    const notice = withRememberedMiss(
      loadFallbackNotice(
        message,
        cpuFallbackReason,
        mmprojFallbackReason,
        offloadWarning(offloadCounts ?? {}),
        expertSpillNote(offloadCounts ?? {}),
      ),
      missedNote ?? null,
    );
    const options = {
      description: notice.description,
      duration: 5000,
      icon: undefined,
    };
    const showToast = notice.degraded ? toast.warning : toast.success;
    const title = notice.title;
    if (autoLoadToastDismissed) {
      showToast(title, options);
      return;
    }
    showToast(title, { ...options, id: toastId });
  };
  let blockedByTrustRemoteCode = false;
  let hadNonTrustFailure = false;
  let loadAttempts = 0;
  let validateFailures = 0;
  const skippedAutoLoadCandidates = new Set<string>();
  // Boxed: a `let` set only in a nested fn narrows to `null`.
  const loadFailure: {
    current: { label: string; detail: string; blamesModel: boolean } | null;
  } = { current: null };
  // A stand-in must report the miss and preserve the last used model (#18002).
  const rememberedMiss: { current: string | null } = { current: null };
  const unavailableNote = lastLoaded
    ? `Your last used model ${failureLabelFor(lastLoaded)} is unavailable locally.`
    : null;

  let autoLoadCancelled = false;

  function noteLoadFailure(label: string, error: unknown): void {
    const detail =
      error instanceof Error && error.message.trim()
        ? error.message.trim()
        : "";
    // loadModel can reject before /load is sent; don't blame the model then.
    const marker = error as {
      unslothTransportFailure?: boolean;
      unslothUserCancelled?: boolean;
    };
    const blamesModel = !(
      marker?.unslothTransportFailure === true ||
      marker?.unslothUserCancelled === true
    );
    loadFailure.current = {
      label,
      // Older backends and non-Error throws carry no detail; still name the model that failed.
      detail:
        detail || "The server did not report a reason. Check the Unsloth logs.",
      blamesModel,
    };
  }

  async function canAutoLoad(request: LoadModelRequest): Promise<boolean> {
    options?.abortSignal?.throwIfAborted();
    const validation = await validateModel(request).catch((error: unknown) => {
      // A rejected /validate never reaches loadAttempts; count it here.
      validateFailures += 1;
      throw error;
    });
    options?.abortSignal?.throwIfAborted();
    // Background auto-load never runs custom code or unsafe files without consent.
    if (
      validation.requires_trust_remote_code ||
      validation.requires_security_review ||
      validation.gguf_review
    ) {
      blockedByTrustRemoteCode = true;
      validateFailures += 1;
      return false;
    }
    // Never install packages from a background load.
    if (validation.requires_transformers_upgrade) {
      hadNonTrustFailure = true;
      validateFailures += 1;
      return false;
    }
    // The picker dialog chooses the engine; the default would crawl (#8861).
    if (validation.managed_engine_offer) {
      hadNonTrustFailure = true;
      validateFailures += 1;
      return false;
    }
    return true;
  }

  function recordCandidateFailure(label: string, error: unknown): void {
    const marker = error as { unslothUserCancelled?: boolean };
    noteLoadFailure(label, error);
    if (marker?.unslothUserCancelled === true) {
      autoLoadCancelled = true;
    }
  }

  async function canAutoLoadRecordingFailures(
    label: string,
    request: LoadModelRequest,
  ): Promise<boolean> {
    try {
      return await canAutoLoad(request);
    } catch (error) {
      recordCandidateFailure(label, error);
      throw error;
    }
  }

  async function loadAutoLoadCandidate(
    candidate: AutoLoadCandidate,
    missedNote: string | null = null,
  ): Promise<boolean> {
    if (
      autoLoadCancelled ||
      loadAttempts >= MAX_AUTO_LOAD_ATTEMPTS ||
      validateFailures >= MAX_AUTO_VALIDATE_FAILURES
    ) {
      return false;
    }
    const modelPath = candidate.loadId ?? candidate.id;
    const failureLabel = failureLabelFor(candidate);
    const readLocal = () =>
      resolveInitialConfig(candidate.id, candidate.ggufVariant).config;
    const config =
      candidate.strataConfig ??
      (await resolvePickConfig(
        modelPath,
        candidate.id,
        candidate.ggufVariant,
        readLocal,
      )) ?? readLocal();
    const engine = engineForModel(config.engine, candidate.kind === "gguf");
    const requestPath = loadPathForEngine(engine, candidate.id, modelPath);
    const platform = usePlatformStore.getState();
    const effectiveMaxSeqLength = resolveLoadMaxSeqLength({
      modelId: candidate.id,
      ggufVariant: candidate.ggufVariant,
      isGguf: candidate.kind === "gguf",
      customContextLength: config.customContextLength,
      isMlx: isServedByMlx(
        candidate.kind === "gguf",
        platform.deviceType,
        platform.chatOnlyReason,
        platform.mlxInference,
      ),
      pinnedMaxSeqLength: config.maxSeqLength,
      defaultMaxSeqLength: candidate.maxSeqLength,
    });
    const effectiveGpuMemoryMode = config.gpuMemoryMode ?? "auto";
    const effectiveGpuLayers = config.gpuLayers ?? GPU_LAYERS_AUTO;
    const effectiveNCpuMoe = config.nCpuMoe ?? 0;
    if (config.selectedGpuIds != null) {
      // On a cold device cache, reconcile passes a stale GPU pick unvalidated.
      await ensureGpuDeviceCache();
    }
    let isDiffusion = false;
    let diffusionUnknown = false;
    // This check needs llama-server, which a managed engine does not.
    if (
      engine === "auto" &&
      candidate.kind === "gguf" &&
      (config.selectedGpuIds != null || config.tensorParallel === true)
    ) {
      const preparedToken = await prepareHfTokenForUse(hfToken);
      if (!preparedToken.proceed) {
        const cancelled = Object.assign(new Error("Model load cancelled."), {
          unslothUserCancelled: true,
        });
        recordCandidateFailure(failureLabel, cancelled);
        throw cancelled;
      }
      const staged = await fetchGgufStagedMetadata({
        model_path: modelPath,
        gguf_variant: candidate.ggufVariant,
        hf_token: preparedToken.token,
      }).catch((error: unknown) => {
        // Same authFetch as validate and load, so a dead backend throws here first.
        recordCandidateFailure(failureLabel, error);
        throw error;
      });
      isDiffusion = staged.isDiffusion;
      diffusionUnknown = staged.diffusionUnknown;
    }
    let resolvedExtraArgs = config.llamaExtraArgs;
    if (candidate.kind === "gguf" && !isDiffusion) {
      try {
        const managed = await loadManagedLlamaFlags();
        const clean = (tokens: readonly string[]) =>
          sanitizeStoredExtraArgs(tokens, managed?.managed ?? new Set<string>(), {
            maxBytes: managed?.maxBytes,
            windowsCommandBudget: managed?.windowsCommandBudget,
          });
        if (resolvedExtraArgs === undefined) {
          const stored = await fetchLoadExtraArgs(
            modelPath,
            candidate.id,
            candidate.ggufVariant ?? null,
          );
          if (stored.explicit) {
            // An empty list clears; omitting it makes /load keep old args.
            resolvedExtraArgs = dropShadowedExtraArgs(clean(stored.tokens), config);
          }
        } else if (resolvedExtraArgs !== null && resolvedExtraArgs.length > 0) {
          // Newly managed flags would be sent explicitly and get a 400.
          const cleaned = clean(resolvedExtraArgs);
          if (cleaned.length !== resolvedExtraArgs.length) {
            resolvedExtraArgs = cleaned.length > 0 ? cleaned : [];
          }
        }
      } catch {
        // An overrides outage must not stop a startup load.
      }
    }
    const effectiveTensorParallel = isDiffusion ? false : config.tensorParallel;
    const effectiveDisableVision = isDiffusion ? false : config.disableVision;
    const effectiveGpuIds =
      config.selectedGpuIds !== undefined
        ? reconcilePersistedGpuIds(
            config.selectedGpuIds,
            config.selectedGpuIndexKind,
            isDiffusion,
            candidate.kind === "gguf" && !diffusionUnknown && engine === "auto",
          )
        : null;
    // A tensor split only fits the GPU set it was saved with.
    const effectiveTensorSplit = reconcileTensorSplit(
      config.tensorSplit,
      config.selectedGpuIds,
      effectiveGpuIds,
    );
    // Manual memory with Auto layers lets llama.cpp --fit size context; send 0 or the pin (GGUF).
    const fitMaxSeqLength = resolveFitMaxSeqLength(
      candidate.kind === "gguf",
      effectiveGpuMemoryMode,
      effectiveGpuLayers,
      config.customContextLength ?? null,
      effectiveMaxSeqLength,
    );
    const candidateIsMlx = isServedByMlx(
      candidate.kind === "gguf",
      platform.deviceType,
      platform.chatOnlyReason,
      platform.mlxInference,
    );
    // MLX uses the saved preference; the live store may be another model's.
    const standingSpec = candidateIsMlx
      ? resolveSpeculativeSettingsForLoad({ usePersistedPreference: true })
      : specSettings;
    const effectiveSpeculativeType = resolveSpeculativeType(
      config.speculativeType,
      standingSpec.speculativeType ?? "auto",
      candidateIsMlx,
    );
    const effectiveSpecDraftNMax =
      config.specDraftNMax ?? standingSpec.specDraftNMax;
    const mlxDrafter = candidateIsMlx
      ? { spec_draft_model: config.specDraftModel ?? null }
      : {};
    const effectiveChatTemplateOverride = config.chatTemplateOverride?.trim()
      ? config.chatTemplateOverride
      : null;
    const request: LoadModelRequest = {
      model_path: requestPath,
      engine,
      ...(engine === "strata" ? { strata_local_only: true } : {}),
      engine_precision: config.enginePrecision ?? "auto",
      engine_parallelism: config.engineParallelism ?? "tensor",
      ...engineLaunchFieldsFromParams(config),
      ...nonStackEngineFields(engine),
      hf_token: hfToken,
      max_seq_length: fitMaxSeqLength,
      open_chat_tokens:
        candidate.kind === "gguf" ? openChatTokens(useChatRuntimeStore.getState()) : undefined,
      load_in_4bit: engine === "auto" && config.loadIn4bit !== false,
      is_lora: false,
      gguf_variant: candidate.ggufVariant,
      trust_remote_code: trustRemoteCode,
      chat_template_override: templateOverrideForEngine(
        engine,
        effectiveChatTemplateOverride,
      ),
      cache_type_kv: config.kvCacheDtype,
      mlx_kv_quant: config.mlxKvQuant ?? null,
      mlx_int8_prefill: config.mlxInt8Prefill ?? false,
      mlx_ane_prefill: config.mlxAnePrefill ?? false,
      mlx_fast_verify: config.mlxFastVerify ?? false,
      mlx_preserve_dtype: config.mlxPreserveDtype ?? false,
      mlx_ple_offload: config.mlxPleOffload ?? null,
      mlx_expert_offload: config.mlxExpertOffload ?? null,
      speculative_type: effectiveSpeculativeType,
      spec_draft_n_max: effectiveSpecDraftNMax,
      ...mlxDrafter,
      tensor_parallel: effectiveTensorParallel,
      disable_vision: effectiveDisableVision,
      n_parallel: config.nParallel ?? null,
      ...llamaServerLoadFields(
        { ...config, llamaExtraArgs: resolvedExtraArgs },
        {
          isGguf: candidate.kind === "gguf",
          isDiffusion,
          isMlx: candidateIsMlx,
          engine,
        },
      ),
      // Don't refuse a remembered DiffusionGemma split (even 0) as full-GGUF occupant.
      ...(candidate.kind === "gguf"
        ? {
            gpu_memory_mode: effectiveGpuMemoryMode,
            gpu_layers: effectiveGpuLayers,
            n_cpu_moe: effectiveNCpuMoe,
            tensor_split: effectiveTensorSplit ?? undefined,
            gpu_ids: effectiveGpuIds ?? undefined,
          }
        : engine !== "auto"
          ? { gpu_ids: effectiveGpuIds ?? undefined }
          : {}),
    };
    if (!(await canAutoLoadRecordingFailures(failureLabel, request))) {
      skippedAutoLoadCandidates.add(
        autoLoadCandidateKey(
          candidate.kind,
          // A cached repo and local row can alias the same files; block both.
          candidate.loadId ?? candidate.id,
          candidate.ggufVariant,
        ),
      );
      return false;
    }
    const autoLoadPin = retainedContextPin({
      isMlx: isServedByMlx(
        candidate.kind === "gguf",
        platform.deviceType,
        platform.chatOnlyReason,
        platform.mlxInference,
      ),
      requestedContextLength: fitMaxSeqLength,
    });
    loadAttempts += 1;
    options?.abortSignal?.throwIfAborted();
    const loadResp = await loadModel({ ...request, alongside: true }).catch((error: unknown) => {
      noteLoadFailure(failureLabel, error);
      throw error;
    });
    reportEvicted(loadResp);
    // Await /load even after cancel to serialize the lifecycle.
    options?.abortSignal?.throwIfAborted();
    applyAutoLoadRuntimeState(options, () => {
      // Save only a global setting, or a remembered model rewrites the default.
      if (config.speculativeType == null && !candidateIsMlx) {
        saveSpeculativeType(effectiveSpeculativeType);
      }
      const loadedModelId = loadResp.model || requestPath;
      const reasoningEnabled = autoLoadReasoningEnabled(
        loadResp,
        loadedModelId,
        modelPath,
        candidate.id,
        options?.reloading,
      );
      noteLoadedModelReasoningMode(loadedModelId, reasoningEnabled, true);
      useChatRuntimeStore.setState({
        activeLoadId: requestPath === candidate.id ? null : requestPath,
      });
      useChatRuntimeStore
        .getState()
        .setCheckpoint(loadedModelId, candidate.ggufVariant ?? undefined, {
          pickedInChat,
          trackQueuedSettings: !options?.preserveVisibleSettings,
        });
      const store = useChatRuntimeStore.getState();
      store.setModelRequiresTrustRemoteCode(
        loadResp.requires_trust_remote_code ?? false,
      );
      const loadedWindow = loadedContextForParams(
        loadedContextFields(loadResp).loadedContextLength,
        effectiveMaxSeqLength,
        store.params.maxSeqLength,
      );
      store.setParams(
        {
          ...withLoadRecommendedSampling(store.params, loadResp, loadedModelId, reasoningEnabled),
          ...engineParamsFrom(loadResp, request.load_in_4bit),
          ...(candidate.kind === "gguf" ? {} : { maxSeqLength: loadedWindow }),
          // Through the ceiling so value and slider agree; the app default could halve Max Tokens.
          maxTokens: localMaxTokensCeiling(
            loadedContextFields(loadResp).loadedContextLength,
            loadedWindow,
          ),
        },
        {
          persist: !options?.preserveVisibleSettings,
          trackQueuedSettings: !options?.preserveVisibleSettings,
          fromModelDefaults: true,
          // A remembered budget may exceed the context; cap by the window.
          maxTokensCap: replayMaxTokensCap(
            candidate.kind === "gguf"
              ? loadedContextFields(loadResp).loadedContextLength
              : loadedWindow,
          ),
        },
      );
      syncModelCapabilities(loadedModelId, {
        ...loadResp,
        display_name: loadResp.display_name ?? candidate.id,
        is_gguf: loadResp.is_gguf ?? candidate.kind === "gguf",
      });
      const noServerTuning =
        engine !== "auto" || (loadResp.is_diffusion ?? false);
      const committedSlots = noServerTuning ? null : (config.nParallel ?? null);
      if (candidate.kind === "gguf") {
        // Not fitMaxSeqLength: the wire value is Auto-resolved and would pin Auto.
        const keepCustomCtx = resolveExplicitCtxPin(config.customContextLength);
        const committedNBatch = noServerTuning ? null : (config.nBatch ?? null);
        const committedNUbatch = noServerTuning
          ? null
          : (config.nUbatch ?? null);
        useChatRuntimeStore.setState({
          ...loadedModelState(loadResp),
          reasoningEnabled,
          reasoningEffort: autoLoadReasoningEffort(loadResp, modelPath, loadedModelId, candidate.id),
          ...resolveToolsEnabledOnLoad(loadResp.supports_tools ?? false),
          // Click-time value, not the resolved backend echo (see performLoad).
          nParallel: committedSlots,
          loadedNParallel: committedSlots,
          ...committedReasoningBudget(
            loadResp,
            engine === "auto" ? config : null,
          ),
          nBatch: committedNBatch,
          loadedNBatch: committedNBatch,
          nUbatch: committedNUbatch,
          loadedNUbatch: committedNUbatch,
          ...committedServerTuningState(config, noServerTuning),
          // Seed rollback args here; the loading lease blocks the status applier.
          loadedLlamaExtraArgs:
            loadResp.requested_llama_extra_args !== undefined
              ? (loadResp.requested_llama_extra_args ?? [])
              : (resolvedExtraArgs ?? null),
          chatTemplateOverride: effectiveChatTemplateOverride,
          loadedChatTemplateOverride: effectiveChatTemplateOverride,
          customContextLength: keepCustomCtx,
          loadedCustomContextLength: keepCustomCtx,
        });
      } else {
        const mlx = candidateIsMlx && !(loadResp.is_diffusion ?? false);
        const nBatch = mlx ? (config.nBatch ?? null) : null;
        const nUbatch = mlx ? (config.nUbatch ?? null) : null;
        useChatRuntimeStore.setState({
          ...loadedModelState(loadResp),
          reasoningEnabled,
          reasoningEffort: autoLoadReasoningEffort(loadResp, modelPath, loadedModelId, candidate.id),
          ...resolveToolsEnabledOnLoad(loadResp.supports_tools ?? false),
          nParallel: committedSlots,
          loadedNParallel: committedSlots,
          ...committedReasoningBudget(loadResp, mlx ? config : null),
          nBatch,
          loadedNBatch: nBatch,
          nUbatch,
          loadedNUbatch: nUbatch,
          ...(mlx ? committedMlxServerTuningState(config) : clearedServerTuningState()),
          // Null so rollback to this model doesn't resend a GGUF's args.
          loadedLlamaExtraArgs: null,
          // A stale true disableVision would carry to the next model.
          disableVision: mlx ? (loadResp.disable_vision ?? false) : false,
          chatTemplateOverride: effectiveChatTemplateOverride,
          loadedChatTemplateOverride: effectiveChatTemplateOverride,
          customContextLength: autoLoadPin,
          loadedCustomContextLength: autoLoadPin,
          activeNativePathToken: null,
          activeNativePathExpiresAtMs: null,
        });
      }
      if (!(loadResp.is_lora ?? false) && missedNote === null) {
        recordLastLocalModelLoad({
          id: candidate.id,
          kind: candidate.kind,
          ggufVariant: candidate.ggufVariant,
        });
      }
      showAutoLoadSuccess(
        candidate.successLabel,
        loadResp.cpu_fallback_reason,
        loadResp.mmproj_fallback_reason,
        offloadCountsFrom(loadResp),
        missedNote,
      );
    });
    return true;
  }
  try {
    // Fail closed: a failed listing must not look empty and start a download.
    const inventory = await Promise.allSettled([
      listCachedGguf(options?.abortSignal),
      listCachedModels(hfToken, options?.abortSignal),
      listLocalModels(),
    ]);
    options?.abortSignal?.throwIfAborted();
    const [ggufSettled, modelsSettled, localSettled] = inventory;
    const allGgufRepos =
      ggufSettled.status === "fulfilled" ? ggufSettled.value : [];
    const allModelRepos =
      modelsSettled.status === "fulfilled" ? modelsSettled.value : [];
    const localRows =
      localSettled.status === "fulfilled" ? localSettled.value.models : [];
    let inventoryIncomplete = inventory.some((r) => r.status === "rejected");
    // Only managed-cache lookups: /api/hub/local also reports hf_cache rows.
    const cachedInventoryFailed =
      ggufSettled.status === "rejected" || modelsSettled.status === "rejected";
    if (inventoryIncomplete) hadNonTrustFailure = true;

    // An unmeasured verdict admits non-GGUF caches chat-only hosts refuse.
    if (
      usePlatformStore.getState().capabilitiesUnknown() &&
      (allModelRepos.some(isChattableCachedRepo) ||
        localRows.some(
          (row) =>
            !isGgufLocalRow(row) &&
            isAutoLoadableLocalRow(row, cachedInventoryFailed),
        ))
    ) {
      await awaitMeasuredVerdict(options?.abortSignal);
      options?.abortSignal?.throwIfAborted();
    }

    const sources = orderAutoLoadSources(
      buildAutoLoadSources(
        allGgufRepos.filter(isChattableCachedRepo),
        allModelRepos.filter(
          (repo) => isChattableCachedRepo(repo) && cachedModelRunsOnThisPlatform(),
        ),
        localRows.filter((row) =>
          isAutoLoadableLocalRow(row, cachedInventoryFailed),
        ),
        store.params.maxSeqLength,
        options?.abortSignal,
      ),
      lastLoaded,
    );

    if (
      lastLoaded?.kind === "gguf" &&
      lastLoaded.ggufVariant &&
      normalizeTarget(lastLoaded.id) === STRATA_CATALOG_REPO
    ) {
      const { id, ggufVariant } = lastLoaded;
      const readLocal = () => resolveInitialConfig(id, ggufVariant).config;
      const config = await resolvePickConfig(id, id, ggufVariant, readLocal);
      if (config?.engine === "strata") {
        const cached = await listCachedStrataModels(options?.abortSignal).catch(() => {
          inventoryIncomplete = true;
          hadNonTrustFailure = true;
          return [];
        });
        options?.abortSignal?.throwIfAborted();
        const row = cached.find(
          ({ repo_id, quant }) =>
            normalizeTarget(repo_id) === STRATA_CATALOG_REPO && sameVariant(quant, ggufVariant),
        );
        if (row) {
          sources.unshift({
            id,
            loadId: row.repo_id,
            kind: "gguf",
            sizeBytes: 0,
            maxSeqLength: 0,
            listVariants: null,
            strata: { quant: row.quant, config },
          });
        }
      }
    }

    const remembered = rememberedSources(sources, lastLoaded);
    const wantedVariant = lastLoaded?.ggufVariant ?? null;
    const attempts = [
      ...(wantedVariant ? [...remembered].map((source) => ({ source, exactVariant: true })) : []),
      // Another model must not answer for the one the chat shows.
      ...(options?.reloading ? [...remembered] : sources).map((source) => ({ source, exactVariant: false })),
    ];
    const candidateResolvedFor = new Set<string>();
    for (const { source, exactVariant } of attempts) {
      if (
        autoLoadCancelled ||
        loadAttempts >= MAX_AUTO_LOAD_ATTEMPTS ||
        validateFailures >= MAX_AUTO_VALIDATE_FAILURES
      ) {
        break;
      }
      const sourceKey = `${exactVariant}:${autoLoadSourceKey(source)}`;
      if (candidateResolvedFor.has(sourceKey)) continue;
      const isRemembered = remembered.has(source);
      const matchesVariant = (entry: AutoLoadCandidate): boolean =>
        (entry.ggufVariant === null && entry.kind === "gguf" && !source.listVariants) ||
        sameVariant(entry.ggufVariant, wantedVariant);
      const isTried = (entry: AutoLoadCandidate): boolean =>
        (exactVariant && !matchesVariant(entry)) ||
        skippedAutoLoadCandidates.has(
          autoLoadCandidateKey(
            entry.kind,
            entry.loadId ?? entry.id,
            entry.ggufVariant,
          ),
        );
      try {
        while (
          !autoLoadCancelled &&
          loadAttempts < MAX_AUTO_LOAD_ATTEMPTS &&
          validateFailures < MAX_AUTO_VALIDATE_FAILURES
        ) {
          const candidate = await resolveAutoLoadCandidate(
            source,
            isRemembered ? wantedVariant : null,
            isTried,
            isRemembered &&
              lastLoaded &&
              rememberedMatch(source, lastLoaded) === "repo"
              ? lastLoaded.id
              : source.id,
          );
          options?.abortSignal?.throwIfAborted();
          if (!candidate) break;
          candidateResolvedFor.add(sourceKey);
          const isRememberedCandidate = isRemembered && (!wantedVariant || matchesVariant(candidate));
          updateAutoLoadToast(
            isRememberedCandidate ? "Loading last used model…" : "Loading a model…",
            failureLabelFor(candidate),
          );
          if (!isRememberedCandidate) rememberedMiss.current ??= unavailableNote;
          const failuresBefore = loadFailure.current;
          const noteRememberedMiss = (): void => {
            if (!isRememberedCandidate || rememberedMiss.current !== null) {
              return;
            }
            const failure =
              loadFailure.current !== failuresBefore ? loadFailure.current : null;
            rememberedMiss.current = rememberedMissNote(
              failureLabelFor(candidate),
              failure?.detail ?? null,
            );
          };
          try {
            if (
              await loadAutoLoadCandidate(
                candidate,
                isRememberedCandidate ? null : rememberedMiss.current,
              )
            ) {
              return { loaded: true, blockedByTrustRemoteCode: false };
            }
            noteRememberedMiss();
          } catch {
            options?.abortSignal?.throwIfAborted();
            noteRememberedMiss();
            hadNonTrustFailure = true;
            // No rejection is recorded here; skip it or the quant loops forever.
            skippedAutoLoadCandidates.add(
              autoLoadCandidateKey(
                candidate.kind,
                candidate.loadId ?? candidate.id,
                candidate.ggufVariant,
              ),
            );
          }
        }
      } catch {
        options?.abortSignal?.throwIfAborted();
        hadNonTrustFailure = true;
        continue;
      }
    }

    // The cap gates the default download too, so the whole /load budget is MAX_AUTO_LOAD_ATTEMPTS.
    if (loadAttempts >= MAX_AUTO_LOAD_ATTEMPTS || loadFailure.current) {
      toast.dismiss(toastId);
      if (loadFailure.current) {
        toast.error(
          loadFailure.current.blamesModel
            ? `Could not load ${loadFailure.current.label}`
            : loadFailure.current.detail,
          {
            description: loadFailure.current.blamesModel
              ? loadFailure.current.detail
              : `Stopped before loading ${loadFailure.current.label}.`,
            duration: 10000,
            closeButton: true,
          },
        );
      }
      return {
        loaded: false,
        blockedByTrustRemoteCode:
          blockedByTrustRemoteCode && !hadNonTrustFailure,
        loadFailureReported: loadFailure.current !== null,
      };
    }

    if (inventoryIncomplete || options?.reloading) {
      toast.dismiss(toastId);
      return { loaded: false, blockedByTrustRemoteCode: false };
    }

    if (
      lastLoaded?.kind !== "gguf" ||
      normalizeTarget(lastLoaded.id) !== DEFAULT_CHAT_MODEL_REPO.toLowerCase() ||
      (wantedVariant && !sameVariant(wantedVariant, DEFAULT_CHAT_MODEL_VARIANT))
    ) {
      rememberedMiss.current ??= unavailableNote;
    }
    try {
      const rt = useChatRuntimeStore.getState();
      if (rt.selectedGpuIds != null) {
        await ensureGpuDeviceCache();
      }
      const defaultGpuIds = reconcilePersistedGpuIds(
        rt.selectedGpuIds,
        rt.selectedGpuIndexKind,
        false,
        true,
      );
      const request: LoadModelRequest = {
        model_path: DEFAULT_CHAT_MODEL_REPO,
        hf_token: hfToken,
        // 0 means model default.
        max_seq_length: 0,
        load_in_4bit: true,
        is_lora: false,
        gguf_variant: DEFAULT_CHAT_MODEL_VARIANT,
        trust_remote_code: trustRemoteCode,
        speculative_type: specSettings.speculativeType,
        spec_draft_n_max: specSettings.specDraftNMax,
        reasoning_budget: -1,
        reasoning_budget_message: "",
        gpu_memory_mode: "auto",
        gpu_layers: GPU_LAYERS_AUTO,
        n_cpu_moe: 0,
        gpu_ids: defaultGpuIds ?? undefined,
      };
      // Preflight before download: training or the placement guard can refuse.
      if (!(await canAutoLoad(request))) {
        toast.dismiss(toastId);
        return { loaded: false, blockedByTrustRemoteCode };
      }
      const download = await ensureDefaultModelDownloaded(
        hfToken,
        options?.abortSignal,
        updateAutoLoadToast,
      );
      options?.abortSignal?.throwIfAborted();
      if (download !== "ready") {
        toast.dismiss(toastId);
        if (download === "cancelled") {
          toast.message(`${DEFAULT_CHAT_MODEL_LABEL} download stopped`, {
            description:
              "No model is loaded. Pick one from the top bar, or download another from the Hub, then send again.",
            duration: 8000,
            closeButton: true,
          });
        }
        return {
          loaded: false,
          blockedByTrustRemoteCode,
          loadFailureReported: download === "cancelled",
        };
      }
      updateAutoLoadToast(
        `Loading ${DEFAULT_CHAT_MODEL_LABEL}…`,
        `${DEFAULT_CHAT_MODEL_REPO} (${DEFAULT_CHAT_MODEL_VARIANT})`,
      );
      loadAttempts += 1;
      options?.abortSignal?.throwIfAborted();
      const loadResp = await loadModel({ ...request, alongside: true });
      reportEvicted(loadResp);
      options?.abortSignal?.throwIfAborted();
      applyAutoLoadRuntimeState(options, () => {
        saveSpeculativeType(specSettings.speculativeType);
        const reasoningEnabled = autoLoadReasoningEnabled(loadResp, DEFAULT_CHAT_MODEL_REPO);
        noteLoadedModelReasoningMode(DEFAULT_CHAT_MODEL_REPO, reasoningEnabled, true);
        useChatRuntimeStore
          .getState()
          .setCheckpoint(DEFAULT_CHAT_MODEL_REPO, DEFAULT_CHAT_MODEL_VARIANT, {
            pickedInChat,
            trackQueuedSettings: !options?.preserveVisibleSettings,
          });
        const store = useChatRuntimeStore.getState();
        store.setModelRequiresTrustRemoteCode(
          loadResp.requires_trust_remote_code ?? false,
        );
        store.setParams(
          {
            ...withLoadRecommendedSampling(
              store.params,
              loadResp,
              DEFAULT_CHAT_MODEL_REPO,
              reasoningEnabled,
            ),
            ...engineParamsFrom(loadResp, request.load_in_4bit),
            maxTokens: localMaxTokensCeiling(
              loadedContextFields(loadResp).loadedContextLength,
              unreportedWindowMaxTokens(loadResp.is_gguf ?? false, store.params.maxTokens),
            ),
          },
          {
            persist: !options?.preserveVisibleSettings,
            trackQueuedSettings: !options?.preserveVisibleSettings,
            fromModelDefaults: true,
            maxTokensCap: replayMaxTokensCap(
              loadedContextFields(loadResp).loadedContextLength,
            ),
          },
        );
        syncModelCapabilities(DEFAULT_CHAT_MODEL_REPO, {
          ...loadResp,
          display_name: loadResp.display_name ?? DEFAULT_CHAT_MODEL_LABEL,
          is_gguf: loadResp.is_gguf ?? true,
        });
        useChatRuntimeStore.setState({
          ...loadedModelState(loadResp),
          reasoningEnabled,
          reasoningEffort: autoLoadReasoningEffort(loadResp, DEFAULT_CHAT_MODEL_REPO),
          ...resolveToolsEnabledOnLoad(loadResp.supports_tools ?? false),
          // n_parallel was omitted; a staged override would seem applied and be resent.
          nParallel: null,
          loadedNParallel: null,
          ...committedReasoningBudget(loadResp, null),
          nBatch: null,
          loadedNBatch: null,
          nUbatch: null,
          loadedNUbatch: null,
          ...clearedServerTuningState(),
          chatTemplateOverride: null,
        });
        if (rememberedMiss.current === null) {
          recordLastLocalModelLoad({
            id: DEFAULT_CHAT_MODEL_REPO,
            kind: "gguf",
            ggufVariant: DEFAULT_CHAT_MODEL_VARIANT,
          });
        }
        showAutoLoadSuccess(
          `Loaded ${DEFAULT_CHAT_MODEL_LABEL} (${DEFAULT_CHAT_MODEL_VARIANT})`,
          loadResp.cpu_fallback_reason,
          loadResp.mmproj_fallback_reason,
          offloadCountsFrom(loadResp),
          rememberedMiss.current,
        );
      });
      return { loaded: true, blockedByTrustRemoteCode: false };
    } catch {
      options?.abortSignal?.throwIfAborted();
      toast.dismiss(toastId);
      hadNonTrustFailure = true;
      return {
        loaded: false,
        blockedByTrustRemoteCode:
          blockedByTrustRemoteCode && !hadNonTrustFailure,
      };
    }
  } catch {
    options?.abortSignal?.throwIfAborted();
    toast.dismiss(toastId);
    hadNonTrustFailure = true;
    return {
      loaded: false,
      blockedByTrustRemoteCode: blockedByTrustRemoteCode && !hadNonTrustFailure,
    };
  }
}

async function resolveQueuedEmptyLocalModel(
  abortSignal: AbortSignal,
  connectedPicked: () => boolean,
  reloading?: ReloadedModel | null,
): Promise<{
  loaded: boolean;
  blockedByTrustRemoteCode: boolean;
  loadFailureReported?: boolean;
  modelRuntime: QueuedResolvedModelRuntime | null;
}> {
  let lifecycleLease = useChatRuntimeStore.getState().beginModelLoading("loading");
  while (lifecycleLease === null) {
    await waitForModelReady(abortSignal);
    abortSignal.throwIfAborted();
    lifecycleLease = useChatRuntimeStore.getState().beginModelLoading("loading");
  }

  try {
    abortSignal.throwIfAborted();
    let visibleState = useChatRuntimeStore.getState();
    if (!visibleState.params.checkpoint) {
      const result = await autoLoadSmallestModel({ abortSignal, reloading });
      visibleState = useChatRuntimeStore.getState();
      // Opening another chat can select its connected model meanwhile, so look on beside it.
      if (!result.loaded || !isExternalModelId(visibleState.params.checkpoint) || connectedPicked()) {
        return { ...result, modelRuntime: result.loaded ? queuedResolvedModelFromStore(visibleState) : null };
      }
    }
    if (isExternalModelId(visibleState.params.checkpoint)) {
      // Hold the lease: a failed read doesn't prove the server empty.
      const settled = await waitForSettledServerStatus({ abortSignal });
      abortSignal.throwIfAborted();
      if (settled.outcome !== "settled") {
        reportBlockedServerLoad(settled.outcome);
        return {
          loaded: false,
          blockedByTrustRemoteCode: false,
          loadFailureReported: true,
          modelRuntime: null,
        };
      }
      const status = settled.status;
      const checkpoint =
        isSpeechOnlyStatus(status) || isTranslationHeldSlot(status.active_model, null)
        ? null
        : resolveInferenceCheckpointId(status);
      if (checkpoint) {
        return {
          loaded: true,
          blockedByTrustRemoteCode: false,
          modelRuntime: {
            checkpoint,
            activeGgufVariant: status.gguf_variant ?? null,
            supportsTools: status.supports_tools ?? false,
            supportsReasoning: status.supports_reasoning ?? false,
            reasoningAlwaysOn: status.reasoning_always_on ?? false,
            samplingReasoningEnabled: autoLoadReasoningEnabled(status, checkpoint),
            ...reasoningCapsFromLoad(status),
            supportsPreserveThinking:
              status.supports_preserve_thinking ?? false,
            preserveThinking: resolvePreserveThinkingOnLoad(status),
            loadedContextLength: loadedContextFields(status).loadedContextLength,
            loadedIsGguf: loadedContextFields(status).loadedIsGguf,
            loadedIsMlx: loadedContextFields(status).loadedIsMlx,
            loadedEngine: status.engine ?? "auto",
            loadedIsMultimodal: isMultimodalResponse(status),
            modelCapabilities: {
              isVision: status.is_vision ?? false,
              isGguf: status.is_gguf ?? false,
              isMlx: status.is_mlx ?? false,
              isAudio: status.is_audio ?? false,
              audioType: status.audio_type ?? null,
              hasAudioInput: status.has_audio_input ?? false,
              hasVideoInput: status.has_video_input ?? false,
              speaks: status.speaks ?? false,
              chatAudio: status.chat_audio ?? false,
            },
          },
        };
      }

      const visibleExternalState = snapshotVisibleModelState(visibleState);
      const visibleThreadEpoch = visibleState.activeThreadEpoch;
      const visibleSettingsEpoch = visibleState.queuedSettingsEpoch;
      const visibleRoute = window.location.href;
      let result: Awaited<ReturnType<typeof autoLoadSmallestModel>>;
      let modelRuntime: QueuedResolvedModelRuntime | null = null;
      try {
        result = await autoLoadSmallestModel({
          skipAdoptServerModel: true,
          preserveVisibleSettings: true,
          captureResolvedRuntime: (runtime) => {
            modelRuntime = runtime;
          },
          abortSignal,
        });
        if (result.loaded && !modelRuntime) {
          modelRuntime = queuedResolvedModelFromStore(
            useChatRuntimeStore.getState(),
          );
        }
      } finally {
        if (
          useChatRuntimeStore.getState().activeThreadEpoch ===
            visibleThreadEpoch &&
          useChatRuntimeStore.getState().queuedSettingsEpoch ===
            visibleSettingsEpoch &&
          window.location.href === visibleRoute
        ) {
          restoreVisibleModelState(visibleExternalState);
        }
      }
      return { ...result, modelRuntime };
    }

    return {
      loaded: true,
      blockedByTrustRemoteCode: false,
      modelRuntime: queuedResolvedModelFromStore(visibleState),
    };
  } finally {
    useChatRuntimeStore.getState().endModelLoading(lifecycleLease);
  }
}

async function deepResearchRunSettings(
  runtime: ChatRuntimeState,
  threadId: string,
  characterRun: Pick<CharacterRun, "assistant" | "researchSystem"> | null,
  messages: Parameters<typeof userTexts>[0],
  readThreadRecord?: ThreadRecordReader,
): Promise<
  Omit<
    CreateResearchRunInput,
    "threadId" | "userMessageId" | "assistantMessageId" | "question" | "recoveredGenerationId"
  >
> {
  const { params } = runtime;
  const selectedCheckpoint = params.checkpoint.trim();
  const researchExternalSelection =
    parseExternalModelId(selectedCheckpoint);
  const researchExternalProvider = researchExternalSelection
    ? loadExternalProviders().find(
        (provider) =>
          provider.id === researchExternalSelection.providerId,
      )
    : null;
  if (
    !selectedCheckpoint ||
    (researchExternalSelection &&
      providerModelSupportsStudioTools(
        researchExternalProvider?.providerType,
        researchExternalSelection.modelId,
      ) !== true)
  ) {
    throw new Error(
      "Deep research requires a selected local model or a provider that supports Unsloth tools.",
    );
  }
  const inferenceRequest = buildResearchInferenceRequest({
    checkpoint: pinnedCheckpoint(
      servedCheckpoint(
        runtime.loadedModels,
        selectedCheckpoint,
        runtime.activeGgufVariant,
      ),
      runtime.activeGgufVariant,
    ),
    external:
      researchExternalSelection && researchExternalProvider
        ? {
            providerId: researchExternalProvider.id,
            providerType: researchExternalProvider.providerType,
            modelId: researchExternalSelection.modelId,
            maxOutputTokens: getGroundedExternalMaxOutputTokens(
              researchExternalProvider.providerType,
              researchExternalSelection.modelId,
              researchExternalProvider.maxOutputTokens,
            ),
            maxOutputTokensFromSavedCap: externalMaxOutputTokensNeedsConnectionCap(
              researchExternalProvider.providerType,
              researchExternalSelection.modelId,
            ),
            maxOutputTokensPublished: getPublishedExternalMaxOutputTokens(
              researchExternalProvider.providerType,
              researchExternalSelection.modelId,
            ),
            supportsReasoning: runtime.supportsReasoning,
            supportsReasoningOff: runtime.supportsReasoningOff,
          }
        : undefined,
    temperature: params.temperature,
    topP: params.topP,
    maxTokens: params.maxTokens,
    reasoningRequested: researchReasoningRequested(runtime),
    reasoningStyle: runtime.reasoningStyle,
    reasoningEffort: runtime.reasoningEffort,
    reasoningEffortLevels: runtime.reasoningEffortLevels,
    clampReasoningEffort: (effort, levels) =>
      clampReasoningEffortToLevels(effort, levels, runtime.reasoningEffortDefault),
  });
  const researchProjectId = await resolveProjectId(
    threadId,
    readThreadRecord,
  );
  const projectRagEnabled = researchProjectId
    ? await projectHasSources(researchProjectId)
    : false;
  const researchInstructions = characterRun?.assistant
    ? await withProjectInstructions(threadId, characterRun.researchSystem, readThreadRecord, { agentsMd: true })
    : await resolveChatInstructions(
        threadId,
        params.systemPrompt,
        params.systemVariables,
        readThreadRecord,
        { agentsMd: true },
      );
  const ragScope =
    runtime.ragEnabled || projectRagEnabled
      ? {
          ...(runtime.ragEnabled && runtime.ragSource.type === "kb"
            ? kbRagScope(runtime.ragSource)
            : runtime.ragEnabled
              ? { thread_id: threadId }
              : {}),
          ...(projectRagEnabled && researchProjectId
            ? { project_id: researchProjectId }
            : {}),
          default_top_k: runtime.ragTopK,
          mode: runtime.ragMode,
          autoinject: runtime.ragAutoInject,
          autoinject_min_score: runtime.ragAutoInjectMinScore,
        }
      : undefined;
  const texts = userTexts(messages);
  const latest = splitInlinePastes(texts.at(-1) ?? "");
  const inlinePastes = researchExternalSelection ? [] : latest
    .filter((part) => part.pasted)
    .map((part) => part.text.trim());
  return {
    inferenceRequest,
    ...(researchInstructions ? { instructions: researchInstructions } : {}),
    ...(ragScope ? { ragScope } : {}),
    ...(runtime.researchMcpSources.length
      ? { mcpSources: runtime.researchMcpSources }
      : {}),
    budgets: {
      modelTimeoutSeconds: runtime.researchModelTimeoutSeconds,
    },
    websitePolicy: {
      allowedDomains: [...runtime.researchWebsitePolicy.allowedDomains],
      blockedDomains: [...runtime.researchWebsitePolicy.blockedDomains],
    },
    ...tabCloseRunFields(runtime.keepRunningWhenTabClosed),
    ...(requestHoldsPaste(texts, latest) ? { pastedText: true } : {}),
    ...(inlinePastes.length ? { inlinePastes: [...new Set(inlinePastes)] } : {}),
  };
}

const SIDE_CONTEXT_RESERVE = 4_096;

function sideContextTokens(
  runtime: ChatRuntimeState,
  run: {
    threadId: string | undefined;
    external: { provider: ExternalProviderConfig; modelId: string; replyLimit: number | null } | null;
    systemPrompt: string;
    messages: readonly SerializedMessage[];
    usesTools: boolean;
    mainChat: { threadId: string | null; messages: readonly MessageWithFiles[] };
  },
): number {
  const { threadId, external, mainChat } = run;
  const { checkpoint, maxTokens, maxSeqLength } = runtime.params;
  const reported = runtime.externalContextWindows[checkpoint];
  const window =
    external && !reported?.displayOnly
      ? reported?.window || resolveModelCatalogEntry(external.provider.providerType, external.modelId)?.contextLength
      : null;
  const loaded = runtime.loadedContextLength ?? maxSeqLength;
  let trigger = external
    ? cloudCompactionTrigger({
        contextLength: window,
        autoCompactTokens: external.provider.autoCompactTokens,
        autoCompactPercent: effectiveAutoCompactPercent(
          chatAutoCompactPercent(runtime, threadId),
          modelAutoCompactPercent(runtime, checkpoint),
          autoCompactPercentForModel(external.provider, external.modelId),
          runtime.autoCompactPercent,
        ),
      })
    : localCompactionTrigger({
        contextLength: loaded,
        maxTokens,
        percent: localAutoCompactPercent(runtime, threadId),
      });
  if (!trigger) return 0;
  // Strict servers refuse prompts leaving no room for the whole reply.
  if (external && window) trigger = Math.min(trigger, window - (external.replyLimit ?? 0));
  let taken = SIDE_CONTEXT_RESERVE + sentTokens(run.systemPrompt) + sentTokens(run.messages);
  if (run.usesTools) taken += trigger / 3;
  if (!external && runtime.loadedParallelSlots !== 1) {
    const running = Object.keys(useChatRuntimeStore.getState().localRunByThreadId);
    if (running.some((id) => id !== mainChat.threadId)) return 0;
    if (running.length > 0) {
      // Mirrors _openai_llama_admission_tokens.
      const reply = maxTokens > 0 && maxTokens < loaded ? maxTokens : 1_024;
      const sent = mainChat.messages.map(({ content, attachments = [] }) => [content, attachments.map((file) => (file as { content?: unknown }).content)]);
      const share = run.usesTools && runtime.loadedParallelSlots ? loaded / runtime.loadedParallelSlots : 0;
      trigger = Math.min(trigger, loaded - reply);
      taken += Math.max(share, sentTokens(run.systemPrompt) + sentTokens(sent) + reply);
    }
  }
  return trigger - Math.max(trigger / 3, taken);
}

export function createOpenAIStreamAdapter(
  options: OpenAIStreamAdapterOptions = {},
): ChatModelAdapter {
  const adapter = {
    async *run({
      messages: rawMessages,
      runConfig,
      abortSignal,
      unstable_threadId,
      unstable_assistantMessageId,
    }) {
      // Before any await: a pick during admission is newer than this send's model.
      const runModelIntentAtStart = persistChatModelSelection.intent();
      const current = useChatRuntimeStore.getState();
      const { draftEpoch } = current;
      const { activeThreadId: shownThreadId, activeThreadEpoch, localPick: pickAtSend } =
        pickerOfPreStreamRun(preStreamRunThreadIdsForAdapter(unstable_threadId, current.activeThreadId)) ?? current;
      const authEpoch = getAuthSessionEpoch();
      // Before any await: another chat may be on screen by then.
      const besideProjectIdAtSend =
        options.side?.chat() === shownBrowserChat()
          ? useChatRuntimeStore.getState().activeProjectId
          : undefined;
      const sideContext = options.side?.context() ?? [];
      // A decision-only GGUF answers /v1/systemone, never /v1/chat/completions:
      // the composer text is the state and the configured question is sent as-is.
      if (useChatRuntimeStore.getState().loadedIsDecision) {
        const newestUser = lastUserMessage(rawMessages);
        const state = userMessageText(newestUser);
        if (!state) {
          throw new Error(
            "Type the text the model should decide on, then send again.",
          );
        }
        const question = useDecisionConfigStore.getState().question;
        if (!decisionQuestionReady(question)) {
          const needs =
            question.type === "choice"
              ? "instructions and at least two options"
              : question.type === "score"
                ? "instructions and at least one level"
                : "instructions";
          throw new Error(
            `This decision question needs ${needs}. Edit it in the composer, then send again.`,
          );
        }
        const wire = decisionQuestionToWire(question);
        const images = userMessageImageDataUrls(newestUser);
        const labels =
          question.type === "choice" &&
          wire.body.criteria &&
          typeof wire.body.criteria === "object" &&
          !Array.isArray(wire.body.criteria)
            ? (wire.body.criteria as Record<string, string>)
            : undefined;
        const response = await runLoadedDecision(
          {
            state,
            questions: { [wire.name]: wire.body },
            ...(images.length > 0 ? { images } : {}),
          },
          abortSignal,
        );
        const tokens = response.usage?.input_tokens ?? 0;
        const ms =
          typeof response.latency_ms === "number" ? response.latency_ms : 0;
        yield {
          content: [
            { type: "text" as const, text: formatDecisionResult(response) },
          ],
          // The card renders from this; the text above keeps history, search and copy working.
          metadata: {
            custom: {
              decision: {
                type: question.type,
                answers: response.answers ?? {},
                labels,
                usage: response.usage,
                latency_ms: ms,
                model: response.model ?? null,
                native: response,
              },
            },
          },
        };
        return;
      }

      const mainMessages = options.side?.messages() ?? [];
      // Read before the first await: later awaits make the store unreliable for the project.
      const mainThreadId = (options.side && threadOfChat(options.side.chat())) ?? undefined;
      const creationClaim = unstable_threadId
        ? readThreadCreationClaim(unstable_threadId)
        : undefined;
      const composerProjectIdAtSend = creationClaim
        ? creationClaim.projectId
        : (useChatRuntimeStore.getState().activeProjectId ?? null);
      await useChatRuntimeStore.getState().hydratePersistedSettings();
      await settleProjectApps();
      // The backend reads settings from SQLite, so flush the debounced mirror.
      await flushPendingChatSettings();
      await awaitPendingQwenDefaultsMigration();
      // Every run path reaches here, so wait for this chat's own settings (else a chat stored as "ask"
      // could run tools on installation defaults). Bound to this run's chat.
      const runThreadId =
        unstable_threadId ?? useChatRuntimeStore.getState().activeThreadId;
      // Refuse rather than send with another chat's tools, which is unrecoverable.
      if (!(await awaitThreadScopedPairing(runThreadId))) {
        throw new Error(
          "This chat's settings could not be loaded, so the message was not sent. Reopen the chat and try again.",
        );
      }
      await prepareComparePaneRun(
        options.pairId,
        options.modelType,
        abortSignal,
        () => waitForModelReady(abortSignal),
      );
      abortSignal.throwIfAborted();
      let runtime = useChatRuntimeStore.getState();
      const resolvedThreadId =
        (runThreadId ?? runtime.activeThreadId) || undefined;
      // The incognito toggle counts only for the on-screen thread.
      const browserTemporary = resolvedThreadId
        ? isThreadIncognito(resolvedThreadId) ||
          (resolvedThreadId === runtime.activeThreadId && runtime.incognito)
        : runtime.incognito;
      // Side chats are marked temporary too, but their pictures stay in Images.
      const temporaryChatField =
        browserTemporary && options.toolScope !== SIDE_CHAT_TOOL_SCOPE ? { temporary_chat: true } : {};
      if (resolvedThreadId && temporaryChatField.temporary_chat) holdTemporaryChat(resolvedThreadId);
      const startsChat = rawMessages.filter((message) => message.role === "user").length === 1;
      const temporaryDraftField = startsChat && temporaryChatField.temporary_chat ? takeTemporaryChatDraft(draftEpoch) : {};
      if (resolvedThreadId) {
        rememberComposerProjectForRun(resolvedThreadId, composerProjectIdAtSend);
        if (options.side) {
          await rememberSideChatProject(
            resolvedThreadId,
            options.side.chat(),
            besideProjectIdAtSend,
            creationClaim?.projectId,
          );
        }
      }
      const sharedThreadRecordRead = resolvedThreadId
        ? createRetryableSharedRead(
            () => getStoredChatThreadReadResult(resolvedThreadId),
            (result) => result.cacheable,
          )
        : undefined;
      const readThreadRecord = sharedThreadRecordRead
        ? async () => (await sharedThreadRecordRead()).thread
        : undefined;
      const releaseCurrentPreStreamRun = () =>
        releasePreStreamRunForThreadIds([unstable_threadId, resolvedThreadId]);
      const queuedRunSettings = consumeQueuedChatRunSettings(resolvedThreadId);
      let queuedEmptyModelRuntime: QueuedResolvedModelRuntime | null = null;
      const runModelIntent =
        queuedRunSettings?.modelIntent ?? runModelIntentAtStart;
      let runModelPersisted = false;
      const queuedEmptyModelSampling = (
        live: ChatRuntimeState,
      ): Partial<InferenceParams> | undefined => {
        const loaded = queuedEmptyModelRuntime;
        if (
          !queuedRunSettings ||
          live.threadScopedSettingsPending ||
          resolvedThreadId === undefined ||
          live.activeThreadId !== resolvedThreadId ||
          loaded?.samplingThreadId !== resolvedThreadId ||
          !loaded.sampling
        ) {
          return undefined;
        }
        // Only values still at the other thinking mode's Qwen recommendation switch.
        const thinking = loaded.reasoningAlwaysOn || queuedRunSettings.reasoningEnabled;
        const from: Record<string, unknown> | null =
          loaded.supportsReasoning && thinking !== loaded.samplingReasoningEnabled
            ? resolveQwenThinkingParams(loaded.checkpoint, !thinking, loaded.activeGgufVariant)
            : null;
        const to: Record<string, unknown> | null = from
          ? resolveQwenThinkingParams(loaded.checkpoint, thinking, loaded.activeGgufVariant)
          : null;
        const sampling = Object.fromEntries(
          Object.entries(loaded.sampling).map(([key, value]) => [
            key,
            from && to && key in to && from[key] === value ? to[key] : value,
          ]),
        );
        const chatOwned = new Set<string>(queuedRunSettings.chatOwnedSamplingKeys ?? []);
        return (
          recommendedValuesForPick(
            Object.fromEntries(Object.entries(sampling).filter(([key]) => !chatOwned.has(key))),
            queuedRunSettings.activePresetSource,
            queuedRunSettings.presetEditedKeys,
          ) ?? undefined
        );
      };
      let speakerChatModel: { checkpoint: string; variant: string | null } | undefined;
      const persistRunModel = async (
        modelId: string,
        modelGgufVariant: string | null,
      ) => {
        if (!resolvedThreadId || !modelId || runModelPersisted) {
          return;
        }
        runModelPersisted = true;
        await persistChatModelSelection(
          resolvedThreadId,
          speakerChatModel?.checkpoint ?? modelId,
          speakerChatModel ? speakerChatModel.variant : modelGgufVariant,
          runModelIntent,
        );
      };
      if (queuedRunSettings) {
        runtime = { ...runtime, ...queuedRunSettings };
      }
      let reloading: ReloadedModel | null = null;
      if (!options.pairId && (await localModelIsGone(runtime, abortSignal))) {
        const { activeGgufVariant: ggufVariant, params: { checkpoint } } = runtime;
        const live = useChatRuntimeStore.getState();
        if (live.params.checkpoint === checkpoint && live.activeGgufVariant === ggufVariant && !live.modelLoading) {
          lastReload = {
            id: checkpoint,
            kind: live.loadedIsGguf ? "gguf" : "model",
            ggufVariant,
            reasoningEnabled: live.reasoningEnabled,
          };
          reloading = lastReload;
          live.clearCheckpoint({ preserveChatRuns: true });
        }
        // Another message can be reloading it already. A model picked meanwhile must not answer.
        if (!live.params.checkpoint && lastReload?.id === checkpoint && lastReload.ggufVariant === ggufVariant) {
          reloading = lastReload;
        }
        if (reloading) {
          runtime = { ...runtime, params: { ...runtime.params, checkpoint: "" } };
          if (queuedRunSettings) queuedRunSettings.params = runtime.params;
        }
      }
      abortSignal.throwIfAborted();
      const threadAlreadyResearched = Boolean(
        resolvedThreadId &&
          useResearchRunStore.getState().claimedThreadIds[resolvedThreadId],
      );
      if (runtime.deepResearchEnabled && threadAlreadyResearched) {
        if (queuedRunSettings) {
          Object.assign(queuedRunSettings, withDeepResearchSpent(queuedRunSettings));
          runtime = { ...runtime, ...queuedRunSettings };
        } else {
          runtime.setDeepResearchEnabled(false, { remember: false });
          runtime = useChatRuntimeStore.getState();
        }
      }
      const startDeepResearch = async function* (
        researchQuestion: string,
        transitionSignal: AbortSignal = abortSignal,
      ) {
        if (runtime.modelLoading) {
          toast.info("Waiting for model to finish loading…");
          try {
            await waitForModelReady(transitionSignal);
          } catch (error) {
            throw error;
          }
        }
        if (!runtime.params.checkpoint) {
          let resolution: Awaited<
            ReturnType<typeof resolveQueuedEmptyLocalModel>
          >;
          try {
            resolution = await resolveQueuedEmptyLocalModel(transitionSignal, connectedPickedSince, reloading);
          } catch (error) {
            throw error;
          }
          queuedEmptyModelRuntime = resolution.modelRuntime;
          if (!resolution.loaded) {
            if (!resolution.loadFailureReported) {
              toast.error(
                resolution.blockedByTrustRemoteCode
                  ? "This model needs your approval"
                  : "No model loaded",
                {
                  description: resolution.blockedByTrustRemoteCode
                    ? "Select it from the top bar to review and approve it, or pick another model."
                    : "Pick a model in the top bar, then retry.",
                },
              );
            }
            throw new Error("Load a model first.");
          }
        }
        const sendTimeRuntime = runtime;
        const withResolvedModel = <T extends typeof sendTimeRuntime>(base: T): T =>
          queuedEmptyModelRuntime === null
            ? base
            : {
                ...base,
                params: {
                  ...base.params,
                  checkpoint: queuedEmptyModelRuntime.checkpoint,
                },
                activeGgufVariant: queuedEmptyModelRuntime.activeGgufVariant,
                supportsTools: queuedEmptyModelRuntime.supportsTools,
                supportsReasoning: queuedEmptyModelRuntime.supportsReasoning,
                reasoningAlwaysOn: queuedEmptyModelRuntime.reasoningAlwaysOn,
                reasoningStyle: queuedEmptyModelRuntime.reasoningStyle,
                supportsReasoningOff: queuedEmptyModelRuntime.supportsReasoningOff,
                reasoningEffortLevels: queuedEmptyModelRuntime.reasoningEffortLevels,
                reasoningEffortDefault: queuedEmptyModelRuntime.reasoningEffortDefault,
                supportsPreserveThinking:
                  queuedEmptyModelRuntime.supportsPreserveThinking,
                preserveThinking: queuedEmptyModelRuntime.preserveThinking,
                loadedContextLength: queuedEmptyModelRuntime.loadedContextLength,
                loadedIsGguf: queuedEmptyModelRuntime.loadedIsGguf,
                loadedIsMlx: queuedEmptyModelRuntime.loadedIsMlx,
                loadedEngine: queuedEmptyModelRuntime.loadedEngine,
                models: mergeQueuedModelCapabilities(
                  base.models,
                  queuedEmptyModelRuntime.checkpoint,
                  queuedEmptyModelRuntime.modelCapabilities,
                ),
              };
        runtime = queuedRunSettings
          ? queuedRunSettings.params.checkpoint
            ? { ...sendTimeRuntime, ...queuedRunSettings }
            : withResolvedModel({
                ...sendTimeRuntime,
                ...queuedRunSettings,
                params: {
                  ...queuedRunSettings.params,
                  ...queuedEmptyModelSampling(sendTimeRuntime),
                  checkpoint: sendTimeRuntime.params.checkpoint,
                },
              })
          : withResolvedModel(sendTimeRuntime);
        const { params } = runtime;
        if (!resolvedThreadId) throw new Error("Research requires a saved chat.");
        if (!unstable_assistantMessageId) {
          throw new Error(
            "Deep research could not bind its assistant message. Please retry the send.",
          );
        }
        const userMessage = [...messages]
          .reverse()
          .find((m) => m.role === "user");
        if (!userMessage) throw new Error("Research requires a user message.");
        const userMessageIndex = rawMessages.indexOf(userMessage);
        const userMessageParentId =
          userMessageIndex > 0 ? rawMessages[userMessageIndex - 1]!.id : null;
        const researchSettings = await deepResearchRunSettings(
          runtime,
          resolvedThreadId,
          characterRun,
          messages,
          readThreadRecord,
        );
        if (transitionSignal.aborted) return;

        const threadKey = resolvedThreadId;
        // Background stop/archive/delete need this map entry: add it before creating the run.
        let researchRunId: string | null = null;
        let researchAttempt = 0;
        let researchStopRequested = false;
        const researchServerCancel = () => {
          researchStopRequested = true;
          if (researchRunId) {
            void cancelResearchRun(researchRunId, researchAttempt).catch(() => {});
          }
        };
        runtime.registerThreadServerCancel(threadKey, researchServerCancel);
        releaseCurrentPreStreamRun();
        void persistRunModel(params.checkpoint, runtime.activeGgufVariant);
        runtime.setThreadRunning(threadKey, true, {
          owner: researchServerCancel,
        });
        let report = "";
        let releaseResearchFollow: (() => void) | null = null;
        const researchFollowController = new AbortController();
        const detachResearchFollow = () => {
          researchFollowController.abort({ detach: true });
        };
        const forwardAdapterAbort = () => {
          researchFollowController.abort(abortSignal.reason);
        };
        abortSignal.addEventListener("abort", forwardAdapterAbort, {
          once: true,
        });
        try {
          const storedUserMessage = (
            await listStoredChatMessages(resolvedThreadId)
          ).find((message) => message.id === userMessage.id);
          await saveStoredChatMessage({
            id: userMessage.id,
            threadId: resolvedThreadId,
            // A stored null is an edited root; `??` would reparent it.
            parentId:
              storedUserMessage && storedUserMessage.parentId !== undefined
                ? storedUserMessage.parentId
                : userMessageParentId,
            role: "user",
            content: userMessage.content,
            metadata: { ...storedUserMessage?.metadata, ...userMessage.metadata?.custom },
            ...(userMessage.attachments?.length
              ? { attachments: userMessage.attachments }
              : {}),
            createdAt: userMessage.createdAt?.getTime?.() ?? Date.now(),
          });
          const createdRun = await createResearchRun({
            threadId: resolvedThreadId,
            userMessageId: userMessage.id,
            assistantMessageId: unstable_assistantMessageId,
            // Omit empty fields: old backends 422 on unknown fields.
            ...(researchQuestion ? { question: researchQuestion } : {}),
            ...researchSettings,
          });
          researchRunId = createdRun.id;
          researchAttempt = createdRun.retryCount ?? 0;
          if (researchStopRequested) {
            void cancelResearchHandoff(createdRun.id, researchAttempt).catch(() => {});
            return;
          }
          releaseResearchFollow = beginExternalResearchFollow(
            createdRun,
            detachResearchFollow,
          );
          if (abortSignal.aborted) {
            const detached = Boolean(
              (abortSignal.reason as { detach?: boolean } | undefined)?.detach,
            );
            if (!detached) {
              try {
                ingestResearchUpdate(await cancelResearchHandoff(createdRun.id, researchAttempt));
              } catch {
                // The durable run stays visible and can be stopped again after recovery.
              }
            }
            return;
          }
          let yieldedStatus: string | null = null;
          for await (const run of watchResearchRun(createdRun.id, {
            signal: researchFollowController.signal,
          })) {
            if (typeof run.report === "string") {
              report = run.report;
            }
            const settled = terminalResearchStatuses.has(run.status);
            // Per-delta yields would drive an autosave the server rejects.
            if (run.status === yieldedStatus && !settled) {
              continue;
            }
            yieldedStatus = run.status;
            yield {
              content: [{ type: "text" as const, text: report }],
              metadata: {
                custom: {
                  researchRunId: run.id,
                  researchRun: run,
                  serverManaged: true,
                  serverRevision: run.lastEventSeq,
                },
              },
            };
          }
        } catch (error) {
          if (
            !abortSignal.aborted &&
            !researchFollowController.signal.aborted
          ) {
            throw error;
          }
        } finally {
          abortSignal.removeEventListener("abort", forwardAdapterAbort);
          releaseResearchFollow?.();
          runtime.clearThreadServerCancel(threadKey, researchServerCancel);
          runtime.setThreadRunning(threadKey, false, {
            owner: researchServerCancel,
          });
        }
      };
      const deepResearchHandoff = newDeepResearchHandoff();
      const continuation = readContinuationRequest(runConfig);
      let deepResearchArmed =
        runtime.deepResearchEnabled &&
        !options.pairId &&
        !options.side &&
        (options.modelType === undefined || options.modelType === "base");
      const browserTools = browserAgentToolsForTurn(resolvedThreadId);
      const computerTools = computerUseToolsForTurn();
      const stepwiseTools = browserTools.length > 0 || computerTools.length > 0;
      const toolConfirmationIdsByBackendId = new Map<string, string>();
      // Local tool ids repeat across turns and panes; scope by pane and unstable_threadId (reader's remoteId).
      const toolOutputPaneScope = toolThreadScope(
        options.toolScope ?? toolPaneScope(options.modelType, options.pairId),
        unstable_threadId,
      );
      const scopedToolOutputKey = (id: string) =>
        toolOutputKey(toolOutputPaneScope, id);
      const runToolLiveOutputKeys = new Set<string>();
      const toolOutputBuffer = createToolOutputBuffer({
        has: (key) => key in useChatRuntimeStore.getState().toolLiveOutput,
        append: (key, text) =>
          useChatRuntimeStore.getState().appendToolLiveOutput(key, text),
      });
      const resolvedThreadKey = resolvedThreadId ?? null;
      const activeThreadIdAtRunStart =
        useChatRuntimeStore.getState().activeThreadId ?? null;
      const pendingImageEditReferenceForRun = runtime.pendingImageEditReference;
      const selectedImageEditReference =
        (pendingImageEditReferenceForRun?.threadId ?? null) ===
        resolvedThreadKey
          ? pendingImageEditReferenceForRun
          : null;
      const clearSelectedImageEditReference = () => {
        if (!selectedImageEditReference) {
          return;
        }
        const store = useChatRuntimeStore.getState();
        const pending = store.pendingImageEditReference;
        if (
          pending?.openaiImageGenerationCallId ===
            selectedImageEditReference.openaiImageGenerationCallId &&
          pending.openaiResponseId ===
            selectedImageEditReference.openaiResponseId &&
          (pending.threadId ?? null) ===
            (selectedImageEditReference.threadId ?? null)
        ) {
          store.clearPendingImageEditReference();
        }
      };
      const bringsItsModel = Boolean(queuedRunSettings || options.pairId);
      const sharesPicker = Boolean(options.side) || (startsChat && shownThreadId === null);
      const chatIds = [resolvedThreadId ?? null, ...(sharesPicker ? [shownThreadId, unsentChatId(activeThreadEpoch)] : [])];
      const connectedPickedSince = () =>
        chatIds.some(
          (id) => id && isExternalModelId(persistChatModelSelection.supersededBy(id, runModelIntentAtStart)?.modelId),
        );
      const besideNewChat = Boolean(options.side) && shownThreadId === null;
      const readChat = async () => (await readThreadRecord?.()) ?? unsavedChat(resolvedThreadId, creationClaim, besideNewChat);
      const loading = runtime.modelLoading || awaitsLocalPick(runtime);
      const runtimeAtSend = runtime;
      const chatOwnedAtSend = withChatOwnedSettings(runtime);
      const waits = loading && (bringsItsModel || !keepsConnectedModel(runtime, chatIds, await readChat()));
      if (waits) {
        toast.info("Waiting for model to finish loading…");
        try {
          await waitForModelReady(abortSignal);
        } catch (error) {
          clearSelectedImageEditReference();
          throw error;
        }
      }

      const { localPick: lastPick, params: { checkpoint: selectedNow } } = useChatRuntimeStore.getState();
      const pick = lastPick === pickAtSend ? null : lastPick;
      const { mayUseConnected, pickMissed } = afterModelWait({
        pick,
        selectedAtSend: runtime.params.checkpoint,
        waited: waits,
        chatIds,
        chat: pick && (await readChat()),
      });
      if (!runtime.params.checkpoint && !(mayUseConnected && isExternalModelId(selectedNow))) {
        let resolution: Awaited<
          ReturnType<typeof resolveQueuedEmptyLocalModel>
        >;
        try {
          resolution = await resolveQueuedEmptyLocalModel(abortSignal, connectedPickedSince, reloading);
        } catch (error) {
          clearSelectedImageEditReference();
          throw error;
        }
        queuedEmptyModelRuntime = resolution.modelRuntime;
        if (queuedRunSettings?.inheritedParamKeys && queuedEmptyModelRuntime) {
          queuedRunSettings.params = withModelMemory(queuedRunSettings, queuedEmptyModelRuntime.checkpoint);
        }
        if (!resolution.loaded) {
          if (!resolution.loadFailureReported) {
            toast.error(
              resolution.blockedByTrustRemoteCode
                ? "This model needs your approval"
                : "No model loaded",
              {
                description: resolution.blockedByTrustRemoteCode
                  ? "Select it from the top bar to review and approve it, or pick another model."
                  : "Pick a model in the top bar, then retry.",
              },
            );
          }
          clearSelectedImageEditReference();
          throw new Error("Load a model first.");
        }
      }

      const liveRuntime = useChatRuntimeStore.getState();
      // A pending thread-settings read means the store holds defaults.
      const runChatSettingsLive =
        !liveRuntime.threadScopedSettingsPending &&
        (liveRuntime.activeThreadId === runtimeAtSend.activeThreadId ||
          (resolvedThreadId !== undefined &&
            liveRuntime.activeThreadId === resolvedThreadId));
      runtime = queuedRunSettings
        ? queuedRunSettings.params.checkpoint
          ? { ...liveRuntime, ...queuedRunSettings }
          : {
              ...liveRuntime,
              ...queuedRunSettings,
              params: {
                ...queuedRunSettings.params,
                ...queuedEmptyModelSampling(liveRuntime),
                checkpoint:
                  queuedEmptyModelRuntime?.checkpoint ??
                  liveRuntime.params.checkpoint,
              },
              activeGgufVariant:
                queuedEmptyModelRuntime !== null
                  ? queuedEmptyModelRuntime.activeGgufVariant
                  : liveRuntime.activeGgufVariant,
              supportsTools:
                queuedEmptyModelRuntime?.supportsTools ??
                liveRuntime.supportsTools,
              supportsReasoning:
                queuedEmptyModelRuntime?.supportsReasoning ??
                liveRuntime.supportsReasoning,
              reasoningAlwaysOn:
                queuedEmptyModelRuntime?.reasoningAlwaysOn ??
                liveRuntime.reasoningAlwaysOn,
              reasoningStyle:
                queuedEmptyModelRuntime?.reasoningStyle ??
                liveRuntime.reasoningStyle,
              supportsReasoningOff:
                queuedEmptyModelRuntime?.supportsReasoningOff ??
                liveRuntime.supportsReasoningOff,
              reasoningEffortLevels:
                queuedEmptyModelRuntime?.reasoningEffortLevels ??
                liveRuntime.reasoningEffortLevels,
              reasoningEffortDefault:
                queuedEmptyModelRuntime?.reasoningEffortDefault ??
                liveRuntime.reasoningEffortDefault,
              supportsPreserveThinking:
                queuedEmptyModelRuntime?.supportsPreserveThinking ??
                liveRuntime.supportsPreserveThinking,
              preserveThinking:
                queuedEmptyModelRuntime?.preserveThinking ??
                liveRuntime.preserveThinking,
              loadedContextLength:
                queuedEmptyModelRuntime !== null
                  ? queuedEmptyModelRuntime.loadedContextLength
                  : liveRuntime.loadedContextLength,
              loadedIsGguf:
                queuedEmptyModelRuntime !== null
                  ? queuedEmptyModelRuntime.loadedIsGguf
                  : liveRuntime.loadedIsGguf,
              loadedIsMlx:
                queuedEmptyModelRuntime !== null
                  ? queuedEmptyModelRuntime.loadedIsMlx
                  : liveRuntime.loadedIsMlx,
              loadedEngine: queuedEmptyModelRuntime?.loadedEngine ?? liveRuntime.loadedEngine,
              loadedIsMultimodal:
                queuedEmptyModelRuntime?.loadedIsMultimodal ??
                liveRuntime.loadedIsMultimodal,
              models: mergeQueuedModelCapabilities(
                liveRuntime.models,
                queuedEmptyModelRuntime?.checkpoint ?? "",
                queuedEmptyModelRuntime?.modelCapabilities ?? null,
              ),
            }
        : runChatSettingsLive
          ? liveRuntime
          :
            liveRuntime.params.checkpoint === runtimeAtSend.params.checkpoint &&
              (liveRuntime.activeGgufVariant ?? null) === (runtimeAtSend.activeGgufVariant ?? null)
            ? withRunThreadScopedSettings(liveRuntime, runtimeAtSend)
            : withLoadedModelOverrides(
                withRunThreadScopedSettings(liveRuntime, chatOwnedAtSend),
                liveRuntime,
              );
      runtime = withChatFullAccess(runtime, liveRuntime.chatFullAccessGrants, resolvedThreadId);
      const userId = rawMessages.at(-1)?.id;
      const refusedAt = userId ? refusedMessageIntents.get(userId) : undefined;
      const connectedPicked = refusedAt === undefined
        ? mayUseConnected || connectedPickedSince()
        : chatIds.some((id) => id && persistChatModelSelection.supersededBy(id, refusedAt)?.modelId === runtime.params.checkpoint);
      const isUnpicked = ({ params: { checkpoint } }: ChatRuntimeState) =>
        !connectedPicked && !bringsItsModel && isExternalModelId(checkpoint);
      const found = queuedEmptyModelRuntime;
      const loaded = found
        ? {
            ...runtimeAtSend,
            ...found,
            reasoningEnabled: found.samplingReasoningEnabled,
            params: found.modelParams ?? { ...runtimeAtSend.params, checkpoint: found.checkpoint },
            models: mergeQueuedModelCapabilities(runtimeAtSend.models, found.checkpoint, found.modelCapabilities),
          }
        : pick && runtimeForPick(pick);
      if (loaded && isUnpicked(runtime)) {
        runtime = withChatFullAccess(
          withLoadedModelOverrides(withRunThreadScopedSettings(loaded, chatOwnedAtSend), loaded),
          liveRuntime.chatFullAccessGrants,
          resolvedThreadId,
        );
      }
      // Single chat also runs as "base", so require pairId.
      const comparePane = options.pairId ? options.modelType : undefined;
      runtime = withComparePaneQwenSampling(
        withComparePaneReasoning(runtime, comparePane, options.pairId),
        comparePane,
      );
      if (!queuedRunSettings || options.pairId)
        runtime = withCompareSettings(runtime, options.pairId, comparePane, resolvedThreadId);
      // Read before the next wait lets the user open another chat.
      const chatThinking = queuedRunSettings
        ? queuedRunSettings.chatThinking
        : (runChatSettingsLive ? withChatOwnedSettings(liveRuntime) : chatOwnedAtSend).reasoningEnabled;
      // Must run before params are read: the speaker's model replaces the chat's.
      const characterTurn = await resolveCharacterTurn({
        threadId: resolvedThreadId,
        messages: rawMessages,
        runConfig,
        revalidate: true,
      });
      let speakerModelMeta: Awaited<ReturnType<typeof speakerModelRun>>["meta"];
      let speakerServedModel: string | undefined;
      let speakerUsesOwnModel = false;
      if (characterTurn && !options.pairId) {
        const speaking = await speakerModelRun(characterTurn, runtime, abortSignal, chatThinking);
        runtime = speaking.runtime;
        speakerModelMeta = speaking.meta;
        speakerChatModel = speaking.chatModel;
        speakerUsesOwnModel = Boolean(speaking.chatModel || speaking.matchedAssignment);
        speakerServedModel = speaking.served;
      } else if (!options.pairId) {
        await restoreDisplacedChatModel(
          runtime.params.checkpoint,
          isExternalModelId(runtime.params.checkpoint) ? null : (runtime.activeGgufVariant ?? null),
          abortSignal,
        );
      }
      if (!speakerUsesOwnModel && (isUnpicked(runtime) || (pickMissed && !bringsItsModel))) {
        clearSelectedImageEditReference();
        if (userId) refusedMessageIntents.set(userId, runModelIntentAtStart);
        refuseToSend(chatIds, pick);
      }
      if (userId && refusedAt !== undefined) refusedMessageIntents.delete(userId);
      const { params } = runtime;
      if (
        options.pairId &&
        (options.modelType === "base" || options.modelType === "lora") &&
        params.checkpoint !== runtimeAtSend.params.checkpoint
      ) {
        throw new Error("The loaded LoRA changed. Reload the adapter saved with this comparison.");
      }
      const chatRunsSupported =
        resolvedThreadId &&
        unstable_assistantMessageId &&
        !isThreadIncognito(resolvedThreadId)
          ? askChatGenerationSupport(resolvedThreadId)
          : undefined;
      // Fills the cache the instructions read below.
      void resolveAgentsMd(composerProjectIdAtSend);
      const sandboxSessionId = await resolveSandboxSessionId(
        resolvedThreadId,
        readThreadRecord,
      );
      const toolConfirmationScopeId = resolvedThreadId
        ? `${sandboxSessionId || "_default"}:${resolvedThreadId}`
        : sandboxSessionId || "_default";
      const {
        supportsTools,
        toolsEnabled,
        mcpEnabledForChat: mcpPillOn,
        confirmToolCalls,
        bypassPermissions,
        permissionMode,
        webFetchToolsEnabled,
        ragEnabled,
        ragSource,
        ragMode,
        ragTopK,
        ragAutoInject,
        ragAutoInjectMinScore,
      } = runtime;
      const codeToolsEnabled = codeToolsOn(runtime);
      if (
        deepResearchArmed &&
        !supportsTools &&
        !isExternalModelId(params.checkpoint)
      ) {
        deepResearchArmed = false;
        if (!queuedRunSettings) {
          runtime.setDeepResearchEnabled(false, { remember: false });
        }
        runtime = { ...runtime, deepResearchEnabled: false };
        toast.info("Deep Research needs a model that supports tools");
      }
      const ragProjectId = await resolveProjectId(
        resolvedThreadId,
        readThreadRecord,
      );
      const projectRagEnabled = ragProjectId
        ? await projectHasSources(ragProjectId)
        : false;
      const projectFolder = ragProjectId
        ? await getStoredChatProject(ragProjectId, { requireWorkspace: false }).then(
            (project) => project?.folder,
            () => undefined,
          )
        : undefined;
      const externalSelection = parseExternalModelId(params.checkpoint);
      const isExternalRequest = externalSelection !== null;
      const externalRouting = resolveExternalRouting(params.checkpoint);
      if (externalRouting.kind === "unavailable") {
        const refusal = EXTERNAL_ROUTING_REFUSALS[externalRouting.reason];
        toast.error(refusal.title, { description: refusal.description });
        clearSelectedImageEditReference();
        throw new Error(refusal.error);
      }
      const externalProvider =
        externalRouting.kind === "external" ? externalRouting.provider : null;
      const externalReasoningCaps: ReturnType<
        typeof getExternalReasoningCapabilities
      > =
        externalSelection && externalProvider
          ? getExternalReasoningCapabilities(
              externalProvider.providerType,
              externalSelection.modelId,
              {
                id: externalProvider.id,
                isReasoningProvider: externalProvider.isReasoningModel === true,
                baseUrl: externalProvider.baseUrl ?? null,
                apiType: externalProvider.apiType,
                reasoningConfig: externalProvider.reasoningConfig,
              },
            )
          : {
              supportsReasoning: runtime.supportsReasoning,
              reasoningStyle: runtime.reasoningStyle,
              reasoningAlwaysOn: false,
              supportsReasoningOff: false,
              reasoningEffortLevels: ["low", "medium", "high"] as const,
            };
      if (
        isExternalRequest &&
        thinkingIsOff({
          ...runtime,
          ...externalReasoningCaps,
          reasoningEffortDefault: externalReasoningCaps.fallbackEffort ?? null,
        })
      ) {
        runtime = { ...runtime, preserveThinking: false };
      }
      const providerCompactionTargetConnectionKey =
        providerCompactionConnectionKey(
          externalProvider?.id,
          externalProvider?.baseUrl,
          externalProvider?.apiType,
        );

      const externalUsesStudioTools =
        providerModelSupportsStudioTools(
          externalProvider?.providerType,
          externalSelection?.modelId,
        ) === true;

      const supportsStudioToolsForThisTurn = isExternalRequest
        ? externalUsesStudioTools
        : supportsTools;
      const hostedImageGenerationForThisTurn = Boolean(
        externalProvider &&
          externalSelection &&
          providerSupportsBuiltinImageGeneration(
            externalProvider.providerType,
            externalSelection.modelId,
            externalProvider.baseUrl,
            externalProvider.apiType,
          ),
      );
      let createImageServerId: string | null = null;
      let createImageGenerator: string | null = null;
      // A hosted image model keeps its own image_generation. Deep Research runs its own tools, so it wins.
      // A queued turn sent with Create image off stays off, and turning it off before the turn runs wins too.
      let createImageEnabled =
        (queuedRunSettings?.createImageEnabled ?? true) &&
        useCreateImageStore.getState().enabled &&
        !deepResearchArmed;
      const createImageOn =
        createImageEnabled &&
        supportsStudioToolsForThisTurn &&
        !hostedImageGenerationForThisTurn;
      let createImageModelMissing = false;
      const createImageHasNoModel = () => {
        createImageModelMissing = true;
        if (runtime.localVideoModelReady) return;
        toast.info("No image model is loaded for Create image", {
          description: "This reply is text only. Pick one from + > Create image.",
        });
      };
      const connectedGenerator = createImageOn ? connectedGeneratorForTurn() : null;
      if (connectedGenerator) {
        createImageGenerator = connectedGenerator;
      } else if (createImageOn && !isExternalRequest && localCreateImageSwapAllowed()) {
        createImageGenerator = await createImageGeneratorForTurn();
        // An Eject during the read wins.
        if (!useCreateImageStore.getState().enabled) createImageEnabled = false;
        else if (!createImageGenerator) createImageHasNoModel();
      } else if (createImageOn) {
        if ((await createImageModelReady()) === false) {
          // An Eject during the read wins here too, or a resident video model would still be offered.
          if (!useCreateImageStore.getState().enabled) createImageEnabled = false;
          else createImageHasNoModel();
        } else {
          try {
            createImageServerId = await ensureUnslothToolsServer({
              list: () => listMcpServers(),
              create: (payload) => createMcpServer(payload),
              enable: (id) => updateMcpServer(id, { isEnabled: true }),
            });
          } catch (error) {
            toast.error("Couldn't turn on the built-in MCP server for Create image", {
              description: error instanceof Error ? error.message : String(error),
            });
            clearSelectedImageEditReference();
            throw error;
          }
          if (!useCreateImageStore.getState().enabled) {
            createImageEnabled = false;
            createImageServerId = null;
          }
        }
      }
      const mcpEnabledForChat = mcpPillOn || createImageServerId !== null;
      const selectedModelSummary = runtime.models.find(
        (model) => model.id === params.checkpoint,
      );
      const externalApiKey =
        externalRouting.kind === "external" ? externalRouting.apiKey : "";
      const externalModelId =
        externalRouting.kind === "external" ? externalRouting.modelId : "";

      const imageGenerationEnabledForThisTurn =
        (createImageEnabled || selectedImageEditReference !== null) &&
        hostedImageGenerationForThisTurn &&
        !deepResearchArmed;
      const residentMediaTools = localMediaToolsForTurn({
        createImageEnabled,
        supportsBuiltinImageGeneration: hostedImageGenerationForThisTurn,
        supportsTools: supportsStudioToolsForThisTurn,
        localImageModelReady: runtime.localImageModelReady,
        localVideoModelReady: runtime.localVideoModelReady,
      });
      const localMediaTools = createImageTurnTools(residentMediaTools, {
        serverId: createImageServerId,
        modelMissing: createImageModelMissing,
        generator: createImageGenerator,
      });
      const geminiImageModeForThisTurn =
        isGeminiApiProviderType(externalProvider?.providerType) &&
        imageGenerationEnabledForThisTurn;
      const webSearchEnabledForThisTurn = Boolean(
        externalProvider &&
          externalSelection &&
          toolsEnabled &&
          providerSupportsBuiltinWebSearch(
            externalProvider.providerType,
            externalSelection.modelId,
            externalProvider.baseUrl,
          ),
      );
      const codeExecEnabledForThisTurn = Boolean(
        externalProvider &&
          externalSelection &&
          codeToolsEnabled &&
          !geminiImageModeForThisTurn &&
          providerSupportsBuiltinCodeExecution(
            externalProvider.providerType,
            externalSelection.modelId,
            externalProvider.baseUrl,
            externalProvider.apiType,
          ),
      );
      const webFetchEnabledForThisTurn = Boolean(
        externalProvider &&
          webFetchToolsEnabled &&
          !deepResearchArmed &&
          providerSupportsBuiltinWebFetch(externalProvider.providerType),
      );
      const providerShipsWebFetch = Boolean(
        externalProvider &&
          providerSupportsBuiltinWebFetch(externalProvider.providerType),
      );
      // Hosted code_execution and local python/terminal are separate trust boundaries.
      const {
        local: studioLocalCodeTools,
        hosted: hostedCodeToolsForThisTurn,
      } = selectCodeToolNames({
        codeToolsEnabled,
        hostedCodeExecutionForThisTurn: codeExecEnabledForThisTurn,
        providerHostsCodeExecution: providerHostsCodeExecution(
          externalProvider?.providerType,
          externalProvider?.baseUrl,
          externalProvider?.apiType,
        ),
      });

      if (selectedImageEditReference && !imageGenerationEnabledForThisTurn) {
        clearSelectedImageEditReference();
        toast.error("Image editing is unavailable", {
          description:
            "Select an OpenAI image-generation model, then retry the edit.",
        });
        throw new Error("Image generation edit unavailable.");
      }

      const targetReadsImages = isExternalRequest
        ? providerModelTakesMcpImages(
            externalProvider?.providerType,
            externalSelection?.modelId,
            externalProvider ?? undefined,
          )
        : localTargetReadsImages(runtime);
      const mcpImagesLocalMarkers =
        !isExternalRequest &&
        runtime.models.find((model) => model.id === runtime.params.checkpoint)
          ?.isGguf === false;
      const imageModelLoaded = !!params.checkpoint && !runtime.modelLoading;
      const imageGateReason = getImageInputUnavailableReason({
        activeModel: runtime.models.find((m) => m.id === params.checkpoint),
        isExternalModel: isExternalRequest,
        externalSupportsVision: providerModelSupportsVision(
          externalProvider?.providerType,
          externalSelection?.modelId,
        ),
        externalModelLabel: externalSelection?.modelId ?? null,
        loadedIsMultimodal: runtime.loadedIsMultimodal,
        modelLoaded: imageModelLoaded,
        loadError: runtime.lastModelLoadError,
        visionDisabledByUser: runtime.loadedVisionDisabledByUser,
        visionNeedsGpu: runtime.loadedVisionNeedsGpu,
        mmprojFallbackReason: runtime.mmprojFallbackReason,
      });
      const dropEarlierImages =
        imageGateReason !== null && (isExternalRequest || imageModelLoaded);
      const carriedTurn = continuation?.carried;
      const carriedContent = (carriedTurn?.content ?? []) as ReturnType<
        typeof parseAssistantContent
      >;
      const carriedToolParts = (carriedContent as { type: string }[]).filter(
        (part) => part.type === "tool-call",
      ) as ToolCallMessagePart[];
      const carriedCustom = (
        carriedTurn?.metadata as { custom?: Record<string, unknown> } | undefined
      )?.custom;
      const historyMessages = carriedTurn
        ? [
            ...rawMessages,
            {
              id: "",
              role: "assistant",
              content: carriedContent,
              metadata: carriedTurn.metadata,
            } as unknown as RunMessage,
          ]
        : rawMessages;
      // Bound before building the envelope to never stringify dropped content.
      const messages = boundMcpImageResults(historyMessages, {
        readsImages: targetReadsImages,
        localMarkers: mcpImagesLocalMarkers,
        uncapped: !isExternalRequest && compactingLlamaCppChat(runtime),
      });
      const replayReasoning = !isExternalRequest || (
        providerSupportsPreserveThinking(
          externalProvider?.providerType,
          externalSelection?.modelId,
          externalProvider,
        ) &&
        runtime.preserveThinking
      ) || providerModelReplaysReasoning(
        externalProvider?.providerType,
        externalSelection?.modelId,
        externalProvider?.baseUrl,
      );
      const survivingMessages = pruneOutboundHistory(messages, replayReasoning);
      addNamedLines(survivingMessages, mainMessages);
      const omittedImages = dropEarlierImages && omitEarlierImages(survivingMessages);
      // A character chat sends its own prompt: the cast's cards, the persona and the scene.
      const characterRun = await prepareCharacterRun({
        threadId: resolvedThreadId,
        messages: survivingMessages,
        turn: characterTurn,
        model: speakerModelMeta,
        modelName: displayModelName(speakerModelMeta?.model ?? externalSelection?.modelId ?? params.checkpoint),
      });
      const roleplayCustom = characterRun ? { roleplay: characterRun.replyMeta } : {};
      const isGgufForCompaction = isServedByLlamaCpp({
        loadedIsGguf: runtime.loadedIsGguf,
        activeGgufVariant: runtime.activeGgufVariant,
        activeNativePathToken: runtime.activeNativePathToken,
        checkpoint: params.checkpoint,
      });
      const activeModel = runtime.models.find((m) => m.id === params.checkpoint);
      const servedByMlx =
        !isExternalModelId(params.checkpoint) &&
        runtime.loadedIsMlx === true &&
        activeModel?.chatAudio === true;
      const replayAudio =
        (isGgufForCompaction || servedByMlx) && activeModel?.hasAudioInput
          ? previousAudioTurn(survivingMessages, !queuedRunSettings && !continuation)
          : undefined;
      const replayVideo = externalProvider
        ? await unlessConnectionMoved(
            previousVideoTurn(survivingMessages, { checkpoint: params.checkpoint, provider: externalProvider }),
            externalProvider,
          )
        : isGgufForCompaction && activeModel?.hasVideoInput
          ? previousVideoTurn(survivingMessages)
          : undefined;
      const lonePicture = sideContext.some(({ pictures }) => pictures)
        ? undefined
        : firstLonePicture(survivingMessages, params.checkpoint);
      const { messages: renderedMessages, sandboxAttachments } =
        supportsStudioToolsForThisTurn &&
        studioLocalCodeTools.includes("python")
          ? withSandboxAttachmentPaths(
              survivingMessages,
              sandboxSessionId && folderSession({ sessionId: sandboxSessionId, folder: projectFolder }),
            )
          : { messages: survivingMessages, sandboxAttachments: [] };
      const outboundHistory = characterOutbound(characterRun, renderedMessages);
      const parents = externalProvider?.providerType === "anthropic"
        ? await claudeParents(
            outboundHistory.map((message) => toOpenAIMessages(message, replayReasoning)),
            externalProvider.id,
            externalSelection?.modelId ?? params.checkpoint,
          )
        : [];
      const resumesTurn = carriedTurn && outboundHistory.at(-1)?.role === "assistant";
      const claudeParent = parents[outboundHistory.length - (resumesTurn ? 1 : 0)];
      let outboundMessages = outboundHistory
        .flatMap((message, index) => {
          const saved = (message.metadata as { custom?: Record<string, unknown> } | undefined)?.custom;
          const serialized = toOpenAIMessages(
            message,
            replayReasoning,
            isGeminiApiProviderType(externalProvider?.providerType),
            !!parents[index] && saved?.claudeParent === parents[index],
          );
          const [turn] = serialized;
          if (lonePicture && message.id === lonePicture.id && Array.isArray(turn?.content)) {
            turn.content.sort((a, b) => Number(b.type === "image_url") - Number(a.type === "image_url"));
          }
          if (replayAudio && message.id === replayAudio.id && turn?.role === "user") {
            const parts =
              typeof turn.content === "string"
                ? [{ type: "text" as const, text: turn.content }]
                : turn.content ?? [];
            turn.content = [
              ...parts,
              ...replayAudio.clips.map((data) => ({
                type: "input_audio" as const,
                input_audio: { data },
                studio_replay: true as const,
              })),
            ];
          }
          if (replayVideo && message.id === replayVideo.id && turn?.role === "user") {
            turn.content = [
              ...(typeof turn.content === "string"
                ? [{ type: "text" as const, text: turn.content }]
                : turn.content ?? []),
              { type: "video_url" as const, video_url: { url: replayVideo.url } },
            ];
          }
          return isExternalRequest
            ? withProviderCompaction(message, serialized, {
                providerType: toExternalBackendProviderType(
                  externalProvider?.providerType,
                ),
                modelId: externalSelection?.modelId,
                connectionKey: providerCompactionTargetConnectionKey,
              })
            : serialized;
        })
        .filter((message): message is NonNullable<typeof message> =>
          Boolean(message),
        );
      if (selectedImageEditReference) {
        const referenceMessage = toOpenAIImageEditReferenceMessage(
          selectedImageEditReference,
        );
        if (!referenceMessage) {
          clearSelectedImageEditReference();
          toast.error("This generated image cannot be edited", {
            description:
              "The original image reference is missing. Generate the image again, then retry the edit.",
          });
          throw new Error("Generated image edit reference missing.");
        }
        let insertAt = outboundMessages.length;
        for (let i = outboundMessages.length - 1; i >= 0; i -= 1) {
          if (outboundMessages[i]?.role === "user") {
            insertAt = i;
            break;
          }
        }
        outboundMessages.splice(
          insertAt,
          0,
          referenceMessage as unknown as SerializedMessage,
        );
      }

      const resumedThought = continuation
        ? carriedThought(continuation, {
            resumesThought: resumesThought({
              loadedIsGguf: runtime.loadedIsGguf,
              loadedIsMlx: runtime.loadedIsMlx,
              activeGgufVariant: runtime.activeGgufVariant,
              activeNativePathToken: runtime.activeNativePathToken,
              checkpoint: params.checkpoint,
            }),
            managedEngine:
              !isExternalModelId(params.checkpoint) &&
              runtime.loadedEngine !== "auto",
          })
        : "";
      const hasGeminiReplayContinuation = Boolean(
        continuation &&
          isGeminiApiProviderType(externalProvider?.providerType) &&
          (continuation.geminiReplayTurns?.length ||
            continuation.thoughtParts?.length ||
            continuation.answerParts?.length ||
            continuation.thoughtSignature),
      );
      if (
        continuation &&
        !carriedTurn &&
        !continuation.partial &&
        !resumedThought &&
        !hasGeminiReplayContinuation
      ) {
        toast.error("This response cannot be resumed", {
          description:
            "It stopped mid-thought, and only GGUF and MLX models can resume a thought. Use Retry instead.",
        });
        throw new Error("A response that stopped mid-thought cannot be resumed here.");
      }
      // Without trailing text the prompt ends at the last tool result, so the model takes its next turn.
      const resumesText = Boolean(
        continuation &&
          (!carriedTurn || continuation.partial || resumedThought),
      );
      const continuationCompaction = continuation
        ? providerCompactionForTarget(
            continuation,
            toExternalBackendProviderType(externalProvider?.providerType),
            externalSelection?.modelId,
            providerCompactionTargetConnectionKey,
          )
        : null;
      let claudePartial: string | undefined;
      if (continuation && resumesText) {
        const resumedPartial = characterRun
          ? characterRun.prefill(continuation.partial)
          : continuation.partial;
        if (externalProvider?.providerType === "anthropic") claudePartial = resumedPartial;
        const geminiReplayTurns =
          isGeminiApiProviderType(externalProvider?.providerType)
            ? continuation.geminiReplayTurns
            : undefined;
        if (geminiReplayTurns?.length) {
          outboundMessages.push(
            ...serializeGeminiContinuationTurns(geminiReplayTurns, false),
          );
        } else {
          outboundMessages.push({
            role: "assistant",
            content: continuationCompaction && !carriedTurn
              ? [
                  continuationCompaction,
                  ...(resumedPartial
                    ? [{ type: "text" as const, text: resumedPartial }]
                    : []),
                ]
              : resumedPartial,
            ...(resumedThought ? { reasoning_content: resumedThought } : {}),
            ...(continuation.thoughtParts && continuation.thoughtParts.length > 0
              ? {
                  extra_content: withGeminiThoughtReplayParts(
                    undefined,
                    continuation.thoughtParts,
                  ),
                }
              : {}),
          });
          attachAssistantThoughtSignature(
            outboundMessages,
            continuation.thoughtSignature,
          );
        }
      }
      // Anthropic 400s on a trailing assistant turn; a provider-run tool leaves one with no text to extend.
      if (
        continuation &&
        (resumesText
          ? rejectsAssistantPrefill(externalProvider?.providerType)
          : outboundMessages.at(-1)?.role === "assistant")
      ) {
        outboundMessages.push({
          role: "user",
          content: CONTINUE_INSTRUCTION,
        });
      }

      const combinedSystemPrompt = characterRun
        ? await withProjectInstructions(resolvedThreadId, characterRun.system, readThreadRecord, {
            agentsMd: true,
          })
        : await resolveChatInstructions(
            resolvedThreadId,
            params.systemPrompt,
            params.systemVariables,
            readThreadRecord,
            { agentsMd: true },
          );
      const externalReplyLimit = () =>
        // Claude Code's cap is shared with thinking: send only the connection's saved limit.
        externalProvider?.providerType === CLAUDE_AGENT_PROVIDER_TYPE
          ? externalProvider.maxOutputTokens || null
          : externalRequestMaxTokens(
              externalProvider?.providerType,
              externalSelection?.modelId,
              externalProvider?.maxOutputTokens,
              params.maxTokens,
              externalProvider,
            );
      if (options.side) {
        const clip =
          findLatestUserAudioBase64(survivingMessages, !queuedRunSettings && !continuation) ||
          findLatestUserVideoBase64(survivingMessages);
        const tokens = clip ? 0 : sideContextTokens(runtime, {
          threadId: resolvedThreadId,
          external: externalProvider && { provider: externalProvider, modelId: externalModelId, replyLimit: externalReplyLimit() },
          systemPrompt: combinedSystemPrompt,
          messages: outboundMessages,
          usesTools:
            supportsStudioToolsForThisTurn &&
            (toolsEnabled || codeToolsEnabled || mcpEnabledForChat || ragEnabled || projectRagEnabled),
          mainChat: { threadId: threadOfChatKey(options.side.chat()), messages: mainMessages },
        });
        const seesPictures = imageGateReason === null;
        const history = withLongerFiles(sideContext, mainMessages, tokens, seesPictures);
        const firstPictureLeads = /gemma-?4/i.test(params.checkpoint);
        outboundMessages = [
          ...sideChatTurns(history, seesPictures, firstPictureLeads),
          ...outboundMessages,
        ];
      }
      if (combinedSystemPrompt) {
        prependSystemPrompt(outboundMessages, combinedSystemPrompt);
      }
      let disabledToolGuard: string | null = null;
      const disabledToolGuardProviderType = externalProvider?.providerType;
      if (
        disabledToolGuardProviderType === "anthropic" ||
        disabledToolGuardProviderType === "openai"
      ) {
        const webLabel = providerShipsWebFetch
          ? "web search or web fetch"
          : "web search";
        const anyWebEnabledForThisTurn =
          webSearchEnabledForThisTurn || webFetchEnabledForThisTurn;
        if (
          !anyWebEnabledForThisTurn &&
          !codeExecEnabledForThisTurn &&
          !imageGenerationEnabledForThisTurn
        ) {
          disabledToolGuard =
            (deepResearchArmed
              ? "If deep_research is available, call it for factual questions and research requests " +
                "as described, even for a single current fact. It can fetch live data for you. " +
                "If it is unavailable, explain any relevant limitations. " +
                `Direct ${webLabel}, code execution, and image generation are disabled. `
              : `You do not have ${webLabel}, code execution, or image generation tools in this conversation. ` +
                "Answer from your own knowledge. " +
                "If a request genuinely requires tool use, live data fetch, running code, or image generation, " +
                "inform the user that you do not have access to these capabilities. ") +
            "Do not return tool-call syntax inside your response.";
        } else if (!anyWebEnabledForThisTurn && !codeExecEnabledForThisTurn) {
          disabledToolGuard =
            `You do not have ${webLabel} or code execution tools in this conversation. ` +
            "You may still use image generation tools when they are available and useful. " +
            "If a request genuinely requires live data fetch or running code, " +
            "inform the user that you do not have access to these capabilities. " +
            "Do not return tool-call syntax inside your response.";
        } else if (!anyWebEnabledForThisTurn) {
          const availableTools = [
            codeExecEnabledForThisTurn ? "code execution" : null,
            imageGenerationEnabledForThisTurn ? "image generation" : null,
          ].filter(Boolean);
          disabledToolGuard =
            `You do not have ${webLabel} tools in this conversation. ` +
            (availableTools.length > 0
              ? `You may still use ${availableTools.join(" and ")} tools when they are available and useful. `
              : "") +
            "If a request genuinely requires live data fetch or web search tool use, " +
            "inform the user that you do not have access to these capabilities. " +
            "Do not return tool-call syntax inside your response.";
        } else if (!codeExecEnabledForThisTurn) {
          const availableTools = [
            webLabel,
            imageGenerationEnabledForThisTurn ? "image generation" : null,
          ].filter(Boolean);
          disabledToolGuard =
            "You do not have code execution tools in this conversation. " +
            `You may still use ${availableTools.join(" and ")} tools when they are available and useful. ` +
            "If a request genuinely requires running code or code execution tool use, " +
            "inform the user that you do not have access to these capabilities. " +
            "Do not return tool-call syntax inside your response.";
        }
      }
      type OutboundMessage = (typeof outboundMessages)[number];
      function addSystemInstruction(
        targetMessages: OutboundMessage[],
        text: string | null,
      ): void {
        if (!text) return;
        const firstMessage = targetMessages[0];
        if (firstMessage?.role === "system") {
          if (typeof firstMessage.content === "string") {
            targetMessages[0] = {
              ...firstMessage,
              content: `${firstMessage.content}\n\n${text}`,
            };
          } else {
            targetMessages[0] = {
              ...firstMessage,
              content: [
                ...(Array.isArray(firstMessage.content)
                  ? firstMessage.content
                  : []),
                { type: "text", text: `\n\n${text}` },
              ],
            };
          }
          return;
        }
        targetMessages.unshift({ role: "system", content: text });
      }

      const generationUserMessage = [...survivingMessages]
        .reverse()
        .find((message) => message.role === "user");
      // Scan post-prune history so a refused turn's media cannot leak forward.
      const imageBase64 = findLatestUserImageBase64(survivingMessages);
      // A newly staged clip would move a continuation to the uncontinuable audio path.
      const audioBase64 = findLatestUserAudioBase64(
        survivingMessages,
        !queuedRunSettings && !continuation,
      );
      const videoBase64 = findLatestUserVideoBase64(survivingMessages);

      addSystemInstruction(outboundMessages, disabledToolGuard);

      const blockAttachmentRun = (reason: string): never => {
        toast.error(reason);
        // Flip on then off so compare-mode waitForRunEnd resolves.
        const gatedThreadKey = resolvedThreadId || "__default";
        // Own token: an ownerless clear of "__default" drops siblings still generating.
        const gateOwner = createImageGateRunOwner();
        runtime.setThreadRunning(gatedThreadKey, true, { owner: gateOwner });
        runtime.setThreadRunning(gatedThreadKey, false, { owner: gateOwner });
        clearSelectedImageEditReference();
        throw new Error(reason);
      };
      if (imageBase64 || hasImagePart(survivingMessages)) {
        if (imageGateReason) {
          blockAttachmentRun(imageGateReason);
        }
      }
      if (omittedImages) {
        toast.info("This model cannot see earlier images. They remain in your chat.");
      }
      const attachedMediaReason = attachedMediaUnavailableReason({
        activeModel,
        checkpoint: params.checkpoint,
        modelLabel:
          activeModel?.name ||
          externalModelLabel(params.checkpoint) ||
          params.checkpoint,
        audio: Boolean(findLatestUserAudioBase64(survivingMessages, false)),
        audioCount: latestUserAudioClips(survivingMessages).length,
        video: Boolean(videoBase64),
        externalTakesVideo: externalModelTakesVideo(params.checkpoint),
      });
      if (attachedMediaReason) {
        blockAttachmentRun(attachedMediaReason);
      }
      if (audioBase64 && !queuedRunSettings) {
        const audioName = runtime.pendingAudioName;
        if (audioName) {
          const lastUserMsg = [...survivingMessages]
            .reverse()
            .find((m) => m.role === "user");
          if (lastUserMsg) sentAudioNames.set(lastUserMsg.id, audioName);
        }
        runtime.clearPendingAudio();
      }
      const useAdapter = await resolveUseAdapter(
        resolvedThreadId,
        options,
        readThreadRecord,
      );

      const threadKey = resolvedThreadId || "__default";
      const browserChat = options.pairId
        ? `compare:${options.pairId}`
        : options.side
          ? options.side.chat()
          : threadKey === "__default"
          ? shownBrowserChat()
          : undefined;
      // Autosave re-keys "__default" mid-run, so resolve the key per use.
      const liveThreadKey = (owner: () => void) => {
        const key = threadKey === "__default" ? useChatRuntimeStore.getState().runKeyForOwner(threadKey, owner) : threadKey;
        if (key !== "__default") useChatRuntimeStore.getState().adoptChatFullAccessRun(cancelId, key);
        return key;
      };

      const cancelId =
        typeof crypto !== "undefined" && "randomUUID" in crypto
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(36).slice(2)}`;

      // cancelByThreadId only reaches the visible thread's cancelRun().
      const runAbort = new AbortController();
      const runSignal = runAbort.signal;
      const forwardAbort = () => runAbort.abort(abortSignal.reason);
      // Also this run's identity token in per-thread maps.
      const serverCancel = () => runAbort.abort();
      let stopSandboxNotice: (() => void) | undefined;
      if (abortSignal.aborted) {
        forwardAbort();
      } else {
        abortSignal.addEventListener("abort", forwardAbort, { once: true });
      }

      const isMlxForCompaction =
        !isExternalModelId(params.checkpoint) && runtime.loadedIsMlx === true;
      const isManagedEngineForCompaction =
        !isExternalModelId(params.checkpoint) && runtime.loadedEngine !== "auto";
      const isNpuForCompaction = isNpuModelId(params.checkpoint);
      const isTransformersForCompaction =
        !isExternalModelId(params.checkpoint) &&
        runtime.loadedIsGguf === false &&
        runtime.loadedIsMlx === false;
      const isCloudForCompaction = isExternalModelId(params.checkpoint);
      const compactNow =
        takeThreadCompactionRequest(resolvedThreadId) &&
        (isGgufForCompaction || isMlxForCompaction || isNpuForCompaction ||
          isCloudForCompaction);
      const userMessageIdField = userMessageIdRequestField(
        resolvedThreadId && isThreadIncognito(resolvedThreadId)
          ? undefined
          : generationUserMessage?.id,
      );

      // Gate durability on this turn's attachments, or old media blocks it for later turns.
      const currentTurnMessages = [generationUserMessage] as unknown as Parameters<
        typeof findLatestUserImageBase64
      >[0];
      const [mcpImage, ...extraToolImages] = toolOnlyImages(
        generationUserMessage,
      );
      if (extraToolImages.length > 0) {
        throw new Error("Attach only one image for MCP tools per message.");
      }
      const currentTurnCarriesMedia = Boolean(
        mcpImage ||
          findLatestUserImageBase64(currentTurnMessages) ||
          findLatestUserAudioBase64(currentTurnMessages, !queuedRunSettings && !continuation) ||
          findLatestUserVideoBase64(currentTurnMessages),
      );
      const generationCandidate = isDurableRunCandidate({
        externalKeyInBrowser: isExternalRequest && externalApiKey !== "",
        modelIsAudio: activeModel?.isAudio,
        loadedIsDiffusion: runtime.loadedIsDiffusion,
        turnCarriesMedia: currentTurnCarriesMedia,
        // Yield the partial first so autosave lands before admission, which 409s substantive placeholders.
        continuation,
        threadId: resolvedThreadId,
        incognito: resolvedThreadId ? isThreadIncognito(resolvedThreadId) : false,
        assistantMessageId: unstable_assistantMessageId,
        hasUserMessage: Boolean(generationUserMessage),
      });
      let generationDecision: "pending" | "durable" | "legacy" =
        generationCandidate ? "pending" : "legacy";
      let generationRun: ChatGenerationRun | null = null;
      let generationRunId: string | null = null;
      let generationSeq = 0;
      let generationStatus: ChatGenerationStatus | null = null;
      let generationFirstChunkAt: number | undefined;
      let generationChunkCount = 0;
      let generationStopRequested = false;
      let generationStalled = false;
      let savedReply: Awaited<ReturnType<typeof getSettledReply>>;
      let parseThink = true;
      let reasoningContentSeen = false;
      const generationCustom = () => ({
        ...(reasoningContentSeen ? { splitReasoningSeen: true } : {}),
        ...(generationRunId
          ? {
              generationRunId,
              generationSeq,
              generationStatus,
              generationFirstChunkAt,
              generationChunkCount,
              generationSettled: generationIsSettled(
                generationStatus,
                generationSeq,
                generationRun?.lastEventSeq ?? Number.POSITIVE_INFINITY,
              ),
              generationLocallyInterrupted: generationStalled,
              ...(generationRun?.finishReason === "interrupted" ? { generationInterrupted: true } : {}),
              serverManaged: true,
              parseThinkTags: parseThink,
            }
          : {}),
      });
      const modelStamp: ModelStamp = {
        modelId: params.checkpoint,
        ...(videoBase64 && externalProvider
          ? { videoConnectionKey: providerCompactionTargetConnectionKey }
          : {}),
        ...(!isExternalRequest && runtime.activeGgufVariant ? { ggufVariant: runtime.activeGgufVariant } : {}),
        ...((externalSelection?.modelId ?? selectedModelSummary?.name)
          ? { label: externalSelection?.modelId ?? selectedModelSummary?.name }
          : {}),
        providerType: externalProvider?.providerType ?? "local",
        ...(externalProvider?.name ? { providerName: externalProvider.name } : {}),
      };
      if (activeModel?.isAudio && !activeModel?.hasAudioInput) {
        const audioCancel = () => runAbort.abort();
        runtime.registerThreadServerCancel(threadKey, audioCancel);
        releaseCurrentPreStreamRun();
        void persistRunModel(params.checkpoint, runtime.activeGgufVariant);
        runtime.setThreadRunning(threadKey, true, { owner: audioCancel });
        try {
          const audioMetadata = { metadata: { custom: { modelStamp, ...roleplayCustom } } };
          yield {
            content: [{ type: "text" as const, text: "Generating audio..." }],
            ...audioMetadata,
          };

          const result = await generateAudio(
            {
              model: params.checkpoint,
              messages: outboundMessages,
              // Same run in both registries, or the stop-chats prompt counts it twice.
              ...(resolvedThreadId ? { thread_id: resolvedThreadId } : {}),
              ...temporaryChatField,
              stream: false,
              temperature: params.temperature,
              top_p: params.topP,
              max_tokens: params.maxTokens,
              top_k: params.topK,
              min_p: params.minP,
              repetition_penalty: params.repetitionPenalty,
              presence_penalty: params.presencePenalty,
              ...(useAdapter === undefined ? {} : { use_adapter: useAdapter }),
            },
            runSignal,
            // A speech model would read the user's line or a turn instruction aloud as the reply.
            { requireText: Boolean(characterRun) },
          );

          const audioUrl = `data:audio/wav;base64,${result.audio.data}`;
          yield {
            content: [
              {
                type: "text" as const,
                text: `<audio-player src="${audioUrl}" />`,
              },
            ],
            ...audioMetadata,
          };
        } catch (err) {
          if (!runSignal.aborted) {
            toast.error("Audio generation failed", {
              description: err instanceof Error ? err.message : "Unknown error",
            });
          }
          throw err;
        } finally {
          abortSignal.removeEventListener("abort", forwardAbort);
          const audioKey = liveThreadKey(audioCancel);
          runtime.setThreadRunning(audioKey, false, { owner: audioCancel });
          runtime.clearThreadServerCancel(audioKey, audioCancel);
        }
        return;
      }

      let waitingFirstChunk = true;
      let firstTokenSettled = false;
      const streamStartTime = Date.now();
      let responseModelId = externalSelection?.modelId ?? params.checkpoint;
      let firstTokenTime: number | undefined;
      let totalChunks = 0;
      let lastFinishReason: string | null = null;
      let resolveFirstToken: (() => void) | null = null;
      let rejectFirstToken: ((err: unknown) => void) | null = null;
      const firstTokenPromise = new Promise<void>((resolve, reject) => {
        resolveFirstToken = resolve;
        rejectFirstToken = reject;
      });
      void firstTokenPromise.catch(() => {});

      function settleFirstTokenOk(): void {
        if (firstTokenSettled) return;
        firstTokenSettled = true;
        resolveFirstToken?.();
      }

      function settleFirstTokenErr(err: unknown): void {
        if (firstTokenSettled) return;
        firstTokenSettled = true;
        rejectFirstToken?.(err);
      }

      const warmupDelayMs = 450;
      const warmupTimer = setTimeout(() => {
        if (!waitingFirstChunk) return;
        if (runSignal.aborted) return;
        runtime.setGeneratingStatus("waiting");
      }, warmupDelayMs);
      releaseCurrentPreStreamRun();
      void persistRunModel(params.checkpoint, runtime.activeGgufVariant);
      runtime.setThreadRunning(threadKey, true, {
        local: !isExternalRequest,
        owner: serverCancel,
      });
      const continuationPartial = continuation
        ? continuationSeed(
            continuation.partial,
            resumedThought,
            continuation.splitReasoningSeen === true,
          )
        : "";
      const geminiContinuationReplayTurns =
        continuation?.geminiReplayTurns?.length
          ? continuation.geminiReplayTurns
          : undefined;
      const resumesInsideThought = Boolean(resumedThought) && !continuation?.partial;
      let cumulativeText = continuationPartial;
      const passText = () => cumulativeText.slice(continuationPartial.length);
      const priorTiming = continuation?.priorTiming;
      let passSoFar: (() => PriorPassTiming) | null = null;
      const geminiContinuationReplay = (
        final: boolean,
      ): GeminiContinuationReplay | undefined =>
        geminiContinuationReplayTurns
          ? {
              turns: geminiContinuationReplayTurns,
              visiblePrefix: continuation?.partial ?? "",
              stripVisiblePrefix:
                !final ||
                !isRestart(
                  continuation?.partial ?? "",
                  cumulativeText.slice(continuationPartial.length),
                ),
            }
          : undefined;
      // Reading cumulativeText flattens it, O(reply): feed trackers deltas.
      const thinkTags = createThinkTagTracker();
      const placeholderWatch = createTrailingPlaceholderWatch();
      let streamedChars = 0;
      let producedReplyText = false;
      const repairContinuation =
        isExternalRequest && !resumesExactly(externalProvider?.providerType);
      // Repair the finished turn once; per-arrival runs could shrink published text.
      const mergeContinuation = createContinuationMerger(
        continuationPartial,
        repairContinuation,
      );
      // An extend-only parse cannot follow if the final merge rewrites the prefix.
      const trustAppends = !(continuationPartial && repairContinuation);
      let segmentedText = createSegmentedAssistantText({ trustAppends });
      const setParseThink = (next: boolean): void => {
        if (next === parseThink) {
          return;
        }
        parseThink = next;
        segmentedText = createSegmentedAssistantText({
          trustAppends,
          parseThink,
        });
      };
      const appendCumulative = (text: string): void => {
        if (!text) {
          return;
        }
        cumulativeText += text;
        segmentedText.appendText(text);
        thinkTags.append(text);
        placeholderWatch.append(text);
      };
      if (cumulativeText) {
        thinkTags.append(cumulativeText);
        placeholderWatch.append(cumulativeText);
      }
      let codexReasoningLedger: CodexReasoningLedger = {
        byToolCall: readCodexReasoning(carriedTurn?.metadata)?.byToolCall ?? {},
      };
      let openAIResponsesReasoningLedger: CodexReasoningLedger = {
        byToolCall:
          readOpenAIResponsesReasoning(carriedTurn?.metadata)?.byToolCall ?? {},
      };
      let codexRoundToolCallIds: string[] = [];
      let claudeSteps = claudeParent && carriedCustom?.claudeParent === claudeParent
        ? carriedCustom.claudeSteps as ClaudeSteps | undefined
        : undefined;
      let contextTruncation: OpenAIChatChunk["context_truncated"];
      let compactionMarkers = carriedCustom?.compactionMarkers as
        | CompactionMarker[]
        | undefined;
      let droppedHistoryWarned = false;
      let compactionFailure: CompactionFailureReason | null = null;
      let providerCompaction: ProviderCompactionContentPart | undefined =
        continuationCompaction ?? undefined;
      let providerCompactionAfterToolCalls: number | undefined =
        continuationCompaction
          ? continuation?.providerCompactionAfterToolCalls
          : undefined;
      let providerCompactionProviderType: string | undefined =
        continuationCompaction
          ? continuation?.providerCompactionProviderType
          : undefined;
      let providerCompactionModelId: string | undefined =
        continuationCompaction
          ? continuation?.providerCompactionModelId
          : undefined;
      let providerCompactionOriginConnectionKey: string | undefined =
        continuationCompaction
          ? continuation?.providerCompactionConnectionKey
          : undefined;

      const liveAssistantContent = () => {
        livePreviewBuild = true;
        try {
          return buildAssistantContent(mergeContinuation(cumulativeText));
        } finally {
          livePreviewBuild = false;
        }
      };
      // Must precede liveCustom, its reader (temporal dead zone).
      let contextWindowExceeded = false;
      let quoteCut = false;
      let repeating = false;
      let tokenLimit = false;
      let reasoningCheckpoint: boolean | undefined;
      // Provisional reason on every yield, as aborts skip terminal yields; a reported window outranks it.
      const liveCustom = () => ({
        modelStamp,
        queued: queuedRunSettings ? true : undefined,
        ...reasoningDurationTracker.metadata(),
        resumeTiming: passSoFar ? addPass(priorTiming, passSoFar()) : priorTiming,
        openaiCodexReasoning: codexReasoningLedger,
        openaiResponsesReasoning: openAIResponsesReasoningLedger,
        claudeSteps,
        claudeParent,
        contextTruncation,
        compactionMarkers,
        providerCompaction,
        providerCompactionAfterToolCalls,
        providerCompactionProviderType,
        providerCompactionModelId,
        providerCompactionConnectionKey: providerCompactionOriginConnectionKey,
        geminiContinuationReplay: geminiContinuationReplay(false),
        // A legacy (browser-tool / attachment / incognito) run that ends because you closed the tab has no
        // server-side run to resume from, so its last streamed yield is what persists. Mark it an interruption
        // — partial kept + Resume — instead of a silent blank/ambiguous state. Durable runs keep "cancelled":
        // their reconnect path marks state via recovery, and an explicit Stop still reads as cancelled below.
        // A window the provider reported as full outranks either guess (utils/continuation.ts).
        incomplete: {
          reason: resolveIncompleteReason(
            // After an explicit Stop, yields carry it so the turn persists as cancelled.
            incompleteReason ??
                (generationDecision === "durable" ? "cancelled" : "interrupted"),
            contextWindowExceeded,
          ),
        },
        // A closed tab keeps only the last streamed yield; any later yield replaces this.
        generationInterrupted: generationDecision !== "durable",
        ...generationCustom(),
        ...roleplayCustom,
      });
      let incompleteReason: IncompleteReason | null = null;
      let requestedMaxTokens: number | undefined;
      // null if unknown, Infinity if only the output cap can bind.
      let servedContextLength: number | null = null;
      const isMlxRequest = !isExternalRequest && activeModel?.isMlx === true;
      const reasoningDurationTracker = createReasoningDurationTracker();
      if (carriedTurn) {
        const known = carriedCustom?.reasoningDurations;
        reasoningDurationTracker.seedFinishedGroups(
          countReasoningGroups(carriedContent),
          Array.isArray(known) ? known : [],
        );
      }
      if (resumedThought) {
        reasoningDurationTracker.seedThought({
          duration: continuation?.reasoningDuration,
          open: resumesInsideThought,
          textLength: resumedThought.length,
        });
      }
      let reasoningContentOpen = resumesInsideThought;
      reasoningContentSeen =
        resumesInsideThought || continuation?.splitReasoningSeen === true;
      type ToolCallProvenance = {
        source?: string;
        healed?: boolean;
        forced?: boolean;
        provisional?: boolean;
        duplicate?: boolean;
        reason?: string;
        mcp_server?: string;
        [key: string]: unknown;
      };
      type PositionedToolCallPart = ToolCallMessagePart & {
        backendToolCallId?: string;
        generationToolCallId?: string;
        toolApprovalId?: string;
        mcpConnection?: string;
        quotedCall?: boolean;
        paidPicture?: PaidPicture;
        textCursor?: number;
        _delta_index?: number;
        _has_stable_id?: boolean;
        _announced_only?: boolean;
        _resend_suspect?: boolean;
        _superseded?: boolean;
        _from_fork?: boolean;
        extra_content?: unknown;
        provenance?: ToolCallProvenance;
      };
      const toolCallParts: PositionedToolCallPart[] = [];
      const googleReviews = new Map<string, AbortController>();
      const reservedToolCallIds = new Set<string>();
      const providerSentToolCallIds = new Set<string>();
      const boundaryScans = new Map<
        string,
        ReturnType<typeof createBoundaryScan>
      >();
      const isPlainRecord = (v: unknown): v is Record<string, unknown> =>
        typeof v === "object" && v !== null && !Array.isArray(v);
      const openTailIds = new Set<string>();
      // Parked until the next object shows if a repeated name is a resend or new call.
      const pendingExtraByPartId = new Map<string, Record<string, unknown>>();
      const endProviderTurn = (): boolean => {
        let changed = false;
        // Mirrors backend _call_is_finished: judge the arguments alone.
        for (const tailId of openTailIds) {
          const at = toolCallParts.findIndex((p) => p.toolCallId === tailId);
          if (at === -1) continue;
          const part = toolCallParts[at];
          const scanned = splitTopLevelJsonObjects(part.argsText ?? "");
          if (scanned.complete.length > 0 && !scanned.tail) continue;
          toolCallParts.splice(at, 1);
          releaseStreamedCard(part.toolCallId);
          changed = true;
        }
        // Keep lone announcements: they may be zero-parameter tools.
        for (let at = toolCallParts.length - 1; at >= 0; at -= 1) {
          const part = toolCallParts[at] as PositionedToolCallPart;
          if (
            (!part._superseded &&
              !part._resend_suspect &&
              !(part._announced_only && part._from_fork)) ||
            part.argsText
          )
            continue;
          // Move metadata to the previous call: it can hold Gemini's replay-required thought signature.
          const previous = toolCallParts[at - 1] as
            | PositionedToolCallPart
            | undefined;
          if (part.extra_content !== undefined && previous) {
            previous.extra_content = {
              ...(previous.extra_content ?? {}),
              ...part.extra_content,
            };
          }
          toolCallParts.splice(at, 1);
          releaseStreamedCard(part.toolCallId);
          changed = true;
        }
        // Drop nameless calls here too: the backend does so before reserving ids.
        for (let at = toolCallParts.length - 1; at >= 0; at -= 1) {
          const part = toolCallParts[at] as PositionedToolCallPart;
          if (part.toolName || part._delta_index === undefined) continue;
          toolCallParts.splice(at, 1);
          releaseStreamedCard(part.toolCallId);
          changed = true;
        }
        for (const [partId, waiting] of pendingExtraByPartId) {
          const at = toolCallParts.findIndex((part) => part.toolCallId === partId);
          if (at === -1) continue;
          const part = toolCallParts[at] as PositionedToolCallPart;
          toolCallParts[at] = {
            ...part,
            extra_content: {
              ...(isPlainRecord(part.extra_content) ? part.extra_content : {}),
              ...waiting,
            },
          };
          changed = true;
        }
        pendingExtraByPartId.clear();
        if (changed) renumberMintedCards();
        openTailIds.clear();
        // Next round restarts at index 0; drop _delta_index so names do not merge.
        for (let at = 0; at < toolCallParts.length; at += 1) {
          const part = toolCallParts[at] as PositionedToolCallPart;
          if (part._delta_index === undefined) continue;
          const closed = { ...part };
          delete closed._delta_index;
          toolCallParts[at] = closed;
        }
        return changed;
      };
      const scanArgsText = (partId: string, text: string) => {
        let scan = boundaryScans.get(partId);
        if (!scan) {
          scan = createBoundaryScan();
          boundaryScans.set(partId, scan);
        }
        return scan.feed(text);
      };
      const mintStreamedCardId = (deltaIndex: number | undefined): string =>
        mintStreamedToolCallId(toolCallParts, deltaIndex, reservedToolCallIds);
      const paintStreamedCard = (partId: string): void => {
        reservedToolCallIds.add(partId);
        bindStreamedToolCallCard(toolPartIdByBackendId, partId);
      };
      const liveArgsTextById = new Map<string, string>();
      const unparsedLiveArgs = new Set<string>();
      const releaseStreamedCard = (partId: string): void => {
        reservedToolCallIds.delete(partId);
        toolPartIdByBackendId.delete(partId);
        for (const [backendId, mapped] of [...toolPartIdByBackendId]) {
          if (mapped !== partId) continue;
          toolPartIdByBackendId.delete(backendId);
          reservedToolCallIds.delete(backendId);
          providerSentToolCallIds.delete(backendId);
        }
        boundaryScans.delete(partId);
        openTailIds.delete(partId);
        liveArgsTextById.delete(partId);
        unparsedLiveArgs.delete(partId);
        pendingExtraByPartId.delete(partId);
      };
      // Renumber in the backend's walk order, or tool_start reaches the wrong card.
      const renameStreamedCard = (from: string, to: string): void => {
        reservedToolCallIds.delete(from);
        toolPartIdByBackendId.delete(from);
        const scan = boundaryScans.get(from);
        if (scan) boundaryScans.set(to, scan);
        boundaryScans.delete(from);
        if (openTailIds.delete(from)) openTailIds.add(to);
        const live = liveArgsTextById.get(from);
        if (live !== undefined) liveArgsTextById.set(to, live);
        liveArgsTextById.delete(from);
        if (unparsedLiveArgs.delete(from)) unparsedLiveArgs.add(to);
        const pending = pendingExtraByPartId.get(from);
        if (pending) pendingExtraByPartId.set(to, pending);
        pendingExtraByPartId.delete(from);
        const at = codexRoundToolCallIds.indexOf(from);
        if (at !== -1) codexRoundToolCallIds[at] = to;
        paintStreamedCard(to);
      };
      const renumberMintedCards = (claimed?: string): void => {
        const minted = toolCallParts.filter(
          (part) =>
            !providerSentToolCallIds.has(part.toolCallId) &&
            // This round's cards only: the backend never renumbers earlier ones.
            (part as PositionedToolCallPart)._delta_index !== undefined,
        ) as PositionedToolCallPart[];
        const carried = minted.map((part) => ({
          part,
          from: part.toolCallId,
          scan: boundaryScans.get(part.toolCallId),
          live: liveArgsTextById.get(part.toolCallId),
          unparsed: unparsedLiveArgs.has(part.toolCallId),
          openTail: openTailIds.has(part.toolCallId),
          pending: pendingExtraByPartId.get(part.toolCallId),
        }));
        for (const held of carried) {
          reservedToolCallIds.delete(held.from);
          toolPartIdByBackendId.delete(held.from);
          boundaryScans.delete(held.from);
          liveArgsTextById.delete(held.from);
          unparsedLiveArgs.delete(held.from);
          openTailIds.delete(held.from);
          pendingExtraByPartId.delete(held.from);
          // Clear before minting: a stale held id makes the mint skip a number.
          const at = toolCallParts.indexOf(held.part);
          if (at !== -1) toolCallParts[at] = { ...held.part, toolCallId: "" };
        }
        // Reserve only after the above loop frees every minted id.
        if (claimed !== undefined) reservedToolCallIds.add(claimed);
        for (const held of carried) {
          const to = mintStreamedCardId(held.part._delta_index);
          paintStreamedCard(to);
          if (held.scan) boundaryScans.set(to, held.scan);
          if (held.live !== undefined) liveArgsTextById.set(to, held.live);
          if (held.unparsed) unparsedLiveArgs.add(to);
          if (held.openTail) openTailIds.add(to);
          if (held.pending) pendingExtraByPartId.set(to, held.pending);
          const at = codexRoundToolCallIds.indexOf(held.from);
          if (at !== -1) codexRoundToolCallIds[at] = to;
          const index = toolCallParts.findIndex((part) => part.toolCallId === "");
          if (index !== -1) {
            toolCallParts[index] = { ...held.part, toolCallId: to };
          }
        }
      };
      const bornSplitToolCalls = (
        extraSegments: string[],
        toolName: string,
        deltaIndex: number | undefined,
        extraContent: unknown,
      ): PositionedToolCallPart[] =>
        extraSegments.map((segment, n) => {
          const isLast = n === extraSegments.length - 1;
          let segmentArgs: ToolCallMessagePart["args"] = {};
          try {
            segmentArgs = JSON.parse(segment) as ToolCallMessagePart["args"];
          } catch {
            segmentArgs = { _raw: segment } as ToolCallMessagePart["args"];
          }
          const bornId = mintStreamedCardId(deltaIndex);
          paintStreamedCard(bornId);
          if (!codexRoundToolCallIds.includes(bornId)) {
            codexRoundToolCallIds.push(bornId);
          }
          return {
            type: "tool-call" as const,
            toolCallId: bornId,
            toolName,
            argsText: segment,
            args: segmentArgs,
            textCursor: cumulativeText.length,
            ...(isLast && extraContent !== undefined
              ? { extra_content: extraContent }
              : {}),
            ...(isLast ? {} : { _has_stable_id: true }),
            ...(deltaIndex !== undefined ? { _delta_index: deltaIndex } : {}),
          };
        });
      // Backend tool ids restart every response, so mint run-unique part ids.
      const toolPartIdByBackendId = new Map<string, string>();
      const resolveToolPartId = (backendToolCallId: string): string =>
        resolveToolCallPartId(
          toolPartIdByBackendId,
          backendToolCallId,
          toolConfirmationIdsByBackendId.get(backendToolCallId),
          toolCallParts[toolCallParts.length - 1]?.toolCallId ?? "",
          () => `${backendToolCallId}:${crypto.randomUUID()}`,
        );
      let legacyGeminiTextSignature: string | undefined;
      const geminiThoughtParts: PositionedGeminiThoughtReplayPart[] =
        geminiContinuationReplayTurns
          ? []
          : (continuation?.thoughtParts?.map((part) => ({
              ...part,
              afterToolCalls: 0,
            })) ?? []);
      const geminiAnswerParts: PositionedGeminiAnswerReplayPart[] =
        geminiContinuationReplayTurns
          ? []
          : (continuation?.answerParts?.map((part) => ({
              ...part,
              afterToolCalls: 0,
            })) ?? []);
      let spokenReplyPart: { type: "text"; text: string } | null = null;
      let replyReader: string | null = null;
      let livePreviewBuild = false;
      let nextLiveArgsParseAt = 0;
      let unparsedLiveArgsChars = 0;
      // A skipped parse must hold the publish gate, or a pause leaves the preview stale.
      let deferLiveArgsParse = (): void => {};
      const parseLiveToolArgsFor = (id: string): void => {
        unparsedLiveArgs.delete(id);
        const accum = liveArgsTextById.get(id);
        const idx = toolCallParts.findIndex((p) => p.toolCallId === id);
        const partial = accum === undefined ? null : parseLiveToolArgs(accum);
        if (partial && idx !== -1) {
          toolCallParts[idx] = {
            ...toolCallParts[idx],
            args: partial.args as ToolCallMessagePart["args"],
            argsText: partial.argsText,
          } as PositionedToolCallPart;
        }
      };
      const flushLiveToolArgs = (): void => {
        if (unparsedLiveArgs.size === 0) return;
        const startedAt = performance.now();
        if (
          livePreviewBuild &&
          startedAt < nextLiveArgsParseAt &&
          unparsedLiveArgsChars < MAX_HELD_CHARS
        ) {
          deferLiveArgsParse();
          return;
        }
        for (const id of [...unparsedLiveArgs]) parseLiveToolArgsFor(id);
        unparsedLiveArgsChars = 0;
        const finishedAt = performance.now();
        nextLiveArgsParseAt = finishedAt + 4 * (finishedAt - startedAt);
      };
      const buildAssistantContent = (rawText: string) => {
        flushLiveToolArgs();
        const positionedTools = toolCallParts
          .map((part, index) => {
            const cursor = (part as PositionedToolCallPart).textCursor;
            return {
              part,
              index,
              cursor:
                typeof cursor === "number" && Number.isFinite(cursor)
                  ? Math.min(Math.max(cursor, 0), rawText.length)
                  : 0,
            };
          })
          .sort((a, b) => a.cursor - b.cursor || a.index - b.index);

        const boundaries: number[] = [];
        for (const positioned of positionedTools) {
          if (boundaries[boundaries.length - 1] !== positioned.cursor) {
            boundaries.push(positioned.cursor);
          }
        }
        const runs = segmentedText.runs(rawText, boundaries);

        const assembled: Array<
          ReturnType<typeof parseAssistantContent>[number] | ToolCallMessagePart
        > = [...carriedContent];
        let toolIndex = 0;

        for (let index = 0; index < boundaries.length; index += 1) {
          assembled.push(...runs[index]);
          const cursor = boundaries[index];
          while (
            toolIndex < positionedTools.length &&
            positionedTools[toolIndex].cursor === cursor
          ) {
            assembled.push(positionedTools[toolIndex].part);
            toolIndex += 1;
          }
        }
        assembled.push(...runs[boundaries.length]);
        if (spokenReplyPart) assembled.push(spokenReplyPart);

        pinGeminiThoughtReplayParts(assembled, geminiThoughtParts);
        pinGeminiAnswerReplayParts(assembled, geminiAnswerParts);
        return pinGeminiTextThoughtSignature(
          assembled,
          geminiAnswerParts.length > 0
            ? undefined
            : legacyGeminiTextSignature,
        );
      };

      const {
        supportsReasoning,
        reasoningEnabled,
        reasoningAlwaysOn,
        reasoningStyle,
        reasoningEffort,
        reasoningEffortLevels,
        reasoningEffortDefault,
      } = runtime;
      const externalReasoningEnabled =
        !externalReasoningCaps.supportsReasoningOff ? true : reasoningEnabled;
      type RequestReasoningEffort = Extract<
        NonNullable<OpenAIChatCompletionsRequest["reasoning_effort"]>,
        "none" | "minimal" | "low" | "medium" | "high" | "max" | "xhigh"
      >;
      type ReasoningRequestFields = Pick<
        OpenAIChatCompletionsRequest,
        "enable_thinking" | "reasoning_effort" | "thinking"
      >;
      const fallbackExternalEffort = (externalReasoningCaps
        .reasoningEffortLevels[0] ?? "low") as RequestReasoningEffort;
      const selectedExternalEffort: RequestReasoningEffort =
        clampReasoningEffortToLevels(
          reasoningEffort,
          externalReasoningCaps.reasoningEffortLevels,
          externalReasoningCaps.fallbackEffort,
        ) as RequestReasoningEffort;
      const localReasoningEffort = clampReasoningEffortToLevels(
        reasoningEffort,
        reasoningEffortLevels,
        reasoningEffortDefault,
      );
      const externalReasoningFields: ReasoningRequestFields =
        !externalReasoningCaps.supportsReasoning
          ? {}
          : externalProvider?.providerType === "custom" &&
              externalProvider.apiType !== "responses"
            ? customReasoningRequestFields(
                externalProvider.reasoningConfig,
                externalReasoningEnabled,
                selectedExternalEffort,
              )
            : externalReasoningCaps.reasoningStyle === "reasoning_effort"
              ? externalReasoningEnabled
                ? { reasoning_effort: selectedExternalEffort }
                : externalReasoningCaps.supportsReasoningOff
                  ? { reasoning_effort: "none" }
                  : { reasoning_effort: fallbackExternalEffort }
              : {
                  thinking: {
                    type: externalReasoningEnabled ? "enabled" : "disabled",
                  },
                };
      const localReasoningFields: ReasoningRequestFields = supportsReasoning
        ? reasoningStyle === "enable_thinking_effort"
          ?
            reasoningEnabled
            ? { enable_thinking: true, reasoning_effort: localReasoningEffort }
            : { enable_thinking: false }
          : reasoningStyle === "reasoning_effort"
            ? reasoningIsOn(runtime)
              ? { reasoning_effort: localReasoningEffort }
              : {}
            : { thinking: { type: reasoningEnabled ? "enabled" : "disabled" } }
        : {};
      const contextReasoningKey = isExternalRequest
        ? undefined
        : contextUsageReasoningKey({
            ...localReasoningFields,
            ...localPreserveThinkingField(runtime),
          });
      // Must precede the continuation yield, saved as is on abort during load.
      setParseThink(
        isExternalRequest
          ? requestParsesThinkTags({
              ...externalReasoningFields,
              provider_type: externalProvider?.providerType,
              external_model: externalSelection?.modelId,
            })
          : reasoningAlwaysOn ||
              Boolean(resumedThought) ||
              requestParsesThinkTags(localReasoningFields),
      );
      // Yielded before the request starts: an abort during load skips the partial-content yield below.
      if (continuation) {
        yield {
          content: buildAssistantContent(cumulativeText),
          metadata: { custom: liveCustom() },
        };
      }

      const parseToolProvenance = (
        value: unknown,
      ): ToolCallProvenance | undefined => {
        if (!value || typeof value !== "object" || Array.isArray(value)) {
          return undefined;
        }
        return { ...(value as Record<string, unknown>) } as ToolCallProvenance;
      };
      const mergeToolProvenance = (
        existing: ToolCallProvenance | undefined,
        incoming: ToolCallProvenance | undefined,
      ): ToolCallProvenance | undefined => {
        if (!incoming) return existing;
        if (!existing) return incoming;
        const merged: ToolCallProvenance = { ...existing, ...incoming };
        for (const key of [
          "healed",
          "forced",
          "provisional",
          "duplicate",
        ] as const) {
          if (existing[key] === true || incoming[key] === true) {
            merged[key] = true;
          }
        }
        return merged;
      };
      const closeReasoningContent = () => {
        if (reasoningContentOpen) {
          appendCumulative("</think>");
          reasoningContentOpen = false;
        }
        reasoningDurationTracker.finishGroup();
      };
      const documentCitationParts: Array<{
        type: "source";
        sourceType: "url";
        id: string;
        url: string;
        title: string;
        metadata?: { description: string };
      }> = [];
      let anthropicRefusalSeen = false;
      const serverTimingState = createStreamTimingState<ServerUsage, ServerTimings>();
      // A first turn gets its thread id mid-run: gate on that adopted key and this run's model.
      const publishContextUsage = (
        reported: NonNullable<
          ReturnType<typeof useChatRuntimeStore.getState>["contextUsage"]
        >,
      ) => {
        const usage = {
          ...reported,
          modelId: params.checkpoint,
          ...(contextReasoningKey ? { reasoningKey: contextReasoningKey } : {}),
        };
        const usageKey = liveThreadKey(serverCancel);
        const usageThreadKey = usageKey === "__default" ? null : usageKey;
        const store = useChatRuntimeStore.getState();
        // File it under this run's own thread even when the gate blocks the visible write, so
        // switching back re-applies it.
        if (usageThreadKey !== null) {
          store.setThreadContextUsage(usageThreadKey, usage);
        }
        store.settleLiveGeneration(usageKey);
        if (
          store.activeThreadId === (usageThreadKey ?? activeThreadIdAtRunStart) &&
          store.params.checkpoint === params.checkpoint
        ) {
          store.setContextUsage(usage);
        }
      };
      let windowCount: number | null = null;
      passSoFar = () => {
        const now = Date.now();
        return {
          totalStreamTime: now - streamStartTime,
          totalChunks,
          toolCallCount: toolCallParts.length,
          ...(windowCount !== null
            ? { tokenCount: windowCount }
            : cumulativeText.length > continuationPartial.length
              ? { tokenCount: Math.max(1, Math.round((cumulativeText.length - continuationPartial.length) / 4)) }
              : {}),
          ...(firstTokenTime !== undefined ? { firstTokenTime } : {}),
          startedAt: streamStartTime,
          durationMs: now - streamStartTime,
          ...(serverTimingState.liveServerTimings
            ? { serverTimings: { ...serverTimingState.liveServerTimings } as unknown as Record<string, number> }
            : {}),
        };
      };

      // Colab-style proxies can swallow fetch aborts: also POST the cancel.
      const onAbortCancel = () => {
        // detach=true means unmount; only explicit Stop cancels the backend run.
        if ((runSignal.reason as { detach?: boolean } | undefined)?.detach) {
          return;
        }
        generationStopRequested = true;
        incompleteReason = "cancelled";
        noteStoppedByUser(unstable_assistantMessageId);
        const { toolConfirmations } = useChatRuntimeStore.getState();
        for (const { toolCallId, toolApprovalId } of toolCallParts) {
          if (toolConfirmations[toolCallId]) noteUnansweredApproval(toolApprovalId);
        }
        if (
          isExternalModelId(createImageGenerator) &&
          toolCallParts.some((part) => PICTURE_CHAT_TOOLS.has(part.toolName) && part.result === undefined)
        ) {
          const temporary = !!resolvedThreadId && isThreadIncognito(resolvedThreadId);
          void import("@/features/images/connection-run")
            .then(async ({ chatStillOrderedNotice, ORDERED_NOTICE }) => {
              const notice = await chatStillOrderedNotice(temporary);
              if (notice) toast.info(notice, ORDERED_NOTICE);
            })
            .catch(() => {});
        }
        const stopPlan = chatGenerationStopPlan(
          generationDecision,
          generationRunId,
        );
        if (stopPlan.cancelRunId) {
          void cancelChatGenerationRun(stopPlan.cancelRunId).catch(() => {});
        }
        if (!stopPlan.postLegacyCancel) return;
        const body: Record<string, string> = { cancel_id: cancelId };
        if (sandboxSessionId) body.session_id = sandboxSessionId;
        // Not authFetch: its 401 redirect kicks the user out mid-stop.
        const token = getAuthToken();
        // apiUrl: in Tauri the webview origin is not the backend.
        void fetch(apiUrl("/api/inference/cancel"), {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...(token ? { Authorization: `Bearer ${token}` } : {}),
          },
          body: JSON.stringify(body),
          keepalive: true,
        }).catch(() => {});
      };

      runtime.registerThreadServerCancel(threadKey, serverCancel);
      const recoveryState = useChatRuntimeStore.getState();
      const minPRecoveryGuard =
        externalProvider?.providerType === "vllm" &&
        recoveryState.activeThreadId === (resolvedThreadId ?? null) &&
        recoveryState.params.checkpoint === params.checkpoint &&
        recoveryState.params.minP === params.minP &&
        recoveryState.params.minPMode === params.minPMode
        ? createMinPRecoveryGuard(
            () => {
              const state = useChatRuntimeStore.getState();
              const connections = useExternalProvidersStore.getState();
              return [
                state.activeThreadId,
                state.params,
                connections.providers,
              ];
            },
            (check) => {
              const stopSettings = useChatRuntimeStore.subscribe(check);
              const stopConnections = useExternalProvidersStore.subscribe(check);
              return () => {
                stopSettings();
                stopConnections();
              };
            },
          )
        : null;
      let keepMinPRecovery = false;
      try {
        if (runSignal.aborted) {
          onAbortCancel();
        } else {
          runSignal.addEventListener("abort", onAbortCancel, { once: true });
        }

        const buildResponseDetails = (
          finishedAt: number,
        ): ResponseDetailsMetadata => ({
          modelId: params.checkpoint,
          modelLabel:
            (isExternalRequest || responseModelId !== params.checkpoint
              ? connectionModelLabel(externalProvider?.providerType, responseModelId)
              : selectedModelSummary?.name || responseModelId) ||
            params.checkpoint ||
            "Unknown model",
          responseModelId:
            responseModelId || externalSelection?.modelId || params.checkpoint,
          ...(externalProvider?.id ? { providerId: externalProvider.id } : {}),
          providerName:
            externalProvider?.name ??
            (isExternalRequest ? "External provider" : "Local model"),
          providerType: externalProvider?.providerType ?? "local",
          startedAt: priorTiming?.startedAt ?? streamStartTime,
          finishedAt,
          durationMs:
            (priorTiming ? (priorTiming.durationMs ?? priorTiming.totalStreamTime) : 0) +
            finishedAt -
            streamStartTime,
          ...(sandboxSessionId ? { sessionId: sandboxSessionId } : {}),
          ...(projectFolder === undefined ? {} : { folder: projectFolder }),
          cancelId,
          toolCalls: Array.from(
            new Set(
              toolCallParts
                .map((part) => part.toolName)
                .filter(
                  (toolName): toolName is string =>
                    typeof toolName === "string" && toolName.length > 0,
                ),
            ),
          ),
          tools: {
            search:
              webSearchEnabledForThisTurn ||
              (!isExternalRequest && supportsTools && toolsEnabled),
            fetch: webFetchEnabledForThisTurn,
            code:
              hostedCodeToolsForThisTurn.length > 0 ||
              (supportsStudioToolsForThisTurn &&
                studioLocalCodeTools.length > 0),
            images:
              imageGenerationEnabledForThisTurn || localMediaTools.length > 0,
            mcp: supportsStudioToolsForThisTurn && mcpEnabledForChat,
            docs:
              supportsStudioToolsForThisTurn &&
              (ragEnabled || projectRagEnabled),
            artifacts: false,
            confirmToolCalls,
            bypassPermissions,
            permissionMode,
          },
        });
        const externalCapabilities = getProviderCapabilities(
          externalProvider?.providerType,
          externalProvider?.apiType,
          externalSelection?.modelId,
          externalProvider?.baseUrl,
        );
        const buildRequestPayload = async (
          forceRefreshPublicKey = false,
        ): Promise<OpenAIChatCompletionsRequest> => {
          const skillTools = skillToolNames(
            // include every user turn because follow-ups still need skills mentioned earlier.
            supportsStudioToolsForThisTurn
              ? await skillsForTools(
                  await resolveProjectId(resolvedThreadId, readThreadRecord),
                  outboundMessages,
                )
              : [],
            codeToolsEnabled,
            userTexts(outboundMessages),
            toolsEnabled || mcpEnabledForChat || ragEnabled || projectRagEnabled,
          );
          if (externalSelection && externalProvider) {
            let openaiCodeExecContainerId: string | null = null;
            let anthropicCodeExecContainerId: string | null = null;
            if (codeExecEnabledForThisTurn && resolvedThreadId) {
              try {
                const thread = await getStoredChatThread(resolvedThreadId);
                openaiCodeExecContainerId =
                  thread?.openaiCodeExecContainerId ?? null;
                anthropicCodeExecContainerId =
                  thread?.anthropicCodeExecContainerId ?? null;
              } catch {
                openaiCodeExecContainerId = null;
                anthropicCodeExecContainerId = null;
              }
              let activeContainerIds: Set<string> | null = null;
              if (externalProvider.providerType === "openai") {
                try {
                  const list = await listOpenAIContainers({
                    providerId: externalProvider.id,

                    apiKey: externalApiKey,
                    baseUrl: externalProvider.baseUrl || null,
                  });
                  activeContainerIds = new Set(list.map((c) => c.id));
                } catch {
                  activeContainerIds = null;
                }
                if (
                  activeContainerIds &&
                  openaiCodeExecContainerId &&
                  !activeContainerIds.has(openaiCodeExecContainerId)
                ) {
                  void updateStoredChatThreadEventually(resolvedThreadId, {
                    openaiCodeExecContainerId: null,
                  }).catch(() => {});
                  openaiCodeExecContainerId = null;
                }
              }
              if (
                !openaiCodeExecContainerId &&
                externalProvider.providerType === "openai"
              ) {
                try {
                  const others = await listStoredChatThreads({
                    includeArchived: true,
                  });
                  for (const t of others) {
                    if (t.id === resolvedThreadId) continue;
                    if (!t.openaiCodeExecContainerId) continue;
                    if (
                      activeContainerIds &&
                      !activeContainerIds.has(t.openaiCodeExecContainerId)
                    ) {
                      void updateStoredChatThreadEventually(t.id, {
                        openaiCodeExecContainerId: null,
                      }).catch(() => {});
                      continue;
                    }
                    openaiCodeExecContainerId = t.openaiCodeExecContainerId;
                    void updateStoredChatThreadEventually(resolvedThreadId, {
                      openaiCodeExecContainerId,
                    }).catch(() => {});
                    break;
                  }
                } catch {
                  /* fall through to lazy-create below */
                }
              }
              if (
                !openaiCodeExecContainerId &&
                externalProvider.providerType === "openai"
              ) {
                const ttl = externalProvider.openaiContainerTtlMinutes;
                const ttlToUse = typeof ttl === "number" && ttl >= 1 ? ttl : 20;
                try {
                  const created = await createOpenAIContainer(
                    {
                      providerId: externalProvider.id,

                      apiKey: externalApiKey,
                      baseUrl: externalProvider.baseUrl || null,
                    },
                    {
                      name: pickFriendlyContainerName(),
                      ttlMinutes: ttlToUse,
                    },
                  );
                  openaiCodeExecContainerId = created.id;
                  void updateStoredChatThreadEventually(resolvedThreadId, {
                    openaiCodeExecContainerId: created.id,
                  }).catch(() => {});
                } catch {
                  openaiCodeExecContainerId = null;
                }
              }
            }
            const externalMaxTokens = externalReplyLimit();
            return {
              model: externalSelection.modelId,
              messages: outboundMessages,
              // Unmarked Studio tool calls read as a client contract, hiding search_conversation (#21920).
              ...studioToolHistoryRequestFieldsAfterReplay(
                survivingMessages as unknown as ToolHistoryMessage[],
              ),
              ...(providerSupportsPreserveThinking(
                externalProvider?.providerType,
                externalSelection.modelId,
                externalProvider,
              )
                ? { preserve_thinking: runtime.preserveThinking }
                : {}),
              ...(externalProvider?.providerType === REMOTE_UNSLOTH_PROVIDER_TYPE
                ? { cancel_id: cancelId }
                : {}),
              stream: true,
              stream_options: { include_usage: true },
              video_base64: findLatestUserVideoBase64(currentTurnMessages),
              ...(resumesText ? { continue_final_message: true } : {}),
              ...(externalCapabilities?.temperature !== false
                ? { temperature: limitSamplingTemperature(params.temperature, externalCapabilities) }
                : {}),
              ...(externalCapabilities?.topP !== false && params.topP < 1
                ? { top_p: params.topP }
                : {}),
              ...(externalMaxTokens == null ? {} : { max_tokens: externalMaxTokens }),

              ...(externalCapabilities?.topK ? { top_k: params.topK } : {}),
              ...(externalCapabilities?.minP
                ? minPSamplingPayload(externalProvider?.providerType, params)
                : {}),
              ...(externalCapabilities?.repetitionPenalty
                ? { repetition_penalty: params.repetitionPenalty }
                : {}),
              ...(externalCapabilities?.presencePenalty
                ? { presence_penalty: params.presencePenalty }
                : {}),
              // Not codeToolsEnabled: hosted code 400s on this body's permission_mode.
              ...(supportsStudioToolsForThisTurn &&
              (toolsEnabled ||
                studioLocalCodeTools.length > 0 ||
                mcpEnabledForChat ||
                ragEnabled ||
                projectRagEnabled ||
                skillTools.length > 0 ||
                stepwiseTools ||
                localMediaTools.length > 0 ||
                // Armed research needs enable_tools, or deep_research is never appended.
                deepResearchArmed)
                ? {
                    enable_tools: true,
                    enabled_tools: [
                      ...(ragEnabled || projectRagEnabled
                        ? ["search_knowledge_base"]
                        : []),
                      ...(toolsEnabled ? ["web_search"] : []),
                      ...skillTools,
                      ...studioLocalCodeTools,
                      ...browserTools,
                      ...computerTools,
                      ...localMediaTools,
                      ...taskListTools(studioLocalCodeTools.length > 0 || browserTools.length > 0),
                      // Hosted tools with no local stand-in are dropped unless listed.
                      ...(imageGenerationEnabledForThisTurn
                        ? ["image_generation"]
                        : []),
                      ...(webFetchEnabledForThisTurn ? ["web_fetch"] : []),
                      ...hostedCodeToolsForThisTurn,
                      ...askUserTool(!options.pairId),
                      ...(options.pairId ? [] : connectAppTool(studioLocalCodeTools.length > 0 || toolsEnabled || mcpEnabledForChat)),
                    ],
                    mcp_enabled: mcpEnabledForChat,
                    ...mcpServerScope(resolvedThreadId, runtime.mcpChatServerIds, createImageServerId, mcpPillOn),
                    permission_mode: permissionMode,
                    sandbox_level: runtime.sandboxLevel,
                    ...(permissionMode === "auto" || permissionMode === "off"
                      ? {}
                      : { confirm_tool_calls: permissionMode === "ask" }),
                    bypass_permissions: bypassPermissions,
                    max_tool_calls_per_message: runtime.maxToolCallsPerMessage,
                    tool_call_timeout:
                      runtime.toolCallTimeout >= 9999
                        ? 9999
                        : runtime.toolCallTimeout * 60,
                    background_tool_calls: offersBackgroundTasks(resolvedThreadId),
                    ...noQuestionsField(messages, !!queuedRunSettings, !options.pairId),
                    auto_heal_tool_calls: runtime.autoHealToolCalls,
                    // Except browser/computer use, send false, not omitted: launchers default UNSLOTH_TOOL_CALL_NUDGE to 1 (#9686).
                    nudge_tool_calls: stepwiseTools ? runtime.nudgeToolCalls : false,
                    deduplicate_tool_calls: runtime.deduplicateToolCalls,
                    // Required: enabled_tools ["web_search"] alone looks like older bundles' hosted search.
                    run_tools_locally: true,
                    ...(sandboxSessionId
                      ? { session_id: sandboxSessionId }
                      : {}),
                    ...userMessageIdField,
                    ...(sandboxAttachments.length > 0
                      ? { sandbox_attachments: sandboxAttachments }
                      : {}),
                    ...(ragEnabled || projectRagEnabled
                      ? {
                          rag_scope: {
                            ...(ragEnabled && ragSource.type === "kb"
                              ? kbRagScope(ragSource)
                              : ragEnabled && resolvedThreadId
                                ? { thread_id: resolvedThreadId, main_thread_id: mainThreadId }
                                : {}),
                            ...(projectRagEnabled && ragProjectId
                              ? { project_id: ragProjectId }
                              : {}),
                            default_top_k: ragTopK,
                            mode: ragMode,
                            autoinject: resolveAutoInject(
                              ragAutoInject,
                              params.checkpoint,
                            ),
                            autoinject_min_score: ragAutoInjectMinScore,
                            ...(ragAutoInject === "off"
                              ? { whole_doc: false }
                              : {}),
                            context_length: ragScopeContextLength({
                              isExternalRequest,
                              loadedContextLength: runtime.loadedContextLength,
                              maxSeqLength: params.maxSeqLength,
                            }),
                          },
                        }
                      : {}),
                  }
                : webSearchEnabledForThisTurn ||
                    webFetchEnabledForThisTurn ||
                    codeExecEnabledForThisTurn ||
                    imageGenerationEnabledForThisTurn
                  ? {
                      enable_tools: true,
                      enabled_tools: [
                        ...(webSearchEnabledForThisTurn ? ["web_search"] : []),
                        ...(webFetchEnabledForThisTurn ? ["web_fetch"] : []),
                        ...(codeExecEnabledForThisTurn
                          ? ["code_execution"]
                          : []),
                        ...(imageGenerationEnabledForThisTurn
                          ? ["image_generation"]
                          : []),
                      ],
                    }
                  // Explicit false: omission enables server tools, billing provider tools.
                  :
                    { enable_tools: false }),
              ...(deepResearchArmed ? { deep_research_armed: true } : {}),
              ...(await buildExternalRoutingFields(
                {
                  provider: externalProvider,
                  modelId: externalModelId,
                  apiKey: externalApiKey,
                },
                { forceRefreshPublicKey },
              )),
              ...apiCompactionRequestFields({
                autoCompactEnabled: runtime.autoCompactEnabled,
                contextLength: resolveModelCatalogEntry(
                  externalProvider.providerType,
                  externalModelId,
                )?.contextLength,
                compactionMode: externalProvider.compactionMode,
                autoCompactTokens: externalProvider.autoCompactTokens,
                autoCompactPercent: effectiveAutoCompactPercent(
                  chatAutoCompactPercent(runtime, resolvedThreadId),
                  modelAutoCompactPercent(runtime, runtime.params.checkpoint),
                  autoCompactPercentForModel(externalProvider, externalModelId),
                  runtime.autoCompactPercent,
                ),
                compactNow,
              }),
              ...(resolvedThreadId ? { thread_id: resolvedThreadId } : {}),
              ...(openaiCodeExecContainerId
                ? {
                    openai_code_exec_container_id: openaiCodeExecContainerId,
                  }
                : {}),
              ...(anthropicCodeExecContainerId
                ? {
                    anthropic_code_exec_container_id:
                      anthropicCodeExecContainerId,
                  }
                : {}),
              ...(supportsProviderPromptCaching(externalProvider.providerType)
                ? {
                    enable_prompt_caching:
                      externalProvider.enablePromptCaching ?? true,
                  }
                : {}),
              ...(supportsProviderPromptCacheTtl(
                externalProvider.providerType,
              ) &&
              (externalProvider.enablePromptCaching ?? true) &&
              isPromptCacheTtl(externalProvider.promptCacheTtl)
                ? { prompt_cache_ttl: externalProvider.promptCacheTtl }
                : {}),
              ...((externalProvider.providerType === "openai_codex"
                ? runtime.codexFastMode
                : params.fastMode) &&
              providerSupportsFastMode(
                externalProvider.providerType,
                externalSelection.modelId,
              )
                ? { fast_mode: true }
                : {}),
              ...externalReasoningFields,
            };
          }

          const turnAudioBase64 = findLatestUserAudioBase64(
            currentTurnMessages,
            !queuedRunSettings && !continuation,
          );
          return {
            model:
              speakerServedModel ??
              servedCheckpoint(
                useChatRuntimeStore.getState().loadedModels,
                params.checkpoint,
                runtime.activeGgufVariant,
              ),
            messages: outboundMessages,
            stream: true,
            ...(resumesText ? { continue_final_message: true } : {}),
            ...studioToolHistoryRequestFieldsAfterReplay(
              survivingMessages as unknown as ToolHistoryMessage[],
            ),
            stream_options: { include_usage: true },
            ...ggufCompactionRequestFields({
              isGguf: isGgufForCompaction,
              isMlx: isMlxForCompaction,
              isManagedEngine: isManagedEngineForCompaction,
              isNpu: isNpuForCompaction,
              isTransformers: isTransformersForCompaction,
              autoCompactEnabled: runtime.autoCompactEnabled,
              rolling: characterRun != null,
              compactNow,
              percent: localAutoCompactPercent(runtime, resolvedThreadId),
            }),
            ...localSamplingFields(params),
            max_tokens: params.maxTokens,
            ...(params.seed == null ||
            !modelReadsSamplingSeed(activeModel, runtime.loadedEngine)
              ? {}
              : { seed: params.seed }),
            // Turn-scoped: a stale screenshot made the backend refuse later text turns' durable runs.
            image_base64: findLatestUserImageBase64(currentTurnMessages),
            audio_base64: turnAudioBase64,
            extra_audio_base64:
              findLatestUserExtraAudioBase64(currentTurnMessages),
            video_base64: findLatestUserVideoBase64(currentTurnMessages),
            cancel_id: cancelId,
            ...(sandboxSessionId ? { session_id: sandboxSessionId } : {}),
            ...(sandboxAttachments.length > 0
              ? { sandbox_attachments: sandboxAttachments }
              : {}),
            ...(resolvedThreadId ? { thread_id: resolvedThreadId } : {}),
            ...userMessageIdField,
            ...(useAdapter === undefined ? {} : { use_adapter: useAdapter }),
            ...localReasoningFields,
            ...localPreserveThinkingField(runtime),
            // Sent for every local chat, since `unsloth run --enable-tools` can open the tool loop with
            // no pill lit. "auto" OMITS confirm_tool_calls (an explicit true would force a stream and
            // defeat the safe-only exception); "off" omits it too, since an explicit false opts out of
            // its risky-call prompt without an OS sandbox; "ask" sends true, full sends false.
            // sandbox_level "low" runs Python/Terminal on software safeguards only; Full access overrides it.
            permission_mode: permissionMode,
            sandbox_level: runtime.sandboxLevel,
            ...(permissionMode === "auto" || permissionMode === "off"
              ? {}
              : { confirm_tool_calls: permissionMode === "ask" }),
            bypass_permissions: bypassPermissions,
            ...(deepResearchArmed ? { deep_research_armed: true } : {}),
            ...(supportsTools &&
              (toolsEnabled ||
                codeToolsEnabled ||
                mcpEnabledForChat ||
                ragEnabled ||
                projectRagEnabled ||
                skillTools.length > 0 ||
                stepwiseTools ||
                localMediaTools.length > 0 ||
                deepResearchArmed)
              ? {
                  enable_tools: true,
                  enabled_tools: [
                    ...(ragEnabled || projectRagEnabled
                      ? ["search_knowledge_base"]
                      : []),
                    ...(toolsEnabled ? ["web_search"] : []),
                    ...skillTools,
                    ...(codeToolsEnabled
                      ? ["python", "terminal", "edit_file", "view_image"]
                      : []),
                    ...browserTools,
                    ...computerTools,
                    ...localMediaTools,
                    ...taskListTools(codeToolsEnabled || browserTools.length > 0),
                    ...askUserTool(!options.pairId),
                    ...(options.pairId ? [] : connectAppTool(codeToolsEnabled || toolsEnabled || mcpEnabledForChat)),
                  ],
                  mcp_enabled: mcpEnabledForChat,
                  ...mcpServerScope(resolvedThreadId, runtime.mcpChatServerIds, createImageServerId, mcpPillOn),
                  ...(ragEnabled || projectRagEnabled
                    ? {
                        rag_scope: {
                          ...(ragEnabled && ragSource.type === "kb"
                            ? kbRagScope(ragSource)
                            : ragEnabled && resolvedThreadId
                              ? { thread_id: resolvedThreadId, main_thread_id: mainThreadId }
                              : {}),
                          ...(projectRagEnabled && ragProjectId
                            ? { project_id: ragProjectId }
                            : {}),
                          default_top_k: ragTopK,
                          mode: ragMode,
                          autoinject: resolveAutoInject(
                            ragAutoInject,
                            params.checkpoint,
                          ),
                          autoinject_min_score: ragAutoInjectMinScore,

                          ...(ragAutoInject === "off"
                            ? { whole_doc: false }
                            : {}),
                          context_length: ragScopeContextLength({
                            isExternalRequest,
                            loadedContextLength: runtime.loadedContextLength,
                            maxSeqLength: params.maxSeqLength,
                          }),
                        },
                      }
                    : {}),
                  auto_heal_tool_calls: runtime.autoHealToolCalls,
                  nudge_tool_calls: runtime.nudgeToolCalls,
                  deduplicate_tool_calls: runtime.deduplicateToolCalls,
                  max_tool_calls_per_message: runtime.maxToolCallsPerMessage,
                  tool_call_timeout: (() => {
                    const mins = runtime.toolCallTimeout;
                    return mins >= 9999 ? 9999 : mins * 60;
                  })(),
                  background_tool_calls: offersBackgroundTasks(resolvedThreadId),
                  ...noQuestionsField(messages, !!queuedRunSettings, !options.pairId),
                }
              : // Explicit false keeps UI-off tools off; --enable-tools still overrides it
                { enable_tools: false }),
          };
        };

        let retriedWithRefreshedKey = false;
        while (true) {
          try {
            let requestPayload: OpenAIChatCompletionsRequest;
            try {
              requestPayload = await buildRequestPayload(
                retriedWithRefreshedKey,
              );
              if (mcpImage) requestPayload = { ...requestPayload, mcp_image: mcpImage };
              if (createImageGenerator) {
                const { askBeforePaid, generator, generatorBuild } = useCreateImageStore.getState();
                const build = generator === createImageGenerator ? generatorBuild : null;
                requestPayload = withLocalCreateImage(requestPayload, createImageGenerator, askBeforePaid, build);
              } else if (createImageServerId !== null) {
                requestPayload = { ...requestPayload, create_image_server: createImageServerId };
              }
              requestPayload = { ...requestPayload, ...temporaryChatField };
              requestPayload = { ...requestPayload, ...temporaryDraftField };
              // No tool nudge in character, even with --enable-tools: replies often say "I'll".
              if (characterRun && !characterRun.assistant) {
                requestPayload = { ...requestPayload, stop: characterRun.stop, nudge_tool_calls: false };
              }
              if (activeModel?.speaks && requestPayload.audio_base64) {
                if (canSpeakReplyDirectly(requestPayload, activeModel.chatAudio)) {
                  requestPayload = { ...requestPayload, stop: undefined, modalities: ["text", "audio"] };
                } else {
                  replyReader = requestPayload.model;
                }
              }
            } catch (error) {
              clearSelectedImageEditReference();
              throw error;
            }
            clearSelectedImageEditReference();
            requestedMaxTokens = requestPayload.max_tokens;
            servedContextLength = isExternalRequest
              ? externalStopWindow(
                  externalProvider?.providerType,
                  externalProvider?.baseUrl,
                )
              : (runtime.loadedCustomContextLength ??
                runtime.loadedContextLength ??
                (params.maxSeqLength || null));
            await ThreadAutosaveHandle.awaitFirstSave(resolvedThreadId);
            const browserTurn = turnRequiresLegacyStream(requestPayload);
            if (resolvedThreadId && browserTurn) noteBrowserToolsOffered(resolvedThreadId);
            if (generationDecision === "pending") {
              // Keyed on `enabled_tools`, never `requestPayload.tools`: see durable-gate.ts.
              if (
                browserTurn ||
                requestIsNotStored(resolvedThreadId!, requestPayload)
              ) {
                generationDecision = "legacy";
              } else {
                const admission = explicitStopSignal(runSignal);
                const supported = await (
                  chatRunsSupported?.(admission.signal) ??
                  supportsChatGenerationRuns(resolvedThreadId!, admission.signal)
                ).finally(admission.dispose);
                if (!supported) {
                  generationDecision = "legacy";
                } else {
                  generationDecision = "durable";
                  claimLiveGenerationRun(cancelId, resolvedThreadId!, {
                    provisional: true,
                  });
                  try {
                    generationRun = await createChatGenerationRunUntilAbort(
                      {
                        runId: cancelId,
                        threadId: resolvedThreadId!,
                        userMessageId: generationUserMessage!.id,
                        assistantMessageId: unstable_assistantMessageId!,
                        requestPayload,
                        ...(deepResearchArmed
                          ? { researchSettings: await deepResearchRunSettings(
                              runtime, resolvedThreadId!, characterRun, survivingMessages, readThreadRecord,
                            ) }
                          : {}),
                        ...(characterRun ? { assistantRoleplay: characterRun.replyMeta } : {}),
                        ...(claudeParent ? { assistantClaudeParent: claudeParent } : {}),
                        ...tabCloseRunFields(
                          runtime.keepRunningWhenTabClosed,
                        ),
                      },
                      runSignal,
                    );
                  } catch (error) {
                    if (!isLegacyFallbackChatGenerationAdmissionError(error)) {
                      throw error;
                    }
                    if (isRequestNotStoredError(error)) {
                      noteRequestNotStored(resolvedThreadId!, requestPayload);
                    }
                    generationDecision = "legacy";
                    // Release now: a lingering claim would let the cap fire on a checkpoint-only stream.
                    releaseLiveGenerationRun(cancelId);
                  }
                  if (!generationRun) {
                    // Null on Stop race or unparsable 2xx body; a bare return would settle as complete.
                    if (generationDecision === "durable") {
                      if (runSignal.aborted) {
                        throw runSignal.reason ??
                          new DOMException("Aborted", "AbortError");
                      }
                      throw new Error(
                        "The server accepted the request without starting a generation run",
                      );
                    }
                  } else {
                    generationRunId = generationRun.id;
                    claimLiveGenerationRun(generationRunId, resolvedThreadId!);
                    generationStatus = generationRun.status;
                    if (generationStopRequested) {
                      void cancelChatGenerationRun(generationRun.id).catch(
                        () => {},
                      );
                    }
                  }
                }
              }
            }

            const kvCacheHint =
              !isExternalRequest &&
              offersKvCacheHint(
                runtime.loadedIsGguf,
                // What is running: status reports the request, which is null for Auto even after a step to q8_0.
                runtime.loadedEffectiveKvCacheDtype ?? runtime.loadedKvCacheDtype,
              );
            const durableStream = async function* () {
              const lengthCheck = createReasoningOnlyLengthCheck({
                cap: requestPayload.max_tokens ?? null,
                contextLength: servedContextLength,
                local: !isExternalRequest,
                kvCacheHint,
              });
              try {
                for await (const update of followChatGenerationRun(
                  generationRunId!,
                  {
                    initialRun: generationRun!,
                    replayFrom: 0,
                    signal: runSignal,
                  },
                )) {
                  generationRun = update.run;
                  generationStatus = update.run.status;
                  if (update.event) {
                    if (generationChunksWereDropped(generationSeq, update.event.seq)) {
                      savedReply = await getSettledReply(
                        resolvedThreadId!,
                        generationRun.assistantMessageId,
                        runSignal,
                      );
                      if (savedReply) return;
                    }
                    generationSeq = Math.max(generationSeq, update.event.seq);
                    if (update.event.type === "chunk") {
                      const chunk = update.event.payload as OpenAIChatChunk;
                      if (generationChunkCountsTowardTiming(chunk)) {
                        generationChunkCount += 1;
                        if (generationChunkHasSubstantiveDelta(chunk)) {
                          generationFirstChunkAt ??= update.event.createdAt;
                        }
                      }
                      lengthCheck.observe(chunk);
                      yield chunk;
                    }
                  }
                }
              } catch (error) {
                if (!(error instanceof ChatGenerationStalledError)) throw error;
                generationStalled = true;
                notifyPromptQueueRunFailed(resolvedThreadId);
                // Without `incomplete`, assistant-ui deems the partial reply finished.
                incompleteReason = "interrupted";
              }
              if (generationStatus === "failed") {
                throw new ChatGenerationTerminalError(
                  "failed",
                  generationRun?.error ||
                    "The Unsloth backend restarted during generation.",
                );
              }
              if (generationStatus === "cancelled" && !runSignal.aborted) {
                throw new ChatGenerationTerminalError(
                  "cancelled",
                  "Generation was cancelled.",
                );
              }
              if (generationStatus === "completed") {
                lengthCheck.throwIfReasoningOnlyLength();
              }
            };
            const sourceStream =
              generationDecision === "durable"
                ? durableStream()
                : endingAtTokenLimit(
                    streamChatCompletions(
                      requestPayload,
                      runSignal,
                      servedContextLength,
                      kvCacheHint,
                      runtime.keepRunningWhenTabClosed === true &&
                        !browserTurn
                        ? { resumable: resumableLegacyStream(cancelId) }
                        : undefined,
                    ),
                  );
            const canPublish = createStreamPublishGate();
            deferLiveArgsParse = () => canPublish.hold();
            const stream = withTrailingPublish(sourceStream, canPublish);
            let claudeStarting =
              externalProvider?.providerType === CLAUDE_AGENT_PROVIDER_TYPE;
            if (claudeStarting) {
              runtime.setLiveStarting(liveThreadKey(serverCancel), true);
            }

            if (
              requestPayload.sandbox_level === "high" &&
              !requestPayload.bypass_permissions &&
              requestPayload.enabled_tools?.includes("terminal")
            ) {
              const checking = translate("sandboxSetup.checking");
              stopSandboxNotice = watchSandboxCheck((active) => {
                const key = liveThreadKey(serverCancel);
                const mine = useChatRuntimeStore
                  .getState()
                  .toolStatusByThreadId[key]?.find((entry) => entry.owner === serverCancel);
                if (active ? !mine : mine?.status === checking) {
                  runtime.setToolStatus(key, active ? checking : null, serverCancel);
                }
              });
            }

            for await (const chunk of stream) {
              if (
                claudeStarting &&
                chunk !== TRAILING_PUBLISH &&
                Array.isArray((chunk as { choices?: unknown }).choices)
              ) {
                claudeStarting = false;
                runtime.setLiveStarting(liveThreadKey(serverCancel), false);
              }
              if (chunk === TRAILING_PUBLISH) {
                if (canPublish(streamedChars)) {
                  yield {
                    content: liveAssistantContent(),
                    metadata: {
                      timing: buildTiming(
                        streamStartTime,
                        totalChunks,
                        firstTokenTime,
                      ),
                      custom: liveCustom(),
                    },
                  };
                }
                continue;
              }
              const chunkModel = (chunk as { model?: unknown }).model;
              if (typeof chunkModel === "string" && chunkModel.length > 0) {
                responseModelId = chunkModel;
              }

              const admissionStatus = (
                chunk as unknown as {
                  _admissionStatus?: { state?: unknown; reason?: unknown };
                }
              )._admissionStatus;
              if (admissionStatus !== undefined) {
                const threadKey = liveThreadKey(serverCancel);
                if (admissionStatus.state === "waiting") {
                  runtime.setToolStatus(
                    threadKey,
                    admissionStatus.reason === "context_capacity"
                      ? translate("settings.chat.admissionContextCapacity")
                      : admissionStatus.reason === "context_full"
                        ? translate("settings.chat.admissionContextFull")
                        : translate("settings.chat.admissionServingSlot"),
                    serverCancel,
                  );
                } else {
                  runtime.setToolStatus(threadKey, null, serverCancel);
                }
                continue;
              }

              const toolStatusText = (
                chunk as unknown as { _toolStatus?: string }
              )._toolStatus;
              if (toolStatusText !== undefined) {
                if (!toolStatusText) {
                  endProviderTurn();
                }
                runtime.setToolStatus(
                  liveThreadKey(serverCancel),
                  toolStatusText || null,
                  serverCancel,
                );
                continue;
              }

              if (chunk.quote_cut) {
                quoteCut = true;
                continue;
              }

              if (chunk.repeating) {
                repeating = true;
                continue;
              }

              if (chunk.token_limit) {
                tokenLimit = true;
                notifyPromptQueueRunFailed(resolvedThreadId);
                continue;
              }

              if (chunk.context_truncated) {
                runtime.setLiveCompacting(liveThreadKey(serverCancel), false);
                contextTruncation = mergeContextTruncation(
                  contextTruncation,
                  chunk.context_truncated,
                );
                const previousMarkers = compactionMarkers;
                compactionMarkers = appendCompactionMarker(
                  compactionMarkers,
                  chunk.context_truncated,
                  compactionAnchorToolCallId(
                    toolCallParts,
                    chunk.context_truncated,
                  ),
                );
                if (compactionMarkers !== previousMarkers && toolCallParts.length > 0) {
                  canPublish.published();
                  yield {
                    content: liveAssistantContent(),
                    metadata: {
                      timing: buildTiming(streamStartTime, totalChunks, firstTokenTime),
                      custom: liveCustom(),
                    },
                  };
                }
                const activeThreadId = useChatRuntimeStore.getState().activeThreadId;
                const reallyCompacted = promptWasShortened(chunk.context_truncated);
                const noticeKind = reallyCompacted
                  ? compactionNoticeKind(chunk.context_truncated)
                  : null;
                if (
                  (noticeKind === "dropped" || noticeKind === "dropped-after-failed-summary") &&
                  resolvedThreadId &&
                  activeThreadId === resolvedThreadId &&
                  (compactNow || !rollingContextNoticeThreads.has(resolvedThreadId)) &&
                  !droppedHistoryWarned
                ) {
                  rollingContextNoticeThreads.add(resolvedThreadId);
                  droppedHistoryWarned = true;
                  toast.warning(COMPACTION_NOTICE_LABEL[noticeKind], {
                    description:
                      `${COMPACTION_NOTICE_TEXT[noticeKind]} ` +
                      "The full conversation is still visible and saved.",
                    duration: 8000,
                  });
                }
                continue;
              }

              const reasoningMs = (
                chunk as { _reasoningDurationMs?: number } | null | undefined
              )?._reasoningDurationMs;
              if (reasoningDurationTracker.recordServerDuration(reasoningMs)) {
                continue;
              }

              const liveContext = (
                chunk as unknown as {
                  _contextUsage?: {
                    prompt_tokens?: unknown;
                    completion_tokens?: unknown;
                    context_tokens?: unknown;
                    cached_tokens?: unknown;
                    context_window?: unknown;
                    display_only?: unknown;
                  };
                }
              )._contextUsage;
              if (liveContext !== undefined) {
                const {
                  prompt_tokens,
                  completion_tokens,
                  context_tokens,
                  cached_tokens,
                  context_window,
                  display_only,
                } =
                  liveContext ?? {};
                if (
                  (context_window === null ||
                    (typeof context_window === "number" && context_window > 0)) &&
                  isExternalModelId(params.checkpoint)
                ) {
                  useChatRuntimeStore
                    .getState()
                    .setExternalContextWindow(params.checkpoint, context_window, display_only === true);
                }
                if (
                  typeof prompt_tokens === "number" &&
                  typeof completion_tokens === "number" &&
                  typeof context_tokens === "number"
                ) {
                  publishContextUsage({
                    promptTokens: prompt_tokens,
                    completionTokens: completion_tokens,
                    totalTokens: context_tokens,
                    contextTokens: context_tokens,
                    cachedTokens: typeof cached_tokens === "number" ? cached_tokens : 0,
                  });
                }
                continue;
              }

              const generationProgress = (
                chunk as unknown as { _generationProgress?: unknown }
              )._generationProgress;
              if (generationProgress !== undefined) {
                const update = readGenerationProgress(generationProgress);
                if (update?.phase === "prefill") {
                  runtime.setLivePrefill(liveThreadKey(serverCancel), update.prefill);
                } else if (update?.phase === "decode") {
                  runtime.setLiveDecode(liveThreadKey(serverCancel), update.decode);
                } else if (update?.phase === "compacting") {
                  runtime.setLiveCompacting(liveThreadKey(serverCancel), true);
                } else if (update?.phase === "compaction_failed") {
                  runtime.setLiveCompacting(liveThreadKey(serverCancel), false);
                  compactionFailure = update.reason;
                }
                continue;
              }

              const diffusionFrame = (
                chunk as unknown as {
                  _diffusionFrame?: {
                    block?: number;
                    step?: number;
                    total?: number;
                    text?: string;
                  };
                }
              )._diffusionFrame;
              if (diffusionFrame !== undefined) {
                runtime.setActiveDiffusionCanvas(liveThreadKey(serverCancel), {
                  block: diffusionFrame.block ?? 0,
                  step: diffusionFrame.step ?? 0,
                  total: diffusionFrame.total ?? 0,
                  text: diffusionFrame.text ?? "",
                });
                continue;
              }

              const toolEvent = (
                chunk as unknown as { _toolEvent?: Record<string, unknown> }
              )._toolEvent;
              if (toolEvent !== undefined) {
                // Unsloth tool events end the provider turn; finish_reason won't do, as hosted tools run inside it.
                if (!chunk.choices && toolEvent.tool_name !== "studio_load_skill") {
                  endProviderTurn();
                }
                // Deep Research is an ordinary tool to every loop that runs it, so the handoff is read off the
                // shared events. An ungated pair is not rendered: the research card is the reply.
                if (
                  toolEvent.tool_name === "deep_research" &&
                  readDeepResearchToolEvent(deepResearchHandoff, toolEvent)
                ) {
                  if (deepResearchHandoff.question !== null) break;
                  continue;
                }
                notifyChatImageToolSettled(toolEvent);
                if (toolEvent.type === "tool_approved") {
                  const approvedBackendId =
                    (toolEvent.tool_call_id as string) || "";
                  const approvedId = toolEvent.approval_id;
                  const confirmationId =
                    toolConfirmationIdsByBackendId.get(approvedBackendId) ??
                    (typeof approvedId === "string" && approvedId
                      ? toolCallParts.find(
                          (p) => p.toolApprovalId === approvedId,
                        )?.toolCallId
                      : undefined);
                  if (confirmationId) {
                    useChatRuntimeStore
                      .getState()
                      .clearToolConfirmation(confirmationId);
                  }
                  continue;
                }
                // Persist container_id onto the thread (OpenAI / Anthropic).
                if (toolEvent.type === "container_ready") {
                  const newContainerId = toolEvent.container_id as
                    | string
                    | undefined;
                  // Durable Anthropic events save atomically with the server event.
                  if (
                    newContainerId &&
                    resolvedThreadId &&
                    !(generationRun && toolEvent.provider_type === "anthropic")
                  ) {
                    const field =
                      externalProvider?.providerType === "anthropic"
                        ? "anthropicCodeExecContainerId"
                        : "openaiCodeExecContainerId";
                    void updateStoredChatThreadEventually(resolvedThreadId, {
                      [field]: newContainerId,
                    }).catch(() => {});
                  }
                  continue;
                }
                if (toolEvent.type === "compaction_block") {
                  const nextCompaction = providerCompactionPart(toolEvent);
                  if (nextCompaction) {
                    providerCompaction = nextCompaction;
                    providerCompactionProviderType =
                      toExternalBackendProviderType(
                        externalProvider?.providerType,
                      );
                    providerCompactionModelId = externalSelection?.modelId;
                    providerCompactionOriginConnectionKey =
                      providerCompactionTargetConnectionKey;
                    // Count prior tool calls so replay keeps the marker after the rounds it summarizes.
                    providerCompactionAfterToolCalls = [
                      ...carriedToolParts,
                      ...toolCallParts,
                    ].filter(
                      (part) =>
                        part.toolName !== "studio_load_skill" &&
                        toolCallPartSurvivesOpenAIReplay(part),
                    ).length;
                  }
                  continue;
                }
                if (toolEvent.type === "document_citations") {
                  const cits = toolEvent.citations;
                  if (Array.isArray(cits)) {
                    cits.forEach((entry, idx) => {
                      if (!entry || typeof entry !== "object") return;
                      const part = documentCitationToSource(
                        entry as Record<string, unknown>,
                        idx,
                      );
                      if (
                        part &&
                        !documentCitationParts.some((p) => p.id === part.id)
                      ) {
                        documentCitationParts.push(part);
                      }
                    });
                  }
                  continue;
                }
                if (toolEvent.type === "container_invalidated") {
                  if (
                    resolvedThreadId &&
                    !(generationRun && toolEvent.provider_type === "anthropic")
                  ) {
                    const field =
                      externalProvider?.providerType === "anthropic"
                        ? "anthropicCodeExecContainerId"
                        : "openaiCodeExecContainerId";
                    void updateStoredChatThreadEventually(resolvedThreadId, {
                      [field]: null,
                    }).catch(() => {});
                  }
                  continue;
                }
                if (toolEvent.type === "anthropic_refusal") {
                  anthropicRefusalSeen = true;
                  continue;
                }
                if (toolEvent.type === "context_window_exceeded") {
                  contextWindowExceeded = true;
                  // assistant-ui saves the last STREAMED yield: publish now why the turn ended.
                  canPublish.published();
                  yield {
                    content: liveAssistantContent(),
                    metadata: {
                      timing: buildTiming(
                        streamStartTime,
                        totalChunks,
                        firstTokenTime,
                      ),
                      custom: liveCustom(),
                    },
                  };
                  continue;
                }
                if (toolEvent.type === "tool_output" && typeof toolEvent.google_approval === "string") {
                  const callId = String(toolEvent.tool_call_id ?? "");
                  const id = toolEvent.google_approval;
                  const review = new AbortController();
                  googleReviews.get(callId)?.abort();
                  googleReviews.set(callId, review);
                  const stop = () => review.abort();
                  runSignal.addEventListener("abort", stop, { once: true });
                  if (runSignal.aborted) stop();
                  void import("@/features/connectors/google-approval")
                    .then(({ reviewGoogleAction }) =>
                      reviewGoogleAction(id, sandboxSessionId ?? "", review.signal, authEpoch),
                    )
                    .catch(() => {
                      if (!review.signal.aborted && getAuthSessionEpoch() === authEpoch) {
                        toast.error(translate("settings.connectors.failed"));
                      }
                    })
                    .finally(() => {
                      runSignal.removeEventListener("abort", stop);
                      if (googleReviews.get(callId) === review) googleReviews.delete(callId);
                    });
                  continue;
                }
                if (toolEvent.type === "tool_output" && toolEvent.browser_action) {
                  const request = toolEvent.browser_action;
                  const userText = userTexts(survivingMessages).join("\n");
                  void import("@/features/browser/agent/executor").then(
                    ({ parseBrowserAction, runBrowserAction }) => {
                      const action = parseBrowserAction(request);
                      if (action) {
                        void runBrowserAction(action, {
                          runKey: cancelId,
                          chat: browserChat,
                          // Resolved per action: a first turn is re-keyed from "__default" to its id.
                          scope: liveThreadKey(serverCancel),
                          userText,
                          fullAccess: (bypassPermissions && runtime.chatFullAccessPreviousMode === null) || hasChatFullAccess(
                            useChatRuntimeStore.getState().chatFullAccessGrants, liveThreadKey(serverCancel), cancelId,
                          ),
                          temporary: browserTemporary,
                          signal: runSignal,
                        });
                      }
                    },
                    () => {
                      const raw = (request ?? {}) as Record<string, unknown>;
                      if (typeof raw.id !== "string") return;
                      void authFetch("/api/inference/browser-action-result", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                          action_id: raw.id,
                          session_id: typeof raw.session_id === "string" ? raw.session_id : "",
                          result: { ok: false, error: "the browser panel could not load; ask the user to reload Unsloth." },
                        }),
                      }).catch(() => undefined);
                    },
                  );
                  continue;
                }
                if (toolEvent.type === "tool_output" && toolEvent.network_request) {
                  const id = resolveToolPartId((toolEvent.tool_call_id as string) || "");
                  const request = parseNetworkRequest(toolEvent.network_request);
                  if (request?.kind === "website") {
                    const source = messageAllowing(request.host, survivingMessages);
                    if (
                      source &&
                      (await resolveNetworkRequest(
                        request.sessionId, request.id, "allow", false, source.id,
                      ).catch(() => false))
                    ) {
                      continue;
                    }
                  }
                  if (id && request !== undefined) {
                    useChatRuntimeStore.getState().setToolNetworkRequest(
                      id,
                      request,
                      (toolEvent.network_request as { id: string }).id,
                    );
                  }
                  continue;
                }
                if (toolEvent.type === "tool_model_note") {
                  const at = toolModelNoteTarget(
                    toolCallParts as Parameters<typeof toolModelNoteTarget>[0],
                    (toolEvent.tool_call_id as string) || "",
                  );
                  const suffix =
                    typeof toolEvent.suffix === "string" ? toolEvent.suffix : "";
                  if (at !== -1 && suffix) {
                    const existing = toolCallParts[at] as PositionedToolCallPart;
                    toolCallParts[at] = {
                      ...existing,
                      provenance: withToolModelSuffix(
                        existing.provenance as Record<string, unknown> | undefined,
                        suffix,
                      ),
                    } as PositionedToolCallPart;
                    canPublish.published();
                    yield {
                      content: liveAssistantContent(),
                      metadata: {
                        timing: buildTiming(
                          streamStartTime,
                          totalChunks,
                          firstTokenTime,
                        ),
                        custom: liveCustom(),
                      },
                    };
                  }
                  continue;
                }
                if (toolEvent.type === "tool_output") {
                  const backendToolCallId =
                    (toolEvent.tool_call_id as string) || "";
                  const liveId = resolveToolPartId(backendToolCallId);
                  const liveText =
                    typeof toolEvent.text === "string" ? toolEvent.text : "";
                  if (liveId && liveText) {
                    const liveKey = scopedToolOutputKey(liveId);
                    runToolLiveOutputKeys.add(liveKey);
                    toolOutputBuffer.append(liveKey, liveText);
                  }
                  continue;
                }
                if (toolEvent.type === "tool_args") {
                  const backendToolCallId =
                    (toolEvent.tool_call_id as string) || "";
                  const liveId = resolveToolPartId(backendToolCallId);
                  const fragment =
                    typeof toolEvent.text === "string" ? toolEvent.text : "";
                  if (liveId && fragment) {
                    const accum =
                      (liveArgsTextById.get(liveId) ?? "") + fragment;
                    liveArgsTextById.set(liveId, accum);
                    streamedChars += fragment.length;
                    const hasCard = toolCallParts.some(
                      (p) => p.toolCallId === liveId,
                    );
                    if (hasCard) {
                      unparsedLiveArgs.add(liveId);
                      unparsedLiveArgsChars += fragment.length;
                      if (canPublish(streamedChars)) {
                        yield {
                          content: liveAssistantContent(),
                          metadata: {
                            timing: buildTiming(
                              streamStartTime,
                              totalChunks,
                              firstTokenTime,
                            ),
                            custom: liveCustom(),
                          },
                        };
                      }
                    }
                  }
                  continue;
                }
                closeReasoningContent();
                const toolProvenance = parseToolProvenance(
                  toolEvent.provenance,
                );
                if (toolEvent.type === "tool_start") noteMcpToolUse(toolEvent.tool_name);
                if (toolEvent.type === "tool_start") {
                  const backendToolCallId =
                    (toolEvent.tool_call_id as string) || "";
                  const approvalId = (toolEvent.approval_id as string) || "";
                  const awaitingConfirmation =
                    toolEvent.awaiting_confirmation === true;
                  // Reuse the provisional card's id, or that card spins forever.
                  const openPartId = backendToolCallId
                    ? toolPartIdByBackendId.get(backendToolCallId)
                    : undefined;
                  const reuseOpenPart =
                    !!openPartId &&
                    toolCallParts.some((p) => p.toolCallId === openPartId);
                  const id =
                    awaitingConfirmation && approvalId && !reuseOpenPart
                      ? `${toolConfirmationScopeId}:${approvalId}`
                      : backendToolCallId
                        ? resolveToolPartId(backendToolCallId)
                        : approvalId || `${toolEvent.tool_name}_${Date.now()}`;
                  if (awaitingConfirmation && backendToolCallId) {
                    toolConfirmationIdsByBackendId.set(backendToolCallId, id);
                  }
                  // Call ids like call_0 restart per response: drop stale output under this key.
                  const staleKey = scopedToolOutputKey(id);
                  useChatRuntimeStore.getState().clearToolLiveOutput(staleKey);
                  useChatRuntimeStore.getState().clearToolFullOutput(staleKey);
                  unparsedLiveArgs.delete(id);
                  const toolArgs = (toolEvent.arguments ??
                    {}) as ToolCallMessagePart["args"];
                  const toolArgsText = toolCallArgumentsText(
                    toolEvent.arguments_text,
                    toolArgs,
                  );
                  const paidPicture = paidPictureFrom(toolEvent.paid_picture);
                  const mcpConnection =
                    typeof toolEvent.mcp_connection === "string" ? toolEvent.mcp_connection : undefined;
                  const quotedCall = toolEvent.quoted_call === true;
                  const toolIdentity = {
                    backendToolCallId,
                    ...(generationRunId
                      ? {
                          generationToolCallId: `${generationRunId}:${generationSeq}`,
                        }
                      : {}),
                    ...(approvalId ? { toolApprovalId: approvalId, mcpConnection, paidPicture, ...(quotedCall ? { quotedCall } : {}) } : {}),
                  };
                  const idx = toolCallParts.findIndex(
                    (p) => p.toolCallId === id,
                  );
                  if (idx !== -1) {
                    const existing = toolCallParts[
                      idx
                    ] as PositionedToolCallPart;
                    toolCallParts[idx] = {
                      ...existing,
                      ...toolIdentity,
                      toolName: toolEvent.tool_name as string,
                      argsText: toolArgsText,
                      args: toolArgs,
                      provenance: mergeToolProvenance(
                        existing.provenance,
                        toolProvenance,
                      ),
                    };
                  } else {
                    toolCallParts.push({
                      type: "tool-call" as const,
                      toolCallId: id,
                      ...toolIdentity,
                      toolName: toolEvent.tool_name as string,
                      argsText: toolArgsText,
                      args: toolArgs,
                      textCursor: cumulativeText.length,
                      ...(toolProvenance ? { provenance: toolProvenance } : {}),
                    } as PositionedToolCallPart);
                  }
                  if (awaitingConfirmation) {
                    const confirmationThreadKey = liveThreadKey(serverCancel);
                    useChatRuntimeStore
                      .getState()
                      .setToolConfirmation(
                        id,
                        approvalId,
                        sandboxSessionId ?? "",
                        toolConfirmationScopeId,
                        confirmationThreadKey === "__default" ? "" : confirmationThreadKey,
                        toolEvent.image_disclosure as ImageDisclosure | undefined,
                        cancelId,
                        computerUseAsk(toolEvent.computer_use),
                        toolEvent.tool_name as string,
                        sandboxPathsFrom(toolEvent.sandbox_paths),
                        mcpConnection,
                        quotedCall,
                        paidPicture,
                      );
                    if (!runSignal.aborted && getAuthSessionEpoch() === authEpoch) {
                      void applyRememberedToolApproval(id);
                    }
                  }
                } else if (toolEvent.type === "tool_end") {
                  // The round boundary: the last pass's prompt and decode figures must not stand in for the next one's.
                  runtime.clearLiveGenerationForThread(liveThreadKey(serverCancel));
                  const backendToolCallId =
                    (toolEvent.tool_call_id as string) || "";
                  googleReviews.get(backendToolCallId)?.abort();
                  const id = resolveToolPartId(backendToolCallId);
                  if (backendToolCallId) {
                    toolConfirmationIdsByBackendId.delete(backendToolCallId);
                    toolPartIdByBackendId.delete(backendToolCallId);
                  }
                  useChatRuntimeStore.getState().clearToolConfirmation(id);
                  useChatRuntimeStore.getState().setToolNetworkRequest(id, null);
                  const liveKey = scopedToolOutputKey(id);
                  toolOutputBuffer.flush();
                  const liveOutput =
                    useChatRuntimeStore.getState().toolLiveOutput[liveKey] ??
                    "";
                  if (
                    id &&
                    shouldPreserveFullOutput(
                      liveOutput,
                      (toolEvent.result as string) ?? "",
                    )
                  ) {
                    useChatRuntimeStore
                      .getState()
                      .setToolFullOutput(liveKey, liveOutput);
                  }
                  useChatRuntimeStore.getState().clearToolLiveOutput(liveKey);
                  runToolLiveOutputKeys.delete(liveKey);
                  if (unparsedLiveArgs.has(id)) parseLiveToolArgsFor(id);
                  liveArgsTextById.delete(id);
                  const idx = toolCallParts.findIndex(
                    (p) => p.toolCallId === id,
                  );
                  if (idx !== -1) {
                    const rawEvent = (toolEvent.result as string) ?? "";
                    // Extract created files before __IMAGES__, only for file-emitting tools; elsewhere that line is content.
                    const { text: withUi, files: createdFiles, ...ran } =
                      SANDBOX_FILE_TOOLS.has(toolCallParts[idx].toolName ?? "")
                        ? extractCreatedFiles(rawEvent)
                        : { text: rawEvent, files: [] as SandboxFile[] };
                    // Ahead of the image slice, which parses to end of string.
                    const { text: rawResult, ui: mcpUi } =
                      extractMcpUiEnvelope(
                        withUi,
                        toolCallParts[idx].toolName ?? "",
                      );
                    const { text: searchText, images: webImages } =
                      toolCallParts[idx].toolName === SEARCH_IMAGE_TOOL
                        ? extractSearchImages(rawResult)
                        : { text: rawResult, images: [] as SearchImageEntry[] };
                    const imgMarker = "\n__IMAGES__:";
                    const imgIdx = IMAGE_SENTINEL_TOOLS.has(
                      toolCallParts[idx].toolName ?? "",
                    )
                      ? rawResult.lastIndexOf(imgMarker)
                      : -1;
                    let parsedResult:
                      | string
                      | {
                          text: string;
                          images: string[];
                          sessionId: string;
                          files?: SandboxFile[];
                          folder?: number;
                        }
                      | McpImageToolResult
                      | McpUiToolResult
                      | SearchImagesToolResult
                      | {
                          image_b64: string;
                          image_mime: string;
                          size?: string;
                          quality?: string;
                          background?: string;
                          prompt?: string;
                        };
                    const imageB64 = toolEvent.image_b64 as string | undefined;
                    const mcpCandidate = splitMcpImages(rawResult);
                    const mcpImages: McpImageToolResult | null =
                      isMcpImageToolResult(mcpCandidate) ? mcpCandidate : null;
                    if (
                      toolCallParts[idx].toolName === "image_generation" &&
                      typeof imageB64 === "string" &&
                      imageB64
                    ) {
                      parsedResult = {
                        image_b64: imageB64,
                        image_mime:
                          (toolEvent.image_mime as string | undefined) ??
                          "image/png",
                        size: toolEvent.size as string | undefined,
                        quality: toolEvent.quality as string | undefined,
                        background: toolEvent.background as string | undefined,
                        prompt: toolEvent.prompt as string | undefined,
                      };
                    } else if (mcpImages !== null) {
                      parsedResult = mcpImages;
                    } else if (imgIdx !== -1) {
                      const text = rawResult.slice(0, imgIdx);
                      // "_default" is the backend sandbox dir without session_id (tools.py _get_workdir).
                      const sessionId = sandboxSessionId || "_default";
                      try {
                        const images = JSON.parse(
                          rawResult.slice(imgIdx + imgMarker.length),
                        ) as string[];
                        parsedResult = {
                          text,
                          images,
                          sessionId,
                          files: createdFiles,
                          ...ran,
                        };
                      } catch {
                        parsedResult = rawResult;
                      }
                    } else if (
                      createdFiles.length > 0 ||
                      editedSandboxReceiptPath(toolCallParts[idx].toolName, rawResult) ||
                      SANDBOX_RUN_TOOLS.has(toolCallParts[idx].toolName ?? "")
                    ) {
                      parsedResult = withRowAfterMove(
                        toolCallParts[idx].toolName,
                        {
                          text: rawResult,
                          images: [],
                          sessionId: sandboxSessionId || "_default",
                          files: createdFiles,
                          ...ran,
                        },
                        [...rawMessages, { content: toolCallParts }],
                        unmarkedFolder,
                      );
                    } else if (webImages.length > 0) {
                      parsedResult = { text: searchText, webImages };
                    } else {
                      parsedResult = rawResult;
                    }
                    if (mcpUi) {
                      parsedResult = isMcpImageToolResult(parsedResult)
                        ? { ...parsedResult, ui: mcpUi }
                        : {
                            text:
                              typeof parsedResult === "string"
                                ? parsedResult
                                : rawResult,
                            ui: mcpUi,
                          };
                    }
                    const nextArgs =
                      toolEvent.arguments &&
                      typeof toolEvent.arguments === "object"
                        ? (toolEvent.arguments as ToolCallMessagePart["args"])
                        : undefined;
                    const mergedArgs = mergeGoogleNativeParts(
                      { ...(toolCallParts[idx].args ?? {}), ...(nextArgs ?? {}) },
                      toolEvent.google,
                    ) as ToolCallMessagePart["args"];
                    const overwrittenArgumentKeys =
                      nextArgs !== undefined ? Object.keys(nextArgs) : [];
                    const existing = toolCallParts[
                      idx
                    ] as PositionedToolCallPart;
                    toolCallParts[idx] = {
                      ...existing,
                      args: mergedArgs,
                      argsText: mergedToolCallArgumentsText(
                        existing.argsText,
                        mergedArgs,
                        overwrittenArgumentKeys,
                      ),
                      result: parsedResult,
                      provenance: mergeToolProvenance(
                        existing.provenance,
                        toolProvenance,
                      ),
                    };
                  }
                }
                canPublish.published();
                yield {
                  content: liveAssistantContent(),
                  metadata: {
                    timing: buildTiming(
                      streamStartTime,
                      totalChunks,
                      firstTokenTime,
                    ),
                    custom: liveCustom(),
                  },
                };
                continue;
              }

              const chunkTimings = (chunk as Record<string, unknown>).timings as
                | ServerTimings
                | undefined;
              windowCount = windowEvidenceCount(chunkTimings) ?? windowCount;
              consumeServerTimingChunk(
                serverTimingState,
                chunk as StreamTimingChunk<ServerUsage, ServerTimings>,
              );
              if (chunk.usage && chunk.choices?.length === 0) continue;

              totalChunks += 1;
              // Latched: finish_reason can precede the usage chunk.
              if (chunk.choices?.[0]?.finish_reason === "length") {
                incompleteReason = "length";
                if (!isExternalRequest) reasoningCheckpoint = chunk.reasoning_checkpoint;
              } else if (chunk.choices?.[0]?.finish_reason) {
                incompleteReason = null;
              }
              const chunkFinishReason = chunk.choices?.[0]?.finish_reason;
              if (typeof chunkFinishReason === "string" && chunkFinishReason) {
                lastFinishReason = chunkFinishReason;
              }
              if (
                isExternalRequest &&
                externalProvider?.providerType === "openrouter" &&
                externalSelection?.modelId === "openrouter/free"
              ) {
                const chunkModel = (chunk as { model?: unknown }).model;
                if (
                  typeof chunkModel === "string" &&
                  chunkModel.length > 0 &&
                  chunkModel !== externalSelection.modelId
                ) {
                  const storeState = useChatRuntimeStore.getState();
                  if (storeState.lastOpenRouterChosenModel !== chunkModel) {
                    storeState.setLastOpenRouterChosenModel(chunkModel);
                  }
                }
              }
              const rawDelta =
                chunk.choices?.[0]?.delta?.content ||
                chunk.choices?.[0]?.delta?.refusal;
              const {
                text: delta,
                structuredReasoningContinues,
                hasStructuredReasoning,
              } = extractDeltaText(rawDelta);
              const deltaExtraContent = (
                chunk.choices?.[0]?.delta as
                  | { extra_content?: unknown }
                  | undefined
              )?.extra_content;
              let replayStateChanged = false;
              const spokenAudio = (
                chunk.choices?.[0]?.delta as
                  | { audio?: { data?: unknown } }
                  | undefined
              )?.audio?.data;
              if (typeof spokenAudio === "string" && spokenAudio) {
                spokenReplyPart = {
                  type: "text",
                  text: audioPlayerTag(spokenAudio),
                };
                replayStateChanged = true;
              }
              let geminiReplayStateChanged = false;
              let geminiThoughtSignature: string | undefined;
              let capturedGeminiThoughtPart = false;
              if (deltaExtraContent && typeof deltaExtraContent === "object") {
                const extraRecord = deltaExtraContent as Record<
                  string,
                  unknown
                >;
                const eGoogle = extraRecord.google;
                if (eGoogle && typeof eGoogle === "object") {
                  const googleRecord = eGoogle as Record<string, unknown>;
                  const sig = googleRecord.thought_signature;
                  const thoughtPart = googleRecord.thought_part;
                  const answerPart = googleRecord.answer_part;
                  if (
                    thoughtPart &&
                    typeof thoughtPart === "object" &&
                    !Array.isArray(thoughtPart)
                  ) {
                    const thoughtRecord = thoughtPart as Record<string, unknown>;
                    const thoughtText = thoughtRecord.text;
                    const thoughtSignature = thoughtRecord.thought_signature;
                    if (
                      typeof thoughtText === "string" &&
                      (thoughtSignature === undefined ||
                        (typeof thoughtSignature === "string" && thoughtSignature))
                    ) {
                      appendGeminiThoughtReplayPart(
                        geminiThoughtParts,
                        thoughtText,
                        typeof thoughtSignature === "string"
                          ? thoughtSignature
                          : undefined,
                        toolCallParts.length,
                      );
                      capturedGeminiThoughtPart = true;
                      geminiReplayStateChanged = true;
                    }
                  }
                  let capturedAnswerPart = false;
                  if (
                    answerPart &&
                    typeof answerPart === "object" &&
                    !Array.isArray(answerPart)
                  ) {
                    const answerRecord = answerPart as Record<string, unknown>;
                    const answerText = answerRecord.text;
                    const answerSignature = answerRecord.thought_signature;
                    if (
                      typeof answerText === "string" &&
                      (answerSignature === undefined ||
                        (typeof answerSignature === "string" && answerSignature))
                    ) {
                      appendGeminiAnswerReplayPart(
                        geminiAnswerParts,
                        {
                          text: answerText,
                          ...(typeof answerSignature === "string"
                            ? { thoughtSignature: answerSignature }
                            : {}),
                        },
                        toolCallParts.length,
                      );
                      capturedAnswerPart = true;
                      geminiReplayStateChanged = true;
                    }
                  }
                  if (typeof sig === "string" && sig) {
                    const belongsToThought = googleRecord.thought === true;
                    if (belongsToThought) {
                      geminiThoughtSignature = sig;
                    } else if (!capturedAnswerPart) {
                      geminiReplayStateChanged ||= sig !== legacyGeminiTextSignature;
                      legacyGeminiTextSignature = sig;
                    }
                  }
                }
                const codexReasoning = extraRecord.openai_codex_reasoning;
                if (
                  Array.isArray(codexReasoning) &&
                  codexReasoning.length > 0
                ) {
                  codexReasoningLedger = addCodexReasoning(
                    codexReasoningLedger,
                    codexReasoning,
                    codexRoundToolCallIds,
                  );
                  replayStateChanged = true;
                }
                const openAIResponsesReasoning =
                  extraRecord.openai_responses_reasoning;
                if (
                  Array.isArray(openAIResponsesReasoning) &&
                  openAIResponsesReasoning.length > 0
                ) {
                  openAIResponsesReasoningLedger = addCodexReasoning(
                    openAIResponsesReasoningLedger,
                    openAIResponsesReasoning,
                    codexRoundToolCallIds,
                  );
                  replayStateChanged = true;
                }
                const steps = withClaudeStep(claudeSteps, extraRecord, claudePartial);
                if (steps !== claudeSteps) {
                  claudePartial = undefined;
                  replayStateChanged = true;
                  claudeSteps = steps;
                }
              }

              if (chunk.choices?.[0]?.finish_reason) {
                codexRoundToolCallIds = [];
              }
              const reasoning = deltaReasoningText(chunk.choices?.[0]?.delta);
              if (
                !capturedGeminiThoughtPart &&
                isGeminiApiProviderType(externalProvider?.providerType) &&
                (reasoning || geminiThoughtSignature)
              ) {
                appendGeminiThoughtReplayPart(
                  geminiThoughtParts,
                  reasoning,
                  geminiThoughtSignature,
                  toolCallParts.length,
                );
                geminiReplayStateChanged = true;
              }
              // Yield metadata-only Gemini signatures now, or Stop may lose them.
              replayStateChanged ||=
                geminiReplayStateChanged && !delta && !reasoning;
              const rawDeltaToolCalls = (
                chunk.choices?.[0]?.delta as
                  | { tool_calls?: unknown }
                  | undefined
              )?.tool_calls;
              if (
                Array.isArray(rawDeltaToolCalls) &&
                rawDeltaToolCalls.length > 0
              ) {
                closeReasoningContent();
                let addedToolCall = false;
                for (const tc of rawDeltaToolCalls) {
                  if (!tc || typeof tc !== "object") continue;
                  const call = tc as {
                    id?: string;
                    index?: number;
                    function?: { name?: string; arguments?: string };
                    extra_content?: unknown;
                  };
                  const idx =
                    typeof call.index === "number" ? call.index : undefined;
                  const stableId = call.id;
                  const deltaArgs = streamedToolCallArguments(
                    call.function?.arguments,
                  );
                  if (
                    stableId &&
                    !providerSentToolCallIds.has(stableId) &&
                    toolCallParts.some((part) => part.toolCallId === stableId)
                  ) {
                    // Renumber before marking provider-sent, which would exempt a minted card.
                    renumberMintedCards(stableId);
                    providerSentToolCallIds.add(stableId);
                    reservedToolCallIds.add(stableId);
                  }
                  const stablePartId = stableId
                    ? resolveToolPartId(stableId)
                    : undefined;
                  // Reserve before minting so a provider's `tool_call_0` keeps its id.
                  if (stableId) {
                    reservedToolCallIds.add(stableId);
                    providerSentToolCallIds.add(stableId);
                  }
                  if (stablePartId) providerSentToolCallIds.add(stablePartId);
                  const existingIndex = findStreamedToolCallPartIndex(
                    toolCallParts,
                    stablePartId,
                    idx,
                  );
                  const matched =
                    existingIndex === -1
                      ? undefined
                      : toolCallParts[existingIndex];
                  const slotIsClosed = (() => {
                    if (!matched?.argsText) return false;
                    const held = scanArgsText(
                      matched.toolCallId,
                      matched.argsText,
                    );
                    return held.complete.length > 0 && !held.tail;
                  })();
                  const namesThisCall =
                    !!stablePartId && matched?.toolCallId === stablePartId;
                  // Only "{" opens a next call; splitting on a scalar suffix runs the tool twice.
                  const bringsArgs = deltaArgs.trim().startsWith("{");
                  const closedSlot = slotIsClosed && !namesThisCall;
                  const idNamesAnotherCall =
                    !!stablePartId &&
                    !!call.function?.name &&
                    !!matched?.toolName &&
                    // Not a prefix test: catalogs hold both "web" and "web_search".
                    call.function.name !== matched.toolName;
                  const resendsThisCall =
                    !!stablePartId &&
                    !!matched &&
                    !matched._has_stable_id &&
                    call.function?.name === matched.toolName &&
                    deltaArgs === matched.argsText;
                  // At a closed slot, the SAME name is a resend (llama-server, vLLM), not a new call.
                  const namesNextCall =
                    !!call.function?.name &&
                    !!matched?.toolName &&
                    call.function.name !== matched.toolName;
                  const announcesOverAnnouncement =
                    ((matched as PositionedToolCallPart | undefined)
                      ?._announced_only === true ||
                      (matched as PositionedToolCallPart | undefined)
                        ?._resend_suspect === true) &&
                    !matched?.argsText &&
                    !!call.function?.name &&
                    !!matched?.toolName &&
                    call.function.name !== matched.toolName &&
                    bringsArgs;
                  if (announcesOverAnnouncement && matched) {
                    (matched as PositionedToolCallPart)._superseded = true;
                  }
                  const extraIsAmbiguous =
                    closedSlot &&
                    !!call.function?.name &&
                    !!matched?.toolName &&
                    call.function.name === matched.toolName &&
                    isPlainRecord(call.extra_content);
                  const opensNextCall =
                    (closedSlot &&
                      (bringsArgs || idNamesAnotherCall || namesNextCall) &&
                      !resendsThisCall) ||
                    announcesOverAnnouncement;
                  const existing = opensNextCall ? undefined : matched;

                  if (
                    stablePartId &&
                    !codexRoundToolCallIds.includes(stablePartId)
                  ) {
                    codexRoundToolCallIds.push(stablePartId);
                  }
                  const argsFragment = deltaArgs;
                  streamedChars +=
                    argsFragment.length + (call.function?.name?.length ?? 0);
                  if (existing) {
                    const prevName = existing.toolName ?? "";
                    // llama-server resends the growing name, OpenAI streams fragments; same rule as backend.
                    const nameFragment = call.function?.name ?? "";
                    const nextName =
                      !nameFragment || (closedSlot && prevName)
                        ? prevName
                        : nameFragment.startsWith(prevName)
                          ? nameFragment
                          : prevName + nameFragment;
                    const merged = resendsThisCall
                      ? (existing.argsText ?? "")
                      : (existing.argsText ?? "") + argsFragment;
                    // Two objects in one id-less slot are two calls (vLLM, #9807).
                    const split = stablePartId
                      ? { complete: [], tail: "" }
                      : scanArgsText(existing.toolCallId, merged);
                    const splitTailIsOpen = split.tail.length > 0;
                    const segments = splitTailIsOpen
                      ? [...split.complete, split.tail]
                      : split.complete;
                    const isSplit = segments.length > 1;
                    const slotText = isSplit ? segments[0] : merged;
                    let parsedArgs: ToolCallMessagePart["args"] =
                      existing.args ?? {};
                    if (slotText) {
                      try {
                        parsedArgs = JSON.parse(
                          slotText,
                        ) as ToolCallMessagePart["args"];
                      } catch {
                        parsedArgs = {
                          _raw: slotText,
                        } as ToolCallMessagePart["args"];
                      }
                    }
                    const prevExtra = (existing as PositionedToolCallPart)
                      .extra_content;
                    if (extraIsAmbiguous && isPlainRecord(call.extra_content)) {
                      pendingExtraByPartId.set(existing.toolCallId, {
                        ...(pendingExtraByPartId.get(existing.toolCallId) ?? {}),
                        ...call.extra_content,
                      });
                    }
                    const incomingExtra = extraIsAmbiguous
                      ? prevExtra
                      : isPlainRecord(prevExtra) && isPlainRecord(call.extra_content)
                        ? { ...prevExtra, ...call.extra_content }
                        : call.extra_content;
                    if (
                      incomingExtra !== undefined &&
                      JSON.stringify(incomingExtra) !== JSON.stringify(prevExtra)
                    ) {
                      replayStateChanged = true;
                    }
                    const updated: PositionedToolCallPart = {
                      ...(existing as PositionedToolCallPart),
                      ...(stablePartId
                        ? { toolCallId: stablePartId, _has_stable_id: true }
                        : {}),
                      toolName: isSplit ? prevName || nextName : nextName,
                      argsText: slotText,
                      args: parsedArgs,
                      ...(incomingExtra !== undefined && !isSplit
                        ? { extra_content: incomingExtra }
                        : prevExtra !== undefined
                          ? { extra_content: prevExtra }
                          : {}),
                      ...(idx !== undefined ? { _delta_index: idx } : {}),
                      // Any arguments field, even "", means the call started and survives the sweep.
                      _announced_only:
                        (existing as PositionedToolCallPart)._announced_only ===
                          true && call.function?.arguments === undefined,
                      _resend_suspect:
                        (existing as PositionedToolCallPart)._resend_suspect ===
                          true && !slotText,
                    };
                    toolCallParts[existingIndex] = updated;
                    if (stablePartId && stablePartId !== existing.toolCallId) {
                      renameStreamedCard(existing.toolCallId, stablePartId);
                    }
                    if (isSplit) {
                      boundaryScans.delete(existing.toolCallId);
                      boundaryScans.delete(updated.toolCallId);
                      const born = bornSplitToolCalls(
                        segments.slice(1),
                        nextName,
                        idx,
                        call.extra_content,
                      );
                      if (splitTailIsOpen && born.length > 0) {
                        openTailIds.add(born[born.length - 1].toolCallId);
                      }
                      toolCallParts.push(...born);
                      addedToolCall = true;
                    }
                  } else {
                    const callId =
                      stablePartId ||
                      mintStreamedCardId(idx ?? toolCallParts.length);
                    if (!stablePartId) paintStreamedCard(callId);

                    if (!codexRoundToolCallIds.includes(callId)) {
                      codexRoundToolCallIds.push(callId);
                    }
                    const freshSplit = stablePartId
                      ? { complete: [], tail: "" }
                      : splitTopLevelJsonObjects(argsFragment);
                    const freshTailIsOpen = freshSplit.tail.length > 0;
                    const freshSegments = freshTailIsOpen
                      ? [...freshSplit.complete, freshSplit.tail]
                      : freshSplit.complete;
                    const freshIsSplit = freshSegments.length > 1;
                    const nameFragment = call.function?.name ?? "";
                    const heldName = matched?.toolName ?? "";
                    const freshName = nameFragment || heldName;
                    // The last call this delta closes gets the metadata, as in the backend.
                    const waiting = matched
                      ? pendingExtraByPartId.get(matched.toolCallId)
                      : undefined;
                    if (waiting && matched) {
                      pendingExtraByPartId.delete(matched.toolCallId);
                    }
                    const withWaiting =
                      waiting === undefined
                        ? call.extra_content
                        : {
                            ...waiting,
                            ...(isPlainRecord(call.extra_content)
                              ? call.extra_content
                              : {}),
                          };
                    const freshOwnExtra = freshIsSplit ? undefined : withWaiting;
                    const bornExtra = freshIsSplit ? withWaiting : undefined;
                    const argsText = freshIsSplit
                      ? freshSegments[0]
                      : argsFragment;
                    let parsedArgs: ToolCallMessagePart["args"] = {};
                    if (argsText) {
                      try {
                        parsedArgs = JSON.parse(
                          argsText,
                        ) as ToolCallMessagePart["args"];
                      } catch {
                        parsedArgs = {
                          _raw: argsText,
                        } as ToolCallMessagePart["args"];
                      }
                    }
                    const fresh: PositionedToolCallPart = {
                      type: "tool-call" as const,
                      toolCallId: callId,
                      toolName: freshName,
                      argsText,
                      args: parsedArgs,
                      textCursor: cumulativeText.length,
                      ...(freshOwnExtra !== undefined
                        ? { extra_content: freshOwnExtra }
                        : {}),
                      ...(stablePartId ? { _has_stable_id: true } : {}),
                      ...(idx !== undefined ? { _delta_index: idx } : {}),
                      ...(call.function?.arguments === undefined && freshName
                        ? { _announced_only: true }
                        : {}),
                      ...(matched ? { _from_fork: true } : {}),
                      ...(freshName &&
                      heldName &&
                      freshName !== heldName &&
                      freshName.startsWith(heldName)
                        ? { _resend_suspect: true }
                        : {}),
                    };
                    const born = freshIsSplit
                      ? bornSplitToolCalls(
                          freshSegments.slice(1),
                          freshName,
                          idx,
                          bornExtra,
                        )
                      : [];
                    if (freshTailIsOpen && born.length > 0) {
                      openTailIds.add(born[born.length - 1].toolCallId);
                    }
                    toolCallParts.push(fresh, ...born);
                    addedToolCall = true;
                  }
                }
                const mcpStamps = (
                  chunk as { _mcp_provenance?: Record<string, unknown> }
                )._mcp_provenance;
                let stampedProvenance = false;
                if (mcpStamps && typeof mcpStamps === "object") {
                  for (const [backendId, raw] of Object.entries(mcpStamps)) {
                    const partId = resolveToolPartId(backendId);
                    const at = toolCallParts.findIndex(
                      (p) => p.toolCallId === partId,
                    );
                    if (at === -1) continue;
                    const existing = toolCallParts[at] as PositionedToolCallPart;
                    toolCallParts[at] = {
                      ...existing,
                      provenance: mergeToolProvenance(
                        existing.provenance,
                        parseToolProvenance(raw),
                      ),
                    };
                    stampedProvenance = true;
                  }
                }
                // After deltas: finish_reason can share the last name-only delta's chunk.
                if (chunk.choices?.[0]?.finish_reason) {
                  replayStateChanged ||= endProviderTurn();
                }
                const forcePublish =
                  addedToolCall || replayStateChanged || stampedProvenance;
                if (forcePublish || canPublish(streamedChars)) {
                  canPublish.published();
                  yield {
                    content: liveAssistantContent(),
                    metadata: {
                      timing: buildTiming(
                        streamStartTime,
                        totalChunks,
                        firstTokenTime,
                      ),
                      custom: liveCustom(),
                    },
                  };
                }
                continue;
              }
              if (chunk.choices?.[0]?.finish_reason) {
                replayStateChanged ||= endProviderTurn();
              }
              // extra_content can arrive with no content; do not skip it.
              if (replayStateChanged && !delta && !reasoning) {
                const replayContent = liveAssistantContent();
                if (replayContent.length > 0) {
                  canPublish.published();
                  yield {
                    content: replayContent,
                    metadata: {
                      timing: buildTiming(
                        streamStartTime,
                        totalChunks,
                        firstTokenTime,
                      ),
                      custom: liveCustom(),
                    },
                  };
                }
                continue;
              }
              if (!delta && !reasoning) {
                continue;
              }
              const textLenBeforeChunk = cumulativeText.length;
              if (waitingFirstChunk) {
                waitingFirstChunk = false;
                firstTokenTime = Date.now() - streamStartTime;
                settleFirstTokenOk();
                runtime.setGeneratingStatus(null);
              }

              if (reasoning || hasStructuredReasoning) {
                setParseThink(true);
              }
              if (reasoning) {
                if (!reasoningContentOpen) {
                  reasoningDurationTracker.startGroup();
                  appendCumulative(`<think>${markLiteralThinkTags(reasoning)}`);
                  reasoningContentOpen = true;
                  reasoningContentSeen = true;
                } else {
                  appendCumulative(markLiteralThinkTags(reasoning));
                }
              }
              if (delta) {
                if (reasoningContentOpen) {
                  closeReasoningContent();
                }
                if (reasoningContentSeen && typeof rawDelta === "string") {
                  appendCumulative(markLiteralThinkTags(delta));
                } else {
                  appendCumulative(delta);
                }
              }
              streamedChars += reasoning.length + delta.length;
              producedReplyText = true;
              const textEndsInsideThink =
                parseThink && thinkTags.endsInsideThink();
              const assistantContent = liveAssistantContent();

              const parsedReasoningGroupCount =
                countReasoningGroups(assistantContent);
              if (
                parsedReasoningGroupCount > reasoningDurationTracker.groupCount
              ) {
                reasoningDurationTracker.startGroup(
                  parsedReasoningGroupCount - 1,
                );
              }
              if (parsedReasoningGroupCount > 0) {
                // Some providers close reasoning per chunk: reopen so the timer spans the pass.
                reasoningDurationTracker.resumeGroup(
                  parsedReasoningGroupCount - 1,
                  lastReasoningGroupTextLength(assistantContent),
                );
              }
              if (
                reasoningDurationTracker.hasActiveGroup &&
                !reasoningContentOpen &&
                !structuredReasoningContinues &&
                !textEndsInsideThink
              ) {
                reasoningDurationTracker.finishGroup();
              }

              if (
                !replayStateChanged &&
                (assistantContent.length === 0 ||
                  cumulativeText.length === textLenBeforeChunk)
              ) {
                continue;
              }
              if (!replayStateChanged && !canPublish(streamedChars)) {
                continue;
              }

              if (assistantContent.length > 0) {
                canPublish.published();
                yield {
                  content: assistantContent,
                  metadata: {
                    timing: buildTiming(
                      streamStartTime,
                      totalChunks,
                      firstTokenTime,
                    ),
                    custom: liveCustom(),
                  },
                };
              }
            }
            break;
          } catch (streamError) {
            if (
              isExternalRequest &&
              !retriedWithRefreshedKey &&
              isProviderKeyRotationError(streamError)
            ) {
              retriedWithRefreshedKey = true;
              continue;
            }
            // The tool ran, so research is owed even unacknowledged, unless stopped.
            if (deepResearchHandoff.question !== null && !runSignal.aborted) {
              try {
                yield* startDeepResearch(deepResearchHandoff.question, runSignal);
                return;
              } catch (researchError) {
                toast.error("Deep research could not start", {
                  description:
                    researchError instanceof Error
                      ? researchError.message
                      : String(researchError),
                });
              }
            }
            throw streamError;
          }
        }
        if (savedReply) {
          yield {
            content: savedReply.content as ChatModelRunResult["content"],
            metadata: {
              custom: savedReply.metadata,
              timing: savedReply.metadata?.timing as MessageTiming | undefined,
            },
          };
          return;
        }
        // Deep Research card replaces this reply, unless the user already pressed Stop.
        if (deepResearchHandoff.question !== null && !runSignal.aborted) {
          try {
            yield* startDeepResearch(deepResearchHandoff.question, runSignal);
          } catch (error) {
            toast.error("Deep research could not start", {
              description:
                error instanceof Error ? error.message : String(error),
            });
          }
          return;
        }
        // Strip a trailing ${...} only when finished: per arrival it ate real text (#9098).
        if (
          isExternalRequest &&
          producedReplyText &&
          placeholderWatch.isCandidate()
        ) {
          const stripped = stripTrailingTemplatePlaceholder(cumulativeText);
          if (stripped.length !== cumulativeText.length) {
            cumulativeText = stripped;
            thinkTags.retract(cumulativeText);
            placeholderWatch.retract(cumulativeText);
          }
        }
        closeReasoningContent();
        settleFirstTokenOk();

        const sourceParts = [...carriedToolParts, ...toolCallParts].flatMap((tc) => {
          if (
            (tc.toolName !== "web_search" && tc.toolName !== "web_fetch") ||
            !tc.result
          ) {
            return [];
          }
          return parseSourcesFromResult(searchResultText(tc.result));
        });

        const meta = serverTimingState.serverMetadata;
        const resolvedTimings = resolveStreamServerTimings(serverTimingState);
        const finalTokenCount =
          meta?.usage?.completion_tokens ?? estimateTokenCount(passText());
        const finalServerTimings = withPriorServerTimings(
          resolvedTimings,
          priorTiming?.serverTimings,
        );
        const finalTokPerSec = finalServerTimings?.predicted_per_second;
        const serverPromptEvalTime = resolvedTimings?.prompt_ms;

        const cachedTokens =
          resolvedTimings?.cache_n ??
          meta?.usage?.prompt_tokens_details?.cached_tokens ??
          meta?.usage?.cache_read_input_tokens ??
          0;
        const cacheWriteTokens = usageCacheWriteTokens(meta?.usage);

        if (
          meta?.usage &&
          typeof meta.usage.prompt_tokens === "number" &&
          typeof meta.usage.completion_tokens === "number" &&
          typeof meta.usage.total_tokens === "number"
        ) {
          publishContextUsage({
            promptTokens: meta.usage.prompt_tokens,
            completionTokens: meta.usage.completion_tokens,
            totalTokens: meta.usage.total_tokens,
            ...(typeof meta.usage.context_tokens === "number"
              ? { contextTokens: meta.usage.context_tokens }
              : {}),
            cachedTokens,
            cacheWriteTokens,
          });
        }

        if (
          incompleteReason === null &&
          budgetImpliesTruncation({
            isMlx: isMlxRequest,
            maxTokens: requestedMaxTokens,
            completionTokens: meta?.usage?.completion_tokens,
            finishReason: lastFinishReason,
          })
        ) {
          incompleteReason = "length";
        }
        if (incompleteReason === "length" && !reasoningCheckpoint) {
          incompleteReason = lengthIncompleteReason(
            lengthStopCause({
              cap: requestedMaxTokens ?? null,
              contextLength: servedContextLength,
              promptTokens: meta?.usage?.prompt_tokens ?? null,
              completionTokens: windowCount,
            }),
          );
        }

        const finishedAt = Date.now();

        // Never fetch unasked pictures behind approval or after private document retrieval.
        const answerUsedPrivateDocs =
          ragEnabled ||
          projectRagEnabled ||
          messagesUsePrivateContent(messages) ||
          sideContext.some(({ pictures }) => pictures) ||
          toolCallParts.some((part) => part.toolName === "search_knowledge_base");
        // This run's values: a chat switch must not let it read another chat's level.
        const toolCallsNeedApproval = confirmToolCalls && permissionMode === "ask";
        if (
          incompleteReason === null &&
          !isExternalRequest &&
          supportsTools &&
          toolsEnabled &&
          !answerUsedPrivateDocs &&
          !toolCallsNeedApproval &&
          useChatRuntimeStore.getState().searchImages
        ) {
          const answerText = answerTextFromParts(
            buildAssistantContent(mergeContinuation(cumulativeText, { final: true })),
          );
          const subjects = missingListSubjects(answerText, toolCallParts);
          if (subjects.length > 0) {
            // AbortSignal.any is newer than the Safari floor.
            const lookupAbort = new AbortController();
            const onRunAbort = () => lookupAbort.abort();
            runAbort.signal.addEventListener("abort", onRunAbort, { once: true });
            const lookupTimer = setTimeout(() => lookupAbort.abort(), 15_000);
            try {
              const response = await authFetch(
                "/api/inference/search-images/lookup",
                {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({ subjects }),
                  signal: lookupAbort.signal,
                },
              );
              if (response.ok) {
                const data = (await response.json()) as {
                  text?: unknown;
                  images?: unknown;
                };
                const webImages = Array.isArray(data.images)
                  ? data.images.filter(isSearchImageEntry).filter(imageTitleNamesSubject)
                  : [];
                if (webImages.length > 0) {
                  const args = { image_queries: subjects };
                  toolCallParts.push({
                    type: "tool-call" as const,
                    // Ids must match ^[a-zA-Z0-9_-]+$; randomUUID is undefined over plain LAN HTTP.
                    toolCallId: `auto-images-${
                      typeof crypto !== "undefined" && "randomUUID" in crypto
                        ? crypto.randomUUID()
                        : `${Date.now()}-${Math.random().toString(36).slice(2)}`
                    }`,
                    toolName: "web_search",
                    argsText: JSON.stringify(args),
                    args,
                    result: {
                      text: typeof data.text === "string" ? data.text : "",
                      webImages,
                    },
                    textCursor: cumulativeText.length,
                  } as PositionedToolCallPart);
                }
              }
            } catch {
              // Pictures are garnish: a failed lookup leaves the answer as is.
            } finally {
              clearTimeout(lookupTimer);
              runAbort.signal.removeEventListener("abort", onRunAbort);
            }
          }
        }

        if (
          compactNow &&
          !droppedHistoryWarned &&
          !compactionMarkers?.some(
            (marker) =>
              marker.truncation.manual === true &&
              marker.truncation.checkpoint_started === true,
          )
        ) {
          if (compactionFailure) {
            toast.warning("This chat was not compacted", {
              description: `${COMPACTION_FAILURE_TEXT[compactionFailure]} Your message was sent with the full conversation. Try Compact again, or pick another compaction mode for this provider.`,
              duration: 8000,
            });
          } else {
            toast.info("This chat was not compacted", {
              description: !isCloudForCompaction
                ? "Compaction needs the conversation archive and the default checkpoint policy."
                : externalProvider?.compactionMode === "rolling"
                  ? "Drop oldest turns only drops turns once the chat is full. Pick Reset to latest turn or Summarize older turns for this provider to compact on demand."
                  : externalProvider?.compactionMode === "checkpoint"
                    ? "Compaction needs the conversation archive and a model that can use Studio's tools."
                    : "There was nothing before your latest message to summarize.",
            });
          }
        }
        const finalTiming = withPriorTiming(
          buildTiming(
            streamStartTime,
            totalChunks,
            firstTokenTime ?? serverPromptEvalTime,
            finishedAt - streamStartTime,
            finalTokenCount,
            toolCallParts.length,
            finalTokPerSec,
          ),
          priorTiming,
          finalTokPerSec,
        );

        reasoningDurationTracker.finishGroup();
        const finalContent = [
          ...buildAssistantContent(mergeContinuation(cumulativeText, { final: true })),
          ...sourceParts,
          ...documentCitationParts,
        ];
        const finalIncompleteReason =
          (tokenLimit ? "token_limit" : null) ??
          (repeating ? "repeating" : null) ??
          resolveIncompleteReason(incompleteReason, contextWindowExceeded) ??
          (quoteCut ? "quote_cut" : null) ??
          (hasRenderableContent(finalContent) ? null : "empty");
        if (continuation && !producedReplyText && !finalIncompleteReason) {
          toast("The model had nothing to add", {
            description: "It ended the reply where it already stopped.",
          });
        }
        yield {
          content: finalContent,
          metadata: {
            timing: finalTiming,
            custom: {
              ...reasoningDurationTracker.metadata(),

              openaiCodexReasoning: codexReasoningLedger,
              openaiResponsesReasoning: openAIResponsesReasoningLedger,
              claudeSteps,
              claudeParent,
              reasoningCheckpoint,
              contextTruncation,
              compactionMarkers,
              providerCompaction,
              providerCompactionAfterToolCalls,
              providerCompactionProviderType,
              providerCompactionModelId,
              providerCompactionConnectionKey:
                providerCompactionOriginConnectionKey,
              geminiContinuationReplay: geminiContinuationReplay(true),
              incomplete: finalIncompleteReason
                ? { reason: finalIncompleteReason }
                : undefined,
              generationInterrupted: generationStalled,
              anthropicRefusal: anthropicRefusalSeen || undefined,
              serverTimings: finalServerTimings ?? undefined,
              stopReason: lastFinishReason ?? undefined,
              contextUsage: meta?.usage
                ? {
                    promptTokens: meta.usage.prompt_tokens,
                    completionTokens: meta.usage.completion_tokens,
                    totalTokens: meta.usage.total_tokens,
                    ...(typeof meta.usage.context_tokens === "number"
                      ? { contextTokens: meta.usage.context_tokens }
                      : {}),
                    cachedTokens,
                    cacheWriteTokens,
                    ...usageRateDetails(meta.usage),
                    modelId: params.checkpoint,
                    ...(contextReasoningKey ? { reasoningKey: contextReasoningKey } : {}),
                    ...contextUsageMarkers([
                      ...threadBranchRecords(rawMessages),
                      { id: "", role: "assistant", content: finalContent },
                    ]),
                  }
                : undefined,
              responseDetails: buildResponseDetails(finishedAt),
              modelStamp,
              timing: finalTiming,
              ...generationCustom(),
              ...roleplayCustom,
            },
          },
        };
        if (replyReader && !runSignal.aborted) {
          runSignal.removeEventListener("abort", onAbortCancel);
          await ThreadAutosaveHandle.saveReply(resolvedThreadId);
          runtime.setToolStatus(
            liveThreadKey(serverCancel),
            translate("settings.voice.readAloud.sectionTitle"),
            serverCancel,
          );
          const speaker = characterTurn?.cast.find((member) => member.id === characterTurn.speaker.speakerId);
          const player = await readReplyAloud(finalContent, speaker, replyReader, runSignal);
          if (player && !runSignal.aborted) {
            yield { content: [...finalContent, { type: "text" as const, text: player }] };
          }
        }
      } catch (err) {
        settleFirstTokenErr(
          err instanceof Error ? err : new Error("Generation failed"),
        );
        if (!runSignal.aborted) {
          const msg = err instanceof Error ? err.message : String(err);
          if (
            minPRecoveryGuard?.isValid() &&
            shouldOfferMinPRecovery(msg, externalProvider?.providerType, params)
          ) {
            keepMinPRecovery = true;
            const cleanupTimer = setTimeout(
              () => minPRecoveryGuard.dispose(),
              8000,
            );
            const disposeRecovery = () => {
              clearTimeout(cleanupTimer);
              minPRecoveryGuard.dispose();
            };
            toast.error("Min P is incompatible with speculative decoding", {
              description: `This server requires Min P to be disabled. Set it to 0, then retry. ${msg}`,
              duration: 8000,
              action: {
                label: "Set Min P to 0",
                onClick: () => {
                  const valid = minPRecoveryGuard.isValid();
                  disposeRecovery();
                  if (valid) {
                    const state = useChatRuntimeStore.getState();
                    state.setParams(
                      { ...state.params, minPMode: "custom", minP: 0 },
                      { minPChoiceEdited: true },
                    );
                  }
                },
              },
              onDismiss: disposeRecovery,
              onAutoClose: disposeRecovery,
            });
          } else if (err instanceof GenerationLengthError) {
            toast.error("Response ran out of tokens", {
              // The error already picked Max Tokens vs Context Length advice; do not override it here.
              description:
                msg ||
                "The model used the full Max Tokens budget while thinking " +
                  "and did not produce a final answer. Increase Max Tokens in " +
                  "chat Settings or turn off thinking, then retry.",
              duration: 8000,
            });
          } else if (err instanceof ChatGenerationTerminalError) {
            if (err.generationStatus === "failed") {
              toast.error("Response interrupted", {
                description:
                  err.message ||
                  "The Unsloth backend stopped during generation.",
                duration: 8000,
              });
            }
          } else if (err instanceof StreamInterruptedError) {
            toast.error("Response interrupted", {
              description:
                "The connection dropped before the model finished. " +
                "The partial answer is kept.",
              duration: 8000,
            });
          } else if (isContextLimitError(msg)) {
            const irreducible =
              contextTruncation?.fits === false ? contextTruncation : null;
            const budget =
              irreducible?.prompt_target ?? irreducible?.context_length ?? 0;
            // latest_turn_tokens prices a whole prompt: first subtract the shared prompt floor.
            const oneTurnIsTheProblem = latestTurnIsTheProblem(
              irreducible,
              budget,
            );
            const userCanShortenIt =
              (irreducible?.latest_turn_role ?? "user") === "user";
            const tooLong =
              `${latestTurnOwnTokens(irreducible).toLocaleString()} tokens on its own, ` +
              `against the ${budget.toLocaleString()} tokens this ` +
              `${irreducible?.context_length?.toLocaleString()}-token window leaves for the prompt. ` +
              "The earlier turns were already removed and it still does not fit, so " +
              "shortening the conversation will not help. ";
            toast.error("Context limit reached", {
              description: oneTurnIsTheProblem
                ? userCanShortenIt
                  ? `This message is ${tooLong}` +
                    'Shorten this message, or raise "Context" ' +
                    "in the chat Settings panel (⚙ in the top-right)."
                  : `The last tool result is ${tooLong}` +
                    'Raise "Context" in the chat Settings panel (⚙ in the top-right), ' +
                    "or ask for less output from that tool."
                : historyCannotHelp(irreducible)
                  ?
                    "Even with every earlier turn dropped, this prompt would still be " +
                    "too long, so shortening the conversation will not help. " +
                    'Raise "Context" in the chat Settings panel (⚙ in the top-right), ' +
                    "or reduce what every request carries: the system prompt and any " +
                    "tools that are enabled."
                  :
                    "The conversation has filled the model's context window. " +
                    'Increase "Context" in the chat Settings panel (⚙ in the top-right), ' +
                    "or start a new chat.",
              duration: 8000,
            });
          } else {
            toast.error("Generation failed", {
              description: msg || "Unknown error",
            });
          }
          if (!isExternalRequest) {
            void syncInferenceStatusToStore({ includeLoras: false, quiet: true });
          }
        }
        // An explicit Stop is an abort too, but must persist its latched "cancelled" reason via the replacement yield below.
        if (!abortSignal.aborted || generationStopRequested) {
          closeReasoningContent();
          const partialText = mergeContinuation(cumulativeText, { final: true });
          const partialContent = buildAssistantContent(partialText);
          const partialTiming = withPriorTiming(
            buildTiming(
              streamStartTime,
              totalChunks,
              firstTokenTime,
              Date.now() - streamStartTime,
              estimateTokenCount(continuation ? passText() : partialText),
              toolCallParts.length,
            ),
            priorTiming,
          );
          yield {
            content: partialContent,
            metadata: {
              timing: partialTiming,
              custom: {
                ...reasoningDurationTracker.metadata(),
                claudeSteps,
                claudeParent,
                contextTruncation,
                compactionMarkers,
                providerCompaction,
                providerCompactionAfterToolCalls,
                providerCompactionProviderType,
                providerCompactionModelId,
                providerCompactionConnectionKey:
                  providerCompactionOriginConnectionKey,
                geminiContinuationReplay: geminiContinuationReplay(true),
                incomplete: {
                  reason: resolveIncompleteReason(
                    incompleteReasonAfterError(
                      incompleteReason,
                      err instanceof GenerationLengthError
                        ? lengthIncompleteReason(err.stopCause)
                        : err instanceof ChatGenerationTerminalError &&
                            err.generationStatus === "cancelled"
                          ? "cancelled"
                          : "interrupted",
                    ),
                    contextWindowExceeded,
                  ),
                },
                generationInterrupted: err instanceof StreamInterruptedError,
                timing: partialTiming,
                resumeTiming: passSoFar ? addPass(priorTiming, passSoFar()) : priorTiming,
                ...generationCustom(),
                ...roleplayCustom,
              },
            },
          };
        }
        throw err;
      } finally {
        for (const review of googleReviews.values()) review.abort();
        if (!keepMinPRecovery) minPRecoveryGuard?.dispose();
        // Always release both ids, or a claimed run with a dead stream is never recovered.
        releaseLiveGenerationRun(cancelId);
        forgetPageBoundReply(cancelId);
        if (generationRunId) releaseLiveGenerationRun(generationRunId);
        if (
          generationRunId &&
          (generationStatus === "completed" ||
            generationStatus === "failed" ||
            generationStatus === "cancelled")
        ) {
          forgetServerActiveGenerationRun(generationRunId);
        }
        runSignal.removeEventListener("abort", onAbortCancel);
        abortSignal.removeEventListener("abort", forwardAbort);
        // Resolve once: clears below drop the owner the lookup keys on.
        stopSandboxNotice?.();
        const cleanupKey = liveThreadKey(serverCancel);
        useChatRuntimeStore.getState().clearUnadoptedChatFullAccessRun(cancelId);
        const confirmStore = useChatRuntimeStore.getState();
        for (const part of toolCallParts) {
          confirmStore.clearToolConfirmation(part.toolCallId);
          confirmStore.setToolNetworkRequest(part.toolCallId, null);
        }
        runtime.setGeneratingStatus(null);
        runtime.setToolStatus(cleanupKey, null, serverCancel);
        toolOutputBuffer.flush();
        for (const liveKey of runToolLiveOutputKeys) {
          const store = useChatRuntimeStore.getState();
          const liveOutput = store.toolLiveOutput[liveKey] ?? "";
          if (liveOutput) {
            store.setToolFullOutput(liveKey, liveOutput);
          }
          store.clearToolLiveOutput(liveKey);
        }
        runToolLiveOutputKeys.clear();
        // Scoped clear: a global one wiped another chat's diffusion frame.
        runtime.clearActiveDiffusionCanvasForThread(cleanupKey);
        runtime.clearLiveGenerationForThread(cleanupKey);
        clearTimeout(warmupTimer);
        if (waitingFirstChunk) {
          if (firstTokenSettled) {
            settleFirstTokenOk();
          } else if (runSignal.aborted) {
            settleFirstTokenErr(new Error("Cancelled"));
          } else {
            settleFirstTokenErr(new Error("No tokens received"));
          }
        }
        // serverCancel scopes both clears: runs without a thread id share "__default".
        runtime.setThreadRunning(cleanupKey, false, { owner: serverCancel });
        runtime.clearThreadServerCancel(cleanupKey, serverCancel);
        if (browserTools.length > 0) endBrowserAgentRun(cancelId);
      }
    },
  } satisfies ChatModelAdapter;
  return {
    async *run(args) {
      noteRunStartedThisSession(args.unstable_assistantMessageId);
      invalidateMinPRecoveries();
      const preStreamThreadIds = preStreamRunThreadIdsForAdapter(
        args.unstable_threadId,
        useChatRuntimeStore.getState().activeThreadId,
      );
      const reservationToken = findPreStreamRunReservation(preStreamThreadIds);
      if (reservationToken) {
        adoptPreStreamRunReservation(reservationToken, preStreamThreadIds);
      }
      try {
        yield* adapter.run(args);
      } catch (error) {
        if (!args.abortSignal.aborted) {
          notifyPromptQueueRunFailed(
            args.unstable_threadId ?? preStreamThreadIds[0] ?? null,
          );
        }
        throw error;
      } finally {
        if (
          reservationToken &&
          releasePreStreamRunReservation(reservationToken) &&
          // Stopped, not failed: pausing would hold a message sent since.
          !args.abortSignal.aborted
        ) {
          notifyPromptQueueRunFailed(args.unstable_threadId ?? null);
        }
      }
    },
  };
}
