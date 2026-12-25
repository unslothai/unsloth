// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { readGenerationProgress } from "./lib/generation-progress";
import { NewChatNonceContext } from "./query-draft";
import { useAppShellReadySignal } from "@/components/app-readiness";
import { authFetch, getAuthSessionEpoch } from "@/features/auth";
import { translate } from "@/i18n";
import { isMcpToolOnly, mcpImageMappingsEnabled, projectMcpServers } from "./api/mcp-image";
import { listMcpServers } from "./api/mcp-servers-api";
import {
  classifiedAttachmentFile,
  needsAttachmentTrackInspection,
} from "@/lib/video-utils";
import { setThreadOpenReader, takeThreadOpen } from "@/lib/thread-open-prefetch";
import {
  AssistantRuntimeProvider,
  type Attachment,
  type AttachmentAdapter,
  type ChatModelAdapter,
  type CompleteAttachment,
  CompositeAttachmentAdapter,
  ExportedMessageRepository,
  type ExportedMessageRepositoryItem,
  type LocalRuntimeOptions,
  type PendingAttachment,
  type ThreadHistoryAdapter,
  type ThreadMessage,
  type unstable_RemoteThreadListAdapter,
  useAui,
  useAuiEvent,
  useAuiState,
  useLocalRuntime,
  unstable_useRemoteThreadListRuntime as useRemoteThreadListRuntime,
} from "@assistant-ui/react";
import { createAssistantStream } from "assistant-stream";
import "@/lib/assistant-ui-message-wake";
import {
  type ReactElement,
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
} from "react";
import { toast } from "sonner";
import { characterModelAnswers } from "@/features/characters/answering-model";
import { useBrowserAgentStore } from "@/features/browser/agent/agent-store";
import { ClawAwareAttachmentAdapter, isShownClawThread } from "@/features/claw";
import { browserAgentToolsForTurn } from "@/features/browser/agent/tools";
import { StudioDictationAdapter } from "./adapters/studio-dictation-adapter";
import { StudioSpeechSynthesisAdapter } from "./adapters/studio-speech-synthesis-adapter";
import { trackedSpeechAdapter } from "./voice/active-speech";
import {
  ThreadAutosaveHandle,
  createOpenAIStreamAdapter,
  hasUncountableChatAudio,
  hasUncountableChatVideo,
  messagesContainImage,
  resolveProjectId,
  mcpServerScope,
} from "./api/chat-adapter";
import {
  CHAT_HISTORY_UPDATED_EVENT,
  confirmedChatMessageIds,
  getChatMessage,
  getChatProject,
  uploadChatAttachmentOriginal,
} from "./api/chat-api";
import { forgetThreadReads } from "./api/thread-read-cache";
import { compactionDividerCount } from "@/components/assistant-ui/message-derived";
import {
  selectCodeToolNames,
  selectedToolsRunInStudio as selectToolsRunInStudio,
} from "./api/code-tool-placement";
import {
  cancelResearchRun,
  createResearchRun,
  getResearchThreadState,
  isPermanentResearchError,
} from "./api/research-api";
import {
  cancelChatGenerationRun,
  type ChatGenerationRun,
  getActiveChatGenerationRuns,
  ChatGenerationApiError,
  ChatGenerationStalledError,
  followChatGenerationRun,
  isTerminalChatGenerationRun,
  toolApprovalIsPending,
} from "./api/chat-generation-api";
import {
  TEXT_ATTACHMENT_ACCEPT,
  decodeHtmlAttachmentBytes,
  extractDocxAttachmentText,
  extractHtmlAttachmentText,
  extractOfficeAttachmentText,
  extractPdfAttachmentText,
  getDocumentAttachmentSizeError,
  getDocxAttachmentError,
  getPdfAttachmentTextError,
} from "./attachment-content";
import {
  type ChatAttachmentOriginal,
  persistAttachmentOriginals,
  reuseStagedUpload,
  type SavedAttachmentOriginals,
  savedAttachmentOriginals,
  withAttachmentOriginal,
} from "./attachment-originals";
import { failedAttachment, isLockedOfficeFile } from "./attachment-failure";
import { AudioAttachmentAdapter } from "./audio-attachment-adapter";
import { pdfPassword, pdfPasswordNeeded } from "@/lib/pdf-passwords";
import { noteAttachmentLength } from "./attachment-length";
import { readableText } from "./readable-text";
import { type Readings, addWhileReading } from "./add-while-reading";
import { toolOnlyPlaceholder } from "./sandbox-attachments";
import { DraftScopedAttachmentAdapter } from "./draft-attachment-adapter";
import {
  isBinaryPropertyList,
  isBinaryTrackerModule,
  MAX_TEXT_ATTACHMENT_BYTES,
  isBinaryOfficeTemplate,
  isCompiledFortranModule,
  isBinaryVobSubSubtitle,
  isTextAttachmentName,
  readTextAttachmentOnce,
  UndecodableTextError,
} from "./text-attachment-accept";
import {
  loadConnectionsEnabled,
  loadExternalProviders,
  parseExternalModelId,
  externalModelSupportsStudioTools,
  isExternalModelId,
  providerModelSupportsStudioTools,
  providerModelSupportsVision,
} from "./external-providers";
import {
  CHAT_IMAGE_ACCEPT,
  convertedImageType,
  getChatImageSizeError,
  normalizeChatImage,
  readChatImageDataURL,
} from "./image-normalize";
import { chatModelLoaded } from "./lib/chat-model-loaded";
import {
  MAX_OPEN_DOCUMENT_ARCHIVE_BYTES,
  type OpenDocumentAttachmentContent,
  readActiveOpenDocumentAttachmentContent,
  readOpenDocumentAttachmentContent,
} from "./open-document";
import {
  OPEN_DOCUMENT_ATTACHMENT_ACCEPT,
  RTF_ATTACHMENT_ACCEPT,
  SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS,
  TOOL_ONLY_ATTACHMENT_EXTENSIONS,
  isToolOnlyAttachmentName,
} from "./open-document-accept";
import {
  providerHostsCodeExecution,
  providerSupportsBuiltinCodeExecution,
} from "./provider-capabilities";
import { readRtfAttachmentContent } from "./rtf";
import {
  awaitThreadScopedSettingsWrite,
  getThreadSettingsEditVersion,
  THREAD_SETTINGS_REVISION_KEY,
  beginThreadScopedPairing,
  codeToolsOn,
  commitHeldThreadScopedEditsToTheirThread,
  forgetUnsentTemporaryChat,
  ownsUnsentTemporaryChat,
  threadScopedSettingsSnapshot,
  releaseHeldThreadScopedEdits,
  saveTemporaryChatSettings,
  takeTemporaryChatSettings,
  temporaryChatSettingsForRow,
  useChatRuntimeStore,
} from "./stores/chat-runtime-store";
import { useCreateImageStore } from "./stores/create-image-store";
import {
  ensureResearchRunFollowed,
  watchResearchRun,
  ingestResearchUpdate,
  useResearchRunStore,
} from "./stores/research-run-store";
import { usePromptQueueUI } from "./stores/prompt-queue-ui-store";
import { useGlobalSystemPromptStore } from "./stores/global-system-prompt-store";
import { SIDE_CHAT_TOOL_SCOPE, ToolPaneScopeContext, toolPaneScope } from "./tool-output-scope";
import { ChatProjectScopeContext } from "./chat-project-scope";
import { temporaryCharacterChatRecord } from "@/features/characters/chat-runtime";
import { useCharactersStore } from "@/features/characters/store";
import { takeTemporaryCharacterChat } from "@/features/characters/temporary-chat";
import { readThreadCreationClaim } from "./utils/chat-thread-creation-claim";
import { takeCarriedDraft } from "./utils/draft-project-pick";
import {
  claimUntitledForkTitle,
  claimUntitledRunTitle,
  noteRunStartTitle,
} from "./utils/untitled-fork-title";
import type { MessageRecord, ModelType, ThreadRecord } from "./types";
import type { OpenAIChatChunk } from "./types/api";
import {
  budgetImpliesTruncation,
  restoredAssistantStatus,
} from "./utils/continuation";
import {
  generationChunkCountsTowardTiming,
  generationChunkHasSubstantiveDelta,
  generationChunksWereDropped,
  generationIsCorroboratedLive,
  generationIsSettled,
  generationReplayMetadata,
  createRecoveryPublishSchedule,
  registerRecoveredRunStop,
  threadHasDurableGenerationRun,
  threadHasLiveGenerationRun,
  generationNeedsRecovery,
  requestParsesThinkTags,
  restoreCarriedPartsFromRaw,
  isLiveGenerationRun,
  generationRawContent,
  loadGenerationOverlaySnapshot,
  markServerActiveGenerationRunsUnknown,
  forgetServerActiveGenerationRun,
  syncServerActiveGenerationRuns,
  confirmLiveRuns,
  recoveredContentToImport,
  recoveredReasoningSummaryMetadata,
  recoveredGenerationFinalMetadata,
  replyWentWithRun,
  generationRecoveryMetadata,
  shouldPreserveGenerationMetadata,
  subscribeGenerationRecoveryTriggers,
  appendRecoveredDelta,
} from "./utils/chat-generation-recovery";
import {
  beginSavedHistoryReconciliation,
  isSavedHistoryReconciliationSuperseded,
  reconcileOrdinarySavedMessagesInView,
  subscribeThreadSwitchRecovery,
} from "./utils/saved-history-reconciliation";
import { watchRemoteHistory } from "./utils/remote-history-watch";
import { createGenerationToolRecovery } from "./utils/generation-tool-recovery";
import { providerCompactionConnectionKey } from "./utils/provider-compaction";
import {
  appendCompactionMarker,
  type CompactionMarker,
  compactionAnchorToolCallId,
  mergeContextTruncation,
} from "./utils/context-truncation";
import { registerLiveThreadView } from "./utils/live-thread-head";
import {
  cancelReplyFinishedNotification,
  notifyReplyFinished,
} from "./utils/reply-finished-notification";
import {
  markPendingThinkTag,
  parseAssistantContent,
} from "./utils/parse-assistant-content";
import {
  chatContentPartAttachmentIdFromSignature,
  chatContentPartAttachmentSignature,
  onChatAttachmentDeleted,
} from "./utils/chat-attachment-events";
import { chatHistoryClearBoundary } from "./utils/chat-history-clear-boundary";
import { useBranchHeadRecorder } from "./hooks/use-branch-head-recorder";
import { savedBranchHead } from "./utils/branch-head";
import {
  createParentResolver,
  orderBySelectedBranch,
  orderParentsFirst,
  relinkLostParents,
  resolveSavedBranchHead,
} from "./utils/message-order";
import {
  branchContextUsage,
  contextUsageMarkers,
  estimateBranch,
  revisionTotal,
  sameContextUsage,
  threadBranchRecords,
  withMessageRevision,
} from "./utils/saved-context-usage";
import {
  awaitStoredChatThreadWrites,
  deleteStoredChatThreads,
  ensureStoredChatThread,
  getSettledReply,
  getStoredChatMessage,
  getStoredChatThread,
  getStoredChatThreadReadResult,
  isExpectedBackgroundChatStorageError,
  isThreadIncognito,
  listStoredChatMessages,
  readStoredChatMessages,
  listStoredChatThreads,
  markThreadIncognito,
  registerNewThreadIdSource,
  saveStoredChatMessage,
  saveStoredChatThread,
  syncStoredChatMessages,
  trackStoredChatThreadRecord,
  unmarkThreadIncognito,
  updateStoredChatThread,
} from "./utils/chat-history-storage";
import {
  isChatThreadDeleted,
  markChatThreadDeleted,
} from "./utils/chat-thread-tombstones";
import {
  answeringCheckpoint,
  fallbackTitleFromUserText,
  titleCheckpoint,
} from "./utils/chat-title";
import { generateTitleWithModel } from "./utils/generate-title";
import { noteMessagesStored, syncExportedRepositoryToBackend } from "./utils/delete-thread-message";
import {
  ImageInputUnavailableError,
  getImageInputUnavailableReason,
} from "./utils/image-input-support";
import {
  attachmentContentText,
  attachmentsSample,
  pastedTextOf,
} from "./utils/pasted-text";
import { annotationsOfFile } from "./utils/document-annotations";
import { projectPlaceOf, withProjectPlace } from "./utils/project-files";
import { completeTextAttachment } from "./utils/queued-text-attachments";
import {
  adoptPreStreamRunReservation,
  claimPreStreamRunReservation,
  failPreStreamRunReservation,
  findPreStreamRunReservation,
  isPreStreamRunReservationCancelled,
  preStreamRunThreadIdsForRuntime,
  releasePreStreamRunReservation,
} from "./utils/pre-stream-run-reservation";
import {
  notifyPromptQueueRunFailed,
  requestTemporaryPromptQueueStop,
} from "./utils/prompt-queue-boundary";
import {
  currentContextUsageReasoningKey,
  currentContextUsageSettingsKey,
  refreshContextUsage,
  setActiveBranchReader,
  setContextUsageCountedElsewhere,
} from "./utils/refresh-context-usage";
import {
  RUN_CHECKPOINT_INTERVAL_MS,
  type RunCheckpointScheduler,
  createRunCheckpointScheduler,
} from "./utils/run-checkpoint-scheduler";
import { isAssistantLocalThreadId } from "./utils/thread-ids";
import { sanitizeThreadScopedSettings } from "./utils/thread-scoped-settings";
import { VideoAttachmentAdapter } from "./video-attachment-adapter";

setContextUsageCountedElsewhere(isShownClawThread);

function readThreadOpening(threadId: string) {
  return loadGenerationOverlaySnapshot(
    threadId,
    getActiveChatGenerationRuns,
    (id) => listStoredChatMessages(id, { view: "display" }),
  );
}
setThreadOpenReader(readThreadOpening);

const pendingHistoryAppendByMessageId = new Map<string, Promise<void>>();
const unsettledHistoryAppendIds = new Set<string>();
const pendingRunStartReadyByMessageId = new Map<
  string,
  Promise<string | undefined>
>();
const pendingRunStartThreadIdsByMessageId = new Map<string, string[]>();

function matchesAccept(file: { name: string; type: string }, accept: string): boolean {
  if (accept === "*") return true;
  const extension = `.${file.name.split(".").pop()?.toLowerCase() ?? ""}`;
  const mime = file.type.toLowerCase();
  return accept.split(",").some((entry) => {
    const token = entry.trim().toLowerCase();
    if (token.startsWith(".")) return token === extension;
    if (token.endsWith("/*")) return mime.startsWith(token.slice(0, -1));
    return token === mime;
  });
}

const UNSUPPORTED_ATTACHMENT_HINT =
  "Attach images, audio, video, PDFs, Office and OpenDocument files, e-books, email, or text and code files.";

class PreStreamAwareAttachmentAdapter implements AttachmentAdapter {
  private readonly delegate: AttachmentAdapter;
  private readonly getThreadIds: () => Array<string | null | undefined>;

  private readonly alwaysTemporary: boolean;

  constructor(
    delegate: AttachmentAdapter,
    getThreadIds: () => Array<string | null | undefined>,
    alwaysTemporary = false,
  ) {
    this.delegate = delegate;
    this.getThreadIds = getThreadIds;
    this.alwaysTemporary = alwaysTemporary;
  }

  // "*": the runtime's own check refuses silently, so add() toasts instead.
  readonly accept = "*";

  add(state: { file: File }) {
    let file = state.file;
    if (!matchesAccept(file, this.delegate.accept) && isTextAttachmentName(file.name)) {
      file = new File([file], file.name, {
        type: "text/plain",
        lastModified: file.lastModified,
      });
    }
    if (!matchesAccept(file, this.delegate.accept)) {
      const reason = `${file.name} can't be attached`;
      toast.error(reason, { description: UNSUPPORTED_ATTACHMENT_HINT });
      throw new Error(reason);
    }
    if (file !== state.file) state = { ...state, file: withProjectPlace(file, projectPlaceOf(state.file)) };
    // A composite picks its adapter synchronously from the name and MIME type, and both say "video"
    // for an audio-only 3GP recording or a TypeScript .ts, so settle that from the file's own bytes
    // first, as the native readers do. Every other file goes straight through.
    if (!needsAttachmentTrackInspection(state.file)) {
      return this.delegate.add(state);
    }
    return this.addInspected(state);
  }

  private async addInspected(state: {
    file: File;
  }): Promise<PendingAttachment> {
    const file = withProjectPlace(await classifiedAttachmentFile(state.file), projectPlaceOf(state.file));
    const added = await this.delegate.add({ ...state, file });
    if (Symbol.asyncIterator in added) {
      let last: PendingAttachment | undefined;
      for await (const value of added) last = value;
      if (!last) throw new Error("The attachment adapter yielded nothing.");
      return last;
    }
    return added;
  }

  remove(attachment: Attachment): Promise<void> {
    return this.delegate.remove(attachment);
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    const threadIds = this.getThreadIds();
    const reservationToken = findPreStreamRunReservation(threadIds);
    const incognito = this.alwaysTemporary || useChatRuntimeStore.getState().incognito;
    const epoch = getAuthSessionEpoch();
    try {
      return await withAttachmentOriginal(
        attachment,
        await this.delegate.send(attachment),
        incognito,
        epoch,
        pythonToolRunsInStudio(),
      );
    } catch (error) {
      toast.error(translate("chatComposer.toast.prepareAttachmentsFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
      if (reservationToken && failPreStreamRunReservation(reservationToken)) {
        notifyPromptQueueRunFailed(threadIds.find(Boolean) ?? null);
      }
      throw error;
    }
  }
}

const MCP_TOOL_IMAGE_MIMES = ["image/png", "image/jpeg", "image/webp"];

const MCP_LOOKUP_FAILED =
  "Could not read your MCP servers, so the image was not attached. Try again.";

async function mcpToolOnlyEnabled(): Promise<boolean | null> {
  const state = useChatRuntimeStore.getState();
  const checkpoint = state.params.checkpoint;
  const toolsSupported = parseExternalModelId(checkpoint)
    ? externalModelSupportsStudioTools(checkpoint)
    : state.supportsTools ||
      !chatModelLoaded({
        checkpoint,
        modelLoading: state.modelLoading,
        isExternalModel: false,
        residentCheckpoint: state.residentCheckpoint,
      });
  if (!toolsSupported || !state.mcpEnabledForChat) return false;
  try {
    const projectId = await resolveProjectId(state.activeThreadId ?? undefined);
    const [servers, project] = await Promise.all([
      listMcpServers(),
      projectId ? getChatProject(projectId) : null,
    ]);
    const selected = mcpServerScope(state.activeThreadId, state.mcpChatServerIds).mcp_server_ids;
    return mcpImageMappingsEnabled(projectMcpServers(projectMcpServers(servers, selected), project?.mcpServerIds));
  } catch {
    return null;
  }
}

class VisionImageAdapter implements AttachmentAdapter {
  accept = CHAT_IMAGE_ACCEPT;
  private readonly prepared = new Map<
    string,
    Promise<{ file: File; image: string } | null>
  >();
  private readonly toolOnlyIds = new Set<string>();

  async *add({
    file: picked,
  }: {
    file: File;
  }): AsyncGenerator<PendingAttachment, void> {
    const state = useChatRuntimeStore.getState();
    const checkpoint = state.params.checkpoint;
    const activeModel = state.models.find((m) => m.id === checkpoint);
    const externalSelection = parseExternalModelId(checkpoint);
    const isExternalModel = externalSelection !== null;
    const modelLoaded = chatModelLoaded({
      checkpoint,
      modelLoading: state.modelLoading,
      isExternalModel,
      residentCheckpoint: state.residentCheckpoint,
    }) && !characterModelAnswers(state);
    let externalSupportsVision: boolean | null = null;
    let externalModelLabel: string | null = null;
    if (externalSelection !== null) {
      const providers = loadConnectionsEnabled() ? loadExternalProviders() : [];
      const provider = providers.find(
        (p) => p.id === externalSelection.providerId,
      );
      externalSupportsVision = providerModelSupportsVision(
        provider?.providerType,
        externalSelection.modelId,
      );
      externalModelLabel = externalSelection.modelId;
    }
    const unavailableReason = !modelLoaded
      ? null
      : getImageInputUnavailableReason({
          activeModel,
          isExternalModel,
          externalSupportsVision,
          externalModelLabel,
          loadedIsMultimodal: state.loadedIsMultimodal,
          modelLoaded,
          loadError: state.lastModelLoadError,
          visionDisabledByUser: state.loadedVisionDisabledByUser,
          mmprojFallbackReason: state.mmprojFallbackReason,
        });
    const mcpToolOnlyState = await mcpToolOnlyEnabled();
    // Fail closed: a configured mapping may be what this read missed.
    if (mcpToolOnlyState === null) {
      // The message is the id, so a refusal that covers the whole drop toasts once.
      toast.error(MCP_LOOKUP_FAILED, { id: MCP_LOOKUP_FAILED });
      throw new Error(MCP_LOOKUP_FAILED);
    }
    const mcpToolOnly = mcpToolOnlyState;
    if (unavailableReason && !mcpToolOnly) {
      toast.error(unavailableReason, { id: unavailableReason });
      throw new ImageInputUnavailableError(unavailableReason);
    }
    if (
      mcpToolOnly &&
      (picked.size > 10 * 1024 * 1024 ||
        (!MCP_TOOL_IMAGE_MIMES.includes(picked.type) &&
          convertedImageType(picked) === null))
    ) {
      const reason =
        "Images for MCP tools must be PNG, JPEG or WebP and at most 10 MB.";
      toast.error(reason, { id: reason });
      throw new Error(reason);
    }

    if (mcpToolOnly && this.toolOnlyIds.size > 0) {
      const reason = "Only one image per message can go to MCP tools.";
      toast.error(reason, { id: reason });
      throw new Error(reason);
    }

    const sizeError = getChatImageSizeError(picked);
    if (sizeError) {
      toast.error(sizeError);
      throw new Error(sizeError);
    }
    const attachment = {
      id: crypto.randomUUID(),
      type: "image",
      name: picked.name,
      contentType: picked.type,
      file: picked,
      ...(mcpToolOnly ? { mcpToolOnly: true } : {}),
      status: { type: "requires-action", reason: "composer-send" },
    } satisfies PendingAttachment & { mcpToolOnly?: boolean };
    if (mcpToolOnly) this.toolOnlyIds.add(attachment.id);
    // The composer clears the draft before awaiting send(), so read the photo now.
    const prepared = normalizeChatImage(picked).then(async (file) => {
      if (mcpToolOnly && file.size > 10 * 1024 * 1024) {
        throw new Error("The converted image is over the 10 MB limit for MCP tools.");
      }
      return { file, image: await readChatImageDataURL(file) };
    });
    // A draft switch can close the generator at the first yield, before the await below.
    this.prepared.set(attachment.id, prepared.catch(() => null));
    yield {
      ...attachment,
      status: { type: "running", reason: "uploading", progress: 0 },
    };
    try {
      const { file } = await prepared;
      // Removed or sent while reading: yielding again would restore the chip.
      if (!this.prepared.has(attachment.id)) return;
      yield { ...attachment, name: file.name, contentType: file.type, file };
    } catch (error) {
      if (!this.prepared.delete(attachment.id)) return;
      this.toolOnlyIds.delete(attachment.id);
      toast.error(error instanceof Error ? error.message : String(error));
      throw error;
    }
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    const prepared = this.prepared.get(attachment.id);
    this.prepared.delete(attachment.id);
    this.toolOnlyIds.delete(attachment.id);
    const result = await prepared;
    if (!result) {
      // The composer already cleared the draft; throwing here would lose the text too.
      toast.error(`Could not read ${attachment.name}. The message was sent without it.`);
      return {
        id: attachment.id,
        type: "image",
        name: attachment.name,
        contentType: attachment.contentType,
        content: [],
        status: { type: "complete" },
      };
    }
    const { file, image } = result;
    const current = await mcpToolOnlyEnabled();
    if (current !== isMcpToolOnly(attachment)) {
      const reason =
        current === null
          ? MCP_LOOKUP_FAILED
          : "MCP image settings changed since this image was attached. Remove it and attach it again.";
      throw new Error(reason);
    }
    // Also flagged on the part so modelVisibleMessage drops it.
    const toolOnly = isMcpToolOnly(attachment) ? { mcpToolOnly: true } : {};
    return {
      id: attachment.id,
      type: "image",
      ...toolOnly,
      name: file.name,
      contentType: file.type,
      content: [{ type: "image", image, ...toolOnly }],
      status: { type: "complete" },
    };
  }

  async remove(attachment: { id: string }): Promise<void> {
    this.prepared.delete(attachment.id);
    this.toolOnlyIds.delete(attachment.id);
  }
}

function documentText(attachment: PendingAttachment, text: string): CompleteAttachment {
  return {
    id: attachment.id,
    type: "document",
    name: attachment.name,
    contentType: attachment.contentType,
    content: [{ type: "text", text }],
    status: { type: "complete" },
  };
}

type PdfText = { text: string; unread?: string };

class PDFAttachmentAdapter implements AttachmentAdapter {
  accept = "application/pdf";
  private readonly texts: Readings<PdfText> = new Map();

  private async read(file: File): Promise<PdfText> {
    let unread: string | undefined;
    try {
      const text = await extractPdfAttachmentText(file, {
        password: await pdfPassword(file),
        onUnread: (reason) => {
          unread = reason;
        },
      });
      return { text, unread };
    } catch (cause) {
      const password = pdfPasswordNeeded(cause);
      const message = password
        ? translate("chatComposer.attachment.locked", { name: file.name })
        : `PDF file could not be read: ${file.name}`;
      throw Object.assign(new Error(message), { password });
    }
  }

  async *add({
    file,
  }: {
    file: File;
  }): AsyncGenerator<PendingAttachment, void> {
    const sizeError = getDocumentAttachmentSizeError(file, "PDF");
    if (sizeError) {
      toast.error(sizeError);
      throw new Error(sizeError);
    }
    yield* addWhileReading(file, this.texts, () => this.read(file), ({ text, unread }) => {
      const refused = getPdfAttachmentTextError(file.name, text, pythonToolOpensAttachments());
      return {
        text,
        refused: refused && (unread ?? refused),
        warning: unread ?? (text ? undefined : translate("chatComposer.attachment.toolOnly", { name: file.name })),
      };
    });
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    const reading = this.texts.get(attachment.id) ?? this.read(attachment.file);
    this.texts.delete(attachment.id);
    const { text } = await reading;
    const error = getPdfAttachmentTextError(attachment.name, text, pythonToolOpensAttachments());
    if (error) throw new Error(error);
    return documentText(attachment, text ? `[PDF: ${attachment.name}]\n${text}` : toolOnlyPlaceholder(attachment.name));
  }

  remove(attachment: Attachment): Promise<void> {
    this.texts.delete(attachment.id);
    return Promise.resolve();
  }
}

class TextAttachmentAdapter implements AttachmentAdapter {
  // MIME is unreliable for source files, so also match by extension.
  accept = TEXT_ATTACHMENT_ACCEPT;

  async add({ file }: { file: File }): Promise<PendingAttachment> {
    // Check size before reading to avoid holding huge bytes and decoded text.
    if (file.size > MAX_TEXT_ATTACHMENT_BYTES) {
      const reason = `Text attachments are limited to ${
        MAX_TEXT_ATTACHMENT_BYTES / (1024 * 1024)
      } MB.`;
      toast.error(reason);
      throw new Error(reason);
    }
    if (await isBinaryPropertyList(file)) {
      const reason =
        "Binary property-list files aren't supported. Convert the file to text before attaching it.";
      toast.error(reason);
      throw new Error(reason);
    }
    if (await isBinaryVobSubSubtitle(file)) {
      const reason =
        "VobSub bitmap subtitles aren't supported. Convert the .sub file to SRT or VTT before attaching it.";
      toast.error(reason);
      throw new Error(reason);
    }
    if (await isBinaryTrackerModule(file)) {
      const reason =
        "Tracker .mod audio files aren't supported as text attachments.";
      toast.error(reason);
      throw new Error(reason);
    }
    if (await isCompiledFortranModule(file)) {
      const reason =
        "Compiled Fortran .mod modules aren't supported as text attachments.";
      toast.error(reason);
      throw new Error(reason);
    }
    if (await isBinaryOfficeTemplate(file)) {
      const reason =
        "Legacy Word and PowerPoint templates aren't supported as text attachments.";
      toast.error(reason);
      throw new Error(reason);
    }
    try {
      noteAttachmentLength(file, await readTextAttachmentOnce(file, pastedTextOf(file), readableText));
    } catch (error) {
      if (error instanceof UndecodableTextError) {
        toast.error(error.message);
      }
      throw error;
    }
    return {
      id: crypto.randomUUID(),
      type: "document",
      name: file.name,
      contentType: file.type,
      file,
      status: { type: "requires-action", reason: "composer-send" },
    };
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    const annotations = annotationsOfFile(attachment.file);
    const text = annotations
      ? ""
      : await readTextAttachmentOnce(attachment.file, pastedTextOf(attachment.file), readableText);
    return completeTextAttachment(attachment, text);
  }

  remove(): Promise<void> {
    return Promise.resolve();
  }
}

class HtmlAttachmentAdapter implements AttachmentAdapter {
  accept = "text/html";

  async add({ file }: { file: File }): Promise<PendingAttachment> {
    return {
      id: crypto.randomUUID(),
      type: "document",
      name: file.name,
      contentType: file.type,
      file,
      status: { type: "requires-action", reason: "composer-send" },
    };
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    const bytes = new Uint8Array(await attachment.file.arrayBuffer());
    const text = extractHtmlAttachmentText(decodeHtmlAttachmentBytes(bytes));
    return documentText(attachment, `[HTML: ${attachment.name}]\n${text}`);
  }

  remove(): Promise<void> {
    return Promise.resolve();
  }
}

async function officeFileError(file: File, reason: string): Promise<string> {
  const locked = await isLockedOfficeFile(file).catch(() => false);
  return locked ? translate("chatComposer.attachment.locked", { name: file.name }) : reason;
}

abstract class ReadDocumentAdapter implements AttachmentAdapter {
  abstract accept: string;
  protected abstract label(name: string, type: string): string;
  protected abstract read(file: File): Promise<string>;
  private readonly texts: Readings = new Map();

  add({ file }: { file: File }): AsyncGenerator<PendingAttachment, void> {
    return addWhileReading(file, this.texts, () => this.read(file));
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    const text = await (this.texts.get(attachment.id) ?? this.read(attachment.file));
    this.texts.delete(attachment.id);
    const label = this.label(attachment.name, attachment.contentType ?? "");
    return documentText(attachment, `[${label}: ${attachment.name}]\n${text}`);
  }

  remove(attachment: Attachment): Promise<void> {
    this.texts.delete(attachment.id);
    return Promise.resolve();
  }
}

class DocxAttachmentAdapter extends ReadDocumentAdapter {
  accept =
    ".docx,application/vnd.openxmlformats-officedocument.wordprocessingml.document";

  protected label = () => "DOCX";

  protected async read(file: File): Promise<string> {
    const refusal = await getDocxAttachmentError(file);
    if (refusal) throw new Error(await officeFileError(file, refusal));
    try {
      return await extractDocxAttachmentText(file);
    } catch {
      throw new Error(await officeFileError(file, `DOCX file could not be read: ${file.name}`));
    }
  }
}

const OFFICE_LABELS: Record<string, "XLSX" | "PPTX"> = {
  xlsx: "XLSX",
  xlsm: "XLSX",
  pptx: "PPTX",
};

class OfficeAttachmentAdapter extends ReadDocumentAdapter {
  accept = [
    ".xlsx,.xlsm,.pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.ms-excel.sheet.macroEnabled.12",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  ].join(",");

  protected label(name: string, type: string): "XLSX" | "PPTX" {
    const extension = name.split(".").pop()?.toLowerCase() ?? "";
    const byName = Object.hasOwn(OFFICE_LABELS, extension) ? OFFICE_LABELS[extension] : undefined;
    return byName ?? (type.includes("presentationml") ? "PPTX" : "XLSX");
  }

  protected async read(file: File): Promise<string> {
    const label = this.label(file.name, file.type);
    try {
      return await extractOfficeAttachmentText(file, label);
    } catch (cause) {
      const message = (cause as Error | undefined)?.message;
      const tooLarge = `${label} file is too large: ${file.name}`;
      throw new Error(
        message === tooLarge || message === "File is too large to preview."
          ? tooLarge
          : await officeFileError(file, `${label} file could not be read: ${file.name}`),
      );
    }
  }
}

class RtfAttachmentAdapter extends ReadDocumentAdapter {
  accept = RTF_ATTACHMENT_ACCEPT;

  protected label = () => "RTF";

  protected async read(file: File): Promise<string> {
    try {
      return (await readRtfAttachmentContent(file, file.name)).text;
    } catch (cause) {
      throw new Error(`RTF file could not be read: ${file.name}: ${(cause as Error).message}`);
    }
  }
}

class ServerDocumentAttachmentAdapter implements AttachmentAdapter {
  accept = SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS;
  // null: no text to inline, so the python tool opens the file, as when .epub/.odp were tool-only.
  private readonly texts = new Map<string, Promise<string | null>>();

  owns(id: string): boolean {
    return this.texts.has(id);
  }

  private read(file: File): Promise<string | null> {
    // Loaded on use: the first screen has no document to read.
    const text = import("./server-document").then((m) => m.extractServerDocumentText(file));
    return text.catch((cause: unknown) => {
      // Not PDFs: their originals stop at 50 MB (chat_originals.max_bytes), so a textless one here is refused.
      if (
        (cause as Error | undefined)?.name === "NoDocumentTextError" &&
        isToolOnlyAttachmentName(file.name) &&
        pythonToolOpensAttachments()
      ) {
        return null;
      }
      throw cause;
    });
  }

  add({ file }: { file: File }): AsyncGenerator<PendingAttachment, void> {
    return addWhileReading(file, this.texts, () => this.read(file));
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    const pending = this.texts.get(attachment.id) ?? this.read(attachment.file);
    this.texts.delete(attachment.id);
    const text = await pending;
    // Rechecked: without the python tool no original is kept, leaving the model only the placeholder.
    if (text === null && !pythonToolOpensAttachments()) {
      throw new Error(`${attachment.name} has no text to read. Turn on Tools so the python tool can open it.`);
    }
    return documentText(
      attachment,
      text === null ? toolOnlyPlaceholder(attachment.name) : attachmentContentText(attachment.name, text, false),
    );
  }

  remove(attachment: Attachment): Promise<void> {
    this.texts.delete(attachment.id);
    return Promise.resolve();
  }
}

class LargeDocumentFallbackAdapter implements AttachmentAdapter {
  private readonly browser: AttachmentAdapter;
  private readonly server: ServerDocumentAttachmentAdapter;

  constructor(
    browser: AttachmentAdapter,
    server: ServerDocumentAttachmentAdapter,
  ) {
    this.browser = browser;
    this.server = server;
  }

  get accept(): string {
    return this.browser.accept;
  }

  add(state: { file: File }) {
    return state.file.size > MAX_OPEN_DOCUMENT_ARCHIVE_BYTES
      ? this.server.add(state)
      : this.browser.add(state);
  }

  send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    return this.server.owns(attachment.id)
      ? this.server.send(attachment)
      : this.browser.send(attachment);
  }

  remove(attachment: Attachment): Promise<void> {
    return this.server.owns(attachment.id)
      ? this.server.remove(attachment)
      : this.browser.remove(attachment);
  }
}

/** .dot/.pot are Graphviz and gettext text unless their bytes are a Word or PowerPoint template. */
class OfficeTemplateAdapter implements AttachmentAdapter {
  accept = ".dot,.pot";
  private readonly text: AttachmentAdapter;
  private readonly server: ServerDocumentAttachmentAdapter;

  constructor(text: AttachmentAdapter, server: ServerDocumentAttachmentAdapter) {
    this.text = text;
    this.server = server;
  }

  async *add(state: { file: File }): AsyncGenerator<PendingAttachment, void> {
    if (await isBinaryOfficeTemplate(state.file)) {
      yield* this.server.add(state);
      return;
    }
    yield await (this.text.add(state) as Promise<PendingAttachment>);
  }

  send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    return this.server.owns(attachment.id)
      ? this.server.send(attachment)
      : this.text.send(attachment);
  }

  remove(attachment: Attachment): Promise<void> {
    return this.server.owns(attachment.id)
      ? this.server.remove(attachment)
      : this.text.remove(attachment);
  }
}

class OpenDocumentAttachmentAdapter implements AttachmentAdapter {
  private readonly active = new Set<string>();
  private readonly sending = new Set<string>();
  private readonly content = new Map<
    string,
    Promise<OpenDocumentAttachmentContent | null>
  >();

  accept = OPEN_DOCUMENT_ATTACHMENT_ACCEPT;

  async *add({
    file,
  }: { file: File }): AsyncGenerator<PendingAttachment, void> {
    const id = crypto.randomUUID();
    this.active.add(id);
    const attachment = {
      id,
      type: "document",
      name: file.name,
      contentType: file.type,
      file,
      status: { type: "running", reason: "uploading", progress: 0 },
    } satisfies PendingAttachment;

    yield attachment;
    const content = readActiveOpenDocumentAttachmentContent(
      file,
      file.name,
      file.type,
      () => this.active.has(id),
    );
    this.content.set(id, content);

    try {
      if ((await content) && this.active.has(id) && !this.sending.has(id)) {
        yield {
          ...attachment,
          status: { type: "requires-action", reason: "composer-send" },
        };
      }
    } catch {
      const removed = !this.active.delete(id);
      this.content.delete(id);
      if (removed || this.sending.has(id)) return;
      const message = translate("chatComposer.attachment.unreadable", { name: file.name });
      toast.error(message);
      yield failedAttachment(attachment, { message });
    }
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    this.sending.add(attachment.id);
    try {
      const content =
        (await this.content.get(attachment.id)) ??
        (await readOpenDocumentAttachmentContent(
          attachment.file,
          attachment.name,
          attachment.contentType ?? "",
        ));
      const { label, text } = content;

      return documentText(attachment, `[${label}: ${attachment.name}]\n${text}`);
    } finally {
      this.active.delete(attachment.id);
      this.content.delete(attachment.id);
      this.sending.delete(attachment.id);
    }
  }

  remove(attachment: { id: string }): Promise<void> {
    this.active.delete(attachment.id);
    this.sending.delete(attachment.id);
    this.content.delete(attachment.id);
    return Promise.resolve();
  }
}

const MAX_TOOL_ONLY_ATTACHMENT_BYTES = 200 * 1024 * 1024;

/** Whether this turn's python tool runs in Studio's sandbox; chat-adapter.ts decides it the same way. */
export function pythonToolRunsInStudio(
  state: Parameters<typeof codeToolsOn>[0] = useChatRuntimeStore.getState(),
): boolean {
  // The effective Code state, as the send path computes it: Full access turns it on locally.
  const codeToolsEnabled = codeToolsOn(state);
  const external = parseExternalModelId(state.params.checkpoint);
  if (!external) return state.supportsTools && codeToolsEnabled;
  const provider = (
    loadConnectionsEnabled() ? loadExternalProviders() : []
  ).find((p) => p.id === external.providerId);
  if (
    !provider ||
    providerModelSupportsStudioTools(
      provider.providerType,
      external.modelId,
    ) !== true
  ) {
    return false;
  }
  return selectCodeToolNames({
    codeToolsEnabled,
    hostedCodeExecutionForThisTurn: providerSupportsBuiltinCodeExecution(
      provider.providerType,
      external.modelId,
      provider.baseUrl,
      provider.apiType,
    ),
    providerHostsCodeExecution: providerHostsCodeExecution(
      provider.providerType,
      provider.baseUrl,
      provider.apiType,
    ),
  }).local.includes("python");
}

export function selectedToolsRunInStudio(
  state: Parameters<typeof codeToolsOn>[0] &
    Pick<
      ReturnType<typeof useChatRuntimeStore.getState>,
      "toolsEnabled" | "deepResearchEnabled" | "mcpEnabledForChat"
    > & { enabledMcpServers: number },
): boolean {
  const external = parseExternalModelId(state.params.checkpoint);
  const provider = external
    ? (loadConnectionsEnabled() ? loadExternalProviders() : []).find(
        (p) => p.id === external.providerId,
      )
    : undefined;
  return selectToolsRunInStudio({
    toolsEnabled: state.toolsEnabled,
    mcpEnabledForChat: state.mcpEnabledForChat,
    enabledMcpServers: state.enabledMcpServers,
    codeToolsEnabled: codeToolsOn(state),
    deepResearchEnabled: state.deepResearchEnabled,
    external: Boolean(external),
    supportsStudioTools: Boolean(
      external &&
        provider &&
        providerModelSupportsStudioTools(
          provider.providerType,
          external.modelId,
        ) === true,
    ),
    hostedCodeExecutionForThisTurn: Boolean(
      external &&
        provider &&
        providerSupportsBuiltinCodeExecution(
          provider.providerType,
          external.modelId,
          provider.baseUrl,
          provider.apiType,
        ),
    ),
    providerHostsCodeExecution: Boolean(
      provider &&
        providerHostsCodeExecution(
          provider.providerType,
          provider.baseUrl,
          provider.apiType,
        ),
    ),
  });
}

function pythonToolOpensAttachments(): boolean {
  return pythonToolRunsInStudio() && !useChatRuntimeStore.getState().incognito;
}

class ToolOnlyAttachmentAdapter implements AttachmentAdapter {
  accept = TOOL_ONLY_ATTACHMENT_EXTENSIONS;
  private readonly alwaysTemporary: boolean;
  constructor(alwaysTemporary = false) {
    this.alwaysTemporary = alwaysTemporary;
  }
  private readonly uploads = new Map<
    string,
    Promise<ChatAttachmentOriginal | null>
  >();
  private readonly uploadedAt = new Map<string, number>();

  private upload(file: File): Promise<ChatAttachmentOriginal | null> {
    return uploadChatAttachmentOriginal(file).catch(() => null);
  }

  async *add({
    file,
  }: {
    file: File;
  }): AsyncGenerator<PendingAttachment, void> {
    const refusal = !pythonToolRunsInStudio()
      ? `Turn on Tools with a model that runs the python tool to attach ${file.name}.`
      : this.alwaysTemporary || useChatRuntimeStore.getState().incognito
        ? `Temporary chats save no files, so the python tool cannot open ${file.name}.`
        : file.size > MAX_TOOL_ONLY_ATTACHMENT_BYTES
          ? `File is too large: ${file.name}`
          : null;
    if (refusal) {
      toast.error(refusal);
      throw new Error(refusal);
    }
    const attachment = {
      id: crypto.randomUUID(),
      type: "document",
      name: file.name,
      contentType: file.type,
      file,
      status: { type: "running", reason: "uploading", progress: 0 },
    } satisfies PendingAttachment;
    yield attachment;
    const upload = this.upload(file);
    this.uploads.set(attachment.id, upload);
    this.uploadedAt.set(attachment.id, Date.now());
    const original = await upload;
    if (this.uploads.get(attachment.id) !== upload) return;
    if (!original) {
      this.uploads.delete(attachment.id);
      const message = `Could not upload ${file.name}`;
      toast.error(message);
      yield failedAttachment(attachment, { message });
      return;
    }
    yield {
      ...attachment,
      status: { type: "requires-action", reason: "composer-send" },
    };
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    const original =
      (reuseStagedUpload(this.uploadedAt.get(attachment.id))
        ? await this.uploads.get(attachment.id)
        : null) ?? (await this.upload(attachment.file));
    this.uploads.delete(attachment.id);
    this.uploadedAt.delete(attachment.id);
    const text = original
      ? toolOnlyPlaceholder(attachment.name)
      : `[${attachment.name} could not be uploaded, so it cannot be read]`;
    const complete = documentText(attachment, text);
    return original ? ({ ...complete, original } as CompleteAttachment) : complete;
  }

  async remove(attachment: { id: string }): Promise<void> {
    this.uploads.delete(attachment.id);
    this.uploadedAt.delete(attachment.id);
  }
}

function extractTextParts(m: ThreadMessage | undefined): string {
  if (!m) return "";
  const content = Array.isArray(m.content) ? m.content : [];
  return content
    .filter((p): p is Extract<typeof p, { type: "text" }> => p.type === "text")
    .map((p) => p.text)
    .join("")
    .trim();
}

// A paste-only turn has its text in an attachment, so include it for the title.
function titleTextOf(m: ThreadMessage | undefined): string {
  const text = extractTextParts(m);
  if (m?.role !== "user") return text;
  const sample = attachmentsSample(m.attachments);
  if (sample.length === 0) return text;
  return text.length > 0 ? `${text}\n\n${sample}` : sample;
}

const inflightTitleByKey = new Set<string>();
const titleByRemoteId = new Map<string, Promise<string>>();

function cloneContent(
  content: ThreadMessage["content"],
): ThreadMessage["content"] {
  if (typeof content === "string") {
    return content;
  }
  return Array.isArray(content) ? JSON.parse(JSON.stringify(content)) : [];
}

function cloneAttachments(
  attachments: readonly CompleteAttachment[] | undefined,
): readonly CompleteAttachment[] {
  if (!Array.isArray(attachments)) {
    return [];
  }
  return JSON.parse(JSON.stringify(attachments.map((attachment) => ({ ...attachment, file: undefined }))));
}

function toThreadMessage(m: MessageRecord): ThreadMessage {
  const content =
    Array.isArray(m.content) && m.content.length > 0
      ? cloneContent(m.content)
      : [{ type: "text" as const, text: "" }];

  if (m.role === "user") {
    return {
      id: m.id,
      createdAt: new Date(m.createdAt),
      role: "user" as const,
      content: content as Extract<ThreadMessage, { role: "user" }>["content"],
      attachments: cloneAttachments(m.attachments),
      metadata: {
        custom: {
          ...(m.metadata?.createdAtEstimated === true ? { createdAtEstimated: true } : {}),
          ...(m.metadata?.scheduledTask ? { scheduledTask: m.metadata.scheduledTask } : {}),
          ...(typeof m.metadata?.revision === "number" ? { revision: m.metadata.revision } : {}),
          // A character chat's hidden opening and turn markers must stay hidden after a reload.
          ...(m.metadata?.roleplay ? { roleplay: m.metadata.roleplay } : {}),
          ...((m.metadata as Record<string, unknown> | undefined)?.claw
            ? { claw: (m.metadata as Record<string, unknown>).claw }
            : {}),
        },
      },
    };
  }
  if (m.role === "system") {
    const textPart = {
      type: "text" as const,
      text: content
        .filter(
          (part): part is Extract<typeof part, { type: "text" }> =>
            part.type === "text",
        )
        .map((part) => part.text)
        .join("\n"),
    };
    return {
      id: m.id,
      createdAt: new Date(m.createdAt),
      role: "system" as const,
      content: [textPart],
      metadata: {
        custom: (m.metadata as Record<string, unknown>) ?? {},
      },
    };
  }
  const custom = (m.metadata as Record<string, unknown>) ?? {};
  const savedTiming = custom.timing as
    | import("@assistant-ui/react").MessageTiming
    | undefined;
  const generationStatus = custom.generationStatus;
  const hasRunId = typeof custom.generationRunId === "string";
  const generationUnfinished =
    hasRunId &&
    (generationStatus === "queued" ||
      generationStatus === "running" ||
      generationStatus === "cancelling");
  const generationUnsettled =
    hasRunId &&
    generationStatus === "completed" &&
    custom.generationSettled !== true;
  // Never restore running from metadata alone; unverified runs show as interrupted.
  const needsGenerationRecovery =
    generationUnsettled ||
    (generationUnfinished && generationIsCorroboratedLive(custom, m.threadId));
  const restoredCustom =
    generationUnfinished &&
    !needsGenerationRecovery &&
    custom.incomplete === undefined
      ? { ...custom, incomplete: { reason: "interrupted" as const } }
      : custom;
  const restoredStatus = restoredAssistantStatus({ custom: restoredCustom });
  return {
    id: m.id,
    createdAt: new Date(m.createdAt),
    role: "assistant" as const,
    content: content as Extract<
      ThreadMessage,
      { role: "assistant" }
    >["content"],
    status: needsGenerationRecovery ? { type: "running" } : restoredStatus,
    metadata: {
      custom: restoredCustom,
      ...(savedTiming ? { timing: savedTiming } : {}),
      steps: [],
      unstable_annotations: [],
      unstable_data: [],
      unstable_state: null,
    },
  };
}

type GenerationRecovery = {
  promise: Promise<void>;
  views: Set<ReturnType<typeof useAui>>;
};

const generationRecoveries = new Map<string, GenerationRecovery>();

function scheduleGenerationRecovery(
  threadId: string,
  storedMessage: MessageRecord,
  records: MessageRecord[],
  aui: ReturnType<typeof useAui>,
): void {
  const metadata = (storedMessage.metadata ?? {}) as Record<string, unknown>;
  const runId = metadata.generationRunId;
  if (typeof runId !== "string" || !generationNeedsRecovery(metadata)) return;
  // This tab streams the run itself; a second, lagging writer would corrupt it.
  if (isLiveGenerationRun(runId)) return;
  const existingRecovery = generationRecoveries.get(runId);
  if (existingRecovery) {
    existingRecovery.views.add(aui);
    return;
  }
  const views = new Set([aui]);
  const history = orderBySelectedBranch(records, storedMessage.id).slice(0, -1);

  const recovery = (async () => {
    let cursor = Number(metadata.generationSeq ?? 0);
    if (!Number.isSafeInteger(cursor) || cursor < 0) cursor = 0;
    const stored = generationRawContent(storedMessage.content);
    const restartEmptyReplay = stored.raw.length === 0 && stored.carried.length === 0;
    if (restartEmptyReplay) cursor = 0;
    const carried = stored.carried;
    // Keyed exactly as the live stream (toolConfirmationScopeId) so cards are the same.
    const toolRecovery = createGenerationToolRecovery(carried, runId, cursor, {
      register: (partId, approvalId, sessionId, toolName, mcpConnection) =>
        useChatRuntimeStore
          .getState()
          .setToolConfirmation(
            partId,
            approvalId,
            sessionId,
            `${sessionId || "_default"}:${threadId}`,
            threadId,
            undefined,
            runId,
            undefined,
            toolName,
            undefined,
            mcpConnection,
          ),
      resolve: (partId) =>
        useChatRuntimeStore.getState().clearToolConfirmation(partId),
    });
    // Settled before disarmAll so an arm cannot land after the run is over.
    let seededApprovals: Promise<void> | null = null;
    let { raw, reasoningOpen } = stored;
    let splitReasoningSeen = metadata.splitReasoningSeen === true;
    // The live stream marked a trailing tag fragment only when reasoning arrived split out.
    if (splitReasoningSeen) raw = markPendingThinkTag(raw);
    let parseThink = metadata.parseThinkTags !== false;
    let completionTokens: number | undefined;
    let recoveryUsage:
      | {
          prompt_tokens?: unknown;
          completion_tokens?: unknown;
          total_tokens?: unknown;
          prompt_tokens_details?: { cached_tokens?: unknown };
          cache_creation_input_tokens?: unknown;
          cache_read_input_tokens?: unknown;
        }
      | undefined = (metadata.generationRecoveryUsage as typeof recoveryUsage) ?? undefined;
    let recoveryTimings: Record<string, unknown> | undefined =
      (metadata.generationRecoveryTimings as Record<string, unknown>) ?? undefined;
    let firstChunkAt =
      typeof metadata.generationFirstChunkAt === "number" &&
      Number.isFinite(metadata.generationFirstChunkAt)
        ? metadata.generationFirstChunkAt
        : undefined;
    let totalChunks = Number(metadata.generationChunkCount ?? 0);
    if (!Number.isSafeInteger(totalChunks) || totalChunks < 0) totalChunks = 0;
    let quoteCut =
      (metadata.incomplete as { reason?: unknown } | undefined)?.reason ===
      "quote_cut";
    let currentMetadata = { ...metadata };
    let stopped = false;
    const serverCancel = () => {
      stopped = true;
      void cancelChatGenerationRun(runId).catch(() => {});
    };
    const runtime = useChatRuntimeStore.getState();
    runtime.registerThreadServerCancel(threadId, serverCancel);
    const unregisterStop = registerRecoveredRunStop(threadId, serverCancel);
    runtime.setThreadRunning(threadId, true, {
      local: true,
      owner: serverCancel,
    });

    // Save and finalisation share one rebuild, or names lag or are empty.
    const rebuild = () =>
      toolRecovery.withSources(
        restoreCarriedPartsFromRaw(
          reasoningOpen ? `${raw}</think>` : raw,
          carried,
          { parseThink },
        ),
      ) as MessageRecord["content"];
    const toolNames = (content: MessageRecord["content"]): string[] =>
      (Array.isArray(content) ? content : []).flatMap((part) => {
        const card = part as { type?: string; toolName?: unknown };
        return card.type === "tool-call" && typeof card.toolName === "string"
          ? [card.toolName]
          : [];
      });

    let serverWrites = false;
    let republish: ReturnType<typeof setTimeout> | null = null;
    let republishes = 0;
    let lastRunning = true;
    /** `running` is passed in: a stalled follow settles while the run is non-terminal. */
    const commit = async (
      nextMetadata: Record<string, unknown>,
      running: boolean,
      save = true,
      content = rebuild(),
    ) => {
      currentMetadata = nextMetadata;
      lastRunning = running;
      if (save && !serverWrites) {
        await saveStoredChatMessage({
          id: storedMessage.id,
          threadId,
          parentId: storedMessage.parentId ?? null,
          role: "assistant",
          content,
          metadata: nextMetadata,
          createdAt: storedMessage.createdAt,
        }).catch(() => {
          // A newer server status can reject this save; settlement retries with full content.
        });
      }

      let shown = false;
      for (const view of views) {
        const listItem = view.threadListItem().getState();
        if (
          listItem.remoteId !== threadId ||
          listItem.id !== view.threads().getState().mainThreadId
        )
          continue;
        try {
          const exported = view.thread().export();
          shown ||= exported.messages.some((item) => item.message.id === storedMessage.id);
          const messages = exported.messages.map((item) =>
            item.message.id === storedMessage.id
              ? {
                  ...item,
                  message: {
                    ...item.message,
                    content: recoveredContentToImport(
                      item.message.content,
                      content,
                    ),
                    status: running
                      ? { type: "running" as const }
                      : restoredAssistantStatus({ custom: nextMetadata }),
                    metadata: {
                      ...item.message.metadata,
                      custom: nextMetadata,
                    },
                  } as ThreadMessage,
                }
              : item,
          );
          view.thread().import({ ...exported, messages });
        } catch {
          // Storage remains authoritative if the thread unmounted between awaits.
        }
      }
      if (!shown && serverWrites && running && republish === null && republishes < 40) {
        republishes += 1;
        republish = setTimeout(() => {
          republish = null;
          if (lastRunning) void commit(currentMetadata, true, false);
        }, 250);
      }
    };

    const dropFromViews = () => {
      for (const view of views) {
        const listItem = view.threadListItem().getState();
        if (listItem.remoteId !== threadId) continue;
        try {
          const exported = view.thread().export();
          const dropped = exported.messages.find((item) => item.message.id === storedMessage.id);
          if (!dropped) continue;
          const messages = exported.messages.filter((item) => item !== dropped);
          const headId =
            exported.headId === storedMessage.id ? dropped.parentId : exported.headId;
          view.thread().import({ ...exported, headId, messages });
        } catch {
        }
      }
    };

    const schedule = createRecoveryPublishSchedule(RUN_CHECKPOINT_INTERVAL_MS);
    let pendingHandoff = false;
    const publish = async (run: ChatGenerationRun) => {
      const status = run.status;
      const runModel = useChatRuntimeStore
        .getState()
        .models.find((model) => model.id === run.requestPayload.model);
      const lengthLimited =
        run.finishReason === "length" ||
        budgetImpliesTruncation({
          isMlx: runModel?.isMlx === true,
          maxTokens: run.requestPayload.max_tokens,
          completionTokens,
          finishReason: run.finishReason,
        });
      let nextMetadata = generationRecoveryMetadata({
        current: currentMetadata,
        runId,
        status,
        cursor,
        lastEventSeq: run.lastEventSeq,
        lengthLimited,
        quoteCut,
        firstChunkAt,
        totalChunks,
        usage: recoveryUsage,
        timings: recoveryTimings,
      });
      if (nextMetadata.generationSettled === true) {
        const content = rebuild();
        nextMetadata = recoveredGenerationFinalMetadata({
          current: nextMetadata,
          run,
          usage: recoveryUsage,
          timings: recoveryTimings,
          firstChunkAt,
          totalChunks,
          toolCalls: toolNames(content),
          markers: contextUsageMarkers([
            ...history,
            { id: storedMessage.id, role: "assistant", content },
          ]),
        });
      }
      const settled = nextMetadata.generationSettled === true;
      if (settled && serverWrites) {
        // The producer's saved row is final (it carries metadata the events lack); no row: drop the stream.
        const saved = await getChatMessage(threadId, storedMessage.id).catch(() => undefined);
        if (saved === null) {
          dropFromViews();
          return;
        }
        if (saved?.metadata) nextMetadata = { ...nextMetadata, ...saved.metadata };
      }
      // A completed snapshot can precede the hidden tool replay; keep it unsettled until research binds it.
      pendingHandoff = settled && (status === "completed" || status === "failed") &&
        !!run.requestPayload.research_handoff && !run.cancelRequested && !stopped;
      if (pendingHandoff) nextMetadata.generationSettled = false;
      await commit(
        nextMetadata,
        generationNeedsRecovery(nextMetadata),
        schedule.takeSave(settled),
      );
    };
    const caughtUp = (run: ChatGenerationRun) =>
      schedule.shouldPublish(
        cursor,
        generationIsSettled(run.status, cursor, run.lastEventSeq),
      );

    let researchQuestion: string | null = null;
    let lastRun: ChatGenerationRun | undefined;
    try {
      let lastPublishedStatus = "";
      let identityValidated = false;
      // Catch the follower's no-progress deadline throw here, or the message stays running forever.
      let followStalled = false;
      try {
        for await (const update of followChatGenerationRun(runId, {
          replayFrom: toolRecovery.replayFrom,
        })) {
          if (!identityValidated) {
            if (
              update.run.id !== runId ||
              update.run.threadId !== threadId ||
              update.run.assistantMessageId !== storedMessage.id
            ) {
              return;
            }
            serverWrites =
              (update.run.requestPayload as { contentWriter?: unknown } | undefined)
                ?.contentWriter === "server";
            if (cursor === 0 && raw.length === 0) {
              const requestMessages = update.run.requestPayload.messages;
              const lastRequestMessage = Array.isArray(requestMessages)
                ? requestMessages.at(-1)
                : undefined;
              if (
                lastRequestMessage?.role === "assistant" &&
                typeof lastRequestMessage.content === "string"
              ) {
                // The placeholder is empty until the first save, so seed replay from the request.
                raw = lastRequestMessage.content;
              }
            }
            // Re-arm parked approvals only while the run can still be answered.
            if (!isTerminalChatGenerationRun(update.run)) {
              // Not awaited: awaiting holds /events closed, and /events marks the run attended.
              seededApprovals = toolRecovery.armSeededApprovals(
                update.run.requestPayload?.session_id,
                (approvalId) =>
                  toolApprovalIsPending(
                    approvalId,
                    typeof update.run.requestPayload?.session_id === "string"
                      ? update.run.requestPayload.session_id
                      : "",
                  ),
              );
              seededApprovals.catch(() => {});
            }
            if (typeof metadata.parseThinkTags !== "boolean") {
              parseThink = requestParsesThinkTags(update.run.requestPayload);
              currentMetadata = {
                ...currentMetadata,
                parseThinkTags: parseThink,
              };
            }
            schedule.attach(update.run.lastEventSeq);
            identityValidated = true;
          }
          lastRun = update.run;
          if (update.event && generationChunksWereDropped(cursor, update.event.seq)) {
            const saved = await getSettledReply(threadId, storedMessage.id);
            if (saved) {
              forgetServerActiveGenerationRun(runId);
              await commit(saved.metadata ?? {}, false, false, saved.content);
              return;
            }
          }
          let advanced = false;
          let recoveredProviderCompaction: ReturnType<
            typeof toolRecovery.apply
          >;
          const handedOff = researchQuestion !== null;
          if (update.event?.type === "chunk") {
            recoveredProviderCompaction = toolRecovery.apply(
              update.event.payload,
              raw.length,
              update.event.seq,
              update.run.requestPayload.session_id,
            );
            researchQuestion = toolRecovery.researchQuestion();
          }
          if (update.event && update.event.seq > cursor) {
            advanced = true;
            cursor = update.event.seq;
            if (update.event.type === "chunk" && !handedOff) {
              const chunk = update.event.payload as {
                _admissionStatus?: { state?: unknown; reason?: unknown };
                _generationProgress?: unknown;
                _reasoningDurationMs?: unknown;
                usage?: {
                  prompt_tokens?: unknown;
                  completion_tokens?: unknown;
                  total_tokens?: unknown;
                  prompt_tokens_details?: { cached_tokens?: unknown };
                  cache_creation_input_tokens?: unknown;
                  cache_read_input_tokens?: unknown;
                };
                timings?: Record<string, unknown>;
                choices?: Array<{ delta?: unknown }>;
                context_truncated?: OpenAIChatChunk["context_truncated"];
                quote_cut?: boolean;
              };
              if (
                caughtUp(update.run) &&
                (chunk as { _toolEvent?: { type?: unknown } })._toolEvent?.type === "tool_end"
              ) {
                useChatRuntimeStore.getState().clearLiveGenerationForThread(threadId);
              }
              if ("_admissionStatus" in chunk) {
                if (caughtUp(update.run)) {
                  const admissionStatus = chunk._admissionStatus ?? {};
                  const store = useChatRuntimeStore.getState();
                  if (admissionStatus.state === "waiting") {
                    store.setToolStatus(
                      threadId,
                      admissionStatus.reason === "context_capacity"
                        ? translate("settings.chat.admissionContextCapacity")
                        : translate("settings.chat.admissionServingSlot"),
                      serverCancel,
                    );
                  } else {
                    store.setToolStatus(threadId, null, serverCancel);
                  }
                }
                continue;
              }
              // Live figures only once caught up: a replayed backlog would flash every old sample.
              if ("_generationProgress" in chunk) {
                if (caughtUp(update.run)) {
                  const progress = readGenerationProgress(chunk._generationProgress);
                  const store = useChatRuntimeStore.getState();
                  if (progress?.phase === "prefill") {
                    store.setLivePrefill(threadId, progress.prefill);
                  } else if (progress?.phase === "decode") {
                    store.setLiveDecode(threadId, progress.decode);
                  } else if (progress?.phase === "compacting") {
                    store.setLiveCompacting(threadId, true);
                  } else if (progress?.phase === "compaction_failed") {
                    store.setLiveCompacting(threadId, false);
                  }
                  // A frame can end the replay: show what it rebuilt, or a replayed tool result stays hidden.
                  if (update.run.status !== lastPublishedStatus) {
                    lastPublishedStatus = update.run.status;
                    await publish(update.run);
                  }
                }
                continue;
              }
              if ("_reasoningDurationMs" in chunk) {
                currentMetadata = recoveredReasoningSummaryMetadata(
                  currentMetadata,
                  chunk._reasoningDurationMs,
                );
                if (caughtUp(update.run)) {
                  lastPublishedStatus = update.run.status;
                  await publish(update.run);
                }
                continue;
              }
              if (generationChunkCountsTowardTiming(chunk)) {
                totalChunks += 1;
              }
              if (generationChunkHasSubstantiveDelta(chunk)) {
                firstChunkAt ??= update.event.createdAt;
              }
              if (chunk.context_truncated) {
                useChatRuntimeStore.getState().setLiveCompacting(threadId, false);
                const toolCalls = carried
                  .map((entry) => entry.part as { type?: unknown } | null)
                  .filter((part) => part?.type === "tool-call") as Array<{
                  toolCallId?: unknown;
                  toolName?: unknown;
                }>;
                currentMetadata = {
                  ...currentMetadata,
                  contextTruncation: mergeContextTruncation(
                    currentMetadata.contextTruncation as OpenAIChatChunk["context_truncated"],
                    chunk.context_truncated,
                  ),
                  compactionMarkers: appendCompactionMarker(
                    currentMetadata.compactionMarkers as CompactionMarker[] | undefined,
                    chunk.context_truncated,
                    compactionAnchorToolCallId(toolCalls, chunk.context_truncated),
                  ),
                };
              }
              if (recoveredProviderCompaction) {
                const sourceProviderType = update.run.requestPayload.provider_type;
                const sourceModelId =
                  update.run.requestPayload.external_model ??
                  update.run.requestPayload.model;
                currentMetadata = {
                  ...currentMetadata,
                  ...recoveredProviderCompaction,
                  providerCompactionProviderType:
                    typeof sourceProviderType === "string"
                      ? sourceProviderType
                      : undefined,
                  providerCompactionModelId:
                    typeof sourceModelId === "string"
                      ? sourceModelId
                      : undefined,
                  providerCompactionConnectionKey:
                    providerCompactionConnectionKey(
                      update.run.requestPayload.provider_id,
                      update.run.requestPayload.provider_base_url,
                      update.run.requestPayload.provider_api_type,
                    ),
                };
              }
              if (chunk.quote_cut === true) quoteCut = true;
              if (chunk.usage) recoveryUsage = chunk.usage;
              if (chunk.timings) recoveryTimings = chunk.timings;
              if (typeof chunk.usage?.completion_tokens === "number") {
                completionTokens = chunk.usage.completion_tokens;
              }
              const wasParsing = parseThink;
              const wasSplit = splitReasoningSeen;
              ({ raw, reasoningOpen, parseThink, splitReasoningSeen } =
                appendRecoveredDelta(
                  { raw, reasoningOpen, parseThink, splitReasoningSeen },
                  chunk.choices?.[0]?.delta,
                ));
              if (parseThink && !wasParsing) {
                currentMetadata = { ...currentMetadata, parseThinkTags: true };
              }
              if (splitReasoningSeen && !wasSplit) {
                currentMetadata = { ...currentMetadata, splitReasoningSeen: true };
              }
            }
          }
          if (update.event && !advanced && update.run.requestPayload.research_handoff) continue;
          const shouldPublish =
            caughtUp(update.run) &&
            ((update.event?.type === "chunk" && advanced) ||
              update.run.status !== lastPublishedStatus ||
              generationIsSettled(
                update.run.status,
                cursor,
                update.run.lastEventSeq,
              ));
          if (shouldPublish) {
            lastPublishedStatus = update.run.status;
            await publish(update.run);
          }
          if (isTerminalChatGenerationRun(update.run)) {
            // Disarm in the finally covers every exit; a stale mapping would cap later streams.
            forgetServerActiveGenerationRun(runId);
          }
        }
      } catch (error) {
        if (!(error instanceof ChatGenerationStalledError)) throw error;
        followStalled = true;
      }
      if (followStalled) notifyPromptQueueRunFailed(threadId);
      if (
        researchQuestion !== null &&
        !followStalled && !stopped &&
        // The successful tool marker precedes the model's acknowledgement, which can fail.
        (lastRun?.status === "completed" || lastRun?.status === "failed") &&
        !lastRun.cancelRequested &&
        lastRun.id === runId && lastRun.threadId === threadId &&
        lastRun.assistantMessageId === storedMessage.id &&
        cursor >= lastRun.lastEventSeq
      ) {
        try {
          const state = await getResearchThreadState(threadId);
          const matches = (active: typeof state.activeRun) =>
            active?.assistantMessageId === storedMessage.id &&
            active.userMessageId === lastRun?.userMessageId ? active : null;
          let researchRun = matches(state.activeRun);
          if (!researchRun && !state.hasRun && !state.activeRun && !stopped) {
            const saved = lastRun.requestPayload.research_handoff;
            if (!saved?.inferenceRequest) {
              throw new Error("The original research settings are unavailable. Please resend the question.");
            }
            try {
              researchRun = await createResearchRun({
                ...saved,
                recoveredGenerationId: runId,
                threadId,
                userMessageId: lastRun.userMessageId,
                assistantMessageId: storedMessage.id,
                ...(researchQuestion ? { question: researchQuestion } : {}),
              });
            } catch (error) {
              researchRun = matches((await getResearchThreadState(threadId)).activeRun);
              if (!researchRun) throw error;
            }
          }
          if (researchRun && !stopped) {
            const { id, retryCount = 0 } = researchRun;
            ensureResearchRunFollowed(id, researchRun);
            const cancel = () => {
              void cancelResearchRun(id, retryCount).catch(() => {});
            };
            runtime.registerThreadServerCancel(threadId, cancel);
            runtime.setThreadRunning(threadId, true, { owner: cancel });
            void (async () => {
              try {
                for await (const update of watchResearchRun(id)) {
                  if ((update.retryCount ?? 0) !== retryCount) break;
                }
              } catch {
                // The store reports connection errors to the research panel.
              } finally {
                runtime.clearThreadServerCancel(threadId, cancel);
                runtime.setThreadRunning(threadId, false, { owner: cancel });
              }
            })();
            await commit(
              {
                ...currentMetadata,
                generationSettled: true,
                incomplete: undefined,
                researchRunId: researchRun.id,
                researchRun,
                serverManaged: true,
                serverRevision: researchRun.lastEventSeq,
              },
              false,
              false,
            );
          }
        } catch (error) {
          if (!stopped) {
            toast.error("Deep research could not start", {
              description: error instanceof Error ? error.message : String(error),
            });
          }
          if (
            pendingHandoff &&
            !stopped &&
            !isPermanentResearchError(error) &&
            lastRun.requestPayload.research_handoff?.inferenceRequest
          ) {
            await commit(currentMetadata, false, false);
            return;
          }
        }
      }
      if (pendingHandoff && currentMetadata.generationSettled !== true && !followStalled) {
        await commit({ ...currentMetadata, generationSettled: true }, false);
      }
      if (followStalled || generationNeedsRecovery(currentMetadata)) {
        // Fence the run server-side, or create_run 409s; a producer-written run is the producer's to end.
        if (!serverWrites) serverCancel();
        // The follow hit its no-progress deadline; settle the reply, keeping replayed content.
        await commit(
          {
            ...currentMetadata,
            ...generationReplayMetadata({
              cursor,
              firstChunkAt,
              totalChunks,
              usage: recoveryUsage,
              timings: recoveryTimings,
            }),
            incomplete: { reason: "interrupted" as const },
            // Stops another follower starting; history.load clears it if the server still has the run.
            generationLocallyInterrupted: true,
          },
          false,
        );
      }
    } catch (error) {
      if (
        error instanceof ChatGenerationApiError &&
        error.status === 404 &&
        (await replyWentWithRun(serverWrites, restartEmptyReplay, () =>
          getChatMessage(threadId, storedMessage.id),
        ))
      ) {
        dropFromViews();
        return;
      }
      throw error;
    } finally {
      useChatRuntimeStore.getState().clearLiveGenerationForThread(threadId);
      // EVERY exit, not just the terminal one: a permanent follower error (another tab deletes the
      // thread, the run row cascades, the request 404s) throws past the terminal branch into the
      // outer catch, leaving a seeded card in the global store for the session. `soleRequest` counts
      // entries, so a later real approval reads as non-sole and loses its Enter/Escape chords.
      // Joined first because the arming is no longer awaited at its call site, so without this a
      // late arm lands after the disarm and leaves the card up on a finished run.
      unregisterStop();
      if (seededApprovals) await seededApprovals.catch(() => {});
      toolRecovery.disarmAll();
      const store = useChatRuntimeStore.getState();
      store.setToolStatus(threadId, null, serverCancel);
      store.setThreadRunning(threadId, false, { owner: serverCancel });
      store.clearThreadServerCancel(threadId, serverCancel);
    }
  })()
    .catch(() => {})
    .finally(() => generationRecoveries.delete(runId));
  generationRecoveries.set(runId, { promise: recovery, views });
}

const temporaryThreadCreation = new Map<
  string,
  { modelId: string; modelGgufVariant: string | null | undefined; createdAt: number; memoryOff?: boolean }
>();

export async function ensureThreadRecord({
  threadId,
  modelType,
  pairId,
  projectId,
  incognito,
  neverSent,
  modelId,
  modelGgufVariant,
  createdAt,
  title,
  settings,
  memoryOff,
}: {
  threadId: string;
  modelType: ModelType;
  pairId?: string;
  projectId?: string | null;
  incognito?: boolean;
  neverSent?: boolean;
  modelId?: string;
  modelGgufVariant?: string | null;
  createdAt?: number;
  title?: string;
  settings?: ThreadRecord["settings"];
  memoryOff?: boolean;
}): Promise<void> {
  if (isChatThreadDeleted(threadId)) {
    return;
  }
  // Snapshot synchronously before the await, so later toggles cannot change a retry's identity.
  const runtimeStateAtInit = useChatRuntimeStore.getState();
  const incognitoAtInit = incognito ?? runtimeStateAtInit.incognito;
  const modelIdAtInit = modelId ?? runtimeStateAtInit.params.checkpoint ?? "";
  const modelGgufVariantAtInit =
    modelGgufVariant !== undefined
      ? modelGgufVariant
      : runtimeStateAtInit.activeGgufVariant;
  const createdAtInit = createdAt ?? Date.now();
  // Gate on the caller knowing the thread is new: `__LOCALID_` ids are permanent for all chats.
  const creation = {
    modelId: modelIdAtInit,
    modelGgufVariant: modelGgufVariantAtInit,
    createdAt: createdAtInit,
    memoryOff,
  };
  if (incognitoAtInit && neverSent) {
    markThreadIncognito(threadId);
    temporaryThreadCreation.set(threadId, creation);
    return;
  }
  // A point lookup, not a listing: must not scale with chat count.
  const existing = await getStoredChatThread(threadId);
  if (existing) {
    // Only saving a temporary chat passes these, so the row is from a save that failed later.
    if (title || settings) await updateStoredChatThread(threadId, { title, settings });
    return;
  }
  // After the row check, so an already-persisted thread is never tagged temporary.
  if (incognitoAtInit) {
    markThreadIncognito(threadId);
    temporaryThreadCreation.set(threadId, creation);
    return;
  }

  const record: ThreadRecord = {
    id: threadId,
    title: title ?? "New Chat",
    modelType,
    modelId: modelIdAtInit,
    modelGgufVariant: modelGgufVariantAtInit,
    pairId,
    projectId: projectId ?? null,
    archived: false,
    createdAt: createdAtInit,
    ...(settings && { settings }),
    ...(memoryOff && { memoryOff }),
  };

  try {
    await saveStoredChatThread(record);
  } catch (error) {
    // assistant-ui can overlap first-message persistence, so a concurrent create is success.
    const existingAfterRace = await getStoredChatThread(threadId).catch(
      () => undefined,
    );
    if (existingAfterRace) {
      return;
    }
    throw error;
  }
}

/** Parents before children, so every saved message's parent already exists. */
function parentsFirst(
  items: readonly ExportedMessageRepositoryItem[],
): ExportedMessageRepositoryItem[] {
  return orderParentsFirst(
    items.map((item) => ({ item, id: item.message.id, parentId: item.parentId })),
  ).map(({ item }) => item);
}

/** Save a temporary chat to history in one transaction: a failure leaves at most an empty row,
 *  which a retry reuses. */
export async function persistTemporaryThread({
  threadId,
  modelType,
  messages,
}: {
  threadId: string;
  modelType: ModelType;
  messages: readonly ExportedMessageRepositoryItem[];
}): Promise<SavedAttachmentOriginals> {
  unmarkThreadIncognito(threadId);
  try {
    const times = messages
      .map(({ message }) => message.createdAt?.getTime?.())
      .filter((time): time is number => typeof time === "number");
    const creation = temporaryThreadCreation.get(threadId);
    const character = temporaryCharacterChatRecord(threadId);
    await ensureThreadRecord({
      threadId,
      modelType,
      projectId: null,
      incognito: false,
      ...(creation && {
        modelId: creation.modelId,
        modelGgufVariant: creation.modelGgufVariant,
        memoryOff: creation.memoryOff,
      }),
      createdAt:
        creation?.createdAt ?? (times.length > 0 ? Math.min(...times) : Date.now()),
      // On the row itself, so a chat is never saved without its settings.
      ...(character
        ? {
            title: character.title,
            settings: threadScopedSettingsSnapshot(threadId) ?? character.settings,
          }
        : { settings: temporaryChatSettingsForRow(threadId) }),
    });
    // Before the messages, so a failed save never leaves a transcript without its characters.
    const scene = character ? await character.saveScene() : null;
    const epoch = getAuthSessionEpoch();
    const records: MessageRecord[] = await Promise.all(parentsFirst(messages).map(async ({ parentId, message }) => {
      // Upload in-memory documents now, before the File is lost to JSON.
      const attachments =
        message.role === "user"
          ? cloneAttachments(await persistAttachmentOriginals(message.attachments, epoch))
          : [];
      const metadata = message.metadata?.custom as
        | Record<string, unknown>
        | undefined;
      return {
        id: message.id,
        threadId,
        parentId: parentId ?? null,
        role: message.role,
        content: cloneContent(message.content),
        ...(attachments.length > 0 && { attachments }),
        ...(metadata && { metadata }),
        createdAt: message.createdAt?.getTime?.() ?? Date.now(),
      };
    }));
    await syncStoredChatMessages(threadId, records, { pruneMissing: false });
    temporaryThreadCreation.delete(threadId);
    saveTemporaryChatSettings(threadId);
    if (character) character.saved(scene);
    return savedAttachmentOriginals(records);
  } catch (error) {
    markThreadIncognito(threadId);
    throw error;
  }
}

function createStudioDbAdapter(
  modelType: ModelType,
  pairId?: string,
  projectId?: string | null,
  listThreads = true,
  newThreadSwitchStateRef?: { current: NewThreadSwitchState },
  detached = false,
): unstable_RemoteThreadListAdapter {
  return {
    async fetch(remoteId: string) {
      const thread = await getStoredChatThread(remoteId);
      if (!thread) {
        throw new Error(`Thread ${remoteId} not found`);
      }
      return {
        remoteId: thread.id,
        // Always regular, or assistant-ui unarchives a chat when opened.
        status: "regular",
        title: thread.title,
      };
    },

    async list() {
      if (!listThreads) {
        return { threads: [] };
      }
      let threads: ThreadRecord[];
      try {
        threads = await listStoredChatThreads({
          modelType,
          pairId,
          ...(projectId !== undefined ? { projectId } : {}),
        });
      } catch (error) {
        if (!isExpectedBackgroundChatStorageError(error)) {
          throw error;
        }
        threads = [];
      }
      return {
        threads: threads.map((t) => ({
          status: (t.archived ? "archived" : "regular") as
            | "archived"
            | "regular",
          remoteId: t.id,
          title: t.title,
        })),
      };
    },

    initialize(threadId: string) {
      // Recorded synchronously: a pending attachment may finish after several later drafts.
      const attachmentDraft = getAttachmentDraft(newThreadSwitchStateRef?.current, threadId);
      // Tracked, not awaited: assistant-ui withholds the first message until this resolves.
      const claim = readThreadCreationClaim(threadId);
      const runtimeStateAtInit = useChatRuntimeStore.getState();
      const incognitoAtInit = detached || (claim ? claim.incognito : runtimeStateAtInit.incognito);
      const modelIdAtInit = claim
        ? claim.modelId
        : (runtimeStateAtInit.params.checkpoint ?? "");
      const modelGgufVariantAtInit = claim
        ? claim.modelGgufVariant
        : runtimeStateAtInit.activeGgufVariant;
      const createdAtInit = claim ? claim.createdAt : Date.now();
      const projectIdAtInit = claim ? claim.projectId : projectId;
      const memoryOffAtInit =
        claim && !pairId ? claim.memoryOff : runtimeStateAtInit.draftMemoryOff.includes(pairId ?? "");
      trackStoredChatThreadRecord(threadId, () =>
        ensureThreadRecord({
          threadId,
          modelType,
          pairId,
          projectId: projectIdAtInit,
          incognito: incognitoAtInit,
          // Only initialize() can promise this: it runs once for the id it just minted.
          neverSent: true,
          modelId: modelIdAtInit,
          modelGgufVariant: modelGgufVariantAtInit,
          createdAt: createdAtInit,
          memoryOff: memoryOffAtInit,
        }),
      );
      // Re-key handles a running stream filed under "__default".
      useChatRuntimeStore.getState().adoptDefaultThreadRun(threadId);
      if (attachmentDraft) attachmentDraft.initialized = true;
      return Promise.resolve({ remoteId: threadId, externalId: undefined });
    },

    async rename(remoteId: string, newTitle: string) {
      await ensureStoredChatThread(remoteId);
      await updateStoredChatThread(remoteId, { title: newTitle });
    },

    async archive(remoteId: string) {
      await ensureStoredChatThread(remoteId);
      await updateStoredChatThread(remoteId, { archived: true });
    },

    async unarchive(remoteId: string) {
      // No-op on archive state, or opening an archived chat unarchives it.
      await ensureStoredChatThread(remoteId);
    },

    async delete(remoteId: string) {
      await deleteStoredChatThreads([remoteId]);
    },

    async generateTitle(remoteId: string, messages: readonly ThreadMessage[]) {
      const pending =
        titleByRemoteId.get(remoteId) ?? resolveTitle(remoteId, messages);
      titleByRemoteId.set(remoteId, pending);
      const title = await pending.finally(() => {
        if (titleByRemoteId.get(remoteId) === pending)
          titleByRemoteId.delete(remoteId);
      });
      return createAssistantStream((c) => {
        c.appendText(title);
        c.close();
      });
    },
  };

  async function resolveTitle(
    remoteId: string,
    messages: readonly ThreadMessage[],
  ): Promise<string> {
    const autoTitle = useChatRuntimeStore.getState().autoTitle;
    // A bounded persistence wait can expire; the title is cosmetic so fall back to default.
    const thread = await ensureStoredChatThread(remoteId).catch(
      () => undefined,
    );
    const defaultTitle = "New Chat";

    async function persistTitle(title: string): Promise<void> {
      await ensureStoredChatThread(remoteId, thread);
      await updateStoredChatThread(remoteId, { title });
      if (!pairId) return;
      const paired = (await listStoredChatThreads({ pairId })).find(
        (t) => t.id !== remoteId,
      );
      if (paired) {
        await ensureStoredChatThread(paired.id, paired);
        await updateStoredChatThread(paired.id, { title });
      }
    }

    if (!thread) {
      return defaultTitle;
    }

    if (thread.title && thread.title !== "New Chat") {
      return thread.title;
    }

    const firstUserIndex = messages.findIndex((m) => m.role === "user");
    const firstUser =
      firstUserIndex === -1 ? undefined : messages[firstUserIndex];
    const firstAssistant =
      firstUserIndex === -1
        ? undefined
        : messages.find(
            (m, i) => m.role === "assistant" && i > firstUserIndex,
          );
    const userText = titleTextOf(firstUser) || defaultTitle;
    const assistantText = extractTextParts(firstAssistant);
    const answeredWith = answeringCheckpoint(
      firstAssistant?.metadata?.custom,
    );

    if (!autoTitle) {
      const title = fallbackTitleFromUserText(userText);
      await persistTitle(title);
      return title;
    }

    const key = pairId ? `pair:${pairId}` : `thread:${remoteId}`;
    if (inflightTitleByKey.has(key)) {
      return thread.title || defaultTitle;
    }

    if (pairId) {
      const paired = (await listStoredChatThreads({ pairId })).find(
        (t) => t.id !== remoteId,
      );

      if (paired) {
        const running = useChatRuntimeStore.getState().runningByThreadId;
        if (running[paired.id]) {
          setTimeout(() => {
            void createStudioDbAdapter(
              modelType,
              pairId,
              projectId,
            ).generateTitle(remoteId, messages);
          }, 600);
          return thread.title || defaultTitle;
        }
      }
    }

    inflightTitleByKey.add(key);
    try {
      const title =
        (await generateTitleWithModel({
          checkpoint: titleCheckpoint(
            answeredWith,
            useChatRuntimeStore.getState().params.checkpoint,
          ),
          userText,
          assistantText,
        })) || fallbackTitleFromUserText(userText);

      await persistTitle(title);
      return title;
    } finally {
      inflightTitleByKey.delete(key);
    }
  }
}

type StudioRuntimeAdapters = NonNullable<LocalRuntimeOptions["adapters"]>;

function trackHistoryAppend(
  messageId: string,
  write: Promise<void>,
): Promise<void> {
  pendingHistoryAppendByMessageId.set(messageId, write);
  unsettledHistoryAppendIds.add(messageId);
  const cleanup = () => {
    if (pendingHistoryAppendByMessageId.get(messageId) === write) {
      unsettledHistoryAppendIds.delete(messageId);
    }
    setTimeout(() => {
      if (pendingHistoryAppendByMessageId.get(messageId) === write) {
        pendingHistoryAppendByMessageId.delete(messageId);
      }
    }, 30_000);
  };
  write.then(cleanup, cleanup);
  return write;
}

function trackRunStartReady(
  messageId: string,
  ready: Promise<string | undefined>,
  localThreadId: string,
): Promise<string | undefined> {
  pendingRunStartReadyByMessageId.set(messageId, ready);
  pendingRunStartThreadIdsByMessageId.set(messageId, [localThreadId]);
  ready.then(
    (remoteId) => {
      if (
        remoteId &&
        pendingRunStartReadyByMessageId.get(messageId) === ready
      ) {
        pendingRunStartThreadIdsByMessageId.set(messageId, [
          ...new Set([localThreadId, remoteId]),
        ]);
      }
    },
    () => undefined,
  );
  const cleanup = () => {
    setTimeout(() => {
      if (pendingRunStartReadyByMessageId.get(messageId) === ready) {
        pendingRunStartReadyByMessageId.delete(messageId);
        pendingRunStartThreadIdsByMessageId.delete(messageId);
      }
    }, 30_000);
  };
  ready.then(cleanup, cleanup);
  return ready;
}

function runStartThreadIdsForMessages(
  messages: Parameters<ChatModelAdapter["run"]>[0]["messages"],
): string[] {
  const userMessage = [...messages]
    .reverse()
    .find((message) => message.role === "user");
  return userMessage
    ? (pendingRunStartThreadIdsByMessageId.get(userMessage.id) ?? [])
    : [];
}

async function waitForRunStartHistoryAppend(
  messages: Parameters<ChatModelAdapter["run"]>[0]["messages"],
): Promise<string | undefined> {
  // Deep Research reserves an assistant placeholder, so the user message may not be last.
  const userMessage = [...messages]
    .reverse()
    .find((message) => message.role === "user");
  if (!userMessage) {
    return;
  }
  const runStartReady = pendingRunStartReadyByMessageId.get(userMessage.id);
  const historyAppendReady = pendingHistoryAppendByMessageId.get(
    userMessage.id,
  );
  if (runStartReady === undefined && historyAppendReady === undefined) {
    return undefined;
  }
  let didBecomeReady = false;
  let adoptedThreadId: string | undefined;
  try {
    [adoptedThreadId] = await Promise.all([
      runStartReady ?? Promise.resolve(undefined),
      historyAppendReady?.then(() => undefined),
    ]);
    didBecomeReady = true;
  } finally {
    if (
      didBecomeReady &&
      runStartReady &&
      pendingRunStartReadyByMessageId.get(userMessage.id) === runStartReady
    ) {
      pendingRunStartReadyByMessageId.delete(userMessage.id);
      pendingRunStartThreadIdsByMessageId.delete(userMessage.id);
    }
  }
  return adoptedThreadId;
}

function createPersistedRunAdapter(
  adapter: ChatModelAdapter,
): ChatModelAdapter {
  return {
    ...adapter,
    async *run(options) {
      cancelReplyFinishedNotification();
      const trackedRunStartThreadIds = runStartThreadIdsForMessages(
        options.messages,
      );
      const reservationThreadIds = preStreamRunThreadIdsForRuntime(
        [options.unstable_threadId, ...trackedRunStartThreadIds],
        useChatRuntimeStore.getState().activeThreadId,
      );
      const reservationToken =
        findPreStreamRunReservation(reservationThreadIds);
      if (reservationToken) {
        claimPreStreamRunReservation(reservationToken);
      }
      const throwIfReservationCancelled = () => {
        if (
          reservationToken &&
          isPreStreamRunReservationCancelled(reservationToken)
        ) {
          releasePreStreamRunReservation(reservationToken);
          throw new DOMException("The send was cancelled", "AbortError");
        }
      };
      throwIfReservationCancelled();
      const persistedRunThreadIds = preStreamRunThreadIdsForRuntime(
        [...reservationThreadIds, ...trackedRunStartThreadIds],
        undefined,
      );
      let adoptedThreadId: string | undefined;
      try {
        adoptedThreadId = await waitForRunStartHistoryAppend(options.messages);
      } catch (error) {
        if (reservationToken) {
          releasePreStreamRunReservation(reservationToken);
        }
        // The history write ignores abortSignal, so a rejection here is a real failure (or clear-all)
        // even after a steer.
        notifyPromptQueueRunFailed(
          options.unstable_threadId ?? persistedRunThreadIds[0] ?? null,
        );
        throw error;
      }
      // Outside the catch: steering's reservation cancel is not a history write failure.
      throwIfReservationCancelled();
      if (reservationToken && adoptedThreadId) {
        adoptPreStreamRunReservation(reservationToken, [
          ...reservationThreadIds,
          adoptedThreadId,
        ]);
      }
      // assistant-ui bound unstable_threadId before the await; pass the real id.
      const result = adapter.run(
        !options.unstable_threadId && adoptedThreadId
          ? { ...options, unstable_threadId: adoptedThreadId }
          : options,
      );
      if (!result) {
        return;
      }
      if (typeof result === "object" && Symbol.asyncIterator in result) {
        yield* result;
      } else {
        yield await result;
      }
      if (!options.abortSignal?.aborted) {
        notifyReplyFinished();
      }
    },
  };
}

function useStudioRuntimeAdapters(
  modelType: ModelType,
  pairId?: string,
  reloadReadyThreadId?: string,
  onInitialHistoryReady?: () => void,
  // A ref so the memoized runtime hook identity never changes.
  backgroundedRef?: { current: boolean },
  newThreadSwitchStateRef?: { current: NewThreadSwitchState },
  detached = false,
): StudioRuntimeAdapters {
  const signalReady = useAppShellReadySignal();
  const aui = useAui();

  useEffect(() => registerLiveThreadView(aui), [aui]);

  useEffect(() => {
    // aui.thread() is the visible chat, even in a hidden thread's hook.
    const ownsVisibleThread = (): boolean => {
      try {
        return (
          aui.threads().getState().mainThreadId ===
          aui.threadListItem().getState().id
        );
      } catch {
        return false;
      }
    };
    const recoverCurrentThread = (): Promise<boolean> | undefined => {
      const remoteId = aui.threadListItem().getState().remoteId;
      if (!remoteId || !ownsVisibleThread()) return;
      let parentsAtRead: Map<string, string | null> | undefined;
      let runningAtRead = false;
      const confirmedAtRead = confirmedChatMessageIds(remoteId);
      try {
        const thread = aui.thread();
        if (thread.getState().isLoading) return Promise.resolve(false);
        runningAtRead = thread.getState().isRunning;
        parentsAtRead = new Map(thread.export().messages.map((item) => [item.message.id, item.parentId]));
        if ([...parentsAtRead.keys()].some((id) => unsettledHistoryAppendIds.has(id))) {
          return Promise.resolve(false);
        }
      } catch {
        parentsAtRead = undefined;
      }
      // After the append barrier, so a skipped recovery cannot supersede an in-flight read.
      const generation = beginSavedHistoryReconciliation(remoteId);
      return readStoredChatMessages(remoteId, { view: "display" })
        .then(async (read) => {
          // Before the import: a run newer than the last active-runs read would import as interrupted.
          await confirmLiveRuns(remoteId, read.messages, async (id) =>
            (await getActiveChatGenerationRuns(id))
              .filter((run) => !isTerminalChatGenerationRun(run))
              .map((run) => run.id),
          );
          return read;
        })
        .then(({ messages, fromBackend, backendMessages }) => {
          if (isSavedHistoryReconciliationSuperseded(remoteId, generation)) {
            return true;
          }
          if (aui.threadListItem().getState().remoteId !== remoteId) {
            return true;
          }
          if (!ownsVisibleThread()) return false;
          // A legacy browser copy served during an outage is older, not an external update.
          if (fromBackend) {
            if (backendMessages && parentsAtRead) {
              const thread = aui.thread();
              const current = thread.export().messages;
              const state = thread.getState();
              if (
                runningAtRead || state.isRunning ||
                state.messages.some((message) => message.composer?.isEditing) ||
                useChatRuntimeStore.getState().editingMessageId != null ||
                current.length !== parentsAtRead.size ||
                current.some(({ message, parentId }) =>
                  parentsAtRead.get(message.id) !== parentId ||
                  unsettledHistoryAppendIds.has(message.id),
                )
              ) return false;
            }
            const applied = reconcileOrdinarySavedMessagesInView(aui, remoteId, messages, {
              editingMessageId:
                useChatRuntimeStore.getState().editingMessageId ?? null,
              toThreadMessage,
              idsAtRead: parentsAtRead && new Set(parentsAtRead.keys()),
              ...(backendMessages && parentsAtRead && {
                topology: { messages: backendMessages, confirmedAtRead },
              }),
              runningAtRead,
              followNewest: isShownClawThread(remoteId),
            });
            if (applied) {
              try {
                const thread = aui.thread();
                const speakingId = thread.getState().speech?.messageId;
                if (speakingId && !thread.export().messages.some(({ message }) => message.id === speakingId)) {
                  thread.stopSpeaking();
                }
              } catch {
                // Playback already ended.
              }
            }
            if (!applied && backendMessages && parentsAtRead) {
              const currentIds = new Set(backendMessages.map(({ id }) => id));
              for (const id of confirmedAtRead) {
                if (parentsAtRead.has(id) && !currentIds.has(id)) return false;
              }
            }
          }
          if (isSavedHistoryReconciliationSuperseded(remoteId, generation)) {
            return fromBackend;
          }
          for (const message of messages) {
            if (
              message.role === "assistant" &&
              typeof (message.metadata as Record<string, unknown> | undefined)
                ?.generationRunId === "string"
            ) {
              scheduleGenerationRecovery(remoteId, message, messages, aui);
            }
          }
          return fromBackend;
        })
        .catch(() => false);
    };
    const unsubscribeWake = subscribeGenerationRecoveryTriggers(
      globalThis,
      document,
      recoverCurrentThread,
      { wakeKey: () => aui.threadListItem().getState().remoteId },
    );
    const unsubscribeSwitch = subscribeThreadSwitchRecovery(
      useChatRuntimeStore,
      (threadId) => {
        const item = aui.threadListItem().getState();
        return item.remoteId === threadId || item.id === threadId;
      },
      recoverCurrentThread,
    );
    const unwatchRemote = watchRemoteHistory({
      threadId: () => aui.threadListItem().getState().remoteId ?? null,
      isIdle: () => {
        if (!ownsVisibleThread()) return false;
        if (useChatRuntimeStore.getState().editingMessageId != null) {
          return false;
        }
        try {
          const state = aui.thread().getState();
          return (
            !state.isRunning &&
            !state.messages.some((message) => message.composer?.isEditing)
          );
        } catch {
          return false;
        }
      },
      onThreadChanged: recoverCurrentThread,
    });
    return () => {
      unwatchRemote();
      unsubscribeSwitch();
      unsubscribeWake();
    };
  }, [aui]);

  // Mirror Data-tab deletions, or a later sync writes the attachment back.
  useEffect(() => {
    let active = true;
    let pendingDeletion = Promise.resolve();
    const unsubscribe = onChatAttachmentDeleted((event) => {
      pendingDeletion = pendingDeletion.then(async () => {
        if (!active) return;
        const { messageId, attachmentId } = event;
        try {
          const thread = aui.thread();
          if (attachmentId.startsWith("content-part-sha256-")) {
            for (let attempt = 0; attempt < 3 && active; attempt += 1) {
              const exported = thread.export();
              const target = exported.messages.find(
                (item) => item.message.id === messageId,
              );
              if (!target || !Array.isArray(target.message.content)) return;
              const content = target.message.content;

              const signatures = content.map((part) =>
                chatContentPartAttachmentSignature(part),
              );
              const ids = await Promise.all(
                signatures.map((signature) =>
                  signature === null
                    ? null
                    : chatContentPartAttachmentIdFromSignature(signature),
                ),
              );
              const targetAttachments = (
                target.message as {
                  attachments?: readonly { id: string }[];
                }
              ).attachments;
              const hasTargetAttachment =
                Array.isArray(targetAttachments) &&
                targetAttachments.some(
                  (attachment) => attachment.id === attachmentId,
                );
              if (
                (!ids.includes(attachmentId) && !hasTargetAttachment) ||
                !active
              ) {
                return;
              }

              const latest = thread.export();
              const latestTarget = latest.messages.find(
                (item) => item.message.id === messageId,
              );
              const latestContent = latestTarget?.message.content;
              if (!Array.isArray(latestContent)) return;
              const latestSignatures = latestContent.map((part) =>
                chatContentPartAttachmentSignature(part),
              );
              if (
                signatures.length !== latestSignatures.length ||
                signatures.some(
                  (signature, index) => signature !== latestSignatures[index],
                )
              ) {
                continue;
              }

              const messages = latest.messages.map((item) => {
                if (item.message.id !== messageId) return item;
                const attachments = (
                  item.message as {
                    attachments?: readonly { id: string }[];
                  }
                ).attachments;
                if (
                  !ids.includes(attachmentId) &&
                  !(Array.isArray(attachments) &&
                    attachments.some((attachment) => attachment.id === attachmentId))
                ) return item;
                return {
                  ...item,
                  message: {
                    ...item.message,
                    content: latestContent.filter(
                      (_, index) => ids[index] !== attachmentId,
                    ),
                    metadata: withMessageRevision(item.message.metadata),
                    ...(Array.isArray(attachments)
                      ? {
                          attachments: attachments.filter(
                            (attachment) => attachment.id !== attachmentId,
                          ),
                        }
                      : {}),
                  } as typeof item.message,
                };
              });
              if (active) thread.import({ ...latest, messages });
              return;
            }
            return;
          }

          const exported = thread.export();
          let changed = false;
          const messages = exported.messages.map((item) => {
            if (item.message.id !== messageId) return item;
            const message = item.message;
            const attachments = (
              message as { attachments?: readonly { id: string }[] }
            ).attachments;
            if (
              Array.isArray(attachments) &&
              attachments.some((attachment) => attachment.id === attachmentId)
            ) {
              changed = true;
              return {
                ...item,
                message: {
                  ...message,
                  attachments: attachments.filter(
                    (attachment) => attachment.id !== attachmentId,
                  ),
                  metadata: withMessageRevision(message.metadata),
                } as typeof message,
              };
            }
            if (/^content-part-[0-9]+$/.test(attachmentId)) {
              const idx = Number(attachmentId.slice("content-part-".length));
              const content = message.content;
              if (
                !Array.isArray(content) ||
                !Number.isInteger(idx) ||
                idx < 0 ||
                idx >= content.length
              ) {
                return item;
              }
              const part = content[idx] as { type?: string };
              if (part?.type !== "image" && part?.type !== "audio") return item;
              changed = true;
              return {
                ...item,
                message: {
                  ...message,
                  content: content.filter((_, i) => i !== idx),
                  metadata: withMessageRevision(message.metadata),
                } as typeof message,
              };
            }
            return item;
          });
          if (changed && active) thread.import({ ...exported, messages });
        } catch {
          // No active thread mounted: storage already holds the truth.
        }
      });
      return pendingDeletion;
    });
    return () => {
      active = false;
      unsubscribe();
    };
  }, [aui]);

  const history = useMemo<ThreadHistoryAdapter>(
    () => ({
      async load() {
        const completeLoad = <T,>(result: T, loadedThreadId?: string): T => {
          // A runtime bootstraps on an empty thread first, so an unrequested load is not readiness.
          const loadedTheRequestedThread =
            !reloadReadyThreadId || loadedThreadId === reloadReadyThreadId;
          if (onInitialHistoryReady) {
            if (loadedTheRequestedThread) onInitialHistoryReady();
          } else if (
            modelType === "base" &&
            !pairId &&
            loadedTheRequestedThread
          ) {
            signalReady();
          }
          return result;
        };
        const { remoteId } = aui.threadListItem().getState();
        if (!remoteId) {
          return completeLoad({ messages: [] });
        }
        const roleOrder: Record<string, number> = {
          system: 0,
          user: 1,
          assistant: 2,
        };
        let msgs: MessageRecord[];
        let activeGenerationRuns: ChatGenerationRun[];
        let activeGenerationRunsLoaded: boolean;
        try {
          const started = (await (
            takeThreadOpen(remoteId) as ReturnType<typeof readThreadOpening> | null
          )?.catch(() => null)) ?? null;
          const snapshot = started ?? await loadGenerationOverlaySnapshot(
            remoteId,
            getActiveChatGenerationRuns,
            (id) => listStoredChatMessages(id, { view: "display" }),
          );
          msgs = snapshot.messages;
          activeGenerationRuns = snapshot.activeRuns;
          activeGenerationRunsLoaded = snapshot.activeRunsLoaded;
        } catch (error) {
          if (!isExpectedBackgroundChatStorageError(error)) {
            toast.error(translate("chatComposer.toast.loadChatFailed"), {
              id: `load-chat-${remoteId}`,
              description: error instanceof Error ? error.message : undefined,
              duration: 20_000,
            });
            throw error;
          }
          msgs = [];
          activeGenerationRuns = [];
          activeGenerationRunsLoaded = false;
        }
        // The endpoint can return just-terminalised rows; publish only live ones.
        activeGenerationRuns = activeGenerationRuns.filter(
          (run) => !isTerminalChatGenerationRun(run),
        );
        // Also drop runs the message snapshot shows finished (runs are read first).
        const terminalMessageRuns = new Set(
          msgs
            .filter((message) => {
              const custom = (message.metadata ?? {}) as Record<string, unknown>;
              const status = custom.generationStatus;
              return (
                status === "completed" ||
                status === "failed" ||
                status === "cancelled"
              );
            })
            .map((message) => message.id),
        );
        activeGenerationRuns = activeGenerationRuns.filter(
          (run) => !terminalMessageRuns.has(run.assistantMessageId),
        );
        // Runs are read before messages; recheck when a message names a run the first read missed.
        if (!activeGenerationRunsLoaded) {
          // Retract stale answers, or another tab's live run would show as interrupted.
          markServerActiveGenerationRunsUnknown(remoteId);
        }
        if (activeGenerationRunsLoaded) {
          let answered = true;
          const known = new Set(activeGenerationRuns.map((run) => run.id));
          const missed = msgs.some((message) => {
            const custom = (message.metadata ?? {}) as Record<string, unknown>;
            const runId = custom.generationRunId;
            const status = custom.generationStatus;
            return (
              typeof runId === "string" &&
              !known.has(runId) &&
              (status === "queued" ||
                status === "running" ||
                status === "cancelling")
            );
          });
          if (missed) {
            try {
              const second = await getActiveChatGenerationRuns(remoteId);
              activeGenerationRuns = second.filter(
                (run) => !isTerminalChatGenerationRun(run),
              );
            } catch {
              answered = false;
              markServerActiveGenerationRunsUnknown(remoteId);
            }
          }
          if (answered) {
            syncServerActiveGenerationRuns(
              remoteId,
              activeGenerationRuns.map((run) => run.id),
            );
          }
        }
        for (const run of activeGenerationRuns) {
          const assistant = msgs.find(
            (message) => message.id === run.assistantMessageId,
          );
          if (!assistant) continue;

          assistant.metadata = {
            ...(assistant.metadata ?? {}),
            generationRunId: run.id,
            generationStatus: run.status,
            generationSettled: false,
            serverManaged: true,
            // The server still has the run, so clear the local interrupted marker.
            generationLocallyInterrupted: false,
          };
        }
        const researchThreadState = await getResearchThreadState(
          remoteId,
        ).catch(() => null);
        if (researchThreadState) {
          useResearchRunStore
            .getState()
            .setThreadClaimed(remoteId, researchThreadState.hasRun);
        }
        const activeResearchRun = researchThreadState?.activeRun ?? null;
        if (activeResearchRun) ingestResearchUpdate(activeResearchRun);
        if (activeResearchRun?.assistantMessageId) {
          const assistant = msgs.find(
            (message) => message.id === activeResearchRun.assistantMessageId,
          );
          if (assistant) {
            assistant.metadata = {
              ...(assistant.metadata ?? {}),
              researchRunId: activeResearchRun.id,
              researchRun: activeResearchRun,
              serverManaged: true,
              serverRevision: activeResearchRun.lastEventSeq,
            };
          }
        }
        msgs.sort((a, b) => {
          if (a.createdAt !== b.createdAt) return a.createdAt - b.createdAt;
          const aOrder = roleOrder[a.role] ?? 99;
          const bOrder = roleOrder[b.role] ?? 99;
          if (aOrder !== bOrder) return aOrder - bOrder;
          return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
        });
        msgs = relinkLostParents(msgs);
        for (const message of msgs) {
          if (
            message.role === "assistant" &&
            typeof (message.metadata as Record<string, unknown> | undefined)
              ?.generationRunId === "string"
          ) {
            scheduleGenerationRecovery(
              remoteId,
              {
                ...message,
                content: cloneContent(message.content),
                metadata: { ...(message.metadata ?? {}) },
              },
              msgs,
              aui,
            );
          }
        }

        // select the persisted branch for import and context-usage restoration
        const savedHeadId = isShownClawThread(remoteId) ? null : savedBranchHead(remoteId, msgs);
        // follow the newest stored row to a leaf before parent-first ordering moves the tail.
        const headId = resolveSavedBranchHead(
          msgs,
          savedHeadId ?? msgs.at(-1)?.id,
        );
        const branch = orderBySelectedBranch(msgs, headId);

        const store = useChatRuntimeStore.getState();
        const checkpoint = store.params.checkpoint;
        const localWindow =
          checkpoint && !isExternalModelId(checkpoint) ? store.loadedContextLength : null;
        const shownUsage =
          branchContextUsage(
            branch,
            checkpoint,
            localWindow,
            store.loadedIsGguf ? localWindow : null,
            currentContextUsageReasoningKey(),
          ) ??
          estimateBranch(branch);
        if (shownUsage) {
          // key usage by the loaded thread because the active thread may change during awaits
          store.setThreadContextUsage(remoteId, shownUsage);
          if (store.activeThreadId === remoteId) {
            store.setContextUsage(shownUsage);
          }
        }
        // recount only without exact usage; model switches qualify, and compare panes never own the bar (#7450)
        if ((!shownUsage || shownUsage.estimated) && modelType === "base" && !pairId) {
          void refreshContextUsage({ threadId: remoteId });
        }

        // rebuild branches when parentIds exist; infer sequential parents for mixed legacy threads
        const hasParentIds = msgs.some((m) => m.parentId != null);
        if (hasParentIds) {
          // resolve legacy parents in storage order before sorting parents ahead of children.
          const resolveParent = createParentResolver();
          const ordered = orderParentsFirst(
            msgs.map((m) => ({ record: m, id: m.id, parentId: resolveParent(m) })),
          );
          const messages = ordered.map(({ record, parentId }) => ({
            parentId,
            message: toThreadMessage(record),
          }));
          // A parent link worked out here is not stored yet: the next save writes it.
          noteMessagesStored(
            remoteId,
            messages.filter(({ parentId }, i) => parentId === (ordered[i].record.parentId ?? null)),
          );
          return completeLoad({ headId, messages }, remoteId);
        }
        return completeLoad(
          ExportedMessageRepository.fromArray(msgs.map(toThreadMessage)),
          remoteId,
        );
      },

      append({ parentId, message }: ExportedMessageRepositoryItem) {
        const localThreadId = aui.threadListItem().getState().id;
        const historyClearGeneration = chatHistoryClearBoundary.capture();
        const throwIfHistoryWasCleared = async (remoteId: string) => {
          if (chatHistoryClearBoundary.capture() === historyClearGeneration) {
            return;
          }
          markChatThreadDeleted(remoteId);
          await deleteStoredChatThreads([remoteId]);
          throw new DOMException("Chat history was cleared", "AbortError");
        };
        const initializeThread = aui
          .threadListItem()
          .initialize()
          .then(async (initialized) => {
            await throwIfHistoryWasCleared(initialized.remoteId);
            return initialized;
          });
        trackRunStartReady(
          message.id,
          initializeThread.then(({ remoteId }) => remoteId),
          localThreadId,
        );
        const write = (async () => {
          const { remoteId } = await initializeThread;
          // Clear-all tombstones directly so a stalled request cannot block it.
          await awaitStoredChatThreadWrites(remoteId);
          if (isChatThreadDeleted(remoteId)) {
            await deleteStoredChatThreads([remoteId]);
            return;
          }
          // Not while backgrounded or mid-switch (mainThreadId is still the outgoing thread then).
          const switchState = newThreadSwitchStateRef?.current;
          const switchInFlight = Boolean(
            switchState &&
              switchState.activeNonce !== null &&
              switchState.landedAttempt !== switchState.attempt,
          );
          if (
            modelType === "base" &&
            !pairId &&
            !backgroundedRef?.current &&
            !switchInFlight
          ) {
            const store = useChatRuntimeStore.getState();
            const visibleThreadId = aui.threads().getState().mainThreadId;
            if (
              (visibleThreadId === localThreadId ||
                visibleThreadId === remoteId) &&
              store.activeThreadId !== remoteId
            ) {
              store.setActiveThreadId(remoteId, {
                draftMaterialized: store.activeThreadId === null,
                fromDraft: true,
              });
            }
          }
          const existingMessage = await getStoredChatMessage(
            remoteId,
            message.id,
          );
          await throwIfHistoryWasCleared(remoteId);
          const content = cloneContent(message.content);
          const attachments =
            message.role === "user"
              ? cloneAttachments(message.attachments)
              : [];
          const custom = message.metadata?.custom;
          const createdAt =
            existingMessage?.createdAt ??
            message.createdAt?.getTime?.() ??
            Date.now();
          const existingMetadata = existingMessage?.metadata;
          const incomingRevision = Number(
            (custom as Record<string, unknown> | undefined)?.serverRevision ??
              -1,
          );
          const existingRevision = Number(
            existingMetadata?.serverRevision ?? -1,
          );
          const incomingMetadata = custom as
            | Record<string, unknown>
            | undefined;
          const sameResearchRun =
            typeof existingMetadata?.researchRunId === "string" &&
            existingMetadata.researchRunId === incomingMetadata?.researchRunId;
          const sameGenerationRun =
            typeof existingMetadata?.generationRunId === "string" &&
            existingMetadata.generationRunId ===
              incomingMetadata?.generationRunId;
          const preserveGeneration = shouldPreserveGenerationMetadata(
            existingMetadata,
            incomingMetadata,
          );
          const preserveServerManaged =
            existingMetadata?.serverManaged === true &&
            (preserveGeneration ||
              sameResearchRun ||
              !incomingMetadata?.serverManaged ||
              existingRevision > incomingRevision);
          // Server-managed messages reject client edits with 409, so skip the save.
          if (preserveServerManaged) {
            await throwIfHistoryWasCleared(remoteId);
            return;
          }
          await saveStoredChatMessage({
            id: message.id,
            threadId: remoteId,
            parentId: parentId ?? null,
            role: message.role,
            content,
            ...(attachments.length > 0 && { attachments }),
            ...(incomingMetadata && { metadata: incomingMetadata }),
            createdAt,
          });
          await throwIfHistoryWasCleared(remoteId);
        })();
        return trackHistoryAppend(message.id, write);
      },
    }),
    [
      aui,
      backgroundedRef,
      modelType,
      newThreadSwitchStateRef,
      onInitialHistoryReady,
      pairId,
      reloadReadyThreadId,
      signalReady,
    ],
  );

  // Always registered: the engine is resolved at listen() time.
  const dictation = useMemo(() => new StudioDictationAdapter(), []);
  const speech = useMemo(
    () =>
      StudioSpeechSynthesisAdapter.isSupported()
        ? trackedSpeechAdapter(new StudioSpeechSynthesisAdapter())
        : undefined,
    [],
  );
  const attachments = useMemo(() => {
    const server = new ServerDocumentAttachmentAdapter();
    const text = new TextAttachmentAdapter();
    const largeFallback = (browser: AttachmentAdapter) =>
      new LargeDocumentFallbackAdapter(browser, server);
    const chat = new DraftScopedAttachmentAdapter(
      new PreStreamAwareAttachmentAdapter(
        new CompositeAttachmentAdapter([
          new VisionImageAdapter(),
          new AudioAttachmentAdapter(),
          // Before document adapters: first match wins and .mkv/.mov must not fall through.
          new VideoAttachmentAdapter(),
          // Before text, which claims message/rfc822 (.mht), and tool-only, which lists .epub/.docm/.odp.
          server,
          new OfficeTemplateAdapter(text, server),
          text,
          new HtmlAttachmentAdapter(),
          largeFallback(new PDFAttachmentAdapter()),
          largeFallback(new DocxAttachmentAdapter()),
          largeFallback(new OfficeAttachmentAdapter()),
          largeFallback(new OpenDocumentAttachmentAdapter()),
          new RtfAttachmentAdapter(),
          new ToolOnlyAttachmentAdapter(detached),
        ]),
        () => {
          const state = aui.threadListItem().getState();
          return preStreamRunThreadIdsForRuntime(
            [state.remoteId, state.id],
            useChatRuntimeStore.getState().activeThreadId,
          );
        },
        detached,
      ),
      () => {
        const { id, remoteId } = aui.threadListItem().getState();
        const switchState = newThreadSwitchStateRef?.current;
        const draftAttempt = switchState?.draftAttempt;
        // Saved background runtimes must not replace the foreground draft's token.
        const draft = remoteId ? undefined : getAttachmentDraft(switchState, id);
        return () => {
          let current: ReturnType<ReturnType<typeof aui.threadListItem>["getState"]>;
          try {
            current = aui.threadListItem().getState();
          } catch {
            return false; // The thread was deleted while the adapter read it.
          }
          if (current.id !== id) return false;
          if (isChatThreadDeleted(current.remoteId ?? id)) return false;
          // Saved runtimes remain their own destination while backgrounded.
          if (remoteId) return true;
          const latest = newThreadSwitchStateRef?.current;
          if (latest?.draftAttempt === draftAttempt) return true;
          // Only this add's own draft saving qualifies, not a later draft reusing the runtime.
          return Boolean(current.remoteId && draft?.initialized);
        };
      },
    );
    return new ClawAwareAttachmentAdapter(chat, () =>
      isShownClawThread(aui.threadListItem().getState().remoteId),
    );
  }, [aui, newThreadSwitchStateRef, detached]);
  const adapters = useMemo(
    () => ({ history, dictation, speech, attachments }),
    [history, dictation, speech, attachments],
  );

  return adapters;
}

function useRuntimeHook(
  modelType: ModelType,
  pairId?: string,
  reloadReadyThreadId?: string,
  onInitialHistoryReady?: () => void,
  backgroundedRef?: { current: boolean },
  newThreadSwitchStateRef?: { current: NewThreadSwitchState },
  detached = false,
  side?: SideChatBinding,
): ReturnType<typeof useLocalRuntime> {
  const adapters = useStudioRuntimeAdapters(
    modelType,
    pairId,
    reloadReadyThreadId,
    onInitialHistoryReady,
    backgroundedRef,
    newThreadSwitchStateRef,
    detached,
  );
  const persistedChatAdapter = useMemo(
    () =>
      createPersistedRunAdapter(
        createOpenAIStreamAdapter({
          modelType,
          pairId,
          ...(detached ? { toolScope: SIDE_CHAT_TOOL_SCOPE } : {}),
          side,
        }),
      ),
    [modelType, pairId, detached, side],
  );
  return useLocalRuntime(persistedChatAdapter, { adapters });
}

function createRuntimeHook(
  modelType: ModelType,
  pairId?: string,
  reloadReadyThreadId?: string,
  onInitialHistoryReady?: () => void,
  backgroundedRef?: { current: boolean },
  newThreadSwitchStateRef?: { current: NewThreadSwitchState },
  detached = false,
  side?: SideChatBinding,
) {
  return function useConfiguredRuntimeHook(): ReturnType<
    typeof useLocalRuntime
  > {
    return useRuntimeHook(
      modelType,
      pairId,
      reloadReadyThreadId,
      onInitialHistoryReady,
      backgroundedRef,
      newThreadSwitchStateRef,
      detached,
      side,
    );
  };
}

const MAX_PENDING_SAVED_THREAD_SWITCHES = 16;

type PendingSavedThreadSwitch = { id: string; settled: boolean };

type AttachmentDraft = { openedBy: number; threadId: string; initialized: boolean };

type NewThreadSwitchState = {
  activeNonce: string | null;
  hasSwitched: boolean;
  // Bumped per switch: two switches for the same nonce can be in flight.
  attempt: number;
  // The attempt that opened the current draft: a project picked for the draft keeps it.
  draftAttempt: number;
  // Current draft only: pending adds hold their captured token, so no thread-ID map grows.
  attachmentDraft?: AttachmentDraft;
  // One entry per switch started, matched by id, not id shape.
  pendingSavedThreadIds: PendingSavedThreadSwitch[];
  // ?new= survives materialization, so the nonce/thread pair tells return from new.
  nonceThread: { nonce: string; threadId: string } | null;
  // Only record ownership from a thread this nonce's switch actually opened.
  landedAttempt: number;
};

function getAttachmentDraft(
  state: NewThreadSwitchState | undefined,
  threadId: string,
): AttachmentDraft | undefined {
  if (!state) return undefined;
  if (state.attachmentDraft?.openedBy !== state.draftAttempt || state.attachmentDraft.threadId !== threadId) {
    state.attachmentDraft = { openedBy: state.draftAttempt, threadId, initialized: false };
  }
  return state.attachmentDraft;
}

function ThreadAutoSwitch({
  threadId,
  syncActiveThreadId = true,
  paused,
  newThreadSwitchStateRef,
  onSwitchFailed,
}: {
  threadId: string;
  syncActiveThreadId?: boolean;
  paused: boolean;
  newThreadSwitchStateRef: { current: NewThreadSwitchState };
  onSwitchFailed?: () => void;
}): ReactElement | null {
  const aui = useAui();
  const isLoading = useAuiState(({ threads }) => threads.isLoading);
  const mainThreadId = useAuiState(({ threads }) => threads.mainThreadId);
  const chatActive = useChatActive();

  useEffect(() => {
    // Paused too: the stop names every temporary queue on the page.
    if (isLoading || paused) {
      return;
    }
    newThreadSwitchStateRef.current.activeNonce = null;
    if (mainThreadId !== threadId) {
      // Bumped, not read, so any newer switch supersedes this one.
      const attemptAtStart = (newThreadSwitchStateRef.current.attempt += 1);
      newThreadSwitchStateRef.current.draftAttempt = attemptAtStart;
      // Duplicates included: each arrival must spend exactly one entry.
      const claims = newThreadSwitchStateRef.current.pendingSavedThreadIds;
      const claim: PendingSavedThreadSwitch = { id: threadId, settled: false };
      claims.push(claim);
      if (claims.length > MAX_PENDING_SAVED_THREAD_SWITCHES) {
        claims.splice(0, claims.length - MAX_PENDING_SAVED_THREAD_SWITCHES);
      }
      // A temporary chat is unreachable after this switch, so stop its queue.
      requestTemporaryPromptQueueStop();
      const switchResult = aui.threads().switchToThread(threadId) as unknown;
      if (
        switchResult &&
        typeof (switchResult as Promise<void>).then === "function"
      ) {
        // Both arms retire the claim, or a rejected switch's claim stays armed.
        void (switchResult as Promise<void>).then(
          () => {
            claim.settled = true;
          },
          () => {
            claim.settled = true;
            // Ahead of the staleness guard on purpose: it releases the reload shell.
            onSwitchFailed?.();
            // Only if still current, or a late rejection clears another view's active id.
            if (newThreadSwitchStateRef.current.attempt !== attemptAtStart) return;
            if (syncActiveThreadId) {
              useChatRuntimeStore.getState().setActiveThreadId(null);
            }
          },
        );
      } else {
        claim.settled = true;
      }
    }
  }, [
    aui,
    isLoading,
    mainThreadId,
    newThreadSwitchStateRef,
    onSwitchFailed,
    paused,
    syncActiveThreadId,
    threadId,
  ]);

  useEffect(() => {
    if (isLoading || mainThreadId !== threadId) {
      return;
    }
    // Release every settled claim here; in-flight ones can still land wrong.
    const state = newThreadSwitchStateRef.current;
    state.pendingSavedThreadIds = state.pendingSavedThreadIds.filter(
      (claim) => !claim.settled,
    );
    if (!syncActiveThreadId) {
      return;
    }
    useChatRuntimeStore.getState().setActiveThreadId(threadId);
  }, [
    isLoading,
    mainThreadId,
    newThreadSwitchStateRef,
    syncActiveThreadId,
    threadId,
  ]);

  // Leaving Chat clears activeThreadId but keeps this view mounted, so coming back to the same thread
  // changes none of the deps above. Only fills that hole, never overwrites a live id.
  useEffect(() => {
    if (!chatActive || !syncActiveThreadId || isLoading || mainThreadId !== threadId) {
      return;
    }
    const store = useChatRuntimeStore.getState();
    if (store.activeThreadId != null || isChatThreadDeleted(threadId)) {
      return;
    }
    store.setActiveThreadId(threadId);
  }, [chatActive, isLoading, mainThreadId, syncActiveThreadId, threadId]);

  return null;
}

/** Fills a new temporary chat with the character chat queued for it, if any. */
async function openTemporaryCharacterChat(
  aui: ReturnType<typeof useAui>,
  nonce: string,
  isCurrent: () => boolean,
): Promise<void> {
  const chat = takeTemporaryCharacterChat(nonce);
  const runtime = aui.threads().__internal_getAssistantRuntime?.();
  if (!chat || !runtime) return;
  try {
    // Before initialize(), which reads it to keep the thread off disk.
    useChatRuntimeStore.getState().setIncognito(true);
    const { remoteId } = await runtime.threads.mainItem.initialize();
    if (!isCurrent()) return;
    useCharactersStore
      .getState()
      .setTemporaryScene({ ...chat.scene, threadId: remoteId }, chat.chatSettings);
    runtime.threads.main.import({
      headId: chat.headId,
      messages: chat.messages.map((message) => ({
        parentId: message.parentId ?? null,
        message: toThreadMessage(message),
      })),
    });
    useChatRuntimeStore.getState().setActiveThreadId(remoteId);
  } catch (error) {
    toast.error(translate("characters.chat.startFailed"), {
      description: error instanceof Error ? error.message : String(error),
    });
  }
}

function ThreadNewChatSwitch({
  nonce,
  projectId,
  paused,
  newThreadSwitchStateRef,
}: {
  nonce: string;
  projectId?: string | null;
  paused: boolean;
  newThreadSwitchStateRef: { current: NewThreadSwitchState };
}): ReactElement | null {
  const aui = useAui();
  const isLoading = useAuiState(({ threads }) => threads.isLoading);
  const mainThreadId = useAuiState(({ threads }) => threads.mainThreadId);
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const loadedContextLength = useChatRuntimeStore((s) => s.loadedContextLength);
  const modelLoading = useChatRuntimeStore((s) => s.modelLoading);
  const runActive = useChatRuntimeStore((s) =>
    Object.values(s.runningByThreadId).some(Boolean),
  );
  useEffect(() => {
    if (isLoading || paused) {
      return;
    }
    const switchState = newThreadSwitchStateRef.current;
    if (switchState.activeNonce === nonce) {
      return;
    }
    const recorded =
      switchState.nonceThread?.nonce === nonce
        ? switchState.nonceThread.threadId
        : null;
    const runtimeThreads = aui.threads().__internal_getAssistantRuntime?.();
    // Guarded: getItemById() throws for a dropped id rather than returning undefined.
    let recordedRemoteId: string | undefined;
    if (recorded) {
      try {
        recordedRemoteId = runtimeThreads?.threads
          .getItemById(recorded)
          .getState()?.remoteId;
      } catch {
        recordedRemoteId = undefined;
      }
    }
    // Deletion leaves the runtime item intact, so check tombstones.
    const returningToOwnChat = Boolean(
      recorded && recordedRemoteId && !isChatThreadDeleted(recordedRemoteId),
    );
    if (!returningToOwnChat) {
      switchState.nonceThread = null;
      // Both drafts have no thread id, so setActiveThreadId cannot see this switch.
      useChatRuntimeStore.getState().resetDraftChatSettings();
    }
    const sameDraft = switchState.hasSwitched && takeCarriedDraft(projectId, nonce);
    const shouldClearAttachments = switchState.hasSwitched && !sameDraft;
    const clearAfterSwitch =
      shouldClearAttachments && switchState.activeNonce === null;
    const attempt = switchState.attempt + 1;
    switchState.attempt = attempt;
    if (!sameDraft) switchState.draftAttempt = attempt;
    switchState.activeNonce = nonce;
    switchState.hasSwitched = true;
    const clearAttachments = () => {
      try {
        // Chained: clearAttachments() may reject via the adapter's remove().
        void Promise.resolve(aui.composer().clearAttachments()).catch(
          () => undefined,
        );
      } catch {
        // No thread mounted yet, so there is no composer to carry anything over.
      }
    };
    if (shouldClearAttachments && !clearAfterSwitch) {
      clearAttachments();
    }
    requestTemporaryPromptQueueStop();
    // A project landing remounts with the old nonce, so the reopen must be cancellable.
    let reopenClaim: PendingSavedThreadSwitch | null = null;
    if (returningToOwnChat && recorded) {
      reopenClaim = { id: recorded, settled: false };
      switchState.pendingSavedThreadIds.push(reopenClaim);
      if (
        switchState.pendingSavedThreadIds.length >
        MAX_PENDING_SAVED_THREAD_SWITCHES
      ) {
        switchState.pendingSavedThreadIds.splice(
          0,
          switchState.pendingSavedThreadIds.length -
            MAX_PENDING_SAVED_THREAD_SWITCHES,
        );
      }
    }
    const settleReopenClaim = () => {
      if (!reopenClaim) return;
      reopenClaim.settled = true;
      const switchStateNow = newThreadSwitchStateRef.current;
      if (switchStateNow.activeNonce !== nonce) return;
      const at = switchStateNow.pendingSavedThreadIds.indexOf(reopenClaim);
      if (at !== -1) switchStateNow.pendingSavedThreadIds.splice(at, 1);
    };
    void Promise.resolve(
      returningToOwnChat && recorded
        ? aui.threads().switchToThread(recorded)
        : aui.threads().switchToNewThread(),
    ).then(
      () => {
        settleReopenClaim();
        {
          const switchStateNow = newThreadSwitchStateRef.current;
          if (switchStateNow.attempt === attempt) {
            switchStateNow.landedAttempt = attempt;
            const store = useChatRuntimeStore.getState();
            // A temporary chat's settings are found by its thread.
            if (returningToOwnChat && store.activeThreadId === null) {
              store.setActiveThreadId(recorded);
            }
            void openTemporaryCharacterChat(
              aui,
              nonce,
              () => newThreadSwitchStateRef.current.attempt === attempt,
            );
          }
        }
        if (!clearAfterSwitch) return;
        const switchStateNow = newThreadSwitchStateRef.current;
        // By attempt as well as nonce, or an older completion wipes a newer attachment.
        if (switchStateNow.attempt !== attempt) return;
        if (switchStateNow.activeNonce !== nonce) return;
        clearAttachments();
      },
      () => {
        settleReopenClaim();
        // Release the nonce, or the same New Chat can never be retried.
        const switchStateNow = newThreadSwitchStateRef.current;
        if (
          switchStateNow.attempt === attempt &&
          switchStateNow.activeNonce === nonce
        ) {
          switchStateNow.activeNonce = null;
        }
      },
    );
    useChatRuntimeStore.getState().setActiveThreadId(null);
  }, [aui, isLoading, newThreadSwitchStateRef, nonce, paused, projectId]);

  // Reassert this view's thread if a stale switch lands anyway.
  useEffect(() => {
    if (isLoading || paused) {
      return;
    }
    const switchState = newThreadSwitchStateRef.current;
    if (switchState.activeNonce !== nonce) {
      return;
    }
    // switchToThread() early-returns on the current target (assistant-ui#2577).
    if (
      mainThreadId &&
      switchState.nonceThread?.nonce === nonce &&
      switchState.nonceThread.threadId === mainThreadId
    ) {
      return;
    }
    const claimed = mainThreadId
      ? switchState.pendingSavedThreadIds.findIndex((claim) => claim.id === mainThreadId)
      : -1;
    if (claimed === -1) {
      // Recorded here: the id changes on materialization.
      if (mainThreadId && switchState.landedAttempt === switchState.attempt) {
        switchState.nonceThread = { nonce, threadId: mainThreadId };
      }
      return;
    }
    switchState.pendingSavedThreadIds.splice(claimed, 1);
    const reattachTo =
      switchState.nonceThread?.nonce === nonce
        ? switchState.nonceThread.threadId
        : null;
    void Promise.resolve(
      reattachTo && reattachTo !== mainThreadId
        ? aui.threads().switchToThread(reattachTo)
        : aui.threads().switchToNewThread(),
    ).catch(() => undefined);
  }, [aui, isLoading, mainThreadId, newThreadSwitchStateRef, nonce, paused]);

  useEffect(() => {
    if (
      isLoading ||
      paused ||
      modelLoading ||
      runActive ||
      !checkpoint ||
      loadedContextLength == null
    ) {
      return;
    }
    const store = useChatRuntimeStore.getState();
    if (store.activeThreadId != null || store.contextUsage != null) return;
    void refreshContextUsage();
    // runActive is a dependency: refreshContextUsage declines while generating.
  }, [
    checkpoint,
    loadedContextLength,
    isLoading,
    modelLoading,
    nonce,
    paused,
    runActive,
  ]);

  return null;
}

function NewThreadIdRegistrar(): null {
  const aui = useAui();
  // Register before passive effects read storage.
  useLayoutEffect(
    () =>
      registerNewThreadIdSource(() => aui.threads().getState().newThreadId),
    [aui],
  );
  return null;
}

function ActiveThreadSync({
  enabled: owned,
}: { enabled: boolean }): ReactElement | null {
  // Leaving Chat clears activeThreadId, and a temporary chat's address names no thread to restore it from.
  const enabled = useChatActive() && owned;
  const mainThreadId = useAuiState(({ threads }) => threads.mainThreadId);
  const setActiveThreadId = useChatRuntimeStore(
    (state) => state.setActiveThreadId,
  );

  useEffect(() => {
    if (!enabled) {
      return;
    }
    setActiveThreadId(mainThreadId ?? null);
  }, [enabled, mainThreadId, setActiveThreadId]);

  return null;
}

function NonceThreadResumeRestore({
  enabled: owned,
}: { enabled: boolean }): ReactElement | null {
  const enabled = useChatActive() && owned;
  const aui = useAui();
  const mainThreadId = useAuiState(({ threads }) => threads.mainThreadId);
  const wasEnabledRef = useRef(enabled);

  useEffect(() => {
    const resumed = enabled && !wasEnabledRef.current;
    wasEnabledRef.current = enabled;
    if (!resumed) {
      return;
    }
    // Only fills a hole, never overwrites a live id.
    if (useChatRuntimeStore.getState().activeThreadId != null) {
      return;
    }
    // `__LOCALID_` ids are still real rows; do not skip them.
    if (!mainThreadId) {
      return;
    }
    // An untouched landing must stay untouched; check remoteId, not id shape.
    const runtime = aui.threads().__internal_getAssistantRuntime?.();
    const { remoteId } =
      runtime?.threads.getItemById(mainThreadId).getState() ?? {};
    if (!remoteId) {
      return;
    }
    // Deletes tombstone storage, so check that too.
    if (isChatThreadDeleted(remoteId)) {
      return;
    }
    useChatRuntimeStore.getState().setActiveThreadId(mainThreadId);
  }, [aui, enabled, mainThreadId]);

  return null;
}

const THREAD_READ_RETRY_MS = 1_500;
const THREAD_READ_RETRIES = 2;
const THREAD_READ_TIMEOUT_MS = 8_000;

// Gated on hydration, or the initial settings response overwrites thread values.
function ThreadScopedSettingsSync({
  enabled,
}: { enabled: boolean }): ReactElement | null {
  const activeThreadId = useChatRuntimeStore((state) => state.activeThreadId);
  const pendingNewThreadId = useAuiState(({ threads }) => threads.newThreadId);
  const settingsHydrated = useChatRuntimeStore(
    (state) => state.settingsHydrated,
  );
  const unsentTemporary = useChatRuntimeStore(
    (state) =>
      state.incognito &&
      (activeThreadId === null || activeThreadId === pendingNewThreadId),
  );

  useEffect(() => {
    const { applyThreadScopedSettings } = useChatRuntimeStore.getState();
    if (enabled && unsentTemporary && ownsUnsentTemporaryChat()) return;
    if (activeThreadId === null || !isThreadIncognito(activeThreadId)) forgetUnsentTemporaryChat();
    // Unsent chats have no row; only the pending-new-thread id identifies them.
    if (activeThreadId !== null && activeThreadId === pendingNewThreadId) {
      applyThreadScopedSettings(null, null);
      return;
    }
    if (!enabled) {
      // Compare panes share one composer, so they use installation defaults.
      applyThreadScopedSettings(null, null);
      return;
    }
    if (activeThreadId === null) {
      if (settingsHydrated) applyThreadScopedSettings(null, null);
      return;
    }
    // Start holding edits as soon as the id is known; settings may still be loading.
    beginThreadScopedPairing(activeThreadId);
    if (!settingsHydrated) {
      return () => {
        const now = useChatRuntimeStore.getState();
        if (!now.settingsHydrated || now.activeThreadId !== activeThreadId) {
          commitHeldThreadScopedEditsToTheirThread();
        }
      };
    }
    let cancelled = false;
    let paired = false;
    let unpaired = false;
    let defaulted = false;
    let pairingVersion = 0;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let retriesLeft = THREAD_READ_RETRIES;
    // Abort reads per attempt so losers do not stay open server-side.
    const reads = new Set<AbortController>();
    const abortReads = () => {
      for (const read of reads) read.abort();
      reads.clear();
    };

    const sync = () => {
      if (cancelled || paired) return;
      // Use defaults while the read is out, or a send could run with the outgoing chat's permissions.
      if (!defaulted) {
        defaulted = true;
        applyThreadScopedSettings(null, null);
      }
      beginThreadScopedPairing(activeThreadId);
      const read = new AbortController();
      const version = pairingVersion;
      let readTimer: ReturnType<typeof setTimeout> | undefined;
      reads.add(read);
      // The deadline covers the waits too, which are unbounded on their own.
      void Promise.race([
        Promise.all([
          // This chat's PATCH first, or the read returns the pre-edit snapshot.
          awaitThreadScopedSettingsWrite(activeThreadId),
          // And its row: on a first send the read can overtake the tracked POST.
          awaitStoredChatThreadWrites(activeThreadId),
        ]).then(() =>
          getStoredChatThreadReadResult(activeThreadId, {
            timeoutMs: THREAD_READ_TIMEOUT_MS,
            signal: read.signal,
          }),
        ),
        new Promise<never>((_, reject) => {
          readTimer = setTimeout(() => {
            read.abort();
            reject(new Error("thread settings read timed out"));
          }, THREAD_READ_TIMEOUT_MS);
        }),
      ])
        .finally(() => {
          clearTimeout(readTimer);
          reads.delete(read);
        })
        .then(({ thread, cacheable }) => {
          if (cancelled || paired || version !== pairingVersion) return;
          // A legacy fallback row means the backend GET failed; keep holding and retry.
          if (thread && !cacheable) {
            retryThreadRead();
            return;
          }
          if (!thread) {
            const character = useCharactersStore.getState().temporaryChats[activeThreadId];
            if (character || isThreadIncognito(activeThreadId)) {
              paired = true;
              const temporary = takeTemporaryChatSettings(activeThreadId, character);
              applyThreadScopedSettings(
                activeThreadId,
                temporary ? sanitizeThreadScopedSettings(temporary) : null,
                { temporary: true },
              );
              return;
            }
            releaseHeldThreadScopedEdits();
            if (unpaired) return;
            unpaired = true;
            applyThreadScopedSettings(null, null);
            return;
          }
          paired = true;
          // Omitted fields come back as null, which is not a value to apply.
          applyThreadScopedSettings(
            activeThreadId,
            thread.settings
              ? sanitizeThreadScopedSettings(thread.settings)
              : null,
          );
        })
        .catch(() => {
          if (!paired && version === pairingVersion) retryThreadRead();
        });
    };

    // The read did not answer for this chat: send what is held to the chat it was made in, then
    // keep the chat paired, or every later edit would fall through to the installation defaults.
    // Retry a bounded few times.
    const retryThreadRead = () => {
      if (cancelled) return;
      commitHeldThreadScopedEditsToTheirThread();
      if (retryTimer !== null) return;
      if (retriesLeft <= 0) {
        applyThreadScopedSettings(null, null);
        releaseHeldThreadScopedEdits();
        toast.error("Could not load this chat's settings", {
          description:
            "It is using the default settings. Reopen the chat to try again.",
        });
        return;
      }
      beginThreadScopedPairing(activeThreadId);
      retriesLeft -= 1;
      retryTimer = setTimeout(() => {
        retryTimer = null;
        sync();
      }, THREAD_READ_RETRY_MS);
    };

    let remoteRead: AbortController | null = null;
    const syncRemote = (event: StorageEvent) => {
      if (event.key !== THREAD_SETTINGS_REVISION_KEY) return;
      if (!paired) {
        pairingVersion += 1;
        abortReads();
        forgetThreadReads([activeThreadId]);
        sync();
        return;
      }
      remoteRead?.abort();
      const read = new AbortController();
      remoteRead = read;
      void (async () => {
        while (!cancelled && !read.signal.aborted) {
          const version = getThreadSettingsEditVersion();
          const written = await awaitThreadScopedSettingsWrite(activeThreadId);
          if (!written || cancelled || read.signal.aborted) return;
          if (version !== getThreadSettingsEditVersion()) continue;
          forgetThreadReads([activeThreadId]);
          const { thread, cacheable } = await getStoredChatThreadReadResult(activeThreadId, {
            timeoutMs: THREAD_READ_TIMEOUT_MS,
            signal: read.signal,
          });
          if (cancelled || read.signal.aborted) return;
          if (version !== getThreadSettingsEditVersion()) continue;
          if (!thread || !cacheable) return;
          applyThreadScopedSettings(
            activeThreadId,
            thread.settings ? sanitizeThreadScopedSettings(thread.settings) : null,
            { fromRemote: true },
          );
          return;
        }
      })().catch(() => undefined);
    };

    sync();
    window.addEventListener(CHAT_HISTORY_UPDATED_EVENT, sync);
    window.addEventListener("storage", syncRemote);
    return () => {
      cancelled = true;
      if (retryTimer !== null) clearTimeout(retryTimer);
      abortReads();
      remoteRead?.abort();
      window.removeEventListener("storage", syncRemote);
      commitHeldThreadScopedEditsToTheirThread();
      window.removeEventListener(CHAT_HISTORY_UPDATED_EVENT, sync);
    };
  }, [activeThreadId, enabled, pendingNewThreadId, settingsHydrated, unsentTemporary]);

  return null;
}

// Read the on-screen branch: incognito threads store nothing.
function ActiveBranchRegistrar({
  enabled,
}: { enabled: boolean }): ReactElement | null {
  const aui = useAui();

  useEffect(() => {
    if (!enabled) {
      return;
    }
    setActiveBranchReader(() => {
      try {
        if (aui.threads().getState().mainThreadId !== useChatRuntimeStore.getState().activeThreadId) return null;
        const state = aui.thread().getState();
        return state.isLoading ? null : state.messages;
      } catch {
        // without a mounted thread, recount from stored records
        return null;
      }
    });
    return () => setActiveBranchReader(null);
  }, [aui, enabled]);

  return null;
}

// Same set the thread renders notices for, so the meter never disagrees with the transcript.
function CompactionCountRegistrar({
  onCountChange,
}: {
  onCountChange: (threadId: string, count: number) => void;
}): ReactElement | null {
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const count = useAuiState(
    ({ thread }) => compactionDividerCount(thread.messages),
  );

  useEffect(() => {
    if (threadId) onCountChange(threadId, count);
  }, [count, onCountChange, threadId]);

  return null;
}

// include hidden panes because background replies also move the branch head
function BranchHeadRecorder(): ReactElement | null {
  useBranchHeadRecorder();
  return null;
}

// recount an empty bar after a model change or when deep-link loading races model status
function ThreadContextUsageRecount({
  enabled,
}: { enabled: boolean }): ReactElement | null {
  const aui = useAui();
  const activeThreadId = useChatRuntimeStore((s) => s.activeThreadId);
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const loadedContextLength = useChatRuntimeStore((s) => s.loadedContextLength);
  const modelLoading = useChatRuntimeStore((s) => s.modelLoading);
  const reasoningSettings = useChatRuntimeStore(currentContextUsageReasoningKey);
  const browserTools = useBrowserAgentStore(() => browserAgentToolsForTurn().join(","));
  const globalSystemPromptKey = useGlobalSystemPromptStore((s) =>
    JSON.stringify([s.systemPrompt, s.systemVariables]),
  );
  const createImageEnabled = useCreateImageStore((s) => s.enabled);
  const promptSettings = useChatRuntimeStore((state) =>
    currentContextUsageSettingsKey(state, browserTools, globalSystemPromptKey, createImageEnabled),
  );
  const threadSettingsPending = useChatRuntimeStore((s) => s.threadScopedSettingsPending);
  const threadLoading = useAuiState(({ thread }) => thread.isLoading);
  const savedUsage = useAuiState(({ thread }) => thread.messages.at(-1)?.metadata?.custom?.contextUsage);
  // When prompt settings last changed per thread and model: older saved counts priced another prompt.
  const promptChangedAtRef = useRef(new Map<string, number>());
  const pricedReasoningRef = useRef<{
    threadId: string | null;
    checkpoint: string;
    settings: string | undefined;
    pending: boolean;
    loading: boolean;
    promptSettings: string;
    savedUsage: unknown;
    stale: boolean;
  } | null>(null);
  // subscribe to run state so a recount skipped while busy is retried when the run ends
  const runActive = useChatRuntimeStore((s) =>
    Object.values(s.runningByThreadId).some(Boolean),
  );
  const ownRunActive = useChatRuntimeStore((s) =>
    Boolean(s.activeThreadId && s.runningByThreadId[s.activeThreadId]),
  );
  const queuedPromptPending = usePromptQueueUI((s) => {
    const entry = activeThreadId ? s.byThreadId[activeThreadId] : undefined;
    return Boolean(entry && !entry.paused);
  });
  const tipId = useAuiState(({ thread }) => thread.messages.at(-1)?.id);
  const tipRunning = useAuiState(({ thread }) => {
    const last = thread.messages.at(-1);
    return last?.role === "assistant" && last.status?.type === "running";
  });
  const branchLength = useAuiState(({ thread }) => thread.messages.length);
  const branchRevision = useAuiState(({ thread }) => revisionTotal(thread.messages));
  const pricedTipRef = useRef<{
    threadId: string;
    tipId: string | undefined;
    length: number;
    revision: number;
    ran: boolean;
  } | null>(null);

  useEffect(() => {
    const previous = pricedReasoningRef.current;
    if (
      previous &&
      previous.threadId === activeThreadId &&
      previous.checkpoint === checkpoint &&
      !previous.pending &&
      !previous.loading &&
      previous.promptSettings !== promptSettings
    ) {
      promptChangedAtRef.current.set(JSON.stringify([activeThreadId, checkpoint]), Date.now());
    }
    const stale = Boolean(
      previous &&
      previous.threadId === activeThreadId &&
      previous.checkpoint === checkpoint &&
      previous.savedUsage === savedUsage &&
      !previous.pending &&
      !previous.loading &&
      (previous.stale || previous.promptSettings !== promptSettings),
    );
    pricedReasoningRef.current = {
      threadId: activeThreadId,
      checkpoint,
      settings: reasoningSettings,
      pending: threadSettingsPending,
      loading: threadLoading,
      promptSettings,
      savedUsage,
      stale,
    };
    if (
      !enabled ||
      modelLoading ||
      threadLoading ||
      threadSettingsPending ||
      !previous ||
      previous.threadId !== activeThreadId ||
      previous.checkpoint !== checkpoint ||
      (previous.settings === reasoningSettings && ((!previous.pending && !previous.loading) || reasoningSettings === undefined)) ||
      !checkpoint ||
      isExternalModelId(checkpoint)
    ) {
      return;
    }
    const store = useChatRuntimeStore.getState();
    const shown = store.contextUsage;
    if (shown != null && !shown.estimated && shown.reasoningKey === reasoningSettings) return;
    try {
      if (activeThreadId && aui.threads().getState().mainThreadId !== activeThreadId) return;
      const thread = activeThreadId ? aui.thread().getState() : null;
      if (thread?.isLoading) return;
      const messages = thread?.messages ?? [];
      const branch = threadBranchRecords(messages);
      let usage = branchContextUsage(
        branch,
        checkpoint,
        loadedContextLength,
        store.loadedIsGguf ? loadedContextLength : null,
        currentContextUsageReasoningKey(),
      );
      if (
        usage != null &&
        !usage.estimated &&
        (stale ||
          (usage.reasoningKey === undefined &&
            !previous.pending &&
            previous.settings !== reasoningSettings))
      ) usage = null;
      store.setContextUsage(usage ?? (shown ? { ...shown, estimated: true } : estimateBranch(branch)));
      if (usage != null && !usage.estimated) return;
      if (
        loadedContextLength == null ||
        (!store.loadedIsGguf && !store.loadedIsMlx) ||
        messagesContainImage(messages) ||
        hasUncountableChatAudio(messages) ||
        hasUncountableChatVideo(messages) ||
        (!store.loadedIsGguf && messages.some((message) => message.metadata?.custom?.contextTruncation))
      ) return;
    } catch {
      return;
    }
    void refreshContextUsage();
  }, [activeThreadId, aui, checkpoint, enabled, loadedContextLength, modelLoading, promptSettings, reasoningSettings, savedUsage, threadLoading, threadSettingsPending]);

  useEffect(() => {
    if (
      !enabled ||
      !activeThreadId ||
      modelLoading ||
      runActive ||
      !checkpoint ||
      loadedContextLength == null
    ) {
      return;
    }
    // Only into a blank or estimated bar: restored usage is exact.
    const shown = useChatRuntimeStore.getState().contextUsage;
    if (shown != null && !shown.estimated) return;
    void refreshContextUsage({ threadId: activeThreadId });
  }, [
    activeThreadId,
    checkpoint,
    enabled,
    loadedContextLength,
    runActive,
    modelLoading,
  ]);

  // No exact count follows (cloud model, none, or a local model on a branch the recount declines),
  // and a mounted chat never reruns the history loader, so estimate from the branch it shows. No
  // storage read: a just-sent chat has no server row yet.
  useEffect(() => {
    // The run ends before its last text reaches the thread; the tip stops running once it has.
    if (!enabled || !activeThreadId || runActive || tipRunning || modelLoading) return;
    // An estimate is replaced, so a run that ends without usage still re-prices the new turn.
    const shown = useChatRuntimeStore.getState().contextUsage;
    if (shown != null && !shown.estimated) return;
    let messages: readonly ThreadMessage[];
    try {
      if (aui.threads().getState().mainThreadId !== activeThreadId) return;
      messages = aui.thread().getState().messages;
    } catch {
      return;
    }
    const localWindow =
      checkpoint && !isExternalModelId(checkpoint) ? loadedContextLength : null;
    // The same media checks refreshContextUsage declines on, so exactly one of the two answers.
    if (
      localWindow != null &&
      !messagesContainImage(messages) &&
      !hasUncountableChatAudio(messages) &&
      !hasUncountableChatVideo(messages)
    ) {
      return;
    }
    // The history loader's rules, keyed on the SELECTED model (a resident GGUF stays loaded under a
    // cloud pick): llama.cpp stops at its window (MLX runs past it), and legacy usage without a
    // modelId is trusted only under a local window.
    const store = useChatRuntimeStore.getState();
    const branch = threadBranchRecords(messages);
    const usage =
      branchContextUsage(
        branch,
        checkpoint,
        localWindow,
        store.loadedIsGguf ? localWindow : null,
        currentContextUsageReasoningKey(),
      ) ??
      estimateBranch(branch);
    if (!usage) return;
    store.setThreadContextUsage(activeThreadId, usage);
    store.setContextUsage(usage);
  }, [activeThreadId, aui, checkpoint, enabled, loadedContextLength, modelLoading, runActive, tipRunning]);

  useEffect(() => {
    if (!enabled || !activeThreadId || modelLoading) return;
    let messages: readonly ThreadMessage[];
    try {
      if (aui.threads().getState().mainThreadId !== activeThreadId) return;
      messages = aui.thread().getState().messages;
    } catch {
      return;
    }
    const store = useChatRuntimeStore.getState();
    const tip = messages.at(-1);
    const priced = pricedTipRef.current;
    const current = {
      threadId: activeThreadId,
      tipId: tip?.id,
      length: messages.length,
      revision: branchRevision,
      ran: false,
    };
    if (priced?.threadId !== activeThreadId || priced.tipId == null) {
      pricedTipRef.current = { ...current, ran: ownRunActive };
      return;
    }
    if (ownRunActive) {
      if (!priced.ran) pricedTipRef.current = { ...priced, ran: true };
      return;
    }
    if (
      priced.tipId === tip?.id &&
      priced.length === messages.length &&
      priced.revision === branchRevision
    ) {
      if (priced.ran) pricedTipRef.current = current;
      return;
    }
    if (tipRunning) return;
    if (!tip) {
      pricedTipRef.current = current;
      store.setContextUsage(null);
      if (!runActive && !queuedPromptPending) {
        void refreshContextUsage({ threadId: activeThreadId });
      }
      return;
    }
    const localWindow =
      checkpoint && !isExternalModelId(checkpoint) ? loadedContextLength : null;
    const branch = threadBranchRecords(messages);
    let usage = branchContextUsage(
      branch,
      checkpoint,
      localWindow,
      store.loadedIsGguf ? localWindow : null,
      currentContextUsageReasoningKey(),
    );
    const promptChangedAt = promptChangedAtRef.current.get(JSON.stringify([activeThreadId, checkpoint]));
    if (
      usage != null &&
      !usage.estimated &&
      promptChangedAt !== undefined &&
      (tip.createdAt instanceof Date ? tip.createdAt.getTime() : 0) < promptChangedAt
    ) usage = { ...usage, estimated: true };
    const exact = usage != null && !usage.estimated;
    const recount =
      !exact &&
      localWindow != null &&
      !messagesContainImage(messages) &&
      !hasUncountableChatAudio(messages) &&
      !hasUncountableChatVideo(messages);
    if (recount && (runActive || queuedPromptPending)) {
      store.setThreadContextUsage(activeThreadId, null);
      return;
    }
    pricedTipRef.current = current;
    const shown = store.contextUsage;
    if (priced.ran && (shown == null || shown.estimated)) return;
    if (exact && usage != null) {
      if (!sameContextUsage(shown, usage, checkpoint)) {
        store.setThreadContextUsage(activeThreadId, usage);
        store.setContextUsage(usage);
      }
      return;
    }
    if (recount) {
      store.setContextUsage(usage ?? estimateBranch(branch));
      void refreshContextUsage({ threadId: activeThreadId });
      return;
    }
    if (usage == null && priced.ran && shown != null && !shown.estimated) return;
    const next = usage ?? estimateBranch(branch);
    store.setThreadContextUsage(activeThreadId, next);
    store.setContextUsage(next);
  }, [
    activeThreadId,
    aui,
    branchLength,
    branchRevision,
    checkpoint,
    enabled,
    loadedContextLength,
    modelLoading,
    ownRunActive,
    queuedPromptPending,
    runActive,
    tipId,
    tipRunning,
  ]);

  return null;
}

function CancelRegistrar(): ReactElement | null {
  const aui = useAui();
  const mainThreadId = useAuiState(({ threads }) => threads.mainThreadId);
  const remoteThreadId = useAuiState(
    ({ threadListItem }) => threadListItem.remoteId,
  );

  useEffect(() => {
    if (!mainThreadId) return;
    const runtime = aui.threads().__internal_getAssistantRuntime?.();
    const threadIds = Array.from(
      new Set(
        [mainThreadId, remoteThreadId].filter((id): id is string =>
          Boolean(id),
        ),
      ),
    );
    const cancel = () => {
      for (const threadId of threadIds) {
        try {
          runtime?.threads.getById(threadId).cancelRun();
          return;
        } catch {
          // Try the other alias; the run may also have ended between reads.
        }
      }
    };
    for (const threadId of threadIds) {
      useChatRuntimeStore.getState().registerThreadCancel(threadId, cancel);
    }
    return () => {
      const store = useChatRuntimeStore.getState();
      let thread = null;
      for (const threadId of threadIds) {
        try {
          thread = runtime?.threads.getById(threadId) ?? null;
          if (thread) break;
        } catch {
          // Try the other alias.
        }
      }
      if (!thread?.getState().isRunning) {
        for (const threadId of threadIds) {
          store.clearThreadCancel(threadId, cancel);
        }
        return;
      }
      // assistant-ui runs before preflight sets runningByThreadId, so keep the cancel handle.
      let unsubscribe = () => {};
      unsubscribe = thread.subscribe(() => {
        if (thread.getState().isRunning) {
          return;
        }
        for (const threadId of threadIds) {
          useChatRuntimeStore.getState().clearThreadCancel(threadId, cancel);
        }
        unsubscribe();
      });
    };
  }, [aui, mainThreadId, remoteThreadId]);

  return null;
}

function ThreadBackendAutosave({
  modelType,
  pairId,
  backgrounded,
  newThreadSwitchStateRef,
}: {
  modelType: ModelType;
  pairId?: string;
  backgrounded: boolean;
  newThreadSwitchStateRef: { current: NewThreadSwitchState };
}): ReactElement | null {
  const aui = useAui();
  const saveChainRef = useRef(Promise.resolve());
  const pendingFirstSavesRef = useRef(new Map<string, Promise<void>>());
  // Threads whose last whole-chat save failed: a reply-only checkpoint would leave its parent unsaved.
  const fullSaveDueRef = useRef(new Set<string>());
  // A ref: the save may resolve after the pane is hidden, so read at publish time.
  const backgroundedRef = useRef(backgrounded);
  backgroundedRef.current = backgrounded;

  const reportAutosaveError = useCallback((error: unknown): void => {
    if (!isExpectedBackgroundChatStorageError(error)) {
      console.error("Failed to autosave chat thread", error);
    }
  }, []);

  const saveThread = useCallback(
    async (threadId: string, replyOnly = false): Promise<void> => {
      const runtime = aui.threads().__internal_getAssistantRuntime?.();
      if (!runtime) {
        return;
      }
      const exported = runtime.threads.getById(threadId).export();
      if (exported.messages.length === 0) {
        return;
      }

      const { remoteId } = await runtime.threads
        .getItemById(threadId)
        .initialize();
      if (isChatThreadDeleted(remoteId)) {
        await deleteStoredChatThreads([remoteId]);
        return;
      }
      await ensureStoredChatThread(remoteId);
      const partial = replyOnly && !fullSaveDueRef.current.has(threadId);
      if (!partial) fullSaveDueRef.current.add(threadId);
      await syncExportedRepositoryToBackend(remoteId, exported, {
        replyOnly: partial,
      });
      if (!partial) fullSaveDueRef.current.delete(threadId);
      if (isChatThreadDeleted(remoteId)) {
        await deleteStoredChatThreads([remoteId]);
        return;
      }

      // Only publication is suppressed while backgrounded or mid-switch.
      const switchState = newThreadSwitchStateRef.current;
      const switchInFlight =
        switchState.activeNonce !== null &&
        switchState.landedAttempt !== switchState.attempt;
      if (
        modelType === "base" &&
        !pairId &&
        !backgroundedRef.current &&
        !switchInFlight
      ) {
        const store = useChatRuntimeStore.getState();
        const activeThreadId = runtime.threads.getState().mainThreadId;
        if (activeThreadId === threadId && store.activeThreadId !== remoteId) {
          store.setActiveThreadId(remoteId);
        }
      }
    },
    [aui, modelType, newThreadSwitchStateRef, pairId],
  );

  const queueSave = useCallback(
    (threadId: string, replyOnly = false): Promise<void> => {
      const queued = saveChainRef.current
        .catch(() => {})
        .then(async () => {
          await pendingFirstSavesRef.current.get(threadId);
          await saveThread(threadId, replyOnly);
        })
        .catch(reportAutosaveError);
      saveChainRef.current = queued;
      return queued;
    },
    [reportAutosaveError, saveThread],
  );

  const saveFirstThreadSnapshot = useCallback(
    (threadId: string): void => {
      if (pendingFirstSavesRef.current.has(threadId)) {
        return;
      }

      const promise = saveThread(threadId)
        .catch(reportAutosaveError)
        .finally(() => {
          pendingFirstSavesRef.current.delete(threadId);
        });
      pendingFirstSavesRef.current.set(threadId, promise);
      ThreadAutosaveHandle.registerFirstSave(threadId, promise);
    },
    [reportAutosaveError, saveThread],
  );

  // runEnd only reaches the main thread, so ask the runtime instead.
  const isRunActive = useCallback(
    (threadId: string): boolean => {
      const runtime = aui.threads().__internal_getAssistantRuntime?.();
      if (!runtime) {
        return false;
      }
      try {
        return runtime.threads.getById(threadId).getState().isRunning === true;
      } catch {
        // getById throws for deleted or detached threads.
        return false;
      }
    },
    [aui],
  );

  const queueSaveRef = useRef(queueSave);
  useEffect(() => {
    queueSaveRef.current = queueSave;
  }, [queueSave]);
  const isRunActiveRef = useRef(isRunActive);
  useEffect(() => {
    isRunActiveRef.current = isRunActive;
  }, [isRunActive]);
  const checkpointsRef = useRef<RunCheckpointScheduler | null>(null);
  const checkpoints = useCallback((): RunCheckpointScheduler => {
    checkpointsRef.current ??= createRunCheckpointScheduler(
      (threadId) =>
        threadHasLiveGenerationRun(threadId)
          ? Promise.resolve()
          : queueSaveRef.current(threadId, true),
      {
        isActive: (threadId) => isRunActiveRef.current(threadId),
        isBounded: (threadId) => threadHasDurableGenerationRun(threadId),
      },
    );
    return checkpointsRef.current;
  }, []);

  useEffect(
    () =>
      ThreadAutosaveHandle.registerReplySave((threadId) =>
        isRunActiveRef.current(threadId)
          ? queueSaveRef.current(threadId, true)
          : undefined,
      ),
    [],
  );

  useEffect(() => {
    // Hidden renderers may never fire the next timer, so checkpoint on the way out.
    const flush = () => {
      checkpointsRef.current?.flushAll();
    };
    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") {
        flush();
      }
    };
    window.addEventListener("pagehide", flush);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("pagehide", flush);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      checkpointsRef.current?.stopAll();
    };
  }, []);

  const nameUntitledThread = useCallback(
    async (threadId: string) => {
      const runtime = aui.threads().__internal_getAssistantRuntime?.();
      if (!runtime) return;
      let item;
      try {
        item = runtime.threads.getItemById(threadId);
      } catch {
        return;
      }
      const state = item.getState();
      const startedUntitled = claimUntitledRunTitle(threadId, state);
      const { status, remoteId, title } = state;
      if (status !== "regular" || !remoteId) return;
      if (!startedUntitled && title !== "New Chat") return;
      const record = await getStoredChatThread(remoteId).catch(() => undefined);
      if (!startedUntitled && !claimUntitledForkTitle(record)) return;
      await item.generateTitle().catch(() => undefined);
    },
    [aui],
  );

  useAuiEvent("thread.runEnd", ({ threadId }) => {
    checkpoints().stop(threadId);
    queueSave(threadId);
    void nameUntitledThread(threadId);
  });

  useAuiEvent("thread.runStart", ({ threadId }) => {
    checkpoints().start(threadId);
    const runtime = aui.threads().__internal_getAssistantRuntime?.();
    const state = runtime?.threads.getItemById(threadId).getState();
    noteRunStartTitle(threadId, state ?? {});
    if (!state?.remoteId) {
      saveFirstThreadSnapshot(threadId);
      return;
    }
    queueSave(threadId);
  });

  return null;
}

// False while the chat tab is hidden: runtime stays mounted, views unmount.
export const ChatActiveContext = createContext(true);

// False while a Run handoff (Hub, Library, shared link) owns the chat model picker, so the composer
// cannot take focus from it.
export const ChatComposerFocusableContext = createContext(true);

export function useChatActive(): boolean {
  return useContext(ChatActiveContext);
}

// Both panes mount the same controls, so a window chord needs pane scoping.
const ComparePaneContext = createContext(false);

export function useInComparePane(): boolean {
  return useContext(ComparePaneContext);
}

const DetachedChatContext = createContext(false);

type SideChatBinding = {
  context: () => { role: "user" | "assistant"; content: string }[];
  chat: () => string;
};

export function useInDetachedChat(): boolean {
  return useContext(DetachedChatContext);
}

export function useChatShortcutsActive(): boolean {
  return useContext(ChatActiveContext) && !useContext(DetachedChatContext);
}

export function ChatRuntimeProvider({
  children,
  modelType = "base",
  pairId,
  projectId,
  initialThreadId,
  newThreadNonce,
  syncActiveThreadId = true,
  listThreads = true,
  backgrounded = false,
  detached = false,
  side,
  onInitialHistoryReady,
  onCompactionCountChange,
}: {
  children: ReactNode;
  modelType?: ModelType;
  pairId?: string;
  projectId?: string | null;
  initialThreadId?: string;
  newThreadNonce?: string;
  syncActiveThreadId?: boolean;
  listThreads?: boolean;
  backgrounded?: boolean;
  detached?: boolean;
  side?: SideChatBinding;
  onInitialHistoryReady?: () => void;
  onCompactionCountChange?: (threadId: string, count: number) => void;
}): ReactElement {
  const ownsActiveChat = modelType === "base" && !pairId && !backgrounded && !detached;
  const signalReady = useAppShellReadySignal();
  // A ref so the memo never rebuilds the runtime; a side chat never publishes as the active chat.
  const backgroundedRef = useRef(backgrounded || detached);
  backgroundedRef.current = backgrounded || detached;
  const newThreadSwitchStateRef = useRef<NewThreadSwitchState>({
    activeNonce: null,
    hasSwitched: false,
    attempt: 0,
    draftAttempt: 0,
    pendingSavedThreadIds: [],
    nonceThread: null,
    landedAttempt: 0,
  });
  const runtimeHook = useMemo(
    () =>
      createRuntimeHook(
        modelType,
        pairId,
        initialThreadId,
        onInitialHistoryReady,
        backgroundedRef,
        newThreadSwitchStateRef,
        detached,
        side,
      ),
    [initialThreadId, modelType, onInitialHistoryReady, pairId, detached, side],
  );
  const runtime = useRemoteThreadListRuntime({
    runtimeHook,
    adapter: createStudioDbAdapter(modelType, pairId, projectId, listThreads, newThreadSwitchStateRef, detached),
  });
  const signalFailedInitialSwitchReady = useCallback(() => {
    if (onInitialHistoryReady) {
      onInitialHistoryReady();
    } else if (modelType === "base" && !pairId) {
      signalReady();
    }
  }, [modelType, onInitialHistoryReady, pairId, signalReady]);

  const aui = useAui({});
  useEffect(() => {
    if (!initialThreadId && !newThreadNonce) {
      newThreadSwitchStateRef.current.hasSwitched = true;
    }
  }, [initialThreadId, newThreadNonce]);

  return (
    <AssistantRuntimeProvider runtime={runtime} aui={aui}>
      {/* Pane identity for the tool-output store maps: the adapter prefixes its keys with this scope so
          concurrent panes with colliding tool ids cannot bleed output into each other's cards. */}
      <ChatProjectScopeContext.Provider value={projectId ?? null}>
      <ToolPaneScopeContext.Provider value={detached ? SIDE_CHAT_TOOL_SCOPE : toolPaneScope(modelType, pairId)}>
        <ComparePaneContext.Provider value={Boolean(pairId) || detached}>
        <DetachedChatContext.Provider value={detached}>
        {detached ? null : <NewThreadIdRegistrar />}
        <ActiveThreadSync enabled={ownsActiveChat && !newThreadNonce && !initialThreadId} />
        {/* Compare clears activeThreadId on the way in and this view is hidden rather than unmounted, so
            nothing puts it back: the nonce is unchanged so ThreadNewChatSwitch returns, and
            ActiveThreadSync is off while a nonce is present. ThreadScopedSettingsSync is NOT
            nonce-gated, so the chat came back detached, with no title or context usage. */}
        <NonceThreadResumeRestore enabled={ownsActiveChat && !!newThreadNonce && !initialThreadId} />
        {/* When disabled it writes the defaults, which would replace the open chat's own level. */}
        {detached ? null : <ThreadScopedSettingsSync enabled={ownsActiveChat} />}
        <ActiveBranchRegistrar enabled={ownsActiveChat} />
        <ThreadContextUsageRecount enabled={ownsActiveChat} />
        {onCompactionCountChange ? (
          <CompactionCountRegistrar onCountChange={onCompactionCountChange} />
        ) : null}
        <ThreadBackendAutosave
          modelType={modelType}
          pairId={pairId}
          backgrounded={backgrounded || detached}
          newThreadSwitchStateRef={newThreadSwitchStateRef}
        />
        <CancelRegistrar />
        <BranchHeadRecorder />
        {initialThreadId && (
          <ThreadAutoSwitch
            threadId={initialThreadId}
            syncActiveThreadId={syncActiveThreadId && !backgrounded}
            paused={backgrounded}
            newThreadSwitchStateRef={newThreadSwitchStateRef}
            onSwitchFailed={signalFailedInitialSwitchReady}
          />
        )}
        {!initialThreadId && newThreadNonce && (
          <ThreadNewChatSwitch
            nonce={newThreadNonce}
            projectId={projectId}
            paused={backgrounded}
            newThreadSwitchStateRef={newThreadSwitchStateRef}
          />
        )}
        {/* The view stays mounted (only CSS-hidden) while off-route so the run stays attached and the
            stream alive; unmounting aborts generation. */}
        <NewChatNonceContext.Provider value={initialThreadId ? null : newThreadNonce ?? null}>
          {children}
        </NewChatNonceContext.Provider>
        </DetachedChatContext.Provider>
        </ComparePaneContext.Provider>
      </ToolPaneScopeContext.Provider>
      </ChatProjectScopeContext.Provider>
    </AssistantRuntimeProvider>
  );
}
