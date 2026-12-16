// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  engineDisplayName,
  engineForModel,
  ggufOnManagedEngine,
  templateOverrideForEngine,
} from "@/lib/managed-engine";
import {
  DEFAULT_ENGINE_LAUNCH_FIELDS,
  engineLaunchFieldsFrom,
  engineLaunchFieldsFromParams,
  nonStackEngineFields,
} from "./lib/engine-launch-fields";
import { useChatArtifactsStore } from "./artifacts/store";
import { MemoryMenuItem } from "./memory-menu-item";
import { mlxRuntimeStateFrom } from "./lib/mlx-runtime-state";
import { offloadCountsFrom, offloadWarning } from "./lib/partial-offload";
import { llamaServerLoadFields } from "./lib/load-request";
import {
  clearedServerTuningState,
  committedMlxServerTuningState,
  committedServerTuningState,
} from "./lib/server-tuning-fields";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { useTextareaSkillMentions } from "@/components/assistant-ui/skill-mentions";
import { ComposerDraftPreview } from "@/components/assistant-ui/composer-draft-preview";
import { useExpandedComposerFill } from "@/components/assistant-ui/use-expanded-composer-fill";
import { useChatPreferencesStore } from "./stores/chat-preferences-store";
import {
  composerSubmitIntent,
  composerShortcutLabels,
  composerKeyEventForImeSubmit,
  imeKeydownBlocksComposerSubmit,
} from "./utils/composer-preferences";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { AiSpeechIcon, BookmarkIcon, FileSearchIcon } from "@/lib/hugeicons-derived";
import {
  afterPlusPanelCloses,
  runAfterPlusPanelCloses,
  PLUS_ITEM_DESCRIPTIONS,
  PlusItemText,
  plusOffText,
  PlusMenuFooter,
  PlusSubContent,
  PlusMenuNoResults,
  PlusMenuQueryContext,
  PlusMenuSection,
  matchesPlusQuery,
  plusHeadingLabel,
  plusMenuGroups,
  usePlusMenuPlacement,
  usePlusMenuSearch,
  usePlusSearchLabel,
} from "@/components/assistant-ui/plus-menu-parts";
import { PlusMcpSubmenu, PlusSkillsSubmenu } from "@/features/chat/plus-menu-submenus";

const NEEDS_TOOL_MODEL = "Needs a model with tool calling";
import { InternetGlyph } from "@/lib/internet-icon";
import { MicIcon } from "@/lib/mic-icon";
import { BrowserAgentMenuItem, BrowserAgentPill } from "@/features/browser/agent/lazy-composer-toggle";
import { CreateImageMenuItem, CreateImagePill } from "./create-image-toggle";
import { CreateImageModelPicker } from "./create-image-model-picker";
import { useCreateImagePickerStore } from "./stores/create-image-store";
import { ComputerUseMenuItem, ComputerUsePill } from "@/features/computer-use/lazy-composer-toggle";
import { markComposerScrollEdges } from "@/lib/composer-scroll-fade";
import { useSurfaceRef } from "@/lib/surface-registry";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { applyQwenThinkingParams } from "@/features/chat/utils/qwen-params";
import { resolveQwenThinkingParams } from "./utils/qwen-sampling-table";
import { FIND_SKIP_ATTRIBUTE } from "@/features/find-in-page";
import {
  DRAFT_N_MAX_SPEC_TYPES,
  resolveSpeculativeType,
} from "@/lib/speculative-modes";
import {
  StudioDictationAdapter,
  isStudioDictationAvailable,
  notifyStudioDictationUnavailable,
} from "@/features/chat/adapters/studio-dictation-adapter";
import { appendTranscriptText } from "@/features/chat/adapters/dictation-text";
import { setInAppDictationActive } from "@/features/chat/adapters/dictation-activity";
import {
  playInAppDictationCue,
  setInAppDictationMuted,
} from "@/features/voice-typing/in-app-dictation";
import { useVoiceTypingStore } from "@/features/voice-typing/voice-typing-store";
import type { StudioDictationSession } from "@/features/chat/adapters/studio-web-speech-dictation-adapter";
import {
  COMPOSER_INPUT_SELECTOR,
  isSurfaceInForeground,
  useShortcut,
  useShortcutLabel,
  useSettingsDialogStore,
  isMacPlatform,
} from "@/features/settings";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import {
  AUDIO_PICKER_ACCEPT,
  isAudioAttachmentFile,
  fileToBase64,
  getAudioAddError,
} from "@/lib/audio-utils";
import { isTauri } from "@/lib/api-base";
import { classifiedAttachmentFiles, isVideoFile } from "@/lib/video-utils";
import { newAttachmentId } from "./audio-attachment-adapter";
import { isDownloadCancelled } from "@/lib/native-files";
import { isMultimodalResponse, type LoadModelRequest } from "./types/api";
import { getImageInputUnavailableReason } from "./utils/image-input-support";
import {
  CHAT_IMAGE_ACCEPT,
  getChatImageSizeError,
  isChatImageFile,
  normalizeChatImage,
} from "./image-normalize";
import { modelIdsMatch } from "@/features/hub/lib/model-identity";
import { CONVERSATION_MARKDOWN_LABEL } from "./utils/conversation-markdown";
import {
  CONVERSATION_HTML_LABEL,
  CONVERSATION_PDF_LABEL,
} from "./utils/conversation-html-format";
import { pasteClipboardFiles } from "./utils/clipboard-files";
import { insertAtCaret, richPasteMarkdown } from "./utils/rich-paste";
import { isPlainPasteChord, plainPasteStillCounts } from "./utils/pasted-text";
import {
  composerDraftKey,
  flushComposerDraft,
  latestDraft,
  NEW_COMPARE_DRAFT_ID,
  stageComposerDraft,
  publishDraft,
  subscribeDraft,
  writeComposerDraft,
} from "./utils/composer-draft";
import { confirmStopRunningChatsIfNeeded } from "./utils/confirm-stop-running-chats";
import { requestLocalPromptQueueStop } from "./utils/prompt-queue-boundary";
import {
  cancelPreStreamRunReservations,
  releasePreStreamRunReservation,
  reservePreStreamRun,
} from "./utils/pre-stream-run-reservation";
import type { ModelLifecycleLease } from "./utils/model-lifecycle-gate";
import { readIncompleteInfo } from "./utils/continuation";
import { useAui } from "@assistant-ui/react";
import {
  ArrowUpIcon,
} from "lucide-react";
import {
  Attachment01Icon,
  CodeIcon,
  Download01Icon,
  ImageIcon,
  LayoutTwoColumnIcon,
  McpServerIcon,
  Scroll01Icon,
  PlusSignIcon,
  Cancel01Icon,
} from "@hugeicons/core-free-icons";
import { FolderAddIcon } from "@/lib/folder-icons";
import { StopIcon } from "@/lib/media-control-icons";
import { useNavigate } from "@tanstack/react-router";
import { useChatActive } from "./runtime-provider";
import { ToolCallsPausedNotice } from "./tool-calls-paused-notice";
import { useChatProjectScope } from "./chat-project-scope";
import { claimThreadCreation } from "./utils/chat-thread-creation-claim";
import { HugeiconsIcon } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";
import { toast } from "@/lib/toast";
import {
  PromptStorageDialog,
  exportConversationShareGPT,
  exportConversationRawJsonl,
  exportConversationMessagesJsonl,
  exportConversationCsv,
  exportConversationMarkdown,
  exportConversationHtml,
  exportConversationPdf,
} from "./prompt-storage/prompt-storage-dialog";
import { ExportFormatItems } from "./components/export-format-items";
import {
  listPromptEntries,
  listPromptLists,
  type PromptEntry,
  type PromptListEntry,
} from "./api/prompts-api";
import { PromptCountBadge } from "./prompt-storage/prompt-count-badge";
import { insertSavedPrompt } from "./prompt-storage/insert-prompt";
import { McpComposerButton, useMcpMenu } from "./mcp-composer-button";
import { ChatSkillsDialog } from "./components/chat-skills-dialog";
import { SkillsComposerButton, useSkillsSwitch } from "./skills-composer-button";
import { PermissionModeComposerPill } from "./permission-mode-select";
import { reasoningCapsFromLoad } from "./lib/apply-inference-status-to-store";
import {
  type ComparePaneKey,
  useCompareReasoningStore,
  withComparePaneReasoning,
} from "./stores/compare-reasoning-store";
import { resyncInferenceStatusAfterServerModelChange } from "./hooks/use-chat-model-runtime";
import { KnowledgeBaseComposerButton } from "@/features/rag/components/knowledge-base-composer-button";
import { NewProjectDialog } from "./components/new-project-dialog";
import { ChatAudioUploadMount } from "./components/chat-audio-upload-mount";
import { useChatProjects } from "./hooks/use-chat-projects";
import { useChatAudioUpload } from "./hooks/use-chat-audio-upload";
import { currentDictationEntryMode } from "./utils/dictation-entry";
import { confirmRemoteCodeIfNeeded } from "@/features/security";
import {
  DEFAULT_MAX_SEQ_LENGTH,
  DEFAULT_PER_MODEL_CONFIG,
  confirmManagedEngineIfNeeded,
  isServedByMlx,
  savedContextPin,
  resolveResidentInitialConfig,
  type PerModelConfig,
  loadedContextFields,
} from "@/features/model-picker";
import { managedEngineFailureLogsAction } from "@/features/settings/lib/view-logs-action";
import { loadManagedLlamaFlags } from "@/features/model-picker/api/llama-flags";
import { fetchLoadExtraArgs } from "@/features/model-picker/api/model-overrides";
import { sanitizeStoredExtraArgs } from "@/features/model-picker/model-config/llama-extra-args";
import { usePlatformStore } from "@/config/env";
import {
  confirmTransformersUpgradeIfNeeded,
  useTransformersUpgradeDialogStore,
} from "@/features/transformers-upgrade";
import { prepareHfTokenForUse } from "@/features/hf-auth";
import {
  fetchGgufStagedMetadata,
  getInferenceStatus,
  LoadModelError,
  loadModel,
  unloadModel,
  validateModel,
} from "./api/chat-api";
import {
  CompareRunOwnership,
  isCompareCancellation,
  throwIfCompareCancelled,
} from "./compare-run-ownership";
import {
  loadedContextForParams,
  mergeBackendRecommendedInference,
  recommendedValuesForPick,
  resolveExplicitCtxPin,
  resolveFitMaxSeqLength,
  retainedContextPin,
  unpinnedLoadContext,
  replayMaxTokensCap,
} from "./presets/preset-policy";
import { ensureGpuDeviceCache } from "@/hooks/use-gpu-info";
import {
  isExternalModelId,
  parseExternalModelId,
  providerModelSupportsVision,

  providerModelSupportsStudioTools,
  isGeminiApiProviderType,
} from "./external-providers";
import { compareModelDisplayName } from "./lib/external-model-label";
import { useExternalProvidersStore } from "./stores/external-providers-store";
import { useComposerPillFit } from "@/hooks/use-composer-pill-fit";
import { useComposerMaxRows } from "@/hooks/use-composer-rows";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { useIsMobile } from "@/hooks/use-mobile";
import { translate, useT } from "@/i18n";
import {
  type PlusMenuItemId,
  usePlusMenuPrefsStore,
} from "./stores/plus-menu-prefs-store";
import {
  resolveComparePlacement,
  shouldPinDiffusionPlacement,
} from "./lib/gpu-placement";
import {
  loadedGpuMemoryFields,
  reconcilePersistedGpuIds,
  resolveLoadedSpeculativeSettings,
  resolvePreserveThinkingOnLoad,
  resolveToolsEnabledOnLoad,
  persistGpuMemoryModeOnLoad,
  resolveSpeculativeSettingsForLoad,
  saveSpeculativeType,
  codeToolsOn,
  localImagePillCount,
  localImageTool,
  useChatRuntimeStore,
} from "./stores/chat-runtime-store";
import {
  kimiSearchExcludesThinking,
  providerHostsCodeExecution,
  providerSupportsBuiltinCodeExecution,
  providerSupportsBuiltinImageGeneration,
  providerSupportsBuiltinWebFetch,
} from "./provider-capabilities";
import { codeToolCanRun } from "./api/code-tool-placement";
import { modelCatalogVersion, subscribeModelCatalog } from "./model-catalog";
import {
  type CompositionEvent,
  type ClipboardEvent,
  type DragEvent as ReactDragEvent,
  type KeyboardEvent,
  type CSSProperties,
  type MutableRefObject,
  type ReactElement,
  type ReactNode,
  Fragment,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

export type CompareMessagePart =
  | { type: "text"; text: string }
  | { type: "image"; image: string }
  | { type: "audio"; audio: string; name: string };

const COMPARE_PANE_FAILURE_KEYS = {
  noReply: "chatCompare.paneNoReply",
  stopped: "chatCompare.paneStopped",
  failed: "chatCompare.paneFailed",
} as const;

export interface CompareHandle {
  append: (content: CompareMessagePart[]) => void;
  appendMessage: (
    content: CompareMessagePart[],
    model: CompareModelSelection | undefined,
  ) => Promise<void>;
  startRun: () => void;
  cancel: () => void;
  isRunning: () => boolean;
  threadIds: () => string[];
  waitForRunEnd: () => Promise<keyof typeof COMPARE_PANE_FAILURE_KEYS | null>;
}

// Inlined to avoid a new icon dep. Kept in sync with the main composer.
// Built on call, like chatExportOptions, so an import cycle cannot leave an exporter undefined.
function composerExportFormats(t: ReturnType<typeof useT>) {
  return [
    { label: t("chatComposer.exportFormats.trainingJsonl"), fn: exportConversationRawJsonl },
    { label: t("chatComposer.exportFormats.messageJsonl"), fn: exportConversationMessagesJsonl },
    { label: "CSV", fn: exportConversationCsv },
    { label: t("chatComposer.exportFormats.shareGptJsonl"), fn: exportConversationShareGPT },
    { label: CONVERSATION_MARKDOWN_LABEL, fn: exportConversationMarkdown },
    { label: CONVERSATION_HTML_LABEL, fn: exportConversationHtml },
    { label: CONVERSATION_PDF_LABEL, fn: exportConversationPdf },
  ];
}

function isNativeComposing(event: Event) {
  return "isComposing" in event && (event as InputEvent).isComposing === true;
}

// Mirrors thread.tsx: Chrome on WSL may never fire compositionend after IME commit.
const IME_STUCK_TIMEOUT_MS = 2500;

function fileToBase64DataURL(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error("Failed to read image file"));
    reader.readAsDataURL(file);
  });
}

function useDictation(
  setText: (value: string | ((prev: string) => string)) => void,
) {
  const dictationEngine = useVoiceSettingsStore((s) => s.dictationEngine);
  const [isDictating, setIsDictating] = useState(false);
  const [isFinalizing, setIsFinalizing] = useState(false);
  const sessionRef = useRef<StudioDictationSession | null>(null);
  const startingRef = useRef(false);
  const finalizingRef = useRef(false);
  const activityOwner = useRef(Symbol("composer-dictation"));
  const muteWhileRecording = useVoiceTypingStore(
    (state) => state.muteWhileRecording,
  );
  const idleStopMs = useVoiceTypingStore((state) => state.idleStopMs);
  const [speechTick, setSpeechTick] = useState(0);

  // Lets the global voice-typing chord stop this dictation instead of
  // starting a second, system-wide session.
  useEffect(() => {
    setInAppDictationActive(activityOwner.current, isDictating);
    return () => setInAppDictationActive(activityOwner.current, false);
  }, [isDictating]);
  useEffect(() => {
    setInAppDictationMuted(isDictating && muteWhileRecording);
    return () => {
      if (isDictating) setInAppDictationMuted(false);
    };
  }, [isDictating, muteWhileRecording]);
  useEffect(() => {
    if (!isDictating) return;
    playInAppDictationCue("start");
    return () => playInAppDictationCue("stop");
  }, [isDictating]);

  const start = useCallback(async () => {
    if (startingRef.current || sessionRef.current) return;
    if (!isStudioDictationAvailable()) {
      notifyStudioDictationUnavailable();
      return;
    }
    startingRef.current = true;

    let session: StudioDictationSession;
    try {
      // Compare feeds two panes, so dictations must not link the single-chat active thread.
      session = new StudioDictationAdapter({ chatId: null }).listen();
    } catch {
      startingRef.current = false;
      notifyStudioDictationUnavailable();
      return;
    }
    sessionRef.current = session;
    setIsDictating(true);

    session.onSpeech((result) => {
      if (!result.isFinal) return;
      setSpeechTick((tick) => tick + 1);
      // Not trimmed: a spoken "new paragraph" can be the whole segment.
      const transcript = result.transcript ?? "";
      if (transcript) {
        setText((prev) => appendTranscriptText(prev, transcript));
      }
    });
    session.onEnd?.(() => {
      if (sessionRef.current === session) sessionRef.current = null;
      finalizingRef.current = false;
      setIsFinalizing(false);
      setIsDictating(false);
    });
    startingRef.current = false;
  }, [setText]);

  const stop = useCallback(() => {
    const session = sessionRef.current;
    if (!session) return;
    if (finalizingRef.current) {
      session.cancel();
      if (sessionRef.current === session) sessionRef.current = null;
      finalizingRef.current = false;
      setIsFinalizing(false);
      setIsDictating(false);
      return;
    }
    finalizingRef.current = true;
    setIsFinalizing(true);
    // Keep the session alive while the final segment transcribes; onEnd clears it.
    void session.stop().catch((error) => {
      console.error("Could not stop dictation:", error);
      session.cancel();
      if (sessionRef.current === session) sessionRef.current = null;
      finalizingRef.current = false;
      setIsFinalizing(false);
      setIsDictating(false);
    });
  }, []);

  useEffect(() => {
    if (!isDictating || idleStopMs <= 0) return;
    const timer = window.setTimeout(() => stop(), idleStopMs);
    return () => window.clearTimeout(timer);
  }, [isDictating, idleStopMs, speechTick, stop]);

  useEffect(() => {
    return () => {
      sessionRef.current?.cancel();
      sessionRef.current = null;
    };
  }, []);

  const supported = StudioDictationAdapter.isSupported(dictationEngine);

  return { isDictating, isFinalizing, start, stop, supported };
}

export type CompareHandles = MutableRefObject<Record<string, CompareHandle>>;

const CompareHandlesContext = createContext<CompareHandles | null>(null);

export function CompareHandlesProvider({
  handlesRef,
  children,
}: {
  handlesRef: CompareHandles;
  children: ReactNode;
}): ReactElement {
  return (
    <CompareHandlesContext.Provider value={handlesRef}>
      {children}
    </CompareHandlesContext.Provider>
  );
}

export function RegisterCompareHandle({
  name,
}: {
  name: string;
}): ReactElement | null {
  const handlesRef = useContext(CompareHandlesContext);
  const aui = useAui();
  const projectScope = useChatProjectScope();

  useEffect(() => {
    if (!handlesRef) {
      return;
    }
    const currentHandles = handlesRef.current;
    const getThreadIds = () => {
      const itemState = aui.threadListItem().getState();
      return Array.from(
        new Set(
          [itemState.id, itemState.remoteId].filter(
            (id): id is string => Boolean(id),
          ),
        ),
      );
    };
    currentHandles[name] = {
      append: (content) =>
        aui
          .thread()
          .append({ role: "user", content, createdAt: new Date() } as never),
      appendMessage: (content, model) => {
        if (model?.id) {
          claimThreadCreation(getThreadIds(), {
            projectId: projectScope,
            incognito: useChatRuntimeStore.getState().incognito,
            modelId: model.id,
            modelGgufVariant: model.ggufVariant ?? null,
            createdAt: Date.now(),
          });
        }
        const count = aui.thread().getState().messages.length;
        aui.thread().append({
          role: "user",
          content,
          createdAt: new Date(),
          startRun: false,
        } as never);
        return new Promise<void>((resolve) => {
          const landed = () => aui.thread().getState().messages.length > count;
          if (landed()) return resolve();
          const unsubscribe = aui.subscribe(() => {
            if (!landed()) return;
            unsubscribe();
            resolve();
          });
        });
      },
      startRun: () => {
        const msgs = aui.thread().getState().messages;
        const lastId = msgs.length > 0 ? msgs[msgs.length - 1].id : null;
        aui.thread().startRun({ parentId: lastId });
      },
      cancel: () => aui.thread().cancelRun(),
      isRunning: () => aui.thread().getState().isRunning,
      threadIds: getThreadIds,
      waitForRunEnd: () =>
        new Promise<keyof typeof COMPARE_PANE_FAILURE_KEYS | null>((resolve, reject) => {
          const runtime =
            aui.threads().__internal_getAssistantRuntime?.();
          const threadIds = getThreadIds();
          let thread = null;
          for (const threadId of threadIds) {
            try {
              thread = runtime?.threads.getById(threadId) ?? null;
              if (thread) break;
            } catch {
              // Thread hydration can retire an alias; try the next one.
            }
          }
          if (!thread) {
            reject(new Error("Comparison thread is unavailable"));
            return;
          }
          let wasRunning = thread.getState().isRunning;
          let unsubscribe = () => {};
          unsubscribe = thread.subscribe(() => {
            const { isRunning, messages } = thread.getState();
            if (isRunning) wasRunning = true;
            if (wasRunning && !isRunning) {
              unsubscribe();
              const last = messages.at(-1);
              if (last?.role !== "assistant") return resolve("noReply");
              // A stalled or remotely cancelled run ends without a matching live status.
              const stamped = readIncompleteInfo(last.metadata)?.reason;
              const live =
                last.status.type === "incomplete" ? last.status.reason : null;
              if (live === "cancelled" || stamped === "cancelled") {
                resolve("stopped");
              } else if (live === "error" || stamped === "interrupted") {
                resolve("failed");
              } else {
                resolve(null);
              }
            }
          });
        }),
    };
    return () => {
      delete currentHandles[name];
    };
  }, [handlesRef, name, aui, projectScope]);

  return null;
}

type PendingImage = { id: string; file: File };

function PendingImageThumb({
  file,
  onRemove,
}: {
  file: File;
  onRemove: () => void;
}): ReactElement {
  const t = useT();
  const [src, setSrc] = useState<string | null>(null);
  useEffect(() => {
    const url = URL.createObjectURL(file);
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  if (!src)
    return <div className="size-14 animate-pulse rounded-lg bg-muted" />;
  return (
    <div
      data-reload-snapshot-sensitive
      data-composer-attachment="image"
      className="relative size-14 shrink-0 overflow-hidden rounded-lg border border-[color-mix(in_oklab,var(--foreground)_calc(20%*var(--contrast-edge-gain,1)),transparent)] bg-muted"
    >
      <img src={src} alt={file.name} className="h-full w-full object-cover" />
      <button
        type="button"
        onClick={onRemove}
        className="absolute top-1 right-1 flex size-5 items-center justify-center rounded-full bg-white text-muted-foreground shadow-sm hover:bg-destructive hover:text-destructive-foreground"
        aria-label={t("chatComposer.removeAttachment")}
      >
        <HugeiconsIcon icon={Cancel01Icon} className="size-3" />
      </button>
    </div>
  );
}

type CompareModelSelection = {
  id: string;
  isLora: boolean;
  ggufVariant?: string;
  isDiffusion?: boolean;
  config?: PerModelConfig;
};

function cleanCompareChatTemplate(
  value: string | null | undefined,
): string | null {
  return value?.trim() ? value : null;
}

function resolveCompareSpecDraftNMax(
  speculativeType: string | null,
  value: number | null,
): number | null {
  return speculativeType != null && DRAFT_N_MAX_SPEC_TYPES.has(speculativeType)
    ? value
    : null;
}

function PillGlyph({ children }: { children: ReactNode }) {
  return (
    <span className="composer-pill-glyph">
      {children}
      <HugeiconsIcon icon={Cancel01Icon} className="composer-pill-x" />
    </span>
  );
}

/** A drop from a portaled child (dialog) that React routes through here but it owns. */
function isPortaledDrop(event: ReactDragEvent): boolean {
  const target = event.target as Element | null;
  return !target?.closest?.(".unsloth-composer-surface");
}

const LOAD_SETTLE_POLL_MS = 1000;
const LOAD_SETTLE_TIMEOUT_MS = 15 * 60_000;

/** Waits for every load: the backend tracks a local GGUF under a path-free id. */
async function waitForBackendLoadToSettle(): Promise<void> {
  const deadline = Date.now() + LOAD_SETTLE_TIMEOUT_MS;
  while (Date.now() < deadline) {
    try {
      const status = await getInferenceStatus();
      if (status.loading.length === 0) return;
    } catch {
      // An unreachable backend has not proven the load ended.
    }
    await new Promise((resolve) => setTimeout(resolve, LOAD_SETTLE_POLL_MS));
  }
}

export function SharedComposer({
  draftId,
  pairSaved,
  pairSubmitted,
  onPairSubmitted,
  handlesRef,
  model1,
  model2,
  onExitCompare,
  onComparingChange,
  model1ThreadId,
  model2ThreadId,
  sendUnavailableReason,
  requireStableCheckpoint = false,
}: {
  draftId: string;
  pairSaved?: boolean;
  pairSubmitted: boolean;
  onPairSubmitted: () => void;
  handlesRef: CompareHandles;
  model1?: CompareModelSelection;
  model2?: CompareModelSelection;
  onExitCompare?: () => void;
  onComparingChange?: (comparing: boolean) => void;
  model1ThreadId?: string;
  model2ThreadId?: string;
  sendUnavailableReason?: string;
  requireStableCheckpoint?: boolean;
}): ReactElement {
  const t = useT();
  const sendShortcut = useChatPreferencesStore((s) => s.sendShortcut);
  const richTextPaste = useChatPreferencesStore((s) => s.richTextPaste);
  const navigate = useNavigate();
  const handleExitCompare = useCallback(() => {
    if (onExitCompare) {
      onExitCompare();
      return;
    }
    navigate({ to: "/chat" });
  }, [navigate, onExitCompare]);
  const incognito = useChatRuntimeStore((s) => s.incognito);
  const shareDraft = useChatPreferencesStore((s) => s.shareComposerDraft);
  const syncDraft = shareDraft && !incognito;
  const unsentPair = pairSaved === false && !pairSubmitted;
  const draftKey = composerDraftKey(unsentPair ? NEW_COMPARE_DRAFT_ID : draftId, shareDraft);
  const draftScope = incognito ? null : draftKey;
  const [text, setText] = useState(() =>
    incognito ? "" : latestDraft(draftKey),
  );
  const [draftSource] = useState(() => Symbol("compare composer"));
  // Text that came from the chat composer, so it isn't published back.
  const remoteDraftRef = useRef<string | null>(null);
  const unsavedDraftRef = useRef<{ key: string; text: string } | null>(null);
  const draftScopeBeforeRef = useRef(draftScope);
  const draftOwnerBeforeRef = useRef({ draftId, shareDraft, draftKey });
  useEffect(() => {
    if (draftScopeBeforeRef.current !== draftScope) {
      draftScopeBeforeRef.current = draftScope;
      const before = draftOwnerBeforeRef.current;
      draftOwnerBeforeRef.current = { draftId, shareDraft, draftKey };
      let next = incognito ? "" : latestDraft(draftKey);
      if (!incognito && before.draftId === draftId && before.shareDraft === shareDraft && text) {
        // Same pair, slot decided by its history: what was typed while it loaded wins.
        writeComposerDraft(before.draftKey, "");
        writeComposerDraft(draftKey, text);
        next = text;
      }
      if (!incognito && !shareDraft) stageComposerDraft(draftKey, next);
      remoteDraftRef.current = next;
      setText(next);
      return;
    }
    if (incognito || text === remoteDraftRef.current) return;
    remoteDraftRef.current = null;
    if (shareDraft) publishDraft(text, draftSource);
    // Emptied (a send, or cleared by hand): gone at once, so a reload can't bring back a sent prompt.
    if (text === "") {
      writeComposerDraft(draftKey, "");
      unsavedDraftRef.current = null;
      return;
    }
    unsavedDraftRef.current = { key: draftKey, text };
    stageComposerDraft(draftKey, text);
    const timer = setTimeout(() => {
      writeComposerDraft(draftKey, text);
      unsavedDraftRef.current = null;
    }, 300);
    return () => clearTimeout(timer);
  }, [text, draftScope, draftKey, incognito, shareDraft, draftSource]);
  useEffect(
    () => () => {
      if (unsavedDraftRef.current !== null) {
        flushComposerDraft(unsavedDraftRef.current.key, unsavedDraftRef.current.text);
        unsavedDraftRef.current = null;
      }
    },
    [draftScope],
  );
  const shortcutLabels = composerShortcutLabels(sendShortcut, isMacPlatform(), text);
  const [running, setRunning] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [pendingImages, setPendingImages] = useState<PendingImage[]>([]);
  const [convertingImages, setConvertingImages] = useState(0);
  const [pendingAudio, setPendingAudio] = useState<
    {
      id: string;
      name: string;
      base64: string;
      contentType: string;
      size: number;
    }[]
  >([]);
  const textRef = useRef(text);
  const pendingImagesRef = useRef(pendingImages);
  const pendingAudioRef = useRef(pendingAudio);
  const readingAudioRef = useRef(new Map<string, number>());
  const setCurrentText = useCallback(
    (value: string | ((previous: string) => string)) => {
      const next =
        typeof value === "function" ? value(textRef.current) : value;
      textRef.current = next;
      setText(next);
    },
    [],
  );
  useEffect(() => {
    if (!syncDraft) return;
    return subscribeDraft(draftSource, (next) => {
      unsavedDraftRef.current = null;
      remoteDraftRef.current = next;
      setCurrentText(next);
    });
  }, [syncDraft, draftSource, setCurrentText]);
  // Attachments still classifying or converting; a ref so runPromptList reads it synchronously.
  const attachingRef = useRef(0);
  useEffect(() => {
    textRef.current = text;
    pendingImagesRef.current = pendingImages;
    pendingAudioRef.current = pendingAudio;
  }, [text, pendingImages, pendingAudio]);
  const [dragging, setDragging] = useState(false);
  const [isComposing, setIsComposing] = useState(false);
  const [newProjectOpen, setNewProjectOpen] = useState(false);
  const [skillsOn, setSkillsOn] = useSkillsSwitch();
  const [promptStorageOpen, setPromptStorageOpen] = useState(false);
  const [recentPrompts, setRecentPrompts] = useState<PromptEntry[]>([]);
  const [recentLists, setRecentLists] = useState<PromptListEntry[]>([]);
  const recentSeqRef = useRef(0);
  const refreshRecentPrompts = useCallback(async () => {
    recentSeqRef.current += 1;
    const seq = recentSeqRef.current;
    try {
      const rows = await listPromptEntries();
      if (seq !== recentSeqRef.current) return;
      const byRecent = [...rows].sort((a, b) => b.updatedAt - a.updatedAt);
      const pinnedIds = usePlusMenuPrefsStore.getState().pinnedPromptIds;
      const pinned = byRecent.filter((p) => pinnedIds.includes(p.id));
      setRecentPrompts(pinned.length > 0 ? pinned : byRecent.slice(0, 3));
    } catch {
      // Clear, don't keep: a stale list row would run its cached items.
      if (seq === recentSeqRef.current) setRecentPrompts([]);
    }
    try {
      const rows = await listPromptLists();
      if (seq !== recentSeqRef.current) return;
      const pinnedIds = usePlusMenuPrefsStore.getState().pinnedListIds;
      setRecentLists(rows.filter((l) => pinnedIds.includes(l.id)));
    } catch {
      if (seq === recentSeqRef.current) setRecentLists([]);
    }
  }, []);
  const plusOrder = usePlusMenuPrefsStore((s) => s.order);
  const plusPins = usePlusMenuPrefsStore((s) => s.pins);
  const plusHeadingLabels = usePlusMenuPrefsStore((s) => s.headingLabels);
  const plusWidth = usePlusMenuPrefsStore((s) => s.widthPercent);
  const plusDescriptions = usePlusMenuPrefsStore((s) => s.showDescriptions);
  const [isQueueRunning, setIsQueueRunning] = useState(false);
  const [queueProgress, setQueueProgress] = useState({ current: 0, total: 0 });
  const queueRef = useRef<string[]>([]);
  const queueIndexRef = useRef(0);
  const isQueueRunningRef = useRef(false);
  const prevRunningRef = useRef(false);
  const prevComparingRef = useRef(false);
  const compareStepSucceededRef = useRef(false);
  const compareRunsRef = useRef(
    new CompareRunOwnership<{ modelPath: string; requestId: string }>(),
  );
  const sendRef = useRef<(() => void) | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const composerSurfaceRef = useSurfaceRef(COMPOSER_INPUT_SELECTOR, textareaRef);
  const pendingFixPrompt = useChatArtifactsStore(
    (state) => state.pendingFixPrompt,
  );
  useEffect(() => {
    if (!pendingFixPrompt) return;
    useChatArtifactsStore.getState().clearFixPrompt();
    setCurrentText((current) =>
      current.trim().length > 0
        ? `${current}\n\n${pendingFixPrompt}`
        : pendingFixPrompt,
    );
    // Not the selector: a hidden single-chat composer stays mounted ahead of this one.
    window.setTimeout(() => textareaRef.current?.focus(), 0);
  }, [pendingFixPrompt, setCurrentText]);
  const composingRef = useRef(false);
  const imeSessionOpenRef = useRef(false);
  const compositionEndedAtRef = useRef(-Infinity);
  const stuckImeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);

  const activeModel = useChatRuntimeStore((s) => {
    const checkpoint = s.params.checkpoint;
    return s.models.find((m) => m.id === checkpoint);
  });
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const connectionsEnabled = useExternalProvidersStore(
    (s) => s.connectionsEnabled,
  );
  const externalProvidersAll = useExternalProvidersStore((s) => s.providers);
  const externalProviders = connectionsEnabled ? externalProvidersAll : [];
  const modelLoaded = useChatRuntimeStore(
    (s) => !!s.params.checkpoint && !s.modelLoading,
  );
  const lastModelLoadError = useChatRuntimeStore((s) => s.lastModelLoadError);
  const loadedIsMultimodal = useChatRuntimeStore((s) => s.loadedIsMultimodal);
  const loadedVisionDisabledByUser = useChatRuntimeStore(
    (s) => s.loadedVisionDisabledByUser,
  );
  const mmprojFallbackReason = useChatRuntimeStore(
    (s) => s.mmprojFallbackReason,
  );
  const setReasoningEnabled = useChatRuntimeStore((s) => s.setReasoningEnabled);
  const supportsTools = useChatRuntimeStore((s) => s.supportsTools);
  const [skillsSwitchOn] = useSkillsSwitch();

  const mentionOpenRef = useRef(false);
  const skillMentions = useTextareaSkillMentions({
    text,
    setText: setCurrentText,
    inputRef: textareaRef,
    composingRef,
    enabled: supportsTools && skillsSwitchOn,
  });
  mentionOpenRef.current = skillMentions.inputProps["aria-expanded"];
  const supportsBuiltinWebSearch = useChatRuntimeStore(
    (s) => s.supportsBuiltinWebSearch,
  );
  const toolsEnabled = useChatRuntimeStore((s) => s.toolsEnabled);
  const setToolsEnabled = useChatRuntimeStore((s) => s.setToolsEnabled);
  const codeToolsEnabled = useChatRuntimeStore(codeToolsOn);
  const setCodeToolsEnabled = useChatRuntimeStore((s) => s.setCodeToolsEnabled);
  const imageToolsEnabled = useChatRuntimeStore((s) => s.imageToolsEnabled);
  const setImageToolsEnabled = useChatRuntimeStore(
    (s) => s.setImageToolsEnabled,
  );
  const mcpEnabledForChat = useChatRuntimeStore((s) => s.mcpEnabledForChat);
  const setMcpEnabledForChat = useChatRuntimeStore(
    (s) => s.setMcpEnabledForChat,
  );
  const { projects } = useChatProjects();
  const recentProjects = [...projects]
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, 3);
  const openProject = (projectId: string) => {
    useChatRuntimeStore.getState().setActiveProjectId(projectId);
    navigate({ to: "/chat", search: { project: projectId } });
  };
  const webFetchToolsEnabled = useChatRuntimeStore(
    (s) => s.webFetchToolsEnabled,
  );
  const setWebFetchToolsEnabled = useChatRuntimeStore(
    (s) => s.setWebFetchToolsEnabled,
  );
  const ragEnabled = useChatRuntimeStore((s) => s.ragEnabled);
  const setRagEnabled = useChatRuntimeStore((s) => s.setRagEnabled);
  const exportThreadIds = [model1ThreadId, model2ThreadId].filter(
    (id): id is string => Boolean(id),
  );
  const lastOpenRouterChosenModel = useChatRuntimeStore(
    (s) => s.lastOpenRouterChosenModel,
  );
  useSyncExternalStore(subscribeModelCatalog, modelCatalogVersion);
  const externalSelection = parseExternalModelId(checkpoint);
  const isExternalModel = externalSelection !== null;
  const selectedExternalProvider =
    externalSelection != null
      ? externalProviders.find((p) => p.id === externalSelection.providerId)
      : undefined;
  const imageUnavailableReason = getImageInputUnavailableReason({
    activeModel,
    isExternalModel,
    externalSupportsVision: providerModelSupportsVision(
      selectedExternalProvider?.providerType,
      externalSelection?.modelId,
    ),
    externalModelLabel: externalSelection?.modelId ?? null,
    loadedIsMultimodal,
    modelLoaded,
    loadError: lastModelLoadError,
    visionDisabledByUser: loadedVisionDisabledByUser,
    mmprojFallbackReason,
  });
  const isCompareMode = Boolean(model1?.id || model2?.id);
  // Compare defers the image check to send: the catalog can lag real capabilities.
  const attachUnavailableReason = isCompareMode ? null : imageUnavailableReason;
  const effectiveExternalModelId =
    selectedExternalProvider?.providerType === "openrouter" &&
    externalSelection?.modelId === "openrouter/free" &&
    lastOpenRouterChosenModel
      ? lastOpenRouterChosenModel
      : externalSelection?.modelId;
  // Kimi's $web_search builtin mandates thinking=disabled
  // (https://platform.kimi.ai/docs/guide/use-web-search). Both pills stay clickable, but turning
  // one on flips the other off, so the visible state matches what the backend sends.
  const isKimiExternal = kimiSearchExcludesThinking(
    selectedExternalProvider?.providerType,
    externalSelection?.modelId,
  );
  const syncKimiPaneThinking = (searchOn: boolean) => {
    for (const [pane, sel] of [
      ["model1", model1],
      ["model2", model2],
    ] as const) {
      const ext = sel ? parseExternalModelId(sel.id) : null;
      const provider = ext
        ? externalProvidersAll.find((p) => p.id === ext.providerId)
        : undefined;
      if (ext && kimiSearchExcludesThinking(provider?.providerType, ext.modelId)) {
        useCompareReasoningStore.getState().setChoice(pane, { enabled: !searchOn });
      }
    }
  };
  // Code never falls back to local execution when a hosted model lacks code support.
  const supportsBuiltinCodeExecution = providerSupportsBuiltinCodeExecution(
    selectedExternalProvider?.providerType,
    effectiveExternalModelId,
    selectedExternalProvider?.baseUrl,
    selectedExternalProvider?.apiType,
  );
  const supportsBuiltinImageGeneration = providerSupportsBuiltinImageGeneration(
    selectedExternalProvider?.providerType,
    effectiveExternalModelId,
    selectedExternalProvider?.baseUrl,
    selectedExternalProvider?.apiType,
  );
  const supportsBuiltinWebFetch = providerSupportsBuiltinWebFetch(
    selectedExternalProvider?.providerType,
  );
  // Gemini rejects codeExecution alongside image modalities.
  const isExternalGemini = isGeminiApiProviderType(selectedExternalProvider?.providerType);
  // The image or video model loaded in Unsloth, reached through generate_image / generate_video.
  const localImageToolHere = useChatRuntimeStore((s) =>
    localImageTool({ ...s, supportsBuiltinImageGeneration }),
  );
  const localImagePills = useChatRuntimeStore((s) =>
    localImagePillCount({ ...s, supportsBuiltinImageGeneration }),
  );
  const imageDisabled =
    !modelLoaded || !(supportsBuiltinImageGeneration || localImageToolHere);
  const imageModeDisablesCode =
    isExternalGemini &&
    imageToolsEnabled &&
    modelLoaded &&
    supportsBuiltinImageGeneration;
  // Image-tier Gemini models always reject codeExecution and reject web_search on older ids, so gate
  // strictly on provider builtin support: local `supportsTools` must not re-enable a pill the
  // Gemini backend silently drops.
  const isGeminiImageTier =
    isExternalGemini && supportsBuiltinImageGeneration;
  const searchDisabled =
    modelLoaded &&
    (isGeminiImageTier
      ? !supportsBuiltinWebSearch
      : !(supportsTools || supportsBuiltinWebSearch));
  const externalUsesStudioTools =
    providerModelSupportsStudioTools(
      selectedExternalProvider?.providerType,
      externalSelection?.modelId,
    ) === true;
  const canRunCode = isExternalModel
    ? codeToolCanRun({
        hostedCodeExecutionForThisTurn: supportsBuiltinCodeExecution,
        providerHostsCodeExecution: providerHostsCodeExecution(
          selectedExternalProvider?.providerType,
          selectedExternalProvider?.baseUrl,
          selectedExternalProvider?.apiType,
        ),
        supportsStudioTools: externalUsesStudioTools,
      })
    : supportsTools;
  const codeDisabled =
    (modelLoaded && (isGeminiImageTier || !canRunCode)) ||
    imageModeDisablesCode;
  // Images pill: the provider's own image generation on OpenAI cloud Responses-API models and the
  // Gemini Nano Banana family, else the image or video model loaded in Unsloth when the chat
  // model calls Unsloth tools.
  const showImagePill = supportsBuiltinImageGeneration || localImageToolHere;
  // Fetch pill: Anthropic-only (web_fetch_20250910 / web_fetch_20260209).
  const webFetchDisabled = !modelLoaded || !supportsBuiltinWebFetch;
  const showWebFetchPill = supportsBuiltinWebFetch;
  const ragDisabled =
    modelLoaded && ((!externalUsesStudioTools && isExternalModel) || !supportsTools);
  const showRagPill = !isExternalModel || externalUsesStudioTools;
  // Above 4 pills, collapse to icons only. Compare, Search, Tools and permissions always show.
  // Narrow viewports collapse too: the labelled row is wider than a phone-width composer.
  const isMobile = useIsMobile();
  const pillCount =
    4 +
    (supportsBuiltinImageGeneration ? 1 : 0) +
    localImagePills +
    (showRagPill && ragEnabled ? 1 : 0) +
    (showWebFetchPill ? 1 : 0) +
    (mcpEnabledForChat ? 1 : 0);
  const { pillRowRef, pillCompact } = useComposerPillFit(
    isMobile || pillCount > 4,
  );
  const toolsDisabled = codeDisabled;
  const setPendingAudioStore = useChatRuntimeStore((s) => s.setPendingAudio);
  const clearPendingAudioStore = useChatRuntimeStore(
    (s) => s.clearPendingAudio,
  );
  const mirroredAudioRef = useRef(false);
  useEffect(() => {
    const [first] = pendingAudio;
    if (first) {
      setPendingAudioStore(first.base64, first.name);
      mirroredAudioRef.current = true;
    } else if (mirroredAudioRef.current) {
      clearPendingAudioStore();
      mirroredAudioRef.current = false;
    }
  }, [pendingAudio, setPendingAudioStore, clearPendingAudioStore]);

  const {
    isDictating,
    isFinalizing: isDictationFinalizing,
    start: startDictationSession,
    stop: stopDictation,
  } = useDictation(setCurrentText);
  const chatActive = useChatActive();
  const compareUploadInstanceId = useId();
  const audioUploadOwner = `${compareUploadInstanceId}:${model1?.id ?? ""}:${model2?.id ?? ""}`;
  const readAudioUploadDraft = useCallback(() => textRef.current, []);
  const writeAudioUploadDraft = useCallback(
    (value: string) => setCurrentText(value),
    [setCurrentText],
  );
  const focusAudioUploadDraft = useCallback(() => {
    textareaRef.current?.focus({ preventScroll: true });
  }, []);
  const audioUpload = useChatAudioUpload({
    owner: audioUploadOwner,
    chatId: null,
    disabled: isDictating || !chatActive,
    readDraft: readAudioUploadDraft,
    writeDraft: writeAudioUploadDraft,
    focusDraft: focusAudioUploadDraft,
  });
  const startDictation = useCallback(() => {
    if (audioUpload.busy || !chatActive) return;
    if (currentDictationEntryMode() === "recording-file") {
      audioUpload.openDialog();
      return;
    }
    startDictationSession();
  }, [audioUpload, chatActive, startDictationSession]);

  useEffect(() => {
    const id = setInterval(() => {
      const handles = handlesRef.current;
      const any = Object.values(handles).some((h) => h.isRunning());
      setRunning(any);
    }, 200);
    return () => clearInterval(id);
  }, [handlesRef]);

  function resetPromptQueue() {
    if (!isQueueRunningRef.current && queueRef.current.length === 0) {
      return;
    }
    isQueueRunningRef.current = false;
    setIsQueueRunning(false);
    queueRef.current = [];
    queueIndexRef.current = 0;
    setQueueProgress({ current: 0, total: 0 });
  }

  function advanceQueue() {
    const nextIndex = queueIndexRef.current + 1;
    if (nextIndex >= queueRef.current.length) {
      resetPromptQueue();
      toast.success(translate("chatComposer.toast.queueComplete"));
      return;
    }
    queueIndexRef.current = nextIndex;
    setQueueProgress({ current: nextIndex + 1, total: queueRef.current.length });
    const next = queueRef.current[nextIndex];
    toast(translate("chatComposer.toast.queueProgress", { current: nextIndex + 1, total: queueRef.current.length }), {
      description: next.length > 80 ? next.slice(0, 80) + "…" : next,
    });
    setCurrentText(next);
    setTimeout(() => { sendRef.current?.(); }, 100);
  }

  // Stop on a failed step so queued prompts are not burned on incomplete results.
  useEffect(() => {
    const wasComparing = prevComparingRef.current;
    prevComparingRef.current = comparing;
    if (!isQueueRunningRef.current || !wasComparing || comparing) return;
    if (!compareStepSucceededRef.current) {
      resetPromptQueue();
      toast.error(translate("chatComposer.toast.queueStopped"), {
        description: translate("chatComposer.toast.queueStoppedDescription"),
      });
      return;
    }
    prevRunningRef.current = false;
    advanceQueue();
  }, [comparing]);

  useEffect(() => {
    const wasRunning = prevRunningRef.current;
    prevRunningRef.current = running;
    if (!isQueueRunningRef.current || !wasRunning || running || comparing) return;
    advanceQueue();
  }, [running, comparing]);

  // The single composer's editor frame (animated height), measured by hand: no autosize here.
  const inputId = useId();
  const uiSpaceScale = useUiSpaceScale();
  const minEditorHeight = Math.round((16 + 24) * uiSpaceScale);
  const maxRows = useComposerMaxRows(24 * uiSpaceScale);
  const maxRowsRef = useRef(maxRows);
  maxRowsRef.current = maxRows;
  const [editorHeight, setEditorHeight] = useState(40);
  const [editorRows, setEditorRows] = useState(1);
  const [isWritingExpanded, setIsWritingExpanded] = useState(false);
  const editorRef = useRef<HTMLDivElement>(null);
  const measureEditor = useCallback(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    // The frame clamps the textarea; lift that while measuring its content.
    ta.style.setProperty("max-height", "none", "important");
    ta.style.setProperty("min-height", "0", "important");
    ta.style.height = "auto";
    const styles = window.getComputedStyle(ta);
    const lineHeight = parseFloat(styles.lineHeight) || 24;
    const paddingY =
      parseFloat(styles.paddingTop) + parseFloat(styles.paddingBottom);
    const maxHeight = lineHeight * maxRowsRef.current + paddingY;
    const content = ta.scrollHeight;
    const next = Math.min(content, maxHeight);
    ta.style.height = "";
    ta.style.removeProperty("max-height");
    ta.style.removeProperty("min-height");
    ta.style.overflowY = content > maxHeight ? "auto" : "hidden";
    setEditorHeight(next);
    setEditorRows(Math.round((next - paddingY) / lineHeight));
  }, []);
  useEffect(measureEditor, [text, maxRows]);
  // Width only: wrapping follows it, while the height is the frame's own animation.
  useEffect(() => {
    const editor = editorRef.current;
    if (!editor) return;
    let width = editor.clientWidth;
    const observer = new ResizeObserver(() => {
      if (editor.clientWidth === width) return;
      width = editor.clientWidth;
      measureEditor();
    });
    observer.observe(editor);
    return () => observer.disconnect();
  }, [measureEditor]);
  // Window capture: runs before the mention popover's own Escape closes it.
  useEffect(() => {
    const collapseOnEscape = (event: globalThis.KeyboardEvent) => {
      if (
        event.key === "Escape" &&
        !event.isComposing &&
        !mentionOpenRef.current &&
        event.target instanceof Node &&
        editorRef.current?.contains(event.target)
      ) {
        setIsWritingExpanded(false);
      }
    };
    window.addEventListener("keydown", collapseOnEscape, true);
    return () => window.removeEventListener("keydown", collapseOnEscape, true);
  }, []);
  const showWritingToggle = text.includes("\n") || editorRows > 3;
  const toggleWritingExpanded = () => {
    setIsWritingExpanded((expanded) => !expanded);
    textareaRef.current?.focus({ preventScroll: true });
  };
  useExpandedComposerFill(editorRef, isWritingExpanded, true);

  const addFilesUntracked = useCallback(
    async (input: FileList | readonly File[] | null) => {
      if (!input?.length) return;
      // Classify first so an audio-only 3GP is not refused as video by extension.
      const files = await classifiedAttachmentFiles(input);
      const next: PendingImage[] = [];
      let droppedImageForUnavailable = false;
      let audioAddError: string | null = null;
      let videoUnsupported = false;
      let otherUnsupported = false;
      let conversionError: string | null = null;
      for (let i = 0; i < files.length; i++) {
        const file = files[i];
        if (!file) continue;
        if (isAudioAttachmentFile(file)) {
          const counted = [
            ...pendingAudioRef.current.map((clip) => clip.size),
            ...readingAudioRef.current.values(),
          ];
          const addError = getAudioAddError(
            counted.length,
            counted.reduce((total, size) => total + size, 0),
            file.size,
          );
          if (addError) {
            audioAddError ??= addError;
            continue;
          }
          const clip = {
            id: newAttachmentId(),
            name: file.name,
            base64: "",
            contentType: file.type,
            size: file.size,
          };
          readingAudioRef.current.set(clip.id, clip.size);
          try {
            clip.base64 = await fileToBase64(file);
          } catch {
            toast.error(translate("chatComposer.toast.audioReadFailed"));
            continue;
          } finally {
            readingAudioRef.current.delete(clip.id);
          }
          // Updated now, not on commit, so the next check already counts it.
          pendingAudioRef.current = [...pendingAudioRef.current, clip];
          setPendingAudio((prev) => [...prev, clip]);
          continue;
        }
        // video_base64 targets one loaded GGUF, so only one compare side could answer.
        if (isVideoFile(file)) {
          videoUnsupported = true;
          continue;
        }
        if (!isChatImageFile(file)) {
          otherUnsupported = true;
          continue;
        }
        if (attachUnavailableReason) {
          droppedImageForUnavailable = true;
          continue;
        }
        const sizeError = getChatImageSizeError(file);
        if (sizeError) {
          toast.error(sizeError);
          continue;
        }
        let image: File;
        setConvertingImages((count) => count + 1);
        try {
          image = await normalizeChatImage(file);
        } catch (error) {
          conversionError ??=
            error instanceof Error ? error.message : String(error);
          continue;
        } finally {
          setConvertingImages((count) => count - 1);
        }
        next.push({ id: crypto.randomUUID(), file: image });
      }
      if (droppedImageForUnavailable && attachUnavailableReason) {
        toast.error(attachUnavailableReason);
      }
      if (audioAddError) {
        toast.error(audioAddError);
      }
      if (conversionError) {
        toast.error(conversionError);
      }
      if (videoUnsupported) {
        toast.error(translate("chatCompare.videoUnsupported"), {
          description: translate("chatCompare.videoUnsupportedDescription"),
        });
      }
      if (otherUnsupported) {
        toast.error(translate("chatCompare.filesUnsupported"), {
          description: translate("chatCompare.filesUnsupportedDescription"),
        });
      }
      setPendingImages((prev) => [...prev, ...next]);
    },
    [attachUnavailableReason],
  );

  const [addingFiles, setAddingFiles] = useState(0);
  const trackAttaching = useCallback(async (work: () => Promise<void>) => {
    attachingRef.current += 1;
    setAddingFiles((count) => count + 1);
    try {
      await work();
    } finally {
      attachingRef.current -= 1;
      setAddingFiles((count) => count - 1);
    }
  }, []);

  const addFiles = useCallback(
    (input: FileList | readonly File[] | null) =>
      trackAttaching(() => addFilesUntracked(input)),
    [trackAttaching, addFilesUntracked],
  );

  // Plain paste: a paste event carries no modifiers, so the chord is read from the keydown before it.
  const plainPasteAtRef = useRef(0);
  const handleFilePaste = useCallback(
    (event: ClipboardEvent<HTMLTextAreaElement>) => {
      const plainPaste = plainPasteStillCounts(plainPasteAtRef.current, performance.now());
      plainPasteAtRef.current = 0;
      pasteClipboardFiles(
        event,
        (pasted) =>
          trackAttaching(async () => {
            // Classify first so a pasted audio-only 3GP is not rejected by extension.
            const files = await classifiedAttachmentFiles(pasted);
            // Let addFiles report audio and image size errors.
            const supported = files.some(
              (file) => isAudioAttachmentFile(file) || isChatImageFile(file),
            );
            if (!supported) throw new Error("Unsupported compare attachment");
            await addFilesUntracked(files);
          }),
        () =>
          toast.error(translate("chatComposer.toast.pasteFilesFailed"), {
            description: translate("chatCompare.pasteUnsupportedDescription"),
          }),
      );
      if (event.defaultPrevented || !richTextPaste || plainPaste) return;
      const markdown = richPasteMarkdown(event.clipboardData);
      if (markdown === null) return;
      event.preventDefault();
      const input = event.currentTarget;
      insertAtCaret(input, markdown, (next, caret) => {
        setCurrentText(next);
        requestAnimationFrame(() => input.setSelectionRange(caret, caret));
      });
    },
    [trackAttaching, addFilesUntracked, richTextPaste, setCurrentText],
  );

  const removePendingImage = useCallback((id: string) => {
    setPendingImages((prev) => prev.filter((p) => p.id !== id));
  }, []);

  function clearStuckImeTimer() {
    if (stuckImeTimerRef.current) {
      clearTimeout(stuckImeTimerRef.current);
      stuckImeTimerRef.current = null;
    }
  }

  function setCompositionState(next: boolean) {
    composingRef.current = next;
    setIsComposing(next);
    clearStuckImeTimer();
    if (next) {
      stuckImeTimerRef.current = setTimeout(() => {
        stuckImeTimerRef.current = null;
        composingRef.current = false;
        setIsComposing(false);
      }, IME_STUCK_TIMEOUT_MS);
    }
  }

  function refreshStuckImeTimer() {
    if (!composingRef.current) {
      return;
    }
    clearStuckImeTimer();
    stuckImeTimerRef.current = setTimeout(() => {
      stuckImeTimerRef.current = null;
      composingRef.current = false;
      setIsComposing(false);
    }, IME_STUCK_TIMEOUT_MS);
  }

  useEffect(() => () => clearStuckImeTimer(), []);

  async function send() {
    if (composingRef.current || convertingImages > 0 || addingFiles > 0) {
      resetPromptQueue();
      return;
    }
    const submittedText = text;
    const submittedImages = pendingImages;
    const submittedAudio = pendingAudio;
    const msg = submittedText.trim();
    if (!msg && submittedImages.length === 0 && submittedAudio.length === 0) {
      resetPromptQueue();
      return;
    }
    if (sendUnavailableReason) {
      resetPromptQueue();
      toast.error(translate("chatCompare.unavailable"), {
        description: sendUnavailableReason,
      });
      return;
    }

    const hasCompareHandles = Boolean(
      handlesRef.current["model1"] || handlesRef.current["model2"],
    );
    const isGeneralizedCompare =
      hasCompareHandles && Boolean(model1?.id && model2?.id);
    const submittedCompareCheckpoint = requireStableCheckpoint
      ? useChatRuntimeStore.getState().params.checkpoint
      : undefined;

    // Both panes need a model: a half-selected send races to an empty bubble.
    if (hasCompareHandles && !isGeneralizedCompare) {
      toast.error(translate("chatCompare.pickModels"), {
        description:
          translate("chatCompare.pickModelsDescription"),
      });
      resetPromptQueue();
      return;
    }

    if (
      submittedImages.length > 0 &&
      !isGeneralizedCompare &&
      imageUnavailableReason
    ) {
      toast.error(imageUnavailableReason);
      resetPromptQueue();
      return;
    }

    const content: CompareMessagePart[] = [];
    for (const { file } of submittedImages) {
      try {
        const image = await fileToBase64DataURL(file);
        content.push({ type: "image", image });
      } catch {
      }
    }
    for (const clip of submittedAudio) {
      content.push({
        type: "audio",
        name: clip.name,
        audio: `data:${clip.contentType};base64,${clip.base64}`,
      });
    }
    if (msg) {
      content.push({ type: "text", text: msg });
    }
    if (content.length === 0) {
      resetPromptQueue();
      return;
    }

    let compareLifecycleLease: ModelLifecycleLease | null = null;
    if (isGeneralizedCompare) {
      compareLifecycleLease = useChatRuntimeStore
        .getState()
        .beginModelLoading("preparing");
      if (compareLifecycleLease === null) {
        toast.info(translate("chatComposer.toast.modelLoading"), {
          description: translate("chatComposer.toast.modelLoadingDescription"),
        });
        resetPromptQueue();
        return;
      }
    }
    const releaseCompareModelLifecycle = () => {
      if (compareLifecycleLease === null) {
        return;
      }
      useChatRuntimeStore.getState().endModelLoading(compareLifecycleLease);
      compareLifecycleLease = null;
    };
    const acquireCompareModelLifecycle = () => {
      if (compareLifecycleLease !== null) {
        return;
      }
      compareLifecycleLease = useChatRuntimeStore
        .getState()
        .beginModelLoading("preparing");
      if (compareLifecycleLease === null) {
        throw new Error(translate("chatCompare.anotherLoadStarted"));
      }
    };
    const submittedDraftIsCurrent = () =>
      textRef.current === submittedText &&
      pendingImagesRef.current === submittedImages &&
      pendingAudioRef.current === submittedAudio;
    const keepChangedDraft = () => {
      releaseCompareModelLifecycle();
      resetPromptQueue();
      toast.info(translate("chatCompare.messageChanged"), {
        description: translate("chatCompare.messageChangedDescription"),
      });
    };
    const clearSubmittedDraft = () => {
      if (unsentPair) {
        unsavedDraftRef.current = null;
        if (!shareDraft) writeComposerDraft(draftKey, "");
      }
      onPairSubmitted();
      setCurrentText("");
      setIsWritingExpanded(false);
      setPendingImages([]);
      setPendingAudio([]);
      clearPendingAudioStore();
      textareaRef.current?.focus();
    };

    let compareStopDecision: Awaited<
      ReturnType<typeof confirmStopRunningChatsIfNeeded>
    > | null = null;
    if (isGeneralizedCompare) {
      try {
        compareStopDecision = await confirmStopRunningChatsIfNeeded(
          translate("chatCompare.loadingModels"),
          "reload",
        );
      } catch (error) {
        releaseCompareModelLifecycle();
        resetPromptQueue();
        toast.error(translate("chatCompare.failed"), {
          description: error instanceof Error ? error.message : translate("chatCompare.unknownError"),
        });
        return;
      }
      if (!compareStopDecision.proceed) {
        releaseCompareModelLifecycle();
        resetPromptQueue();
        return;
      }
    }
    if (!submittedDraftIsCurrent()) {
      keepChangedDraft();
      return;
    }

    if (isGeneralizedCompare) {
      const store = useChatRuntimeStore.getState();
      const trustRemoteCode = store.params.trustRemoteCode ?? false;
      const fallbackTensorParallel = store.tensorParallel;
      const specSettings = resolveSpeculativeSettingsForLoad({
        usePersistedPreference: true,
      });
      let loadedFromConfig = false;

      // Warm the device cache first: on a cold cache the reconcile passes a stale GPU pick.
      try {
        if (store.selectedGpuIds != null) {
          await ensureGpuDeviceCache();
        }
      } catch (error) {
        releaseCompareModelLifecycle();
        resetPromptQueue();
        toast.error(translate("chatCompare.failed"), {
          description: error instanceof Error ? error.message : translate("chatCompare.unknownError"),
        });
        return;
      }
      // Snapshot at Send: the first load's echo rewrites the live store before model 2 loads.
      const compareLoadKnobs = {
        gpuMemoryMode: store.gpuMemoryMode,
        gpuLayers: store.gpuLayers,
        nCpuMoe: store.nCpuMoe,
        splitRatio: store.splitRatio,
        selectedGpuIds: store.selectedGpuIds,
        selectedGpuIndexKind: store.selectedGpuIndexKind,
      };
      if (!submittedDraftIsCurrent()) {
        keepChangedDraft();
        return;
      }
      audioUpload.cancel();
      clearSubmittedDraft();
      const run = compareRunsRef.current.begin();
      const compareSignal = run.controller.signal;
      let upgradeUnloadedActive = false;
      const compareSelectionNeedsLoad = (sel: CompareModelSelection) => {
        if (isExternalModelId(sel.id)) return false;
        const currentStore = useChatRuntimeStore.getState();
        const isAlreadyActive =
          currentStore.params.checkpoint === sel.id &&
          (currentStore.activeGgufVariant ?? null) ===
            (sel.ggufVariant ?? null);
        return !isAlreadyActive || sel.config != null || loadedFromConfig;
      };
      const applyCompareStopDecision = () => {
        cancelPreStreamRunReservations(
          compareStopDecision?.preStreamRunTokens ?? [],
        );
        requestLocalPromptQueueStop(compareStopDecision?.promptQueueThreadIds);
      };
      async function ensureModelLoaded(
        sel: CompareModelSelection,
        pane: ComparePaneKey,
      ): Promise<string> {
        throwIfCompareCancelled(compareSignal);
        // Connected models run at the provider; /load would start the torch loader.
        const selectedId: string = sel.id;
        if (isExternalModelId(selectedId)) {
          const live = useChatRuntimeStore.getState();
          if (live.params.checkpoint !== selectedId) live.setCheckpoint(selectedId, null);
          return "connected";
        }
        const currentStore = useChatRuntimeStore.getState();
        const config = sel.config ?? null;
        // Never the other pane's config; no saved config means all-null defaults.
        const resolved = config
          ? { config, remembered: true }
          : resolveResidentInitialConfig(sel.id, sel.ggufVariant ?? null);
        const ownConfig = resolved.config;
        const ownRemembered = resolved.remembered;
        const isAlreadyActive =
          currentStore.params.checkpoint === sel.id &&
          (currentStore.activeGgufVariant ?? null) ===
            (sel.ggufVariant ?? null);
        if (isAlreadyActive && !config && !loadedFromConfig) {
          applyCompareStopDecision();
          return "ready";
        }
        const targetIsGguf =
          (sel.ggufVariant ?? null) != null ||
          sel.id.toLowerCase().endsWith(".gguf");
        const platform = usePlatformStore.getState();
        let resolvedIsDiffusion = sel.isDiffusion;
        let diffusionUnknown = false;
        if (targetIsGguf && resolvedIsDiffusion === undefined) {
          const preparedToken = await prepareHfTokenForUse(
            currentStore.hfToken,
          );
          if (!preparedToken.proceed) {
            throw new Error(translate("chatCompare.loadCancelled"));
          }
          const staged = await fetchGgufStagedMetadata({
            model_path: sel.id,
            gguf_variant: sel.ggufVariant ?? null,
            hf_token: preparedToken.token,
          });
          resolvedIsDiffusion = staged.isDiffusion;
          diffusionUnknown = staged.diffusionUnknown;
        }
        // /load inherits pass-through args from a resident instance, which a cold pane lacks.
        if (
          targetIsGguf &&
          resolvedIsDiffusion !== true
        ) {
          try {
            // Sanitised because explicit /load args are validated strictly; denied flags would 400.
            const managed = await loadManagedLlamaFlags();
            const clean = (tokens: readonly string[]) =>
              sanitizeStoredExtraArgs(
                tokens,
                managed?.managed ?? new Set<string>(),
                {
                  maxBytes: managed?.maxBytes,
                  windowsCommandBudget: managed?.windowsCommandBudget,
                },
              );
            const local = ownConfig.llamaExtraArgs;
            if (local === undefined) {
              const resolvedArgs = await fetchLoadExtraArgs(
                sel.id,
                sel.id,
                sel.ggufVariant ?? null,
              );
              const cleaned = clean(resolvedArgs.tokens);
              if (cleaned.length > 0) {
                ownConfig.llamaExtraArgs = cleaned;
              } else if (resolvedArgs.explicit) {
                // Send an explicit empty list, or /load carries the resident model's args over.
                ownConfig.llamaExtraArgs = [];
              }
            } else if (local !== null && local.length > 0) {
              const cleaned = clean(local);
              if (cleaned.length !== local.length) {
                ownConfig.llamaExtraArgs = cleaned.length > 0 ? cleaned : [];
              }
            }
          } catch {
            // The load still works; a real overrides outage surfaces there.
          }
        }
        // Without explicit context, let the local backend size it; else the app default, not 128K.
        const effectiveMaxSeqLength =
          savedContextPin(ownConfig) ??
          unpinnedLoadContext(
            targetIsGguf,
            isServedByMlx(
              targetIsGguf,
              platform.deviceType,
              platform.chatOnlyReason,
              platform.mlxInference,
            ),
            DEFAULT_MAX_SEQ_LENGTH,
          );
        const effectiveChatTemplateOverride = cleanCompareChatTemplate(
          ownConfig.chatTemplateOverride,
        );
        const targetIsMlx = isServedByMlx(
          targetIsGguf,
          platform.deviceType,
          platform.chatOnlyReason,
          platform.mlxInference,
        );
        const effectiveSpeculativeType = resolveSpeculativeType(
          ownConfig.speculativeType,
          specSettings.speculativeType ?? "auto",
          targetIsMlx,
        );
        const effectiveSpecDraftNMax = ownRemembered
          ? resolveCompareSpecDraftNMax(
              effectiveSpeculativeType,
              ownConfig.specDraftNMax,
            )
          : specSettings.specDraftNMax;
        const effectiveTensorParallel = resolvedIsDiffusion
          ? false
          : ownRemembered
            ? ownConfig.tensorParallel
            : fallbackTensorParallel;
        // Unconfigured panes get the per-model default (vision on), not the store's value.
        const effectiveDisableVision = resolvedIsDiffusion
          ? false
          : ownRemembered
            ? ownConfig.disableVision
            : DEFAULT_PER_MODEL_CONFIG.disableVision;
        if (ownConfig.selectedGpuIds != null) {
          await ensureGpuDeviceCache();
        }
        // A pane's own split is sent; the shared snapshot is not, as it is bounded by another GGUF.
        const {
          gpuMemoryMode: effectiveGpuMemoryMode,
          gpuLayers: effectiveGpuLayers,
        } = resolveComparePlacement(
          ownConfig,
          compareLoadKnobs,
          shouldPinDiffusionPlacement(
            targetIsGguf,
            resolvedIsDiffusion,
            diffusionUnknown,
          ),
        );
        const effectiveNCpuMoe =
          resolvedIsDiffusion
            ? 0
            : (ownConfig.nCpuMoe ?? compareLoadKnobs.nCpuMoe);
        const llamaGguf =
          targetIsGguf && !diffusionUnknown && !ggufOnManagedEngine(true, ownConfig.engine);
        const effectiveSelectedGpuIds =
          ownConfig.selectedGpuIds !== undefined
            ? reconcilePersistedGpuIds(
                ownConfig.selectedGpuIds,
                ownConfig.selectedGpuIndexKind,
                resolvedIsDiffusion === true,
                llamaGguf,
              )
            : reconcilePersistedGpuIds(
                compareLoadKnobs.selectedGpuIds,
                compareLoadKnobs.selectedGpuIndexKind,
                resolvedIsDiffusion === true,
                llamaGguf,
              );
        // Own config only: inheriting the shared snapshot would be treated as a pin.
        const effectiveCustomContextLength = ownConfig.customContextLength;
        const paneEngine = engineForModel(ownConfig.engine, targetIsGguf);
        let paneEngineFields = {
          engine: paneEngine,
          engine_precision: ownConfig.enginePrecision ?? "auto",
          engine_parallelism: ownConfig.engineParallelism ?? "tensor",
          ...engineLaunchFieldsFromParams(ownConfig),
          ...nonStackEngineFields(paneEngine),
          load_in_4bit: paneEngine === "auto" && ownConfig.loadIn4bit !== false,
          ...(!targetIsGguf && paneEngine !== "auto" && ownConfig.selectedGpuIds !== undefined
            ? {
                gpu_ids:
                  reconcilePersistedGpuIds(
                    ownConfig.selectedGpuIds,
                    ownConfig.selectedGpuIndexKind,
                    false,
                  ) ?? undefined,
              }
            : {}),
        };
        let loadTrustRemoteCode = trustRemoteCode;
        let approvedRemoteCodeFingerprint: string | null = null;
        const compareMaxSeqLength = resolveFitMaxSeqLength(
          targetIsGguf,
          effectiveGpuMemoryMode,
          effectiveGpuLayers,
          effectiveCustomContextLength,
          effectiveMaxSeqLength,
        );
        // Build lazily: the engine offer can replace paneEngineFields before revalidation.
        const panePayload = (): LoadModelRequest => ({
          model_path: sel.id,
          hf_token: currentStore.hfToken || null,
          max_seq_length: compareMaxSeqLength,
          ...paneEngineFields,
          is_lora: sel.isLora,
          gguf_variant: sel.ggufVariant ?? null,
          trust_remote_code: loadTrustRemoteCode,
          chat_template_override: templateOverrideForEngine(
            paneEngineFields.engine,
            effectiveChatTemplateOverride,
          ),
          cache_type_kv: ownConfig.kvCacheDtype ?? null,
          mlx_kv_quant: ownConfig.mlxKvQuant ?? null,
          mlx_int8_prefill: ownConfig.mlxInt8Prefill ?? false,
          mlx_ane_prefill: ownConfig.mlxAnePrefill ?? false,
          mlx_fast_verify: ownConfig.mlxFastVerify ?? false,
          mlx_preserve_dtype: ownConfig.mlxPreserveDtype ?? false,
          mlx_ple_offload: ownConfig.mlxPleOffload ?? null,
          mlx_expert_offload: ownConfig.mlxExpertOffload ?? null,
          speculative_type: effectiveSpeculativeType,
          spec_draft_n_max: effectiveSpecDraftNMax,
          ...(targetIsMlx ? { spec_draft_model: ownConfig.specDraftModel ?? null } : {}),
          tensor_parallel: effectiveTensorParallel,
          disable_vision: effectiveDisableVision,
          n_parallel: ownConfig.nParallel ?? null,
          ...llamaServerLoadFields(ownConfig, {
            isGguf: targetIsGguf,
            isDiffusion: resolvedIsDiffusion === true,
            isMlx: targetIsMlx,
          }),
          // GGUF-only: a non-GGUF target must not inherit a hidden GGUF GPU pick. A manual DiffusionGemma
          // split keeps its layer count, or it is judged a full-GGUF occupant.
          ...(targetIsGguf
            ? {
                gpu_memory_mode: effectiveGpuMemoryMode,
                gpu_layers: effectiveGpuLayers,
                n_cpu_moe: effectiveNCpuMoe,
                tensor_split: compareLoadKnobs.splitRatio ?? undefined,
                gpu_ids: effectiveSelectedGpuIds ?? undefined,
              }
            : {}),
        });
        const validation = await validateModel(panePayload(), {
          signal: compareSignal,
        });
        throwIfCompareCancelled(compareSignal);
        // Same offer as the primary picker: the default engine cannot run it (#8861).
        const engineOffer =
          paneEngine === "auto" ? validation.managed_engine_offer : null;
        if (engineOffer) {
          const engine = await confirmManagedEngineIfNeeded(
            sel.id,
            engineOffer,
            compareSignal,
          );
          throwIfCompareCancelled(compareSignal);
          if (!engine) {
            throw new Error(
              translate("chatCompare.needsEngine", {
                model: compareModelDisplayName(sel.id),
                quantization: engineOffer.quantization,
                engine: engineDisplayName(engineOffer.engines[0] ?? "vllm"),
              }),
            );
          }
          paneEngineFields = {
            engine,
            engine_precision: "auto",
            engine_parallelism: "tensor",
            ...DEFAULT_ENGINE_LAUNCH_FIELDS,
            load_in_4bit: false,
            ...(ownConfig.selectedGpuIds !== undefined
              ? {
                  gpu_ids:
                    reconcilePersistedGpuIds(
                      ownConfig.selectedGpuIds,
                      ownConfig.selectedGpuIndexKind,
                      false,
                    ) ?? undefined,
                }
              : {}),
          };
          Object.assign(
            validation,
            await validateModel(panePayload(), { signal: compareSignal }),
          );
          throwIfCompareCancelled(compareSignal);
        }
        // Upgrade dialog first (mirrors the primary load path).
        if (validation.requires_transformers_upgrade) {
          const upgraded = await confirmTransformersUpgradeIfNeeded({
            modelName: sel.id,
            upgrade: validation.transformers_upgrade,
            trustRemoteCodeFallback:
              validation.custom_code_fallback ??
              validation.requires_trust_remote_code,
            forceCancelActive:
              compareStopDecision?.forceCancelActive ?? false,
          });
          // Unloads the active model even if the swap fails; a later cancel must stop the UI pointing at it.
          if (
            useTransformersUpgradeDialogStore
              .getState()
              .consumeServerUnloadedChat()
            && currentStore.params.checkpoint
          ) {
            upgradeUnloadedActive = true;
          }
          if (!upgraded) {
            throw new Error(
              translate("chatCompare.needsTransformers", { model: compareModelDisplayName(sel.id) }),
            );
          }
        }
        if (
          validation.requires_trust_remote_code ||
          validation.requires_security_review
        ) {
          const approved = await confirmRemoteCodeIfNeeded({
            modelName: sel.id,
            hfToken: currentStore.hfToken || null,
            requiresTrustRemoteCode: true,
            onApprove: (fp) => {
              loadTrustRemoteCode = true;
              approvedRemoteCodeFingerprint = fp;
            },
          });
          if (!approved) {
            throw new Error(
              translate("chatCompare.needsCodeApproval", { model: compareModelDisplayName(sel.id) }),
            );
          }
        }
        throwIfCompareCancelled(compareSignal);
        applyCompareStopDecision();
        const loadRequestId = crypto.randomUUID();
        const resp = await loadModel({
          ...panePayload(),
          hf_token: useChatRuntimeStore.getState().hfToken || null,
          alongside: useChatRuntimeStore.getState().keepModelsLoaded,
          load_request_id: loadRequestId,
          approved_remote_code_fingerprint: approvedRemoteCodeFingerprint,
          force_cancel_active:
            compareStopDecision?.forceCancelActive ?? false,
        }, {
          signal: compareSignal,
          onRequestStart: () => {
            compareRunsRef.current.setLoadingModel(run, {
              modelPath: sel.id,
              requestId: loadRequestId,
            });
          },
        });
        compareRunsRef.current.setLoadingModel(run, null);
        throwIfCompareCancelled(compareSignal);
        // Keep a compare pane's per-model speculative choice load-local: persist the global preference
        // only when it came from global settings, and never from MLX, which only reads it.
        if (ownConfig.speculativeType == null && !targetIsMlx) {
          saveSpeculativeType(effectiveSpeculativeType);
        }
        persistGpuMemoryModeOnLoad(resp, effectiveGpuMemoryMode);
        const compareOffload = offloadWarning(offloadCountsFrom(resp));
        if (compareOffload) {
          toast.warning(
            `${compareModelDisplayName(sel.id)} loaded${compareOffload.titleSuffix}`,
            { description: compareOffload.description, duration: 8000 },
          );
        }
        upgradeUnloadedActive = false;
        const store = useChatRuntimeStore.getState();
        const paneMaxTokensCap = replayMaxTokensCap(
          loadedContextFields(resp).loadedContextLength ??
            (!resp.is_gguf && effectiveMaxSeqLength > 0
              ? effectiveMaxSeqLength
              : null),
        );
        store.setCheckpoint(
          resp.model,
          resp.is_gguf ? (sel.ggufVariant ?? undefined) : null,
          { maxTokensCap: paneMaxTokensCap },
        );
        const paneState = useChatRuntimeStore.getState();
        const paneParams = paneState.params;
        const paneQwenParams = resp.supports_reasoning
          ? recommendedValuesForPick(
              resolveQwenThinkingParams(
                resp.model,
                (resp.reasoning_always_on ?? false) ||
                  // The store still holds the outgoing model's reasoning until the commit below.
                  withComparePaneReasoning(
                    {
                      ...paneState,
                      supportsReasoning: resp.supports_reasoning ?? false,
                      reasoningAlwaysOn: resp.reasoning_always_on ?? false,
                      ...reasoningCapsFromLoad(resp),
                    },
                    pane,
                  ).reasoningEnabled,
                resp.gguf_variant ?? sel.ggufVariant,
              ),
              paneState.activePresetSource,
              paneState.presetEditedKeys,
            )
          : null;
        store.setParams(
          {
            ...mergeBackendRecommendedInference({
              current: paneParams,
              response: resp,
              modelId: resp.model,
              presetSource: paneState.activePresetSource,
              presetEditedKeys: paneState.presetEditedKeys,
              loadedContextLength: loadedContextFields(resp).loadedContextLength,
            }),
            ...paneQwenParams,
            ...(targetIsGguf
              ? {}
              : {
                  maxSeqLength: loadedContextForParams(
                    loadedContextFields(resp).loadedContextLength,
                    effectiveMaxSeqLength,
                    paneParams.maxSeqLength,
                  ),
                }),
          },
          { fromModelDefaults: true, maxTokensCap: paneMaxTokensCap },
        );
        store.setModelRequiresTrustRemoteCode(
          resp.requires_trust_remote_code ?? false,
        );
        // Own saved Context Length: the wire value is Auto-resolved, pinning it would freeze Auto.
        const keepCustomCtx = targetIsGguf
          ? resolveExplicitCtxPin(effectiveCustomContextLength)
          : retainedContextPin({
              isMlx: isServedByMlx(
                targetIsGguf,
                platform.deviceType,
                platform.chatOnlyReason,
                platform.mlxInference,
              ),
              requestedContextLength: compareMaxSeqLength,
            });
        // Diffusion ignores --parallel, so a count there would mint a phantom override.
        const committedSlots =
          ((resp.is_gguf ?? false) && !(resp.is_diffusion ?? false)) || (resp.is_mlx ?? false)
            ? (ownConfig.nParallel ?? null)
            : null;
        const committedNBatch =
          (targetIsGguf || targetIsMlx) && !(resp.is_diffusion ?? false)
            ? (ownConfig.nBatch ?? null)
            : null;
        const committedNUbatch =
          (targetIsGguf || targetIsMlx) && !(resp.is_diffusion ?? false)
            ? (ownConfig.nUbatch ?? null)
            : null;
        useChatRuntimeStore.setState({
          supportsReasoning: resp.supports_reasoning ?? false,
          reasoningAlwaysOn: resp.reasoning_always_on ?? false,
          ...reasoningCapsFromLoad(resp),
          supportsPreserveThinking: resp.supports_preserve_thinking ?? false,
          preserveThinking: resolvePreserveThinkingOnLoad(resp),
          supportsTools: resp.supports_tools ?? false,
          deepResearchEnabled: resolveToolsEnabledOnLoad(
            resp.supports_tools ?? false,
          ).deepResearchEnabled,
          kvCacheDtype: resp.cache_type_kv ?? null,
          loadedKvCacheDtype: resp.cache_type_kv ?? null,
          loadedEffectiveKvCacheDtype: resp.effective_cache_type_kv ?? resp.cache_type_kv ?? null,
          ...mlxRuntimeStateFrom(resp),
          nParallel: committedSlots,
          loadedNParallel: committedSlots,
          reasoningBudget:
            (targetIsGguf || targetIsMlx) && !(resp.is_diffusion ?? false)
              ? (resp.reasoning_budget ?? ownConfig.reasoningBudget)
              : -1,
          loadedReasoningBudget:
            (targetIsGguf || targetIsMlx) && !(resp.is_diffusion ?? false)
              ? (resp.reasoning_budget ?? ownConfig.reasoningBudget)
              : -1,
          reasoningBudgetMessage:
            (targetIsGguf || targetIsMlx) && !(resp.is_diffusion ?? false)
              ? (resp.reasoning_budget_message ??
                ownConfig.reasoningBudgetMessage)
              : "",
          loadedReasoningBudgetMessage:
            (targetIsGguf || targetIsMlx) && !(resp.is_diffusion ?? false)
              ? (resp.reasoning_budget_message ??
                ownConfig.reasoningBudgetMessage)
              : "",
          loadedReasoningBudgetRequested: (targetIsGguf || targetIsMlx) && !resp.is_diffusion
            ? (resp.requested_reasoning_budget ?? ownConfig.reasoningBudget)
            : -1,
          loadedReasoningBudgetMessageRequested: (targetIsGguf || targetIsMlx) && !resp.is_diffusion
            ? (resp.requested_reasoning_budget_message ?? ownConfig.reasoningBudgetMessage)
            : "",
          nBatch: committedNBatch,
          loadedNBatch: committedNBatch,
          nUbatch: committedNUbatch,
          loadedNUbatch: committedNUbatch,
          ...(targetIsGguf && !(resp.is_diffusion ?? false)
            ? committedServerTuningState(ownConfig)
            : targetIsMlx
              ? committedMlxServerTuningState(ownConfig)
              : clearedServerTuningState()),
          // The status applier is held off during the load, so record this pane's args now.
          loadedLlamaExtraArgs:
            resp.requested_llama_extra_args !== undefined
              ? (resp.requested_llama_extra_args ?? [])
              : (ownConfig.llamaExtraArgs ?? null),
          tensorParallel: resp.tensor_parallel ?? false,
          loadedTensorParallel: resp.tensor_parallel ?? false,
          loadedEngine: resp.engine ?? "auto",
          loadedEnginePrecision: resp.engine_precision ?? "auto",
          loadedEngineParallelism: resp.engine_parallelism ?? "tensor",
          loadedEngineLaunch: engineLaunchFieldsFrom(resp),
          loadedDisableVision: resp.disable_vision ?? false,
          disableVision: resp.disable_vision ?? false,
          defaultChatTemplate: resp.chat_template ?? null,
          chatTemplateOverride: effectiveChatTemplateOverride,
          loadedChatTemplateOverride: effectiveChatTemplateOverride,
          loadedCustomContextLength: keepCustomCtx,
          ...loadedGpuMemoryFields(resp),
          loadedIsDiffusion: resp.is_diffusion ?? false,
          loadedIsMultimodal: isMultimodalResponse(resp),
          loadedVisionDisabledByUser: resp.vision_disabled_by_user ?? false,
          mmprojFallbackReason: resp.mmproj_fallback_reason ?? null,
          activeModelIsLocal: resp.is_local_model ?? false,
          customContextLength: keepCustomCtx,
          ...loadedContextFields(resp),
          // Compare loads carry no native lease; clear any stale token/expiry.
          activeNativePathToken: null,
          activeNativePathExpiresAtMs: null,
          ...resolveLoadedSpeculativeSettings(resp),
        });
        loadedFromConfig = config != null;
        // /api/models/list can lag the model's actual state.
        const currentModels = useChatRuntimeStore.getState().models;
        const idx = currentModels.findIndex((m) => m.id === sel.id);
        const synced = {
          isVision: Boolean(resp.is_vision),
          isGguf: Boolean(resp.is_gguf),
          isMlx: Boolean(resp.is_mlx),
          isAudio: Boolean(resp.is_audio),
          audioType: resp.audio_type ?? null,
          hasAudioInput: Boolean(resp.has_audio_input),
          hasVideoInput: Boolean(resp.has_video_input),
          speaks: Boolean(resp.speaks),
        };
        if (idx === -1) {
          store.setModels([
            ...currentModels,
            {
              id: sel.id,
              name: resp.display_name ?? sel.id,
              isLora: sel.isLora,
              ...synced,
            },
          ]);
        } else {
          const next = [...currentModels];
          next[idx] = { ...next[idx], ...synced };
          store.setModels(next);
        }
        return resp.status;
      }

      const handle1 = handlesRef.current["model1"];
      const handle2 = handlesRef.current["model2"];

      await Promise.all([
        handle1?.appendMessage(content, model1),
        handle2?.appendMessage(content, model2),
      ]);

      const name1 = model1?.id ? compareModelDisplayName(model1.id) : "";
      const name2 = model2?.id ? compareModelDisplayName(model2.id) : "";
      const toastId = toast(translate("chatCompare.comparing"), { duration: Infinity });

      setComparing(true);
      onComparingChange?.(true);
      try {
        const failedPanes: string[] = [];
        if (handle1 && model1?.id) {
          toast(translate("chatCompare.loadingModel", { index: 1 }), {
            id: toastId,
            description: name1,
            duration: Infinity,
          });
          const status1 = await ensureModelLoaded(model1, "model1");
          throwIfCompareCancelled(compareSignal);
          releaseCompareModelLifecycle();
          toast(translate("chatCompare.generatingWithModel", { index: 1 }), {
            id: toastId,
            description: `${name1} (${status1})`,
            duration: Infinity,
          });
          const done = handle1.waitForRunEnd();
          handle1.startRun();
          const failure1 = await done;
          throwIfCompareCancelled(compareSignal);
          if (failure1) {
            failedPanes.push(
              translate(COMPARE_PANE_FAILURE_KEYS[failure1], { index: 1, name: name1 }),
            );
          }
        }

        if (handle2 && model2?.id) {
          acquireCompareModelLifecycle();
          const needsLoad = compareSelectionNeedsLoad(model2);
          if (needsLoad) {
            const currentStopDecision =
              await confirmStopRunningChatsIfNeeded(
                translate("chatCompare.loadingSecondModel"),
                "reload",
              );
            if (!currentStopDecision.proceed) {
              throw new Error(translate("chatCompare.secondLoadCancelled"));
            }
            throwIfCompareCancelled(compareSignal);
            compareStopDecision = currentStopDecision;
            toast(translate("chatCompare.loadingModel", { index: 2 }), {
              id: toastId,
              description: name2,
              duration: Infinity,
            });
          }
          const status2 = await ensureModelLoaded(model2, "model2");
          throwIfCompareCancelled(compareSignal);
          releaseCompareModelLifecycle();
          toast(translate("chatCompare.generatingWithModel", { index: 2 }), {
            id: toastId,
            description: `${name2} (${status2})`,
            duration: Infinity,
          });
          const done = handle2.waitForRunEnd();
          handle2.startRun();
          const failure2 = await done;
          throwIfCompareCancelled(compareSignal);
          if (failure2) {
            failedPanes.push(
              translate(COMPARE_PANE_FAILURE_KEYS[failure2], { index: 2, name: name2 }),
            );
          }
        }

        compareStepSucceededRef.current = failedPanes.length === 0;
        if (failedPanes.length > 0) {
          toast.error(translate("chatCompare.incomplete"), {
            id: toastId,
            description: failedPanes.join(" "),
            duration: 4000,
          });
        } else {
          toast.success(translate("chatCompare.complete"), { id: toastId, duration: 2000 });
        }
      } catch (err) {
        compareStepSucceededRef.current = false;
        resetPromptQueue();
        const cancelled = isCompareCancellation(err, compareSignal);
        let cleanupError: unknown = null;
        if (run.cleanup) {
          cleanupError = await run.cleanup.then(
            () => null,
            (error: unknown) => error ?? new Error("Model unload failed"),
          );
          // A load whose cancel failed keeps running; resyncing now would pin the outgoing model.
          if (cleanupError) {
            await waitForBackendLoadToSettle();
          }
          await resyncInferenceStatusAfterServerModelChange();
        }
        if (upgradeUnloadedActive) {
          useChatRuntimeStore.getState().clearCheckpoint();
        }
        if (cancelled && !cleanupError) {
          toast.info(translate("chatCompare.stopped"), { id: toastId, duration: 2000 });
          return;
        }
        const failure = cancelled ? cleanupError : err;
        toast.error(
          cancelled
            ? translate("chatCompare.stoppedLoadNotCancelled")
            : translate("chatCompare.failed"),
          {
            id: toastId,
            description:
              failure instanceof Error ? failure.message : translate("chatCompare.unknownError"),
            action: failure instanceof LoadModelError
              ? managedEngineFailureLogsAction(failure.detail)
              : undefined,
            duration: cancelled ? 5000 : 4000,
          },
        );
      } finally {
        compareRunsRef.current.release(run);
        releaseCompareModelLifecycle();
        setComparing(false);
        onComparingChange?.(false);
      }
    } else {
      const liveRuntime = useChatRuntimeStore.getState();
      if (
        requireStableCheckpoint &&
        (liveRuntime.modelLoading ||
          !modelIdsMatch(
            submittedCompareCheckpoint,
            liveRuntime.params.checkpoint,
          ))
      ) {
        resetPromptQueue();
        toast.error(translate("chatCompare.unavailable"), {
          description: translate("chatCompare.modelChanged"),
        });
        return;
      }
      const handles = Object.values(handlesRef.current);
      const reservations: symbol[] = [];
      if (requireStableCheckpoint) {
        for (const handle of handles) {
          const token = reservePreStreamRun(handle.threadIds(), {
            usesLocalModel: true,
            cancel: () => handle.cancel(),
          });
          if (!token) {
            for (const reservation of reservations) {
              releasePreStreamRunReservation(reservation);
            }
            resetPromptQueue();
            toast.error(translate("chatCompare.unavailable"), {
              description: translate("chatCompare.alreadyStarting"),
            });
            return;
          }
          reservations.push(token);
        }
      }
      audioUpload.cancel();
      clearSubmittedDraft();
      for (const handle of handles) {
        handle.append(content);
      }
    }
  }
  sendRef.current = send;

  function stop() {
    if (isDictating) stopDictation();
    const run = compareRunsRef.current.cancelCurrent();
    // Aborting the fetch frees only the browser; /unload stops the backend load.
    if (run?.loadingModel && !run.cleanup) {
      compareRunsRef.current.setCleanup(
        run,
        // Scoped to this attempt: never evicts a resident model or another tab's load.
        unloadModel({
          model_path: run.loadingModel.modelPath,
          cancel_load_request_id: run.loadingModel.requestId,
        }),
      );
    }
    for (const handle of Object.values(handlesRef.current)) {
      handle.cancel();
    }
  }

  const busy = running || comparing;

  function onKeyDown(e: KeyboardEvent) {
    const msSinceCompositionEnd = e.timeStamp - compositionEndedAtRef.current;
    compositionEndedAtRef.current = -Infinity;
    // IME: Enter commits the candidate (#5318); re-pin composingRef and re-arm the watchdog (#5546).
    const imeKey = e.nativeEvent.isComposing || e.keyCode === 229;
    if (imeKey) {
      if (
        imeKeydownBlocksComposerSubmit(
          e,
          imeSessionOpenRef.current,
          msSinceCompositionEnd,
        )
      ) {
        composingRef.current = true;
        refreshStuckImeTimer();
        return;
      }
      setCompositionState(false);
    }
    // Non-IME key while composingRef is stuck; mirrors the fix in thread.tsx.
    if (composingRef.current) {
      // Candidate-confirming Enter can arrive as non-composing; keep it gated.
      if (e.key === "Enter") {
        if (!e.shiftKey) {
          e.preventDefault();
        }
        refreshStuckImeTimer();
        return;
      }
      setCompositionState(false);
    }
    if (
      composerSubmitIntent(
        imeKey ? composerKeyEventForImeSubmit(e) : e,
        sendShortcut,
        text,
      )
    ) {
      e.preventDefault();
      if (!busy && !isDictating) {
        send();
      }
    }
  }

  const canSend =
    (text.trim().length > 0 ||
      pendingImages.length > 0 ||
      pendingAudio.length > 0) &&
    !busy &&
    !isComposing &&
    !isDictating &&
    convertingImages === 0 &&
    addingFiles === 0 &&
    !sendUnavailableReason;

  useShortcut(
    "startDictation",
    () => {
      // Stop dictation first and ungated, so a recording stays stoppable behind a dialog.
      if (isDictating) {
        stopDictation();
        return;
      }
      if (!isSurfaceInForeground(COMPOSER_INPUT_SELECTOR)) return;
      startDictation();
    },
    { enabled: chatActive },
  );
  // Through sendRef: `send` is render-scoped and cannot outlive the render.
  useShortcut(
    "sendMessage",
    () => {
      if (!isSurfaceInForeground(COMPOSER_INPUT_SELECTOR)) return;
      sendRef.current?.();
    },
    {
      enabled: chatActive && canSend,
      skipInTextFields: true,
      textFieldException: COMPOSER_INPUT_SELECTOR,
    },
  );
  const sendFollowUp = () => {
    if (!isSurfaceInForeground(COMPOSER_INPUT_SELECTOR)) return;
    sendRef.current?.();
  };
  const followUpOptions = {
    enabled: chatActive && canSend,
    skipInTextFields: true,
    textFieldException: COMPOSER_INPUT_SELECTOR,
  };
  useShortcut("queueMessage", sendFollowUp, followUpOptions);
  useShortcut("steerMessage", sendFollowUp, followUpOptions);
  const attachShortcut = useShortcutLabel("attachFiles");
  useShortcut(
    "attachFiles",
    () => {
      if (!isSurfaceInForeground(COMPOSER_INPUT_SELECTOR)) return;
      fileInputRef.current?.click();
    },
    { enabled: chatActive },
  );
  const [plusOpen, setPlusOpen] = useState(false);
  const plusRef = useRef<HTMLButtonElement>(null);
  const search = usePlusMenuSearch(plusOpen, text, setCurrentText, textareaRef, () =>
    setPlusMenuOpen(false),
  );
  const searchOn = (on: boolean) => search.query !== "" || !on;
  // Outside the panel, so the MCP and Skills dialogs survive it closing.
  const mcpMenu = useMcpMenu({ watch: false, openDialog: afterPlusPanelCloses });
  const [skillsDialogOpen, setSkillsDialogOpen] = useState(false);
  const setPlusMenuOpen = (open: boolean) => {
    setPlusOpen(open);
    if (open) void refreshRecentPrompts();
    else search.reset();
  };
  // Same as ComposerToolsMenu: here the single-chat composer is backgrounded and never opens.
  const imagePickerOpen = useCreateImagePickerStore((s) => s.open);
  useEffect(() => {
    if (imagePickerOpen && !plusOpen && chatActive) setPlusMenuOpen(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- reacts to the request only
  }, [imagePickerOpen]);
  useShortcut(
    "openComposerMenu",
    () => {
      // The open menu inerts the composer, so closing skips the gate.
      if (plusOpen) return setPlusMenuOpen(false);
      if (!isSurfaceInForeground(COMPOSER_INPUT_SELECTOR)) return;
      setPlusMenuOpen(true);
    },
    { enabled: chatActive },
  );
  useShortcut("stopGeneration", stop, {
    enabled: chatActive && busy,
    claims: () => isSurfaceInForeground(COMPOSER_INPUT_SELECTOR),
  });

  const runPromptList = useCallback(
    (items: string[]) => {
      const filtered = items.filter((p) => p.trim());
      if (!filtered.length) return;
      // `running` lags the 200ms poll, so ask the handles directly.
      const liveRunning =
        busy || Object.values(handlesRef.current).some((h) => h.isRunning());
      if (liveRunning || isQueueRunningRef.current) {
        toast.error(translate("chatComposer.toast.waitForResponse"));
        return;
      }
      // A compare send holds the loading lease before `comparing` is set.
      if (useChatRuntimeStore.getState().modelLoading) {
        toast.info(translate("chatComposer.toast.modelLoading"), {
          description: translate("chatComposer.toast.modelLoadingDescription"),
        });
        return;
      }
      if (isDictating) {
        toast.error(translate("chatComposer.toast.finishDictatingBeforeList"));
        return;
      }
      // send() cancels an in-flight transcription, which would discard it.
      if (audioUpload.busy) {
        toast.error(translate("chatComposer.toast.waitForTranscriptionBeforeList"));
        return;
      }
      if (
        pendingImagesRef.current.length > 0 ||
        pendingAudioRef.current.length > 0 ||
        attachingRef.current > 0
      ) {
        toast.error(translate("chatComposer.toast.removeAttachmentBeforeList"), {
          description: translate("chatComposer.toast.removeAttachmentBeforeListDescription"),
        });
        return;
      }
      const hasCompareHandles = Boolean(
        handlesRef.current["model1"] || handlesRef.current["model2"],
      );
      const isGeneralizedCompare =
        hasCompareHandles && Boolean(model1?.id && model2?.id);
      if (hasCompareHandles && !isGeneralizedCompare) {
        toast.error(translate("chatCompare.pickModels"), {
          description:
            translate("chatCompare.pickModelsDescription"),
        });
        return;
      }
      setPromptStorageOpen(false);
      queueRef.current = filtered;
      queueIndexRef.current = 0;
      isQueueRunningRef.current = true;
      setIsQueueRunning(true);
      setQueueProgress({ current: 1, total: filtered.length });
      toast(translate("chatComposer.toast.queueProgress", { current: 1, total: filtered.length }), {
        description:
          filtered[0].length > 80 ? `${filtered[0].slice(0, 80)}…` : filtered[0],
      });
      setCurrentText(filtered[0]);
      setTimeout(() => {
        sendRef.current?.();
      }, 100);
    },
    [busy, isDictating, audioUpload.busy, handlesRef, model1?.id, model2?.id, setCurrentText],
  );

  const plusMenuNodes: Partial<Record<PlusMenuItemId, ReactNode>> = {
    // Compare runs no research, so the item has nothing to offer here.
    deepResearch: null,
    // A compare pane is one model per side, never a character chat.
    characters: null,
    assistants: null,
    // Two drafts here, nothing single to rewrite.
    enhancePrompt: null,
    createImage: <CreateImageMenuItem />,
    browserUse: <BrowserAgentMenuItem />,
    computerUse: <ComputerUseMenuItem />,
    chatWithFiles: (
      <DropdownMenuItem
        disabled={ragDisabled}
        className={
          ragEnabled && !ragDisabled ? "text-primary font-medium" : undefined
        }
        onSelect={() => {
          // As in the main composer: a hidden files panel comes back rather than RAG turning off.
          const { ragPanelHidden, setRagPanelHidden } = useChatRuntimeStore.getState();
          if (ragEnabled && ragPanelHidden) {
            setRagPanelHidden(false);
            return;
          }
          setRagEnabled(searchOn(ragEnabled));
        }}
      >
        <HugeiconsIcon icon={FileSearchIcon} strokeWidth={2} />
        <PlusItemText
          label={t("chatComposer.chatWithFiles")}
          description={
            ragEnabled && !ragDisabled ? plusOffText(t("chatComposer.chatWithFiles")) : PLUS_ITEM_DESCRIPTIONS.chatWithFiles
          }
        />
      </DropdownMenuItem>
    ),
    mcp: (
      <PlusMcpSubmenu
        mcp={mcpMenu}
        onClose={() => setPlusMenuOpen(false)}
        disabled={!supportsTools}
        disabledHint={NEEDS_TOOL_MODEL}
      />
    ),
    skills: <PlusSkillsSubmenu onManage={() => afterPlusPanelCloses(() => setSkillsDialogOpen(true))} />,
    // Two chats at once, so this is the account-wide switch only.
    memory: <MemoryMenuItem />,
    savedPrompts: (
      <DropdownMenuSub>
        <DropdownMenuSubTrigger>
          <HugeiconsIcon icon={BookmarkIcon} strokeWidth={2} />
          <PlusItemText label={t("settings.chat.menu.savedPrompts")} description={PLUS_ITEM_DESCRIPTIONS.savedPrompts} />
        </DropdownMenuSubTrigger>
        <PlusSubContent
          collisionPadding={16}
          className="unsloth-plus-menu w-[calc(208px*var(--ui-space-scale,1))]"
        >
          {recentPrompts.map((p) => (
            <DropdownMenuItem
              key={`prompt:${p.id}`}
              onSelect={() => {
                insertSavedPrompt(textareaRef.current, p.text, setCurrentText);
                requestAnimationFrame(() => textareaRef.current?.focus());
              }}
            >
              <span className="truncate">{p.name}</span>
            </DropdownMenuItem>
          ))}
          {recentLists.map((l) => (
            <DropdownMenuItem key={`list:${l.id}`} onSelect={() => runPromptList(l.items)}>
              <span className="truncate">{l.name}</span>
              <PromptCountBadge count={l.items.length} />
            </DropdownMenuItem>
          ))}
          {recentPrompts.length > 0 || recentLists.length > 0 ? (
            <DropdownMenuSeparator />
          ) : null}
          <DropdownMenuItem onSelect={() => setPromptStorageOpen(true)}>
            {t("chatComposer.allSavedPrompts")}
          </DropdownMenuItem>
        </PlusSubContent>
      </DropdownMenuSub>
    ),
    compareChat: (
      <DropdownMenuItem
        className="text-primary font-medium"
        onSelect={handleExitCompare}
      >
        <HugeiconsIcon icon={LayoutTwoColumnIcon} strokeWidth={2} />
        <PlusItemText label={t("settings.chat.menu.compareChat")} description={plusOffText("Compare chat")} />
      </DropdownMenuItem>
    ),
    exportChat: (
      <DropdownMenuSub>
        <DropdownMenuSubTrigger disabled={exportThreadIds.length === 0}>
          <HugeiconsIcon icon={Download01Icon} strokeWidth={2} />
          <PlusItemText
            label={t("settings.chat.menu.exportChat")}
            description={
              exportThreadIds.length === 0 ? "Send a message first" : PLUS_ITEM_DESCRIPTIONS.exportChat
            }
          />
        </DropdownMenuSubTrigger>
        <PlusSubContent
          collisionPadding={16}
          className="unsloth-plus-menu w-[calc(208px*var(--ui-space-scale,1))]"
        >
          <ExportFormatItems
            options={composerExportFormats(t).map(({ label }) => ({ key: label, label }))}
            subContentClassName="unsloth-plus-menu sidebar-row-menu sidebar-menu plus-sub w-[calc(176px*var(--ui-space-scale,1))]"
            onSelect={(label) => {
              const fn = composerExportFormats(t).find((f) => f.label === label)?.fn;
              if (!fn) return;
              if (!exportThreadIds.length) {
                toast.error(translate("chatComposer.toast.nothingToExport"));
                return;
              }
              (async () => {
                for (const id of exportThreadIds) {
                  await fn(id);
                }
              })().catch((error) => {
                if (!isDownloadCancelled(error)) toast.error(translate("projectsPage.exportFailed"));
              });
            }}
          />
        </PlusSubContent>
      </DropdownMenuSub>
    ),
    projects: (
      <DropdownMenuSub>
        <DropdownMenuSubTrigger>
          <HugeiconsIcon icon={ProjectIcon} strokeWidth={2} />
          <PlusItemText label={t("chatComposer.projects")} description={PLUS_ITEM_DESCRIPTIONS.projects} />
        </DropdownMenuSubTrigger>
        <PlusSubContent className="unsloth-plus-menu w-[calc(232px*var(--ui-space-scale,1))]">
          <DropdownMenuItem onSelect={() => afterPlusPanelCloses(() => setNewProjectOpen(true))}>
            <HugeiconsIcon icon={FolderAddIcon} strokeWidth={2} />
            {t("projectsPage.newProject")}
          </DropdownMenuItem>
          <DropdownMenuLabel>{t("projectsPage.recents")}</DropdownMenuLabel>
          {recentProjects.length > 0 ? (
            recentProjects.map((project) => (
              <DropdownMenuItem
                key={project.id}
                onSelect={() => openProject(project.id)}
              >
                <HugeiconsIcon icon={ProjectIcon} strokeWidth={2} />
                <span className="truncate">{project.name}</span>
              </DropdownMenuItem>
            ))
          ) : (
            <DropdownMenuItem disabled={true}>
              {t("chatComposer.noRecentProjects")}
            </DropdownMenuItem>
          )}
        </PlusSubContent>
      </DropdownMenuSub>
    ),
  };
  const placement = usePlusMenuPlacement(plusRef, "top", plusOpen);
  const { query } = search;
  const searchLabel = usePlusSearchLabel();
  const shows = (key: string) => !query || matchesPlusQuery(key, query, searchLabel(key));
  const contextualRows: Record<string, { after: PlusMenuItemId; on: boolean; node: ReactNode }> = {
    uploadAudio: {
      after: "addFiles",
      on: !!activeModel?.hasAudioInput,
      node: (
                  <DropdownMenuItem
                    onSelect={() => audioInputRef.current?.click()}
                  >
                    <HugeiconsIcon icon={AiSpeechIcon} strokeWidth={2} />
                    <PlusItemText label={t("chatComposer.uploadAudio")} description={PLUS_ITEM_DESCRIPTIONS.uploadAudio} />
                  </DropdownMenuItem>
      ),
    },
    images: {
      after: "tools",
      on: showImagePill,
      node: (
                  <DropdownMenuItem
                    disabled={imageDisabled}
                    className={
                      imageToolsEnabled && !imageDisabled
                        ? "text-primary font-medium"
                        : undefined
                    }
                    onSelect={() => setImageToolsEnabled(searchOn(imageToolsEnabled))}
                  >
                    <HugeiconsIcon icon={ImageIcon} strokeWidth={2} />
                    <PlusItemText
                      label={t("chatComposer.images")}
                      description={
                        imageDisabled
                          ? t("composerModelPicker.foot.loadFirst")
                          : imageToolsEnabled
                            ? plusOffText("Images")
                            : PLUS_ITEM_DESCRIPTIONS.images
                      }
                    />
                  </DropdownMenuItem>
      ),
    },
  };
  const panelNodes: Partial<Record<PlusMenuItemId, ReactNode>> = {
    ...plusMenuNodes,
    addFiles: (
                <DropdownMenuItem onSelect={() => fileInputRef.current?.click()}>
                  <HugeiconsIcon icon={Attachment01Icon} strokeWidth={2} />
                  <PlusItemText label={t("settings.chat.menu.addFiles")} />
                  {attachShortcut ? <kbd className="plus-item-kbd">{attachShortcut}</kbd> : null}
                </DropdownMenuItem>
    ),
    webSearch: (
                <DropdownMenuItem
                  disabled={searchDisabled}
                  className={
                    toolsEnabled && !searchDisabled
                      ? "text-primary font-medium"
                      : undefined
                  }
                  onSelect={() => {
                    const next = searchOn(toolsEnabled);
                    setToolsEnabled(next);
                    syncKimiPaneThinking(next);
                    // Mirror the Search pill: Kimi forbids search + thinking together.
                    if (isKimiExternal) {
                      setReasoningEnabled(!next, { persist: false });
                      applyQwenThinkingParams(!next);
                    }
                  }}
                >
                  <InternetGlyph />
                  <PlusItemText
                    label={t("settings.chat.menu.webSearch")}
                    description={
                      searchDisabled
                        ? NEEDS_TOOL_MODEL
                        : toolsEnabled
                          ? plusOffText("Web search")
                          : PLUS_ITEM_DESCRIPTIONS.webSearch
                    }
                  />
                </DropdownMenuItem>
    ),
    tools: (
                <DropdownMenuItem
                  disabled={codeDisabled}
                  className={
                    codeToolsEnabled && !codeDisabled
                      ? "text-primary font-medium"
                      : undefined
                  }
                  onSelect={() => setCodeToolsEnabled(searchOn(codeToolsEnabled))}
                >
                  {/* Scale, not width: an oversized box pushed the label out of line. */}
                  <HugeiconsIcon
                    icon={CodeIcon}
                    strokeWidth={2}
                    className="scale-[1.12]"
                  />
                  <PlusItemText
                    label={t("settings.chat.menu.tools")}
                    description={
                      codeDisabled
                        ? NEEDS_TOOL_MODEL
                        : codeToolsEnabled
                          ? plusOffText("Tools")
                          : PLUS_ITEM_DESCRIPTIONS.tools
                    }
                  />
                </DropdownMenuItem>
    ),
  };
  const rowShown = (key: string) =>
    key in contextualRows
      ? contextualRows[key].on && shows(key)
      : plusPins[key as PlusMenuItemId] !== false && panelNodes[key as PlusMenuItemId] != null && shows(key);
  const withContextual = (id: PlusMenuItemId) => [
    id,
    ...Object.keys(contextualRows).filter((key) => contextualRows[key].after === id),
  ];
  const groups = plusMenuGroups(plusOrder, { projectsLast: true })
    .map((group) => ({ heading: group.heading, rows: group.items.flatMap(withContextual).filter(rowShown) }))
    .filter((group) => group.rows.length > 0);
  const noResults = !!query && groups.length === 0;
  const flatMenu = !groups[0]?.heading;

  return (
    <div
      className="relative flex w-full flex-col"
      // Compare mode's composer, same as the thread's: find searches the conversation, not the
      // chrome around it. This one is rendered from `chat-page.tsx`, outside the marked one.
      {...{ [FIND_SKIP_ATTRIBUTE]: "" }}
      data-writing-expanded={isWritingExpanded ? "true" : undefined}
    >
      <ChatAudioUploadMount audioUpload={audioUpload} />
      <ToolCallsPausedNotice
        checkpoints={[model1?.id, model2?.id].filter((id): id is string => Boolean(id))}
      />

      <PromptStorageDialog
        open={promptStorageOpen}
        onOpenChange={setPromptStorageOpen}
        onUse={(t) => {
          insertSavedPrompt(textareaRef.current, t, setCurrentText);
          requestAnimationFrame(() => textareaRef.current?.focus());
        }}
        onRunList={runPromptList}
      />
      <div
        className="aui-composer-attachment-dropzone unsloth-composer-surface relative z-10"
        onDragOver={(e) => {
          if (isTauri || isPortaledDrop(e)) return;
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          // Phase 1 native model drops own Tauri local-path drops. Restore browser attachment drops in
          // Tauri once Phase 1d adds token bridging.
          if (isTauri || isPortaledDrop(e)) return;
          e.preventDefault();
          setDragging(false);
          void addFiles(e.dataTransfer.files);
        }}
      >
        {/* Gemini-style drop affordance, mirrored from the single composer; blurred only while shown (see thread.tsx). */}
        <div
          className={`pointer-events-none absolute inset-0 z-20 flex flex-col items-center justify-center gap-1 overflow-hidden rounded-[inherit] bg-background/90 transition-opacity duration-150 dark:bg-card/90 ${dragging ? "opacity-100 backdrop-blur-sm" : "opacity-0"}`}
        >
          <HugeiconsIcon
            icon={Attachment01Icon}
            strokeWidth={2}
            className="size-6 text-primary"
          />
          <span className="text-sm font-medium text-primary">{t("chatComposer.dropFiles")}</span>
        </div>
        {/* Always mounted and hidden while empty, the way the assistant-ui composer's own
            attachment strip is, so "no attachments" and "this markup moved" are different
            observations rather than the same absent node. `empty:hidden` keeps the rendered
            result identical to the previous conditional. */}
        <div
          data-composer-attachments=""
          className="mb-2 flex w-full flex-row flex-wrap items-center gap-2 px-1.5 pt-0.5 pb-1 empty:hidden"
        >
          {pendingImages.map(({ id, file }) => (
            <PendingImageThumb
              key={id}
              file={file}
              onRemove={() => removePendingImage(id)}
            />
          ))}
          {pendingAudio.map((clip) => (
            <div
              key={clip.id}
              data-composer-attachment="audio"
              className="flex items-center gap-2 rounded-full border border-[color-mix(in_oklab,var(--foreground)_calc(20%*var(--contrast-edge-gain,1)),transparent)] bg-muted px-3 py-1.5 text-xs"
            >
              <HugeiconsIcon icon={AiSpeechIcon} className="size-3.5 text-muted-foreground" />
              <span data-reload-snapshot-sensitive className="max-w-48 truncate">
                {clip.name}
              </span>
              <button
                type="button"
                onClick={() => {
                  setPendingAudio((prev) =>
                    prev.filter((other) => other.id !== clip.id),
                  );
                }}
                className="flex size-4 items-center justify-center rounded-full hover:bg-destructive hover:text-destructive-foreground"
                aria-label={t("chatComposer.removeAudio")}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="size-3" />
              </button>
            </div>
          ))}
        </div>
        {skillMentions.popover}
        <ComposerDraftPreview text={text} />

        <div
          className="unsloth-composer-line"
          // Always two rows: dictation types into the textarea, it never swaps in a bar.
          data-expanded="true"
        >
          <div
            ref={pillRowRef}
            className="unsloth-composer-left"
            data-pill-compact={pillCompact}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept={CHAT_IMAGE_ACCEPT}
              multiple
              className="hidden"
              onChange={(e) => {
                void addFiles(e.target.files);
                e.target.value = "";
              }}
            />
            <input
              ref={audioInputRef}
              type="file"
              accept={AUDIO_PICKER_ACCEPT}
              multiple
              className="hidden"
              onChange={(e) => {
                void addFiles(e.target.files);
                e.target.value = "";
              }}
            />
            <NewProjectDialog
              open={newProjectOpen}
              onOpenChange={setNewProjectOpen}
            />
            {mcpMenu.dialogs}
            <ChatSkillsDialog open={skillsDialogOpen} onOpenChange={setSkillsDialogOpen} />
            {/* Same + menu as single-chat (ComposerToolsMenu), wired to the compare composer's own file/audio
                inputs and tools. */}
            <DropdownMenu open={plusOpen} onOpenChange={setPlusMenuOpen} modal={false}>
              <DropdownMenuTrigger asChild={true}>
                <button
                  ref={plusRef}
                  type="button"
                  aria-label={t("chatComposer.toolsAndAttachments")}
                  data-tooltip-side="top"
                  title={plusOpen ? undefined : t("chatComposer.addFilesAndMore")}
                  className="unsloth-composer-plus"
                >
                  <HugeiconsIcon icon={PlusSignIcon} className="size-[calc(22px*var(--ui-space-scale,1))] stroke-[1.75px]" />
                </button>
              </DropdownMenuTrigger>
              <DropdownMenuContent
                side="top"
                align="start"
                sideOffset={placement?.sideOffset ?? 0}
                alignOffset={placement?.alignOffset ?? 0}
                avoidCollisions={!placement}
                style={
          placement
            ? ({ width: (placement.width * plusWidth) / 100, "--plus-radius": placement.radius } as CSSProperties)
            : undefined
        }
                className="unsloth-plus-menu composer-plus-menu w-[calc(420px*var(--ui-space-scale,1))]"
                ref={search.contentRef}
                data-plus-flat={flatMenu && !query ? "" : undefined}
                data-plus-plain={plusDescriptions ? undefined : ""}
                onKeyDown={search.onKeyDown}
                {...search.contentProps}
                onCloseAutoFocus={(event) => {
                  event.preventDefault();
                  runAfterPlusPanelCloses();
                }}
              >
                {imagePickerOpen ? <CreateImageModelPicker onClose={() => setPlusMenuOpen(false)} /> : (
        <PlusMenuQueryContext.Provider value={query}>
                {noResults ? <PlusMenuNoResults query={query} /> : null}
                {groups.map((group, index) => (
                  <Fragment key={group.heading ?? `top-${index}`}>
                    {query || !group.heading ? null : (
                      <PlusMenuSection>{plusHeadingLabel(group.heading, plusHeadingLabels)}</PlusMenuSection>
                    )}
                    {group.rows.map((key) => (
                      <Fragment key={key}>
                        {key in contextualRows ? contextualRows[key].node : panelNodes[key as PlusMenuItemId]}
                      </Fragment>
                    ))}
                  </Fragment>
                ))}
                </PlusMenuQueryContext.Provider>
                )}
                {imagePickerOpen ? null : <PlusMenuFooter />}
              </DropdownMenuContent>
            </DropdownMenu>
            {/* Active in compare mode; sits first. Click to exit back to single chat. */}
            <button
              type="button"
              onClick={handleExitCompare}
              className="composer-pill-btn"
              data-active="true"
              data-keep-label="true"
              aria-label={t("chatComposer.exitCompare")}
            >
              <PillGlyph>
                <HugeiconsIcon icon={LayoutTwoColumnIcon} strokeWidth={2} className="size-[calc(14px*var(--ui-space-scale,1))]" />
              </PillGlyph>
              <span>{t("chatComposer.comparePill")}</span>
            </button>
            {/* Permission-level pill sits immediately after Compare and ahead of every other tool pill so the
                Full access danger state reads first. */}
            <PermissionModeComposerPill side="top" />
            <button
              type="button"
              disabled={searchDisabled}
              onClick={() => {
                const next = !toolsEnabled;
                setToolsEnabled(next);
                syncKimiPaneThinking(next);
                // Kimi's $web_search builtin requires thinking=disabled, so toggle the Think pill off when Search is
                // on, mirroring the backend. Per https://platform.kimi.ai/docs/guide/use-web-search.
                if (isKimiExternal) {
                  setReasoningEnabled(!next, { persist: false });
                  applyQwenThinkingParams(!next);
                }
              }}
              className="composer-pill-btn"
              data-pill-label="Search"
              data-active={toolsEnabled && !searchDisabled ? "true" : "false"}
              aria-label={
                toolsEnabled ? t("chatComposer.disableWebSearch") : t("chatComposer.enableWebSearch")
              }
            >
              <PillGlyph>
                <InternetGlyph className="size-[calc(15px*var(--ui-space-scale,1))]" />
              </PillGlyph>
              <span>{t("chatComposer.searchPill")}</span>
            </button>
            <button
              type="button"
              disabled={codeDisabled}
              onClick={() => setCodeToolsEnabled(!codeToolsEnabled)}
              className="composer-pill-btn"
              data-pill-label="Tools"
              data-active={codeToolsEnabled && !codeDisabled ? "true" : "false"}
              aria-label={
                codeToolsEnabled
                  ? t("chatComposer.disableTools")
                  : t("chatComposer.enableTools")
              }
            >
              <PillGlyph>
                <HugeiconsIcon
                  icon={CodeIcon}
                  className="size-[calc(18.5px*var(--ui-space-scale,1))]"
                  strokeWidth={2}
                />
              </PillGlyph>
              <span>{t("settings.chat.menu.tools")}</span>
            </button>
            <CreateImagePill />
            <BrowserAgentPill glyph={(icon) => <PillGlyph>{icon}</PillGlyph>} />
            <ComputerUsePill glyph={(icon) => <PillGlyph>{icon}</PillGlyph>} />
            {showImagePill && (
              <button
                type="button"
                disabled={imageDisabled}
                onClick={() => setImageToolsEnabled(!imageToolsEnabled)}
                className="composer-pill-btn"
                data-pill-label="Images"
                data-active={
                  imageToolsEnabled && !imageDisabled ? "true" : "false"
                }
                aria-label={
                  imageToolsEnabled
                    ? t("chatComposer.disableImages")
                    : t("chatComposer.enableImages")
                }
              >
                <PillGlyph>
                  <HugeiconsIcon
                    icon={ImageIcon}
                    className="size-3.5"
                    strokeWidth={2}
                  />
                </PillGlyph>
                <span>{t("chatComposer.images")}</span>
              </button>
            )}
            {showRagPill && <KnowledgeBaseComposerButton side="top" hasFilesPanel={false} />}
            {showWebFetchPill && (
              <button
                type="button"
                disabled={webFetchDisabled}
                onClick={() => setWebFetchToolsEnabled(!webFetchToolsEnabled)}
                className="composer-pill-btn"
                data-pill-label="Fetch"
                data-active={
                  webFetchToolsEnabled && !webFetchDisabled ? "true" : "false"
                }
                aria-label={
                  webFetchToolsEnabled ? t("chatComposer.disableUrlFetch") : t("chatComposer.enableUrlFetch")
                }
              >
                <PillGlyph>
                  <HugeiconsIcon icon={Download01Icon} className="size-3.5" />
                </PillGlyph>
                <span>{t("chatComposer.fetchPill")}</span>
              </button>
            )}
            {mcpEnabledForChat ? <McpComposerButton side="top" /> : null}
            <SkillsComposerButton side="top" />
          </div>
          <div
            ref={editorRef}
            className="unsloth-composer-editor"
            style={
              {
                "--composer-editor-height": `${text.length === 0 ? minEditorHeight : Math.max(minEditorHeight, editorHeight)}px`,
              } as CSSProperties
            }
          >
              <textarea
                {...skillMentions.inputProps}
                id={inputId}
                ref={composerSurfaceRef}
                data-type-to-activate="composer"
                value={text}
                onChange={(e) => {
                  // ALWAYS mirror the DOM value into React state, even during IME composition: the controlled `value`
                  // must match the DOM at all times, else an unrelated parent re-render reconciles the textarea back
                  // to the stored value mid-composition, wiping the preedit (#5318).
                  setCompositionState(isNativeComposing(e.nativeEvent));
                  setCurrentText(e.target.value);
                  skillMentions.update(
                    e.target.value,
                    e.target.selectionStart ?? e.target.value.length,
                  );
                }}

                onSelect={(event) => {
                  skillMentions.update(
                    event.currentTarget.value,
                    event.currentTarget.selectionStart ??
                      event.currentTarget.value.length,
                  );
                }}
                onScroll={(event) =>
                  markComposerScrollEdges(event.currentTarget)
                }
                onInputCapture={(event) =>
                  markComposerScrollEdges(event.currentTarget)
                }
                onCompositionStart={() => {
                  imeSessionOpenRef.current = true;
                  setCompositionState(true);
                }}
                onCompositionUpdate={() => {
                  refreshStuckImeTimer();
                }}
                onCompositionEnd={(e: CompositionEvent<HTMLTextAreaElement>) => {
                  imeSessionOpenRef.current = false;
                  compositionEndedAtRef.current = e.timeStamp;
                  setCompositionState(false);
                  setCurrentText(e.currentTarget.value);
                }}
                onKeyDown={(event) => {
                  if (!skillMentions.onKeyDown(event)) onKeyDown(event);
                }}
                onKeyDownCapture={(event) => {
                  plainPasteAtRef.current = isPlainPasteChord(event) ? performance.now() : 0;
                }}
                onKeyUpCapture={() => {
                  plainPasteAtRef.current = 0;
                }}
                onPaste={handleFilePaste}
                onBlur={() => {
                  plainPasteAtRef.current = 0;
                  // Mac: switching input methods can fire compositionstart without a matching compositionend,
                  // leaving composingRef pinned. The OS always commits or cancels before focus is lost.
                  imeSessionOpenRef.current = false;
                  setCompositionState(false);

                  skillMentions.close();
                }}
                placeholder={t("chatComposer.comparePlaceholder")}
                // dir="auto" detects RTL from the first strong character; no effect on LTR scripts. Kept next to
                // the placeholder: the IME smoke reads this pair out of the source.
                dir="auto"
                // aui-composer-input carries no styling anywhere; it is the name both composers answer to, so one
                // selector can mean "the composer" whichever is on screen. Escape's decline exception and the
                // dictation foreground check rely on it.
                className="aui-composer-input unsloth-composer-input"
                rows={1}
              />
            {(showWritingToggle || isWritingExpanded) && (
              <TooltipIconButton
                type="button"
                tooltip={
                  isWritingExpanded ? t("chatComposer.collapse") : t("chatComposer.expand")
                }
                aria-expanded={isWritingExpanded}
                aria-controls={inputId}
                className="unsloth-composer-expand absolute -right-1 top-0 size-8 rounded-full bg-transparent text-muted-foreground hover:bg-transparent hover:text-muted-foreground dark:hover:bg-transparent aria-expanded:bg-transparent aria-expanded:text-muted-foreground"
                onMouseDown={(event) => event.preventDefault()}
                onClick={toggleWritingExpanded}
              >
                <svg
                  viewBox="0 0 20 20"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth={2.25}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="size-4"
                  aria-hidden={true}
                >
                  <path
                    d={
                      isWritingExpanded
                        ? "M13 2v5h5M2 13h5v5"
                        : "M11 4h5v5M4 11v5h5"
                    }
                  />
                </svg>
              </TooltipIconButton>
            )}
          </div>
          <div className="aui-composer-action-wrapper flex shrink-0 items-center gap-1.5">
            {
              <>
                {!isDictating ? (
                  audioUpload.busy ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="h-9 gap-1.5 rounded-full px-2.5 text-muted-foreground"
                      aria-label={t("settings.voice.dictation.audioUploadCancel")}
                      title={t("settings.voice.dictation.audioUploadCancel")}
                      onClick={audioUpload.cancel}
                    >
                      <Spinner className="size-4" />
                      <span>{t("settings.voice.dictation.audioUploadTranscribing")}</span>
                      <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" aria-hidden="true" />
                    </Button>
                  ) : (
                    <TooltipIconButton
                      tooltip={t("chatComposer.dictate")}
                      type="button"
                      variant="ghost"
                      className="size-9 rounded-full text-foreground"
                      disabled={!chatActive}
                      onClick={startDictation}
                      aria-label={t("chatComposer.dictate")}
                    >
                      <MicIcon className="unsloth-dictate-icon size-6" />
                    </TooltipIconButton>
                  )
                ) : (
                  <TooltipIconButton
                    tooltip={
                      isDictationFinalizing
                        ? t("chatComposer.cancelTranscription")
                        : t("chatComposer.stopDictation")
                    }
                    type="button"
                    variant="ghost"
                    className="size-9 rounded-full text-destructive"
                    onClick={stopDictation}
                    aria-label={
                      isDictationFinalizing
                        ? t("chatComposer.cancelTranscription")
                        : t("chatComposer.stopDictation")
                    }
                  >
                    <HugeiconsIcon icon={StopIcon} className="composer-glyph-snap size-3.5 animate-pulse fill-current" />
                  </TooltipIconButton>
                )}
              </>
            }
            {isQueueRunning ? (
              // Wrapped: the narrow layout squares every direct button of this group, and this one has a label.
              <div className="ml-1.5 flex">
                <button
                  type="button"
                  onClick={() => {
                    resetPromptQueue();
                    stop();
                  }}
                  aria-label={t("chatComposer.stopPromptQueue")}
                  className="btn-fill flex items-center gap-1.5 rounded-full border border-transparent px-2.5 py-1 text-xs font-semibold text-muted-foreground transition-colors hover:text-foreground "
                >
                  <HugeiconsIcon icon={StopIcon} className="size-2.5 shrink-0 fill-current" />
                  <span className="tabular-nums">
                    {t("chatComposer.stopQueue", { current: queueProgress.current, total: queueProgress.total })}
                  </span>
                </button>
              </div>
            ) : busy ? (
              <Button
                type="button"
                variant="primary"
                size="icon"
                className="aui-composer-cancel ml-1.5 size-9 rounded-full"
                aria-label={t("chatComposer.stopGenerating")}
                onClick={stop}
              >
                <HugeiconsIcon icon={StopIcon} className="composer-glyph-snap size-3.5 fill-current" />
              </Button>
            ) : (
              <TooltipIconButton
                tooltip={
                  sendUnavailableReason ??
                  t("promptQueue.sendTooltip", { shortcut: shortcutLabels.send })
                }
                side="bottom"
                variant="primary"
                size="icon"
                className="aui-composer-send ml-1.5 size-9 rounded-full"
                onClick={send}
                disabled={!canSend}
                aria-label={t("promptQueue.sendLabel")}
              >
                <ArrowUpIcon className="unsloth-send-icon aui-composer-send-icon size-[calc(21px*var(--ui-space-scale,1))] stroke-2" />
              </TooltipIconButton>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
