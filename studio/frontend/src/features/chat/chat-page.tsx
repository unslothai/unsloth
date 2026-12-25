// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { editorPreviewScope } from "./editor-preview/chat-scope";
import { isWebKitGTK } from "@/components/ui/theme-view-transition";
import { useAppShellReadySignal } from "@/components/app-readiness";
import {
  applyModelLoadConfigToRuntime,
  clearModelConfigHandoff,
  currentRuntimePerModelConfig,
  type DeletedModelRef,
  type ExternalConnectionRef,
  type ExternalModelOption,
  type LoraModelOption,
  type ModelOption,
  type ModelSelectorChangeMeta,
  type PerModelConfig,
  isServedByMlx,
  loadedContextFields,
  modelConfigHandoffForDestination,
  resolveInitialConfig,
  resolvePickConfig,
  resolveResidentInitialConfig,
  SidebarFailedLoadConfig,
  SidebarModelConfig,
  ModelInfo,
  hubRepoIdFor,
  useActiveModelConfig,
  useModelConfigHandoffStore,
  pinnedReasoningEffort,
  useModelReasoningEffortStore,
} from "@/features/model-picker";
import {
  ProjectComposer,
  ReplyReloadUnavailableContext,
  Thread,
} from "@/components/assistant-ui/thread";
import {
  endVoiceOnSignOut,
  getVoiceMode,
  loadVoiceMode,
  requestVoiceThreadReset,
  requestVoicePauseToggle,
  requestVoiceToggle,
} from "@/features/chat/voice/voice-loop-bridge";
import { isAudioCppFolderId } from "@/features/audio/audio-cpp-catalog";
import { clearHeldTurn } from "@/features/chat/adapters/studio-voice-loop-adapter";
import {
  type ComposerModelPickerSource,
  ComposerModelPickerContext,
} from "@/components/assistant-ui/composer-model-picker/context";
import { ComposerModelPicker } from "@/components/assistant-ui/composer-model-picker/composer-model-picker";
import { rowReachPx } from "@/components/assistant-ui/distant-rows";
import { LibraryAttachmentTargetContext } from "@/features/library";
import {
  VOICE_DEFAULT_TTS_MODEL,
  chatModelCannotSpeakKey,
  isChatModelVoice,
  voiceRef,
} from "@/features/chat/voice/voice-models";
import { birthKeepsTurn } from "./voice/first-send";
import { createVoiceSlotOwner } from "@/features/chat/voice/voice-slot-owner";
import { unloadVadModel } from "@/features/chat/voice/vad-client";
import { unloadTurnModel } from "@/features/chat/voice/turn-end";
import { unloadSttModel } from "@/features/chat/adapters/studio-model-dictation-adapter";
import { usePlatformStore } from "@/config/env";
import { CopyableErrorChip } from "@/components/ui/copyable-error-chip";
import {
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { NonModalDropdownMenu } from "@/components/ui/non-modal-dropdown-menu";
import { ComparePaneThinking } from "./compare-pane-thinking";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { armPanelDrag } from "@/components/ui/panel-drag-overlay";
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
} from "@/components/ui/resizable";
import { jumpListeners } from "@/components/assistant-ui/message-jump";
import { useSidebar } from "@/components/ui/sidebar";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useIsMobile, useIsCompact } from "@/hooks/use-mobile";
import { holdSidebarPinned, releaseSidebarPinned } from "@/hooks/use-sidebar-pin";
import {
  DOWNLOAD_KIND,
  dismissStartToast,
  dismissStartToastsForModelSelection,
  downloadManager,
  jobKeyOf,
  useRepoDownload,
} from "@/features/hub/download-manager";
import {
  INVENTORY_FRESHNESS_WINDOW_MS,
  listGgufVariants,
  useDeviceInventorySources,
} from "@/features/hub/inventory";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { modelIdsMatch, withoutNamedQuant } from "@/features/hub/lib/model-identity";
import { ChatHeaderMenu, ChatTitleMenu } from "./components/chat-header-menu";
import { EditorPreviewPanel } from "./editor-preview/editor-preview-panel";
import { DeleteChatFilesSwitch } from "./components/delete-chat-files-switch";
import { chatLocalModelOptions } from "./local-model-options";
import { releaseVoiceDecision } from "./voice/voice-decide-model";
import {
  type NativeIntent,
  NativeAttachmentTargetContext,
  NativeAttachmentDragContext,
  NativeAttachmentOwnerScopeContext,
  NativeModelChip,
  NativeModelDropOverlay,
  useNativeIntentStore,
  useNativeModelDrop,
  useNativePathLeasesSupported,
} from "@/features/native-intents";
import { useMarkChatCompare } from "@/features/chat-background";
import { isNpuModelId } from "@/features/npu";
import { GuidedTour, useGuidedTourController } from "@/features/tour";
import { isTauri } from "@/lib/api-base";
// The images and video barrels export only their pages; the status calls alone keep those pages out of the chat chunk.
// eslint-disable-next-line no-restricted-imports
import { getDiffusionStatus } from "@/features/images/api";
// eslint-disable-next-line no-restricted-imports
import { getVideoStatus } from "@/features/video/api";
import {
  subscribeModelDeleted,
  subscribeModelEjected,
  subscribeModelLifecycle,
} from "@/lib/model-lifecycle-events";
import { useDocumentFlag } from "@/lib/document-flag";
import { ggufOnManagedEngine } from "@/lib/managed-engine";
import { chatModelLoaded } from "./lib/chat-model-loaded";
import { hasKnownContextWindow } from "./lib/context-window-known";
import { isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { MODAL_SURFACE, useSurfaceRef } from "@/lib/surface-registry";
import { cn } from "@/lib/utils";
import { setInAppLinkHandler } from "@/lib/open-link";
import {
  BrowserToggleButton,
  FloatingResizeHandles,
  chatKeyOfThread,
  closeOrFloatBrowser,
  floatSurface,
  openUrlInBrowser,
  pinBrowserPage,
  setBrowserPanelAvailable,
  setPanelViewsAvailable,
  useBrowserPrefsStore,
  useBrowserStore,
  useSurfaceTabId,
} from "@/features/browser";
import {
  CONVERSATION_MARKDOWN_FORMAT,
  CONVERSATION_MARKDOWN_LABEL,
} from "./utils/conversation-markdown";
import {
  CONVERSATION_HTML_FORMAT,
  CONVERSATION_HTML_LABEL,
  CONVERSATION_PDF_FORMAT,
  CONVERSATION_PDF_LABEL,
} from "./utils/conversation-html-format";
import { TrashIcon, FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
import {
  ArchiveIcon,
  Download01Icon,
  Edit03Icon,
 
  MoreHorizontalIcon,
  MoreVerticalIcon,
  PinIcon,
  PinOffIcon,
  PencilEdit02Icon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { Folder02Icon, FolderAttachmentIcon, FolderExportIcon } from "@/lib/folder-icons";
import { useAui } from "@assistant-ui/react";
import { HugeiconsIcon } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";
import { useNavigate } from "@tanstack/react-router";
import {
  SaveTemporaryChatMenu,
  TemporaryChatSaveBridge,
} from "./components/temporary-chat-save";
import {
  ActivitySidebar,
  useActivityDocked,
} from "./components/activity-sidebar";
import { ChatFilesBridge, ChatFilesMenu } from "./components/chat-files-menu";
import { SideChatHost } from "./components/side-chat";
import { translate, useT } from "@/i18n";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import {
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactElement,
  createContext,
  lazy,
  memo,
  Suspense,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { createPortal } from "react-dom";
import type { PanelImperativeHandle } from "react-resizable-panels";
import {
  CHAT_HISTORY_UPDATED_EVENT,
  batchCountChatMessages,
  notifyChatHistoryUpdated,
  subscribeChatHistoryUpdated,
} from "./api/chat-api";
import { subscribeChatImageToolSettled } from "./api/chat-image-tool-events";
import { codeToolCanRun } from "./api/code-tool-placement";
import {
  clearAutoOpenedArtifacts,
  useChatArtifactsStore,
} from "./artifacts/store";
import {
  applyTemporaryChatDefault,
  newChatsStartTemporary,
} from "./utils/temporary-chat-default";
import { isKnownTextOnlySelection } from "./utils/model-vision-capability";
import { AppsPageShortcut } from "./mcp-composer-button";
import { connectionModelLabel, useClaudeAgentModelNames } from "./claude-agent";
import { ChatProjectScopeContext } from "./chat-project-scope";
import { ChatSettingsPanel } from "./chat-settings-sheet";
import {
  ResearchActivitySheet,
} from "./components/research-activity-panel";
import { WorkspaceBridges } from "./workspace-surfaces";
import { ChatModelNotice } from "./components/chat-model-notice";
import {
  chatModelSwitchMeta,
  type ChatModelSwitchTarget,
} from "./components/chat-model-notice-switch";
import { LiveContextUsageBar } from "./components/live-context-usage-bar";
import { resolveModelCatalogEntry } from "./model-catalog";
import {
  AUTO_COMPACT_PERCENT_DEFAULT,
  autoCompactPercentForModel,
  cloudCompactionTrigger,
  effectiveAutoCompactPercent,
  localCompactionTrigger,
} from "./utils/auto-compaction";
import {
  chatAutoCompactPercent,
  modelAutoCompactPercent,
} from "./utils/local-request-fields";
import { contextUsageRows } from "./lib/context-usage-bar-state";
import { ModelLoadInlineStatus } from "./components/model-load-status";
import { ProjectSwitcher } from "./components/project-switcher";
import { CastChip, CharacterStage, ChatViewMenu, requestCastReveal } from "@/features/characters";
import { Spinner } from "@/components/ui/spinner";
import { openProjectSettings } from "./stores/project-settings-dialog-store";
import { ProjectFolderChip } from "./components/project-folder-chip";
import {
  buildExternalModelId,
  type ExternalProviderConfig,
  isDecisionConnection,
  isExternalModelId,
  parseExternalModelId,

  providerModelSupportsStudioTools,
  toExternalBackendProviderType,
} from "./external-providers";
import { checkHardwareOnTyping } from "./hardware-on-typing";
import { useChatModelRuntime } from "./hooks/use-chat-model-runtime";
import type { SelectedModelInput } from "./hooks/use-chat-model-runtime";
import {
  deleteChatProject,
  moveChatItemToProject,
  useChatProjects,
} from "./hooks/use-chat-projects";
import {
  type SidebarItem,
  archiveChatItem,
  deleteChatItem,
  renameChatItem,
  useChatSidebarItems,
} from "./hooks/use-chat-sidebar-items";
import { usePinnedChatsStore } from "./stores/pinned-chats-store";
import {
  normalizeSectionName,
  useSidebarOrganizationStore,
} from "./stores/sidebar-organization-store";
import { SectionNameDialog } from "./components/section-name-dialog";
import { ProjectMenuItems } from "./components/project-menu-items";
import { useFileProjectInSection } from "./hooks/use-file-project-in-section";
import {
  clearTrainingCompareHandoff,
  getTrainingCompareHandoff,
  normalizeModelRef,
  pickTrainingCompareTarget,
  trainingCompareSelection,
} from "./lib/training-compare-handoff";
import {
  externalReasoningTakesEffort,
  getExternalReasoningCapabilities,
  providerSupportsPreserveThinking,
  getProviderCapabilities,
  kimiSearchExcludesThinking,
  modelCatalogVersion,
  providerHostsCodeExecution,
  providerSupportsBuiltinCodeExecution,
  providerSupportsBuiltinImageGeneration,
  providerSupportsBuiltinWebFetch,
  providerSupportsBuiltinWebSearch,
  reasoningFieldsAfterCatalogRefresh,
  resolveExternalReasoningEffort,
  subscribeModelCatalog,
} from "./provider-capabilities";
import {
  COMPOSER_INPUT_SELECTOR,
  isSurfaceBackgrounded,
  useShortcut,
} from "@/features/settings";
import {
  ChatActiveContext,
  ChatComposerFocusableContext,
  ChatRuntimeProvider,
  useChatActive,
} from "./runtime-provider";
import {
  type CompareHandle,
  type CompareHandles,
  CompareHandlesProvider,
  RegisterCompareHandle,
  SharedComposer,
} from "./shared-composer";
import {
  isLoadingPick,
  loadComparePaneModel,
  registerComparePaneRunPreparer,
} from "./compare-run-ownership";
import { checkpointMatchesPick } from "./lib/resident-model-match";
import { compareModelDisplayName } from "./lib/external-model-label";
import { BypassPermissionsConfirmDialog } from "./bypass-permissions-menu-item";
import { RootSandboxSetupDialog } from "./sandbox-setup-dialog";
import {
  CHAT_CODE_TOOLS_ENABLED_KEY,
  CHAT_TOOLS_ENABLED_KEY,
  CHAT_WEB_FETCH_TOOLS_ENABLED_KEY,
  PENDING_CHAT_ATTACHMENT_KEY,
  THREAD_SETTINGS_REVISION_KEY,
  forgetNewChatModel,
  isOnNewChatModel,
  loadOptionalBool,
  localMediaReadyFromStatus,
  noteEffortDisplacedByPin,
  pinHoldsLiveEffort,
  readPendingAttachmentTargetClaim,
  reasoningEffortSaved,
  reconcilePinnedReasoningEffort,
  takeEffortDisplacedByPin,
  rememberedModelPill,
  threadScopedOverride,
  resolvePreserveThinkingOnLoad,
  resolveToolsEnabledOnLoad,
  useChatRuntimeStore,
} from "./stores/chat-runtime-store";
import {
  cancelContextBreakdownRefresh,
  refreshContextBreakdown,
} from "./api/context-breakdown-refresh";
import { breakdownInScope, contextBreakdownScope } from "./utils/context-breakdown-key";
import {
  adoptCompareSettings,
  closeCompareSettings,
  openCompareSettings,
  refreshCompareSettings,
  settleCompareSettings,
  useRunSettingsStore,
} from "./stores/compare-settings-store";
import { useContextReportStore } from "./stores/context-report-store";
import {
  engramSwitchCandidate,
  engramTableNeedsDownload,
  wantsDownloadManagerStaging,
} from "./utils/model-download-staging";
import { useChatPreferencesStore } from "./stores/chat-preferences-store";
import { useResearchRunStore } from "./stores/research-run-store";
import { claimRunSettingsDock, useRunSettingsDock } from "./stores/run-settings-dock";
import { useExternalProvidersStore } from "./stores/external-providers-store";
import { buildChatTourSteps } from "./tour";
import type { ChatView, MessageRecord, ThreadRecord } from "./types";
import type { ChatSearch } from "./chat-search";
import {
  type ComparePairReadState,
  checkpointCompareClass,
  comparePairReadState,
  resolveComparePaneThreadIds,
} from "./utils/compare-pane-threads";
import { isChatThreadDeleted } from "./utils/chat-thread-tombstones";
import {
  getStoredChatThread,
  getStoredChatThreadReadResult,
  isExpectedBackgroundChatStorageError,
  listStoredChatMessages,
  listStoredChatThreads,
} from "./utils/chat-history-storage";
import { isCoalescedHistoryEvent } from "./utils/chat-history-revision";
import { persistChatModelSelection } from "./utils/chat-model-selection-persistence";
import { settleCarriedDraft } from "./utils/draft-project-pick";
import {
  heldPickAfterDelete,
  hubAutoLoadChatKey,
  hubAutoLoadStillWanted,
  stepShownDraft,
} from "./utils/hub-auto-load-chat";
import { attachmentsSample } from "./utils/pasted-text";
import {
  type DocumentAnnotations,
  createAnnotationsFile,
} from "./utils/document-annotations";
import { requestTemporaryPromptQueueStop } from "./utils/prompt-queue-boundary";
import { savedBranchHead } from "./utils/branch-head";
import { branchContextUsage, estimateBranch } from "./utils/saved-context-usage";
import {
  currentContextUsageReasoningKey,
  refreshContextUsage,
} from "./utils/refresh-context-usage";
import { orderBySelectedBranch } from "./utils/message-order";
import { isAttachedAs } from "./utils/project-files";
import { isAssistantLocalThreadId } from "./utils/thread-ids";
import {
  consumeProjectSourcesPending,
  hasProjectSourcesPending,
  noteProjectLandingMounted,
} from "@/features/rag/components/project-source-dropzone";
import {
  exportConversationCsv,
  exportConversationHtml,
  exportConversationMarkdown,
  exportConversationMessagesJsonl,
  exportConversationPdf,
  exportConversationRawJsonl,
  exportConversationShareGPT,
  saveChatItemAsProjectSource,
} from "./prompt-storage/prompt-storage-dialog";
import { ExportFormatItems } from "./components/export-format-items";
import { useModelDisplayNamesVersion } from "./model-display-names";
import { syncThreadScroll, trackThreadScroll } from "./thread-scroll-flag";
import { lazyWithoutSuspense, preloadWhenIdle } from "@/lib/lazy-without-suspense";

// Not lazy(): a Suspense reveal is held up to 300 ms, which was most of the pane's first open.
const BrowserPanel = lazyWithoutSuspense(() =>
  import("@/features/browser/browser-panel").then((module) => module.BrowserPanel),
);
const FullViewChatBar = lazyWithoutSuspense(() =>
  import("@/features/browser/full-view-chat").then((module) => module.FullViewChatBar),
);
const FullViewChatButton = lazyWithoutSuspense(() =>
  import("@/features/browser/full-view-chat").then((module) => module.FullViewChatButton),
);
const VoicePanel = lazy(() =>
  loadVoiceMode().then((module) => ({
    default: module.VoicePanel,
  })),
);

// Sandboxed page frames stay outside the trap: same-origin access would weaken their isolation.
const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

// Only what is on screen: background tabs stay mounted under hidden or aria-hidden wrappers.
function focusableIn(container: HTMLElement): HTMLElement[] {
  return Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
    (element) =>
      element.tabIndex !== -1 &&
      !element.closest('[aria-hidden="true"], [inert]') &&
      element.getClientRects().length > 0 &&
      getComputedStyle(element).visibility !== "hidden",
  );
}

/** Puts a staged fix prompt in this view's composer once it is on screen. */
function useStagedFixPrompt(pendingFixPrompt: string | null, active: boolean): void {
  const aui = useAui();
  useEffect(() => {
    if (!pendingFixPrompt || !active) return;
    useChatArtifactsStore.getState().clearFixPrompt();
    const composer = aui.composer();
    const current = composer.getState().text;
    composer.setText(
      current.trim().length > 0
        ? `${current}\n\n${pendingFixPrompt}`
        : pendingFixPrompt,
    );
    // Focus the composer after the overlay returns focus to its opener.
    window.setTimeout(() => {
      document
        .querySelector<HTMLTextAreaElement>(COMPOSER_INPUT_SELECTOR)
        ?.focus();
    }, 0);
  }, [pendingFixPrompt, aui, active]);
}

/** Hosts the browser for the conversation or the project overview (#15046).
 *  `overlay`: the browser covers the chat as a modal, so handing work to the composer closes it first. */
function useBrowserChatHost(active: boolean, overlay = false): void {
  const isMobile = useIsMobile();
  const aui = useAui();
  useEffect(() => {
    if (!active) return;
    setPanelViewsAvailable(true);
    return () => setPanelViewsAvailable(false);
  }, [active]);
  useEffect(() => {
    if (!active || isMobile) return;
    setBrowserPanelAvailable(true);
    setInAppLinkHandler(openUrlInBrowser);
    const focusComposer = () => document.querySelector<HTMLTextAreaElement>(COMPOSER_INPUT_SELECTOR)?.focus();
    useBrowserStore.setState({
      requestEdits: (prompt, file) => {
        const composer = aui.composer();
        const attached = composer.getState().attachments.some((held) => isAttachedAs((held as { file?: File }).file, file));
        if (file && !attached) void composer.addAttachment(file).catch(() => undefined);
        useChatArtifactsStore.getState().stageFixPrompt(prompt);
        if (overlay) useBrowserStore.getState().closePanel();
      },
      // Marks are sent with a reply the overlay would hide, so it stages a prompt like compare does.
      sendAnnotations: overlay ? null : (annotations, files) => sendDocumentAnnotations(aui, annotations, files),
      attachToChat: (file) =>
        aui
          .composer()
          .addAttachment(file)
          .then(() => {
            if (overlay) {
              useBrowserStore.getState().closePanel();
              // After the closing overlay hands focus back to its opener.
              window.setTimeout(focusComposer, 0);
            } else {
              focusComposer();
            }
            return true;
          })
          .catch(() => false),
    });
    return () => {
      setBrowserPanelAvailable(false);
      setInAppLinkHandler(null);
      useBrowserStore.setState({ requestEdits: null, sendAnnotations: null, attachToChat: null });
    };
  }, [active, overlay, isMobile, aui]);
}

// Compare keeps the base view mounted but hidden; the overlay owns the browser then, so it runs once.
const BrowserOverlaidContext = createContext(false);

/** The browser over the chat, where it cannot sit beside it. A modal: focus moves in, stays in, and returns on close. */
function BrowserOverlay({ allowFullView }: { allowFullView: boolean }): ReactElement {
  const t = useT();
  const dialogRef = useRef<HTMLDivElement>(null);
  const modalRef = useSurfaceRef(MODAL_SURFACE, dialogRef);
  useDocumentFlag("data-browser-overlay-open", true);
  useEffect(() => {
    const uncover = () => useBrowserStore.getState().closePanel();
    jumpListeners.add(uncover);
    return () => {
      jumpListeners.delete(uncover);
    };
  }, []);
  useEffect(() => {
    const previous = document.activeElement;
    const id = window.setTimeout(() => {
      const dialog = dialogRef.current;
      if (dialog && !dialog.contains(document.activeElement)) (focusableIn(dialog)[0] ?? dialog).focus();
    }, 0);
    return () => {
      window.clearTimeout(id);
      if (previous instanceof HTMLElement && previous.isConnected) previous.focus();
    };
  }, []);
  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      // Menus, fields and annotating handle their own Escape first.
      const target = event.target as HTMLElement;
      const typing = target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
      if (event.defaultPrevented || typing || useBrowserStore.getState().annotateTabId !== null) return;
      event.preventDefault();
      useBrowserStore.getState().closePanel();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = focusableIn(event.currentTarget);
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (!first || !last) {
      event.preventDefault();
      event.currentTarget.focus();
    } else if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-background/80 sm:p-4"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          useBrowserStore.getState().closePanel();
        }
      }}
    >
      <div
        ref={modalRef}
        role="dialog"
        aria-modal={true}
        data-find-host=""
        aria-label={t("browser.title")}
        tabIndex={-1}
        onKeyDown={onKeyDown}
        className="size-full overflow-hidden border-border bg-background outline-none sm:h-[min(92dvh,900px)] sm:w-[min(96vw,1200px)] sm:rounded-3xl sm:border sm:shadow-xl"
      >
        <Suspense fallback={null}>
          <BrowserPanel active={true} allowFullView={allowFullView} />
        </Suspense>
      </div>
    </div>
  );
}

const ProjectSourcesPanel = lazy(() =>
  import("@/features/rag/components/project-sources-panel").then((module) => ({
    default: module.ProjectSourcesPanel,
  })),
);

const ProjectSettingsPanel = lazy(() =>
  import("@/features/chat/components/project-settings-panel").then((module) => ({
    default: module.ProjectSettingsPanel,
  })),
);

const ProjectFilesPanel = lazy(() =>
  import("@/features/chat/components/project-files-panel").then((module) => ({
    default: module.ProjectFilesPanel,
  })),
);

const EXTERNAL_PROVIDER_DROPDOWN_ORDER: Record<string, number> = {
  openai: 0,
  anthropic: 1,
};

function getExternalProviderDropdownRank(providerType: string): number {
  return EXTERNAL_PROVIDER_DROPDOWN_ORDER[providerType] ?? 2;
}

function messageHasImage(message: MessageRecord): boolean {
  const contentParts = Array.isArray(message.content) ? message.content : [];
  if (contentParts.some((part) => part.type === "image")) {
    return true;
  }
  const attachments = Array.isArray(message.attachments)
    ? message.attachments
    : [];
  for (const attachment of attachments) {
    const parts = Array.isArray(attachment.content) ? attachment.content : [];
    for (const part of parts as Array<{ type?: string }>) {
      if (part?.type === "image") {
        return true;
      }
    }
  }
  return false;
}

/** Send browser annotations as their own message via the composer (same checks); a refused send or a draft leaves them staged. */
function sendDocumentAnnotations(
  aui: ReturnType<typeof useAui>,
  annotations: DocumentAnnotations,
  files: File[] = [],
): Promise<boolean> {
  const composer = aui.composer();
  const drafted = () => {
    const state = composer.getState();
    return { text: state.text.trim().length > 0, attachments: state.attachments.length };
  };
  // Text or files the user staged are their next message: the annotations join it unsent.
  const before = drafted();
  const hasDraft = before.text || before.attachments > 0;
  // Extra files first, after the draft check, so they don't count as a draft. They're optional:
  // one the model can't take (a screenshot on a text-only model) is skipped.
  let extras = 0;
  return files
    .reduce(
      (staged, file) =>
        staged.then(() =>
          composer.addAttachment(file).then(
            () => void extras++,
            () => undefined,
          ),
        ),
      Promise.resolve(),
    )
    .then(() => composer.addAttachment(createAnnotationsFile(annotations)))
    .then(() => {
      const form = [
        ...document.querySelectorAll<HTMLFormElement>("form.aui-composer-root"),
      ].find(
        (element) =>
          element.offsetParent !== null &&
          !element.closest('[aria-hidden="true"], [inert]'),
      );
      if (hasDraft || !form) {
        document
          .querySelector<HTMLTextAreaElement>(COMPOSER_INPUT_SELECTOR)
          ?.focus();
        return true;
      }
      // Two frames, so the composer has rendered the attachment it now sends.
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          const now = drafted();
          if (now.text || now.attachments > 1 + extras) return;
          form.requestSubmit();
        }),
      );
      return true;
    })
    .catch(() => false);
}

function useStoredChatTitle(threadId: string | null): string | undefined {
  const [title, setTitle] = useState<{ id: string; title: string } | null>(
    null,
  );
  useEffect(() => {
    if (!threadId) return;
    let live = true;
    const load = () => {
      getStoredChatThread(threadId)
        .then((thread) => {
          if (!live || !thread) return;
          setTitle((current) =>
            current?.id === threadId && current.title === thread.title
              ? current
              : { id: threadId, title: thread.title },
          );
        })
        .catch(() => undefined);
    };
    // Streaming saves fire this per chunk and never rename the chat.
    const onHistoryUpdated = (event: Event) => {
      if (!isCoalescedHistoryEvent(event)) load();
    };
    load();
    window.addEventListener(CHAT_HISTORY_UPDATED_EVENT, onHistoryUpdated);
    return () => {
      live = false;
      window.removeEventListener(CHAT_HISTORY_UPDATED_EVENT, onHistoryUpdated);
    };
  }, [threadId]);
  return title && title.id === threadId ? title.title : undefined;
}

// WebKitGTK restyles the long thread when panel constraints re-register, then again
// for the staged resize. Keep constraints stable and resize in one step on this renderer.
const IMMEDIATE_CONTEXT_PANEL =
  typeof navigator !== "undefined" &&
  isWebKitGTK(navigator.platform, navigator.userAgent);

const ARTIFACT_PANEL_DEFAULT_SIZE = "38%";
const BROWSER_PANEL_DEFAULT_PX = 540;

function browserPanelDefaultSize(split: HTMLElement | null | undefined): string {
  const width = split?.getBoundingClientRect().width ?? 0;
  if (width <= 0) return "50%";
  return `${Math.min(50, Math.max(30, (BROWSER_PANEL_DEFAULT_PX / width) * 100))}%`;
}
const ARTIFACT_PANEL_TRANSITION_MS = 260;
const ARTIFACT_LAYOUT_INSTANT_ATTRIBUTE = "data-artifact-layout-instant";

/** A sliding width re-wraps every row in reach each frame, so a taller chat resizes in one step. */
function markInstantLayout(surface: HTMLElement | null): void {
  const split = surface?.closest<HTMLElement>(".chat-artifact-split");
  if (!split) return;
  const viewport = split.querySelector<HTMLElement>("#chat-thread .aui-thread-viewport");
  split.toggleAttribute(
    ARTIFACT_LAYOUT_INSTANT_ATTRIBUTE,
    viewport !== null &&
      viewport.clientHeight > 0 &&
      viewport.scrollHeight > viewport.clientHeight + 2 * rowReachPx(window.innerHeight),
  );
}

const SingleContent = memo(function SingleContent({
  threadId,
}: {
  threadId?: string;
}): ReactElement {
  const activeThreadId = useChatRuntimeStore((state) => state.activeThreadId);
  const isMobile = useIsMobile();
  const chatActive = useChatActive();
  // Compare keeps this view mounted but hidden, so the backgrounded copy leaves the prompt to SharedComposer.
  const pendingFixPrompt = useChatArtifactsStore(
    (state) => state.pendingFixPrompt,
  );
  const browserOpen = useBrowserStore((state) => state.open);
  const browserOpenSequence = useBrowserStore((state) => state.openSequence);
  const closeBrowser = useBrowserStore((state) => state.closePanel);
  // Load the pane's module at idle (about 25 ms once) so its first open mounts with the click.
  useEffect(() => preloadWhenIdle(BrowserPanel.preload), []);
  useBrowserChatHost(chatActive);
  useStagedFixPrompt(pendingFixPrompt, chatActive);
  const openResearchRunId = useResearchRunStore((state) => state.openRunId);
  const closeResearchPanel = useResearchRunStore((state) => state.closePanel);
  useEffect(() => {
    if (!activeThreadId || !openResearchRunId) return;
    const openRun =
      useResearchRunStore.getState().sessions[openResearchRunId]?.run;
    if (openRun && openRun.threadId !== activeThreadId) closeResearchPanel();
  }, [activeThreadId, openResearchRunId, closeResearchPanel]);
  // A string, not the run: report deltas replace the run ~12x/s, and this owns the thread pane.
  const openResearchThreadId = useResearchRunStore((state) =>
    openResearchRunId
      ? state.sessions[openResearchRunId]?.run.threadId
      : undefined,
  );
  const artifactPanelRef = useRef<PanelImperativeHandle | null>(null);
  // Sampled on drag end, not onResize: that fires through the open/close animations too.
  const artifactPanelWidthRef = useRef<string | null>(null);
  const hasInitializedArtifactPanelRef = useRef(false);
  const [isArtifactLayoutAnimating, setIsArtifactLayoutAnimating] =
    useState(false);
  const [isArtifactPanelLayoutActive, setIsArtifactPanelLayoutActive] =
    useState(false);
  const [isArtifactSurfaceVisible, setIsArtifactSurfaceVisible] =
    useState(false);
  const researchMatchesThread = Boolean(
    openResearchThreadId &&
      openResearchThreadId === (threadId ?? activeThreadId),
  );
  const compareTabsShown = useBrowserStore((state) => state.chat.startsWith("compare:"));
  const browserOverlaid = useContext(BrowserOverlaidContext) && compareTabsShown;
  const showBrowserPanel = !isMobile && !browserOverlaid && browserOpen;
  const browserFullView =
    useBrowserStore((state) => state.fullView) && showBrowserPanel;
  // Floating stays mounted here, so switching layouts never reloads the page.
  const browserFloating =
    useBrowserStore((state) => state.floating) && showBrowserPanel && !browserFullView;
  const browserDocked = showBrowserPanel && !browserFloating;
  const holdsTypedPages = useBrowserStore((state) =>
    state.tabs.some((tab) => tab.typedAt !== undefined && tab.chat !== state.chat),
  );
  const chatDock = useBrowserStore((state) => state.chatDock);
  const chatOnRight =
    useBrowserPrefsStore((state) => state.chatSide === "right") &&
    browserDocked &&
    !browserFullView;
  const rememberArtifactPanelWidth = useCallback(() => {
    const size = artifactPanelRef.current?.getSize().asPercentage;
    if (size == null) return;
    if (size <= 5) {
      closeOrFloatBrowser();
      return;
    }
    artifactPanelWidthRef.current = `${size}%`;
    if (browserDocked) useBrowserPrefsStore.getState().setDockWidth(size);
  }, [browserDocked]);
  const defaultPanelSizeRef = useRef(ARTIFACT_PANEL_DEFAULT_SIZE);
  useEffect(() => {
    const dockWidth = useBrowserPrefsStore.getState().dockWidth;
    defaultPanelSizeRef.current = !showBrowserPanel
      ? ARTIFACT_PANEL_DEFAULT_SIZE
      : dockWidth === null
        ? browserPanelDefaultSize(contextSurfaceRef.current?.closest<HTMLElement>(".chat-artifact-split"))
        : `${dockWidth}%`;
  });
  const showContextPanel = browserDocked;
  const [settingsDockSlot, setSettingsDockSlot] = useState<HTMLDivElement | null>(null);
  const settingsDockable = browserDocked && !browserFullView && chatActive;
  useEffect(
    () => (settingsDockable && settingsDockSlot ? claimRunSettingsDock(settingsDockSlot) : undefined),
    [settingsDockable, settingsDockSlot],
  );

  const artifactLayoutActive =
    showContextPanel || (!IMMEDIATE_CONTEXT_PANEL && isArtifactPanelLayoutActive);
  const artifactPanelSettledOpen =
    showContextPanel &&
    isArtifactPanelLayoutActive &&
    !isArtifactLayoutAnimating;

  const artifactPanelThread = threadId ?? activeThreadId ?? null;
  // biome-ignore lint/correctness/useExhaustiveDependencies: resetting is the effect
  useEffect(() => {
    artifactPanelWidthRef.current = null;
  }, [artifactPanelThread]);

  // biome-ignore lint/correctness/useExhaustiveDependencies: the open sequence is the re-expand trigger
  useEffect(() => {
    const panel = artifactPanelRef.current;
    if (!panel) return;
    if (IMMEDIATE_CONTEXT_PANEL) {
      panel.resize(
        showContextPanel
          ? (artifactPanelWidthRef.current ?? defaultPanelSizeRef.current)
          : "0%",
      );
      return;
    }
    if (!showContextPanel || browserOpenSequence === 0) return;
    if (!panel.isCollapsed() && panel.getSize().asPercentage > 5) return;
    // expand() alone restores the pre-collapse width, which is zero after a drag shut.
    panel.expand();
    panel.resize(artifactPanelWidthRef.current ?? defaultPanelSizeRef.current);
  }, [browserOpenSequence, showContextPanel]);

  useEffect(() => {
    if (IMMEDIATE_CONTEXT_PANEL) return;
    const panel = artifactPanelRef.current;
    if (!panel) return;

    setIsArtifactSurfaceVisible(false);

    if (!hasInitializedArtifactPanelRef.current) {
      hasInitializedArtifactPanelRef.current = true;
       if (!showContextPanel) {
        panel.resize("0%");
        return;
      }
    }

    setIsArtifactPanelLayoutActive(true);
    setIsArtifactLayoutAnimating(true);
    let resizeFrameId = 0;
    const prepFrameId = window.requestAnimationFrame(() => {
      markInstantLayout(contextSurfaceRef.current);
      resizeFrameId = window.requestAnimationFrame(() => {
        panel.resize(
          showContextPanel
            ? (artifactPanelWidthRef.current ?? defaultPanelSizeRef.current)
            : "0%",
        );
        if (showContextPanel) setIsArtifactSurfaceVisible(true);
      });
    });
    const timeoutId = window.setTimeout(() => {
      setIsArtifactLayoutAnimating(false);
      if (!showContextPanel) {
        setIsArtifactPanelLayoutActive(false);
      }
    }, ARTIFACT_PANEL_TRANSITION_MS + 60);
    return () => {
      window.cancelAnimationFrame(prepFrameId);
      if (resizeFrameId) {
        window.cancelAnimationFrame(resizeFrameId);
      }
      window.clearTimeout(timeoutId);
    };
  }, [showContextPanel]);

  useEffect(() => {
    if (!researchMatchesThread || !openResearchRunId || isMobile || browserOverlaid || !chatActive) return;
    useBrowserStore.getState().openSurface({ surface: "research", runId: openResearchRunId });
    closeResearchPanel();
    useChatRuntimeStore.getState().setSettingsPanelOpen(false);
  }, [researchMatchesThread, openResearchRunId, isMobile, browserOverlaid, chatActive, closeResearchPanel]);

  // Lives here, not in VoiceEngine: SingleContent survives the first-send remount that VoiceEngine does not.
  const prevVoiceThreadIdRef = useRef(activeThreadId);
  useEffect(() => {
    const current = activeThreadId;
    const prev = prevVoiceThreadIdRef.current;
    if (prev === current) {
      prevVoiceThreadIdRef.current = current;
      return;
    }
    // Thread birth (null -> __LOCALID_xxx) is not a switch: skip the reset but advance the ref.
    // A held fragment after a typed send is a draft left for a saved chat; after voice's own first send it is still being said.
    if (prev === null && current !== null) {
      if (getVoiceMode() !== "off" && !birthKeepsTurn()) clearHeldTurn();
      prevVoiceThreadIdRef.current = current;
      return;
    }
    if (getVoiceMode() !== "off") {
      requestVoiceThreadReset(prev);
    }
    prevVoiceThreadIdRef.current = current;
  }, [activeThreadId]);

  // Leaving Chat closes this chat's browser. Compare keeps this view mounted but hidden, and by
  // then the panel on screen is the compare chat's: that one stays as it is.
  const browserChat = useBrowserStore((state) => state.chat);
  const browserChatRef = useRef<string | null>(null);
  if (chatActive) browserChatRef.current = browserChat;
  useEffect(() => {
    if (!chatActive && useBrowserStore.getState().chat === browserChatRef.current) closeBrowser();
  }, [chatActive, closeBrowser]);

  // Width on header/notice only: on the root it would restyle the whole thread per resize.
  const contextSurfaceRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const surface = contextSurfaceRef.current;
    const root = surface?.closest<HTMLElement>("[data-chat-content-root]");
    if (!surface || !root || !browserDocked) return;
    let width = "";
    // Children, not `:scope >`, which matches against the whole thread on every resize frame.
    const insets = () =>
      [...root.children].filter(
        (element): element is HTMLElement =>
          element instanceof HTMLElement && element.hasAttribute("data-side-panel-inset"),
      );
    const apply = () => {
      for (const element of insets()) {
        element.style.setProperty(
          "--studio-side-panel-width",
          chatOnRight ? "0px" : width,
        );
        element.style.setProperty(
          "--studio-side-panel-left",
          chatOnRight ? width : "0px",
        );
      }
    };
    const resizeObserver = new ResizeObserver(() => {
      const size = Math.round(surface.getBoundingClientRect().width);
      const next = `${size > 1 ? size : 0}px`;
      if (next === width) return;
      width = next;
      apply();
    });
    resizeObserver.observe(surface);
    const childObserver = new MutationObserver(apply);
    childObserver.observe(root, { childList: true });
    return () => {
      resizeObserver.disconnect();
      childObserver.disconnect();
      for (const element of insets()) {
        element.style.removeProperty("--studio-side-panel-width");
        element.style.removeProperty("--studio-side-panel-left");
      }
    };
  }, [browserDocked, chatOnRight]);

  useLayoutEffect(() => {
    const surface = contextSurfaceRef.current;
    if (!surface || !browserFloating) return;
    return floatSurface(surface);
  }, [browserFloating]);

  // Moving the chat re-sorts panels to default sizes; restore the browser's width (full view fills).
  const browserLayout = `${browserFullView}:${chatOnRight}`;
  const seenBrowserLayoutRef = useRef(browserLayout);
  useEffect(() => {
    if (seenBrowserLayoutRef.current === browserLayout) return;
    seenBrowserLayoutRef.current = browserLayout;
    const panel = artifactPanelRef.current;
    if (!panel || !browserDocked) return;
    const frameId = window.requestAnimationFrame(() => {
      panel.resize(
        artifactPanelWidthRef.current ?? defaultPanelSizeRef.current,
      );
    });
    return () => window.cancelAnimationFrame(frameId);
  }, [browserLayout, browserDocked]);

  // With no chat beside it, the chat header would sit over the browser's tabs.
  useEffect(() => {
    const root = contextSurfaceRef.current?.closest<HTMLElement>(
      "[data-chat-content-root]",
    );
    if (!root || !browserFullView) return;
    const insets = root.querySelectorAll<HTMLElement>(
      ":scope > [data-side-panel-inset]",
    );
    for (const element of insets) element.style.visibility = "hidden";
    return () => {
      for (const element of insets) element.style.removeProperty("visibility");
    };
  }, [browserFullView]);

  const fullViewChatTitle = useStoredChatTitle(
    browserFullView ? artifactPanelThread : null,
  );

  // Kept at one place in the tree in every layout, so switching layouts never remounts the thread.
  const threadPane = (
    <div
      className={cn(
        "chat-thread-pane flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden",
        browserFullView && chatDock === "minimized" && "hidden",
      )}
    >
      <CharacterStage threadId={threadId}>
        {/* A floating chat has no welcome screen, so its composer shows in a new chat too. */}
        <Thread
          hideWelcome={Boolean(threadId) || browserFullView}
          targetThreadId={threadId}
        />
      </CharacterStage>
    </div>
  );

  return (
    <>
      <ResizablePanelGroup
        orientation="horizontal"
        disableCursor
        data-artifact-layout-animating={
          isArtifactLayoutAnimating ? "true" : "false"
        }
        className={cn(
          "chat-artifact-split relative min-h-0 min-w-0 flex-1 basis-0 overflow-hidden",
          chatOnRight &&
            "[&>#chat-artifact]:order-1 [&>[data-slot=resizable-handle]]:order-2 [&>#chat-thread]:order-3",
        )}
        data-browser-full-view={browserFullView ? "true" : undefined}
        // Not :has(), which re-walks the thread per token (thread-ancestor-has-scope.test.ts).
        data-chat-dock={browserFullView ? chatDock : undefined}
      >
        <ResizablePanel
          id="chat-thread"
          defaultSize="100%"
          // Distinct per layout: re-registering re-sorts panels so resizing follows the chat.
          // On WebKitGTK the open constraints stay registered while closed: the zero-width,
          // collapsed sibling already lets the chat fill the group.
          minSize={
            browserFullView
              ? "0%"
              : chatOnRight
                ? "28%"
                : IMMEDIATE_CONTEXT_PANEL || artifactLayoutActive
                  ? "30%"
                  : "100%"
          }
          className="relative h-full min-h-0 min-w-0 overflow-hidden"
          style={browserFullView ? { overflow: "visible" } : undefined}
        >
          <div
            data-expanded={chatDock === "expanded" ? "true" : "false"}
            className={cn(
              "flex h-full min-h-0 min-w-0 flex-col overflow-hidden [html[data-panel-resizing]_&]:pointer-events-auto",
              browserFullView &&
                (chatDock === "minimized"
                  ? "chat-full-view-dock-minimized"
                  : "chat-full-view-dock group/dock"),
            )}
          >
            <Suspense fallback={null}>
              {browserFullView && chatDock !== "minimized" ? (
                <FullViewChatBar title={fullViewChatTitle} />
              ) : null}
              {browserFullView && chatDock === "minimized" ? (
                <FullViewChatButton />
              ) : null}
            </Suspense>
            {threadPane}
            <div
              ref={setSettingsDockSlot}
              data-run-settings-dock=""
              className="pointer-events-none absolute inset-x-3 top-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-height,48px)+4px)] bottom-[calc(12px*var(--ui-space-scale,1))] z-40 flex justify-end empty:hidden"
            />
          </div>
        </ResizablePanel>
        <ResizableHandle
          withHandle={false}
          // The library's double-click reset would shut the panel without closing the artifact.
          disableDoubleClick
          disabled={!artifactLayoutActive || browserFullView}
          onPointerDown={(event) => {
            if (event.button !== 0) return;
            const drag = armPanelDrag(event.clientX);
            const unpin = pinBrowserPage(event.currentTarget);
            const release = () => {
              window.removeEventListener("pointerup", release);
              window.removeEventListener("pointercancel", release);
              window.removeEventListener("pointermove", moved);
              drag.release();
              unpin();
              rememberArtifactPanelWidth();
            };
            const moved = (move: PointerEvent) => {
              if (move.buttons === 0) release();
              else drag.move(move.clientX);
            };
            window.addEventListener("pointerup", release);
            window.addEventListener("pointercancel", release);
            window.addEventListener("pointermove", moved);
          }}
          onKeyUp={rememberArtifactPanelWidth}
          className={cn(
            "relative z-30 w-5 bg-transparent transition-[width,margin] duration-[260ms] ease-[var(--ease-out-cubic)] hover:bg-transparent hover:shadow-none active:bg-transparent active:shadow-none focus-visible:bg-transparent focus-visible:shadow-none focus-visible:ring-0 focus-visible:ring-offset-0 focus-visible:outline-none",
            chatOnRight ? "-ml-4 -mr-1" : "-ml-1 -mr-4",
            (!artifactLayoutActive || browserFullView) &&
              "pointer-events-none -ml-0 -mr-0 w-0",
          )}
        />
        <ResizablePanel
          panelRef={artifactPanelRef}
          id="chat-artifact"
          defaultSize="0%"
          minSize={IMMEDIATE_CONTEXT_PANEL || artifactPanelSettledOpen ? "30%" : "0%"}
          maxSize={
            chatOnRight
              ? "72%"
              : IMMEDIATE_CONTEXT_PANEL || artifactLayoutActive
                ? "70%"
                : "0%"
          }
          collapsible={IMMEDIATE_CONTEXT_PANEL || showBrowserPanel}
          collapsedSize="0%"
          className={cn(
            "h-full min-h-0 min-w-0 overflow-visible",
            !showContextPanel && "pointer-events-none",
          )}
        >
          <div
            ref={contextSurfaceRef}
            data-artifact-surface-visible={
              (IMMEDIATE_CONTEXT_PANEL ? showContextPanel : isArtifactSurfaceVisible)
                ? "true"
                : "false"
            }
            {...{ "data-browser-floating": browserFloating ? "" : undefined }}
            className={cn(
              "chat-artifact-pop-surface flex h-full min-h-0 min-w-0 flex-col overflow-visible",
              browserDocked && (chatOnRight ? "border-r" : "border-l"),
              browserDocked && "border-border/70",
              browserFloating && "chat-browser-floating",
              holdsTypedPages && !showBrowserPanel && "hidden",
            )}
            // Easing off the closed state's scale would bounce the docked bar's buttons.
            style={showBrowserPanel ? { transform: "none", transitionProperty: browserDocked ? "opacity" : undefined } : undefined}
          >
            {showBrowserPanel || holdsTypedPages ? (
              <Suspense fallback={null}>
                <BrowserPanel active={chatActive} open={showBrowserPanel} floating={browserFloating} floatable={true} />
                {browserFloating ? <FloatingResizeHandles /> : null}
              </Suspense>
            ) : null}
          </div>
        </ResizablePanel>
      </ResizablePanelGroup>
      {openResearchRunId && researchMatchesThread ? (
        <ResearchActivitySheet
          runId={openResearchRunId}
          open={chatActive && isMobile}
          onOpenChange={(open) => {
            if (!open) closeResearchPanel();
          }}
        />
      ) : null}
    </>
  );
});

type CompareModelSelection = {
  id: string;
  isLora: boolean;
  ggufVariant?: string;
  isDiffusion?: boolean;
  config?: PerModelConfig;
  configIsSaved?: boolean;
};

function modelMatchesDeleted(
  model: { id: string; ggufVariant?: string | null },
  deletedModel?: DeletedModelRef,
): boolean {
  if (!deletedModel || model.id !== deletedModel.id) return false;
  return (
    deletedModel.ggufVariant == null ||
    (model.ggufVariant ?? null) === deletedModel.ggufVariant
  );
}

/** LoRA checkpoints can use the fast simultaneous adapter-toggle compare path. */
function useIsLoraCompare(): boolean | null {
  return useChatRuntimeStore((s) =>
    checkpointCompareClass({
      checkpoint: s.params.checkpoint,
      isExternal: isExternalModelId(s.params.checkpoint),
      residentUnknown: s.residentCheckpoint === undefined,
      models: s.models,
      loras: s.loras,
      inventorySettled: s.loraInventorySettled,
    }),
  );
}

/** `pending` while the pair is still being read, so neither component hydrates first. */
function useCompareVariant(pairId: string): {
  state: ComparePairReadState;
  retry: () => void;
} {
  const checkpointIsLora = useIsLoraCompare();
  const [read, setRead] = useState<{
    pairId: string;
    state: ComparePairReadState;
  }>();
  const [storageRetry, setStorageRetry] = useState<{
    pairId: string;
    count: number;
  }>();
  const settled = read?.pairId === pairId ? read.state : undefined;
  const retryCount = storageRetry?.pairId === pairId ? storageRetry.count : 0;

  useEffect(() => {
    if (settled) return;
    let isActive = true;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    const settle = (state: ComparePairReadState) => {
      if (!isActive || state.status === "pending") return;
      if (state.status === "retry") {
        retryTimer = setTimeout(() => {
          if (isActive) setStorageRetry({ pairId, count: retryCount + 1 });
        }, 250);
        return;
      }
      setRead({ pairId, state });
    };
    listStoredChatThreads({ pairId })
      .then(async (threads) => {
        // The listing leaves the settings out.
        const saved = await Promise.all(threads.map(({ id }) => getStoredChatThreadReadResult(id, { bounded: true })));
        if (saved.some(({ unread }) => unread)) throw new Error("A comparison's settings were not read");
        adoptCompareSettings(
          pairId,
          threads.map(({ id, modelId }, index) => ({ id, modelId, settings: saved[index]?.thread?.settings })),
        );
        settle(comparePairReadState({ threads }, checkpointIsLora, retryCount));
      })
      .catch((error) => {
        if (!isExpectedBackgroundChatStorageError(error)) {
          console.error("Could not read a comparison's stored threads", error);
        }
        settle(
          comparePairReadState({ failed: true }, checkpointIsLora, retryCount),
        );
      });
    return () => {
      isActive = false;
      if (retryTimer !== null) clearTimeout(retryTimer);
    };
  }, [pairId, checkpointIsLora, retryCount, settled]);

  const retry = useCallback(() => {
    setRead(undefined);
    setStorageRetry({ pairId, count: 0 });
  }, [pairId]);

  return { state: settled ?? { status: "pending" }, retry };
}

/** The pair read failed. Its persisted shape is unknown, and picking a renderer from the loaded
 *  checkpoint would relabel existing histories, so offer the read again instead. */
function CompareUnreadable({
  onRetry,
}: {
  onRetry: () => void;
}): ReactElement {
  const t = useT();
  return (
    <div className="flex min-h-0 min-w-0 flex-1 basis-0 flex-col items-center justify-center gap-3 p-6 text-center">
      <p className="text-sm text-muted-foreground">
        {t("chatCompare.historyFailed")}
      </p>
      <Button variant="outline" size="sm" onClick={onRetry}>
        {t("chatCompare.tryAgain")}
      </Button>
    </div>
  );
}

function useCompareSettings(pairId: string, ready: boolean): void {
  const loaded = useChatRuntimeStore((s) => s.settingsHydrated) && ready;
  const active = useChatActive();
  useEffect(() => {
    if (!active) return;
    openCompareSettings(pairId);
    return closeCompareSettings;
  }, [active, pairId]);
  useEffect(() => {
    if (!loaded || !active) return;
    settleCompareSettings(pairId);
    const refresh = () => void refreshCompareSettings(pairId).catch(() => undefined);
    const follow = (event: StorageEvent) => {
      if (event.key === THREAD_SETTINGS_REVISION_KEY) refresh();
    };
    refresh();
    window.addEventListener("storage", follow);
    return () => window.removeEventListener("storage", follow);
  }, [active, pairId, loaded]);
}

const CompareContent = memo(function CompareContent({
  pairId,
  projectId,
  models,
  loraModels,
  externalModels,
  externalConnections,
  onFoldersChange,
  onModelsChange,
  deleteDisabled,
  onExitCompare,
  loadPaneModel,
  cancelPaneModelLoad,
}: {
  pairId: string;
  projectId?: string | null;
  models: ModelOption[];
  loraModels: LoraModelOption[];
  externalModels: ExternalModelOption[];
  externalConnections: ExternalConnectionRef[];
  onFoldersChange?: () => void;
  onModelsChange?: (deletedModel?: DeletedModelRef) => void;
  deleteDisabled?: boolean;
  onExitCompare?: () => void;
  loadPaneModel: (selection: SelectedModelInput) => Promise<void>;
  cancelPaneModelLoad: () => Promise<boolean>;
}): ReactElement {
  const { state: compareRead, retry: retryCompareRead } =
    useCompareVariant(pairId);
  useCompareSettings(pairId, compareRead.status === "ready");

  if (compareRead.status === "unreadable") {
    return <CompareUnreadable onRetry={retryCompareRead} />;
  }
  if (compareRead.status !== "ready") return <></>;

  return compareRead.variant === "lora" ? (
    <LoraCompareContent
      pairId={pairId}
      onExitCompare={onExitCompare}
      projectId={projectId}
    />
  ) : (
    <GeneralCompareContent
      pairId={pairId}
      initialThreads={compareRead.threads}
      projectId={projectId}
      models={models}
      loraModels={loraModels}
      externalModels={externalModels}
      externalConnections={externalConnections}
      onFoldersChange={onFoldersChange}
      onModelsChange={onModelsChange}
      deleteDisabled={deleteDisabled}
      onExitCompare={onExitCompare}
      loadPaneModel={loadPaneModel}
      cancelPaneModelLoad={cancelPaneModelLoad}
    />
  );
});

/** Panes are `flex-1 basis-0 min-h-0 min-w-0` so they share space and the viewport scrolls. */
function ComparePane({
  modelType,
  pairId,
  projectId,
  initialThreadId,
  handleName,
  header,
  borderClassName,
  onInitialHistoryReady,
  reloadUnavailableReason,
}: {
  modelType: "base" | "lora" | "model1" | "model2";
  pairId: string;
  projectId?: string | null;
  initialThreadId: string | undefined;
  handleName: string;
  header: ReactElement;
  borderClassName?: string;
  onInitialHistoryReady?: (pane: string) => void;
  reloadUnavailableReason?: string;
}): ReactElement {
  const signalInitialHistoryReady = useMemo(
    () =>
      onInitialHistoryReady
        ? () => onInitialHistoryReady(modelType)
        : undefined,
    [modelType, onInitialHistoryReady],
  );
  return (
    <div
      className={cn(
        "flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden",
        borderClassName,
      )}
    >
      {header}
      <div
        ref={trackThreadScroll}
        data-thread-scroll-host=""
        className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden [&_.aui-thread-viewport]:px-6 lg:[&_.aui-thread-viewport]:px-10">
        <div
          aria-hidden={true}
          className="compare-pane-fade pointer-events-none absolute top-0 left-0 right-[var(--thread-scrollbar-gutter,10px)] z-20 h-6 bg-gradient-to-b from-background to-transparent"
        />
        <ChatRuntimeProvider
          modelType={modelType}
          pairId={pairId}
          projectId={projectId}
          initialThreadId={initialThreadId}
          syncActiveThreadId={false}
          onInitialHistoryReady={signalInitialHistoryReady}
        >
          <RegisterCompareHandle name={handleName} />
          <ReplyReloadUnavailableContext.Provider value={reloadUnavailableReason}>
            <Thread hideComposer={true} hideWelcome={true} />
          </ReplyReloadUnavailableContext.Provider>
        </ChatRuntimeProvider>
      </div>
    </div>
  );
}

function useCompareReloadReadiness(pairId: string): (pane: string) => void {
  const signalReady = useAppShellReadySignal();
  const stateRef = useRef({
    pairId,
    panes: new Set<string>(),
    sent: false,
  });
  if (stateRef.current.pairId !== pairId) {
    stateRef.current = { pairId, panes: new Set<string>(), sent: false };
  }
  return useCallback(
    (pane: string) => {
      const state = stateRef.current;
      if (state.pairId !== pairId || state.sent) {
        return;
      }
      state.panes.add(pane);
      if (state.panes.size < 2) {
        return;
      }
      state.sent = true;
      signalReady();
    },
    [pairId, signalReady],
  );
}

/** Flex, not grid: grid 1fr rows caused autoscroll resize thrash on breakpoint crossings. */
function CompareShell({
  handlesRef,
  projectId,
  children,
  composer,
}: {
  handlesRef: CompareHandles;
  projectId?: string | null;
  children: ReactElement;
  composer: ReactElement;
}): ReactElement {
  useMarkChatCompare();
  return (
    <CompareHandlesProvider handlesRef={handlesRef}>
      <div className="flex min-h-0 min-w-0 flex-1 basis-0 flex-col">
        <div
          data-tour="chat-compare-view"
          className="flex min-h-0 min-w-0 flex-1 basis-0 flex-col pt-[var(--studio-content-top-inset,0px)] lg:flex-row"
        >
          {children}
        </div>
        <div
          data-wallpaper-reading-surface=""
          className="shrink-0 bg-background pl-5 pr-5 md:px-[calc(30px*var(--ui-space-scale,1))] pb-2 pt-1"
        >
          {/* unsloth-composer-shell: the size container the single composer's narrow layout queries. */}
          <div className="unsloth-composer-shell mx-auto w-full max-w-[var(--custom-chat-max-width,48rem)]">
            {/* The panes have their own provider; the shared composer sits outside them. */}
            <ChatProjectScopeContext.Provider value={projectId ?? null}>{composer}</ChatProjectScopeContext.Provider>
          </div>
        </div>
      </div>
    </CompareHandlesProvider>
  );
}

/** Fast path: same model, adapter on/off, simultaneous generation. */
const LoraCompareContent = memo(function LoraCompareContent({
  pairId,
  onExitCompare,
  projectId,
}: {
  pairId: string;
  onExitCompare?: () => void;
  projectId?: string | null;
}): ReactElement {
  const t = useT();
  const handlesRef = useRef<Record<string, CompareHandle>>({});
  const [baseThreadId, setBaseThreadId] = useState<string>();
  const [loraThreadId, setLoraThreadId] = useState<string>();
  const [pairLoraModelId, setPairLoraModelId] = useState<string>();
  const [threadsSettled, setThreadsSettled] = useState(false);
  const [pairSaved, setPairSaved] = useState<boolean>();
  const [submittedPairId, setSubmittedPairId] = useState<string | null>(null);
  const markInitialHistoryReady = useCompareReloadReadiness(pairId);
  const active = useChatActive();
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const checkpointIsLora = useIsLoraCompare();

  // Global: a first compare run starts before either thread exists. Learning ids mid-run would
  // point ThreadAutoSwitch (via initialThreadId) at a live thread.
  const anyRunning = useChatRuntimeStore(
    (s) => Object.keys(s.localRunByThreadId).length > 0,
  );
  // Only re-lists wait: the shared provider keeps a base chat's run alive into compare, so gating
  // the first list on anyRunning left compare blank.
  const listedPairRef = useRef<string | null>(null);

  useEffect(() => {
    if (listedPairRef.current !== pairId) setPairSaved(undefined);
    if (anyRunning && listedPairRef.current === pairId) return;
    listedPairRef.current = pairId;
    let isActive = true;
    setThreadsSettled(false);
    listStoredChatThreads({ pairId })
      .then((threads) => {
        if (!isActive) return;
        // No model1/model2 fallback: a generalized pair never routes here, so adopting one mislabels it.
        const baseThread = threads.find((t) => t.modelType === "base");
        const loraThread = threads.find((t) => t.modelType === "lora");
        setBaseThreadId(baseThread?.id);
        setLoraThreadId(loraThread?.id);
        setPairSaved(Boolean(baseThread || loraThread));
        setPairLoraModelId(
          loraThread?.modelId?.trim() || baseThread?.modelId?.trim() || undefined,
        );
      })
      .catch((error) => {
        if (!isExpectedBackgroundChatStorageError(error)) {
          throw error;
        }
      })
      .finally(() => {
        if (isActive) setThreadsSettled(true);
      });
    return () => {
      isActive = false;
    };
  }, [pairId, anyRunning]);

  useEffect(() => {
    if (!threadsSettled) return;
    if (!baseThreadId) markInitialHistoryReady("base");
    if (!loraThreadId) markInitialHistoryReady("lora");
  }, [
    baseThreadId,
    loraThreadId,
    markInitialHistoryReady,
    threadsSettled,
  ]);

  const sendUnavailableReason = !threadsSettled
    ? t("chatCompare.loadingHistory")
    : checkpointIsLora === null
      ? t("chatCompare.checkingModel")
      : !checkpointIsLora ||
          (pairLoraModelId !== undefined &&
            !modelIdsMatch(pairLoraModelId, checkpoint))
        ? t("chatCompare.loadLoraBeforeSending")
        : undefined;

  useEffect(
    () =>
      registerComparePaneRunPreparer(pairId, async () => {
        if (!threadsSettled) throw new Error(translate("chatCompare.loadingHistory"));
        const store = useChatRuntimeStore.getState();
        const current = store.params.checkpoint;
        if (
          (pairLoraModelId && !modelIdsMatch(pairLoraModelId, current)) ||
          checkpointCompareClass({
            checkpoint: current,
            isExternal: isExternalModelId(current),
            residentUnknown: store.residentCheckpoint === undefined,
            models: store.models,
            loras: store.loras,
            inventorySettled: store.loraInventorySettled,
          }) !== true
        ) {
          throw new Error(translate("chatCompare.loadLoraBeforeRunning"));
        }
      }, true),
    [pairId, pairLoraModelId, threadsSettled],
  );

  return (
    <CompareShell
      handlesRef={handlesRef}
      projectId={projectId}
      composer={
        active ? (
          <SharedComposer
            draftId={pairId}
            pairSaved={pairSaved}
            pairSubmitted={submittedPairId === pairId}
            onPairSubmitted={() => setSubmittedPairId(pairId)}
            handlesRef={handlesRef}
            onExitCompare={onExitCompare}
            model1ThreadId={baseThreadId}
            model2ThreadId={loraThreadId}
            sendUnavailableReason={sendUnavailableReason}
            requireStableCheckpoint={true}
          />
        ) : (
          <></>
        )
      }
    >
      <>
        <ComparePane
          modelType="base"
          pairId={pairId}
          projectId={projectId}
          initialThreadId={baseThreadId}
          handleName="base"
          reloadUnavailableReason={sendUnavailableReason}
          onInitialHistoryReady={
            threadsSettled ? markInitialHistoryReady : undefined
          }
          header={
            <div className="flex shrink-0 items-center gap-2 px-3 py-1.5">
              <span className="text-ui-10 font-semibold uppercase tracking-wider text-muted-foreground">
                {t("chatCompare.baseModel")}
              </span>
              <ComparePaneThinking pane="base" modelId={checkpoint} align="start" />
            </div>
          }
        />
        <ComparePane
          modelType="lora"
          pairId={pairId}
          projectId={projectId}
          initialThreadId={loraThreadId}
          handleName="lora"
          reloadUnavailableReason={sendUnavailableReason}
          onInitialHistoryReady={
            threadsSettled ? markInitialHistoryReady : undefined
          }
          borderClassName="border-t border-border/60 lg:border-t-0 lg:border-l"
          header={
            <div className="flex shrink-0 items-center justify-start gap-2 px-3 py-1.5 lg:justify-end lg:pr-[calc(4rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))]">
              <span className="text-ui-10 font-semibold uppercase tracking-wider text-primary">
                {t("chatCompare.fineTuned")}
              </span>
              <ComparePaneThinking pane="lora" modelId={checkpoint} align="end" />
            </div>
          }
        />
      </>
    </CompareShell>
  );
});

// The chip leaves with its composer (dictation, browser dock, Compare): opening then anchors to nothing.
function composerModelChipShown(): boolean {
  return Array.from(
    document.querySelectorAll<HTMLElement>(
      '[data-chat-page-root] button[data-tour="chat-model-selector"]',
    ),
  ).some((chip) => chip.getClientRects().length > 0 && !chip.closest("[inert]"));
}

function GeneralCompareHeader({
  models,
  loraModels,
  externalModels,
  externalConnections,
  value,
  selectedConfig,
  selectedGgufVariant,
  onValueChange,
  onFoldersChange,
  onModelsChange,
  deleteDisabled,
  side,
  label,
}: {
  models: ModelOption[];
  loraModels: LoraModelOption[];
  externalModels: ExternalModelOption[];
  externalConnections: ExternalConnectionRef[];
  value: string;
  selectedConfig?: PerModelConfig | null;
  selectedGgufVariant?: string | null;
  onValueChange: (
    id: string,
    meta: ModelSelectorChangeMeta,
    configIsSaved?: boolean,
  ) => void;
  onFoldersChange?: () => void;
  onModelsChange?: (deletedModel?: DeletedModelRef) => void;
  deleteDisabled?: boolean;
  side: "left" | "right";
  label?: "Base Model" | "Fine-tuned";
}): ReactElement {
  const t = useT();
  // Controlled so the body-portaled popover cannot linger over another tab off-route.
  const active = useChatActive();
  const [selectorOpen, setSelectorOpen] = useState(false);
  const pickerSource = useMemo<ComposerModelPickerSource>(
    () => ({
      models,
      loraModels,
      lorasFromChatStore: true,
      externalModels,
      onPick: (id, meta) => {
        // A plain pick runs with the model's saved settings; Run settings' own config wins.
        const remembered =
          meta.config || meta.source === "external"
            ? null
            : resolveInitialConfig(id, meta.ggufVariant);
        onValueChange(
          id,
          remembered?.remembered ? { ...meta, config: remembered.config } : meta,
          remembered?.remembered,
        );
        setSelectorOpen(false);
      },
      eject: () => undefined,
      ejectAll: () => undefined,
      externalConnections,
      open: active && selectorOpen,
      onOpenChange: (open) => setSelectorOpen(active && open),
      configRequest: null,
      onConfigRequestAdopted: () => undefined,
      onFoldersChange: onFoldersChange ?? (() => undefined),
      onModelsChange: onModelsChange ?? (() => undefined),
      deleteDisabled: deleteDisabled === true,
      activeModelConfig: selectedConfig ?? null,
      loadedContextLength: null,
      loaded: false,
      selection: {
        id: value,
        ggufVariant: selectedGgufVariant ?? null,
        config: selectedConfig ?? null,
        reasoningPane: side === "left" ? "model1" : "model2",
      },
    }),
    [
      side,
      models,
      loraModels,
      externalModels,
      onValueChange,
      externalConnections,
      active,
      selectorOpen,
      onFoldersChange,
      onModelsChange,
      deleteDisabled,
      selectedConfig,
      value,
      selectedGgufVariant,
    ],
  );

  const { pinned } = useSidebar();
  return (
    <div
      className={cn(
        "pointer-events-none relative z-40 flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-start gap-2 bg-background pt-[var(--studio-chat-header-padding-top,11px)] compare-pane-header",
        side === "left"
          ? pinned
            ? "pl-12 pr-3 md:pl-2"
            : isTauri
              ? "pl-12 pr-3 md:pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]"
              : "pl-12 pr-3 md:pl-[calc(0.5rem*var(--ui-space-scale,1)+max(0px,var(--studio-mac-traffic-light-inset,0px)-var(--sidebar-width-icon,3rem)))]"
          : "pl-3 pr-[calc(3rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))]",
      )}
    >
      <div className="compare-model-picker pointer-events-auto ml-1.5 min-w-0 max-w-[80%]">
        <ComposerModelPickerContext.Provider value={pickerSource}>
          <ComposerModelPicker
            side="bottom"
            align={side === "left" ? "start" : "end"}
          />
        </ComposerModelPickerContext.Provider>
      </div>
      {label ? (
        <span
          className={cn(
            "pointer-events-none hidden h-[var(--studio-chat-control-height,34px)] shrink-0 items-center text-ui-10 font-semibold uppercase tracking-wider sm:flex",
            side === "right" && "ml-auto",
            label === "Fine-tuned" ? "text-primary" : "text-muted-foreground",
          )}
        >
          {t(label === "Fine-tuned" ? "chatCompare.fineTuned" : "chatCompare.baseModel")}
        </span>
      ) : null}
    </div>
  );
}

function generalCompareLabels(
  loraModels: LoraModelOption[],
  model1: CompareModelSelection,
  model2: CompareModelSelection,
): ["Base Model" | "Fine-tuned" | undefined, "Base Model" | "Fine-tuned" | undefined] {
  const baseOf = (sel: CompareModelSelection) =>
    sel.isLora
      ? loraModels.find((lora) => lora.id === sel.id)?.baseModel
      : undefined;
  const isTunedFrom = (tuned: CompareModelSelection, base: CompareModelSelection) => {
    const loraBase = baseOf(tuned);
    return Boolean(loraBase && base.id) &&
      normalizeModelRef(loraBase) === normalizeModelRef(base.id);
  };
  if (isTunedFrom(model1, model2)) return ["Fine-tuned", "Base Model"];
  if (isTunedFrom(model2, model1)) return ["Base Model", "Fine-tuned"];
  return [undefined, undefined];
}

const GeneralCompareContent = memo(function GeneralCompareContent({
  pairId,
  initialThreads,
  projectId,
  models,
  loraModels,
  externalModels,
  externalConnections,
  onFoldersChange,
  onModelsChange,
  deleteDisabled,
  onExitCompare,
  loadPaneModel,
  cancelPaneModelLoad,
}: {
  pairId: string;
  initialThreads: ThreadRecord[];
  projectId?: string | null;
  models: ModelOption[];
  loraModels: LoraModelOption[];
  externalModels: ExternalModelOption[];
  externalConnections: ExternalConnectionRef[];
  onFoldersChange?: () => void;
  onModelsChange?: (deletedModel?: DeletedModelRef) => void;
  deleteDisabled?: boolean;
  onExitCompare?: () => void;
  loadPaneModel: (selection: SelectedModelInput) => Promise<void>;
  cancelPaneModelLoad: () => Promise<boolean>;
}): ReactElement {
  const t = useT();
  const handlesRef = useRef<Record<string, CompareHandle>>({});
  const initialPair = resolveComparePaneThreadIds(initialThreads);
  const [model1ThreadId, setModel1ThreadId] = useState(initialPair.first);
  const [model2ThreadId, setModel2ThreadId] = useState(initialPair.second);
  const [threadsSettled, setThreadsSettled] = useState(true);
  const [pairSaved, setPairSaved] = useState(
    Boolean(initialPair.first || initialPair.second),
  );
  const [submittedPairId, setSubmittedPairId] = useState<string | null>(null);
  const markInitialHistoryReady = useCompareReloadReadiness(pairId);

  const globalCheckpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const globalGgufVariant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const globalIsDiffusion = useChatRuntimeStore((s) => s.loadedIsDiffusion);
  const active = useChatActive();
  // Global, with only RE-lists waiting on it; see the note on the Lora variant above.
  const anyRunning = useChatRuntimeStore(
    (s) => Object.keys(s.runningByThreadId).length > 0,
  );
  // A compare send is idle between the two sequential runs; a re-list there swaps the pane threads mid-send.
  const [comparing, setComparing] = useState(false);
  const busy = anyRunning || comparing;
  const wasBusyRef = useRef(busy);
  const restore = (threadId: string): CompareModelSelection => {
    const thread = initialThreads.find((candidate) => candidate.id === threadId);
    return {
      id: thread?.modelId ?? "",
      isLora: false,
      ggufVariant: thread?.modelGgufVariant ?? undefined,
    };
  };
  const [model1Selection, setModel1] = useState<CompareModelSelection>(() =>
    initialPair.first
      ? restore(initialPair.first)
      : {
          id: globalCheckpoint || "",
          isLora: loraModels.some(
            (lora) => lora.id === globalCheckpoint && lora.exportType === "lora",
          ),
          ggufVariant: globalGgufVariant ?? undefined,
          isDiffusion: globalIsDiffusion,
        },
  );
  const [model2Selection, setModel2] = useState<CompareModelSelection>(() =>
    initialPair.second ? restore(initialPair.second) : { id: "", isLora: false },
  );

  const [model1, model2] = useMemo(() => {
    const resolveLora = (selection: CompareModelSelection): CompareModelSelection =>
      !selection.isLora && loraModels.some(
        (lora) => lora.exportType === "lora" && modelIdsMatch(lora.id, selection.id),
      )
        ? { ...selection, isLora: true }
        : selection;
    return [resolveLora(model1Selection), resolveLora(model2Selection)] as const;
  }, [loraModels, model1Selection, model2Selection]);

  useEffect(
    () =>
      registerComparePaneRunPreparer(pairId, async (pane, signal) => {
        const sel = pane === "model1" ? model1 : model2;
        if (!sel.id) {
          throw new Error(translate("chatCompare.chooseModel"));
        }
        const store = () => useChatRuntimeStore.getState();
        // Connected models run at the provider, as in shared Send; exact match, as provider IDs are case-sensitive.
        if (isExternalModelId(sel.id)) {
          if (store().params.checkpoint !== sel.id)
            store().setCheckpoint(sel.id, null, { pickedInChat: true });
          return;
        }
        // A shared Send has already loaded this pane's model, so it is active here.
        await loadComparePaneModel(
          {
            name: compareModelDisplayName(sel.id),
            isActive: () =>
              checkpointMatchesPick(
                store().params.checkpoint,
                store().activeGgufVariant,
                sel,
              ),
            isLoading: () => isLoadingPick(store().loadingModelPick, sel),
            cancelLoad: () => void cancelPaneModelLoad(),
            load: () => {
              const readLocal = () =>
                sel.config ??
                resolveResidentInitialConfig(sel.id, sel.ggufVariant ?? null)
                  .config;
              const edited = sel.configIsSaved ? undefined : sel.config;
              return loadPaneModel({
                id: sel.id,
                isLora: sel.isLora,
                ggufVariant: sel.ggufVariant,
                ...(sel.ggufVariant || sel.id.toLowerCase().endsWith(".gguf")
                  ? { isGguf: true }
                  : {}),
                isDiffusion: sel.isDiffusion,
                config: edited,
                loadConfig: edited
                  ? undefined
                  : async () => {
                      const config = await resolvePickConfig(
                        sel.id,
                        sel.id,
                        sel.ggufVariant,
                        readLocal,
                      );
                      signal.throwIfAborted();
                      return config ?? readLocal();
                    },
                keepSpeculative: true,
                throwOnError: true,
                previousConfig: currentRuntimePerModelConfig({
                  includeMaxSeqLength: true,
                }),
              });
            },
          },
          signal,
        );
      }),
    [pairId, model1, model2, loadPaneModel, cancelPaneModelLoad],
  );

  const handleModelsChange = useCallback(
    (deletedModel?: DeletedModelRef) => {
      if (modelMatchesDeleted(model1, deletedModel)) {
        setModel1({ id: "", isLora: false });
      }
      if (modelMatchesDeleted(model2, deletedModel)) {
        setModel2({ id: "", isLora: false });
      }
      onModelsChange?.(deletedModel);
    },
    [model1, model2, onModelsChange],
  );

  useEffect(() => {
    const wasBusy = wasBusyRef.current;
    wasBusyRef.current = busy;
    if (busy || !wasBusy) return;
    let isActive = true;
    setThreadsSettled(false);
    listStoredChatThreads({ pairId })
      .then((threads) => {
        if (!isActive) return;
        const pair = resolveComparePaneThreadIds(threads);
        setModel1ThreadId(pair.first);
        setModel2ThreadId(pair.second);
        setPairSaved(Boolean(pair.first || pair.second));
      })
      .catch((error) => {
        if (!isExpectedBackgroundChatStorageError(error)) {
          throw error;
        }
      })
      .finally(() => {
        if (isActive) setThreadsSettled(true);
      });
    return () => {
      isActive = false;
    };
  }, [pairId, busy]);

  useEffect(() => {
    if (!threadsSettled) return;
    if (!model1ThreadId) markInitialHistoryReady("model1");
    if (!model2ThreadId) markInitialHistoryReady("model2");
  }, [
    markInitialHistoryReady,
    model1ThreadId,
    model2ThreadId,
    threadsSettled,
  ]);

  const [model1Label, model2Label] = generalCompareLabels(
    loraModels,
    model1,
    model2,
  );

  return (
    <CompareShell
      handlesRef={handlesRef}
      projectId={projectId}
      composer={
        active ? (
          <SharedComposer
            draftId={pairId}
            pairSaved={pairSaved}
            pairSubmitted={submittedPairId === pairId}
            onPairSubmitted={() => setSubmittedPairId(pairId)}
            handlesRef={handlesRef}
            model1={model1}
            model2={model2}
            onExitCompare={onExitCompare}
            onComparingChange={setComparing}
            model1ThreadId={model1ThreadId}
            model2ThreadId={model2ThreadId}
            sendUnavailableReason={
              threadsSettled ? undefined : t("chatCompare.loadingHistory")
            }
          />
        ) : (
          <></>
        )
      }
    >
      <>
        <ComparePane
          modelType="model1"
          pairId={pairId}
          projectId={projectId}
          initialThreadId={model1ThreadId}
          handleName="model1"
          onInitialHistoryReady={
            threadsSettled ? markInitialHistoryReady : undefined
          }
          header={
            <GeneralCompareHeader
              side="left"
              label={model1Label}
              models={models}
              loraModels={loraModels}
              externalModels={externalModels}
              externalConnections={externalConnections}
              value={model1.id}
              selectedConfig={model1.config}
              selectedGgufVariant={model1.ggufVariant}
              onValueChange={(id, meta, configIsSaved) =>
                setModel1({
                  id,
                  isLora: meta.isLora,
                  ggufVariant: meta.ggufVariant,
                  isDiffusion: meta.isDiffusion,
                  config: meta.config,
                  configIsSaved,
                })
              }
              onFoldersChange={onFoldersChange}
              onModelsChange={handleModelsChange}
              deleteDisabled={deleteDisabled}
            />
          }
        />
        <ComparePane
          modelType="model2"
          pairId={pairId}
          projectId={projectId}
          initialThreadId={model2ThreadId}
          handleName="model2"
          onInitialHistoryReady={
            threadsSettled ? markInitialHistoryReady : undefined
          }
          borderClassName="border-t border-sidebar-border lg:border-t-0 lg:border-l"
          header={
            <GeneralCompareHeader
              side="right"
              label={model2Label}
              models={models}
              loraModels={loraModels}
              externalModels={externalModels}
              externalConnections={externalConnections}
              value={model2.id}
              selectedConfig={model2.config}
              selectedGgufVariant={model2.ggufVariant}
              onValueChange={(id, meta, configIsSaved) =>
                setModel2({
                  id,
                  isLora: meta.isLora,
                  ggufVariant: meta.ggufVariant,
                  isDiffusion: meta.isDiffusion,
                  config: meta.config,
                  configIsSaved,
                })
              }
              onFoldersChange={onFoldersChange}
              onModelsChange={handleModelsChange}
              deleteDisabled={deleteDisabled}
            />
          }
        />
      </>
    </CompareShell>
  );
});

function formatProjectChatDate(timestamp: number): string {
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
  }).format(new Date(timestamp));
}

function createThreadNonce(): string {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

type ProjectChatExportFormat =
  | "raw-jsonl"
  | "messages-jsonl"
  | "csv"
  | "sharegpt-jsonl"
  | typeof CONVERSATION_MARKDOWN_FORMAT
  | typeof CONVERSATION_HTML_FORMAT
  | typeof CONVERSATION_PDF_FORMAT;
function projectChatExportOptions(t: ReturnType<typeof useT>): Array<{
  label: string;
  format: ProjectChatExportFormat;
}> {
  return [
    { label: t("chatComposer.exportFormats.trainingJsonl"), format: "raw-jsonl" },
    { label: t("chatComposer.exportFormats.messageJsonl"), format: "messages-jsonl" },
    { label: "CSV", format: "csv" },
    { label: t("chatComposer.exportFormats.shareGptJsonl"), format: "sharegpt-jsonl" },
    {
      label: CONVERSATION_MARKDOWN_LABEL,
      format: CONVERSATION_MARKDOWN_FORMAT,
    },
    { label: CONVERSATION_HTML_LABEL, format: CONVERSATION_HTML_FORMAT },
    { label: CONVERSATION_PDF_LABEL, format: CONVERSATION_PDF_FORMAT },
  ];
}

async function exportProjectConversation(
  threadId: string,
  format: ProjectChatExportFormat,
): Promise<void> {
  if (format === "raw-jsonl") return exportConversationRawJsonl(threadId);
  if (format === "messages-jsonl")
    return exportConversationMessagesJsonl(threadId);
  if (format === "csv") return exportConversationCsv(threadId);
  if (format === CONVERSATION_MARKDOWN_FORMAT)
    return exportConversationMarkdown(threadId);
  if (format === "sharegpt-jsonl") return exportConversationShareGPT(threadId);
  if (format === CONVERSATION_HTML_FORMAT) return exportConversationHtml(threadId);
  if (format === CONVERSATION_PDF_FORMAT) return exportConversationPdf(threadId);
  const unhandled: never = format;
  throw new Error(`Unhandled export format: ${String(unhandled)}`);
}

async function exportProjectChatItem(
  item: SidebarItem,
  format: ProjectChatExportFormat,
): Promise<void> {
  const ids =
    item.type === "single"
      ? [item.id]
      : (await listStoredChatThreads({ pairId: item.id })).map((t) => t.id);
  for (const id of ids) await exportProjectConversation(id, format);
}

async function saveProjectChatItemAsSource(
  item: SidebarItem,
  projectId: string,
): Promise<void> {
  await saveChatItemAsProjectSource(item, projectId);
}

function extractMessageText(content: MessageRecord["content"]): string {
  if (typeof content === "string") {
    return content;
  }
  if (!Array.isArray(content)) {
    return "";
  }
  return content
    .map((part) => {
      if (part.type === "text") {
        return part.text;
      }
      if (part.type === "image") {
        return translate("chatPage.imageSnippet");
      }
      if (part.type === "audio") {
        return translate("chatPage.audioSnippet");
      }
      return "";
    })
    .filter(Boolean)
    .join(" ");
}

function ProjectLanding({
  projectId,
  projectName,
  items,
  newThreadNonce,
  rotateNewThreadNonce,
  dataLoaded,
  runtimeReady,
}: {
  projectId: string;
  projectName: string;
  items: SidebarItem[];
  newThreadNonce: string;
  rotateNewThreadNonce: () => string;
  dataLoaded: boolean;
  // The provider is hoisted above the view switch, so its owner reports reload readiness down.
  runtimeReady: boolean;
}): ReactElement {
  const t = useT();
  const signalReady = useAppShellReadySignal();
  const navigate = useNavigate();
  const active = useChatActive();
  const wasActiveRef = useRef(active);
  const activeThreadId = useChatRuntimeStore((s) => s.activeThreadId);
  // Captured in render: an earlier sibling's mount effect blanks activeThreadId first.
  const [initialActiveThreadId] = useState(
    () => useChatRuntimeStore.getState().activeThreadId,
  );
  const [projectTab, setProjectTab] = useState<"chats" | "sources" | "files" | "settings">(() =>
    hasProjectSourcesPending(projectId) ? "sources" : "chats",
  );
  // Drop the marker once committed: React may replay the initializer above.
  useEffect(() => {
    consumeProjectSourcesPending(projectId);
    return noteProjectLandingMounted(projectId);
  }, [projectId]);
  const [pendingNewThreadId, setPendingNewThreadId] = useState<string | null>(
    null,
  );
  const overviewActive = active && pendingNewThreadId === null;
  useBrowserChatHost(overviewActive, true);
  useStagedFixPrompt(
    useChatArtifactsStore((state) => state.pendingFixPrompt),
    overviewActive,
  );
  const [previews, setPreviews] = useState<
    Record<string, { snippet: string; date: string }>
  >({});
  const reloadReadySent = useRef(false);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const skipRenameBlurRef = useRef(false);
  // Optimistic title until the debounced sidebar refresh lands, so the old name does not flash.
  const [pendingRename, setPendingRename] = useState<{
    id: string;
    title: string;
  } | null>(null);

  const [deletingProject, setDeletingProject] = useState(false);
  const createCustomSection = useSidebarOrganizationStore((s) => s.createCustomSection);
  const fileProjectInSection = useFileProjectInSection();
  const [creatingSection, setCreatingSection] = useState(false);

  /** Always asks: a project workspace is bigger to remove than a chat's sandbox. */
  function openProjectDelete(): void {
    setDeleteFilesOnDelete(false);
    setDeletingProject(true);
  }

  async function commitProjectDelete(): Promise<void> {
    const deleteFiles = deleteFilesOnDelete;
    setDeletingProject(false);
    setDeleteFilesOnDelete(false);
    try {
      await deleteChatProject(projectId, { deleteFiles });
      notifyChatHistoryUpdated();
      useChatRuntimeStore.getState().setActiveProjectId(null);
      applyTemporaryChatDefault();
      navigate({ to: "/chat", search: { new: createThreadNonce() } });
    } catch (err) {
      toast.error(translate("projectsPage.deleteProjectFailed"), {
        description: err instanceof Error ? err.message : undefined,
      });
    }
  }

  useEffect(() => {
    useChatRuntimeStore.getState().setActiveThreadId(null);
    useChatRuntimeStore.getState().setContextUsage(null);
    setPendingNewThreadId(null);
    settleCarriedDraft(projectId, rotateNewThreadNonce());
    setRenamingId(null);
    setPendingRename(null);
  }, [projectId, rotateNewThreadNonce]);

  useEffect(() => {
    if (!pendingRename) return;
    const match = items.find((item) => item.id === pendingRename.id);
    if (match && match.title === pendingRename.title) setPendingRename(null);
  }, [items, pendingRename]);

  const openRename = useCallback((item: SidebarItem) => {
    skipRenameBlurRef.current = false;
    setRenameDraft(item.title);
    setRenamingId(item.id);
  }, []);

  const commitRename = useCallback(
    async (item: SidebarItem) => {
      const trimmed = renameDraft.trim();
      setRenamingId(null);
      if (!trimmed || trimmed === item.title) return;
      setPendingRename({ id: item.id, title: trimmed });
      try {
        await renameChatItem(item, trimmed);
      } catch (err) {
        setPendingRename(null);
        toast.error(translate("projectsPage.renameChatFailed"), {
          description: err instanceof Error ? err.message : undefined,
        });
      }
    },
    [renameDraft],
  );

  const { projects } = useChatProjects();
  const currentProject = useMemo(
    () => projects.find((project) => project.id === projectId),
    [projects, projectId],
  );
  const pinnedChatIds = usePinnedChatsStore((s) => s.pinnedIds);
  const togglePinnedChat = usePinnedChatsStore((s) => s.togglePin);
  const confirmDeleteChats = useChatPreferencesStore(
    (s) => s.confirmDeleteChats,
  );
  const alwaysDeleteChatFiles = useChatPreferencesStore(
    (s) => s.alwaysDeleteChatFiles,
  );
  const pinnedChatIdSet = useMemo(
    () => new Set(pinnedChatIds),
    [pinnedChatIds],
  );
  const [confirmingDelete, setConfirmingDelete] = useState<SidebarItem | null>(
    null,
  );
  const [deleteFilesOnDelete, setDeleteFilesOnDelete] = useState(false);

  const noopView = useCallback(() => {}, []);

  const handleArchive = useCallback(
    async (item: SidebarItem) => {
      try {
        await archiveChatItem(item, activeThreadId ?? undefined, noopView);
      } catch (err) {
        toast.error(translate("projectsPage.archiveChatFailed"), {
          description: err instanceof Error ? err.message : undefined,
        });
      }
    },
    [activeThreadId, noopView],
  );

  const runDelete = useCallback(
    async (item: SidebarItem, deleteFiles: boolean) => {
      try {
        await deleteChatItem(item, activeThreadId ?? undefined, noopView, {
          deleteFiles,
        });
      } catch (err) {
        toast.error(translate("projectsPage.deleteChatFailed"), {
          description: err instanceof Error ? err.message : undefined,
        });
      }
    },
    [activeThreadId, noopView],
  );

  const handleDelete = useCallback(
    (item: SidebarItem) => {
      if (confirmDeleteChats) {
        setDeleteFilesOnDelete(alwaysDeleteChatFiles);
        setConfirmingDelete(item);
        return;
      }
      void runDelete(item, alwaysDeleteChatFiles);
    },
    [confirmDeleteChats, runDelete, alwaysDeleteChatFiles],
  );

  const handleMoveToProject = useCallback(
    async (item: SidebarItem, targetId: string | null) => {
      try {
        await moveChatItemToProject(item, targetId);
      } catch (err) {
        toast.error(translate("chatPage.project.moveChatFailed"), {
          description: err instanceof Error ? err.message : undefined,
        });
      }
    },
    [],
  );

  const handleExport = useCallback(
    async (item: SidebarItem, format: ProjectChatExportFormat) => {
      try {
        await exportProjectChatItem(item, format);
      } catch (error) {
        if (!isDownloadCancelled(error)) toast.error(translate("projectsPage.exportFailed"));
      }
    },
    [],
  );

  const handleSaveAsSource = useCallback(
    async (item: SidebarItem) => {
      try {
        await saveProjectChatItemAsSource(item, projectId);
      } catch {
        toast.error(translate("chatPage.project.saveToSourcesFailed"));
      }
    },
    [projectId],
  );

  // No composer records under this claim, so passing it refuses adoption.
  const NO_SUCH_CLAIM = -1;

  // Every fresh composer shares one pending key; only the claim tells them apart.
  const pendingTargetClaimRef = useRef<{
    nonce: string;
    claim: number;
  } | null>(null);
  useEffect(() => {
    return useChatRuntimeStore.subscribe((state) => {
      const pending =
        state.projectAttachmentTargetByThread[PENDING_CHAT_ATTACHMENT_KEY];
      if (pending === undefined) return;
      // By claim, not value: re-picking the same destination writes the same string under a new claim.
      const claim = readPendingAttachmentTargetClaim();
      const captured = pendingTargetClaimRef.current;
      if (captured?.nonce === newThreadNonce && captured.claim === claim) {
        return;
      }
      pendingTargetClaimRef.current = { nonce: newThreadNonce, claim };
    });
  }, [newThreadNonce]);

  useEffect(() => {
    const resumed = active && !wasActiveRef.current;
    wasActiveRef.current = active;
    if (!active) {
      return;
    }
    if (!activeThreadId) {
      if (resumed && pendingNewThreadId) {
        // Unless deleted meanwhile: nothing else clears this id, so restoring it shows a tombstoned chat.
        if (!isChatThreadDeleted(pendingNewThreadId)) {
          useChatRuntimeStore.getState().setActiveThreadId(pendingNewThreadId);
          return;
        }
      }
      // Leaving a created chat for a new one: rotate the nonce so the runtime switches to a fresh thread.
      if (pendingNewThreadId) {
        rotateNewThreadNonce();
        setPendingNewThreadId(null);
      }
      return;
    }
    if (
      activeThreadId === initialActiveThreadId ||
      activeThreadId === pendingNewThreadId
    ) {
      return;
    }
    // Hand off the attach choice now: this swap unmounts the bar holding it. Only this composer's
    // own claim, or a later send would consume another composer's pick.
    const captured = pendingTargetClaimRef.current;
    useChatRuntimeStore
      .getState()
      .adoptPendingProjectAttachmentTarget(
        activeThreadId,
        captured?.nonce === newThreadNonce ? captured.claim : NO_SUCH_CLAIM,
      );
    setPendingNewThreadId(activeThreadId);
  }, [
    active,
    activeThreadId,
    initialActiveThreadId,
    pendingNewThreadId,
    newThreadNonce,
    rotateNewThreadNonce,
  ]);

  useEffect(() => {
    let cancelled = false;

    async function loadPreviews(): Promise<void> {
      const entries = await Promise.all(
        items.map(async (item) => {
          if (item.type !== "single") {
            return [
              item.id,
              {
                snippet: translate("settings.chat.menu.compareChat"),
                date: formatProjectChatDate(item.createdAt),
              },
            ] as const;
          }
          const messages = await listStoredChatMessages(item.id).catch(
            () => [],
          );
          const firstUserMessage =
            messages.find((message) => message.role === "user") ?? messages[0];
          return [
            item.id,
            {
              snippet: firstUserMessage
                ? extractMessageText(firstUserMessage.content) ||
                  attachmentsSample(firstUserMessage.attachments)
                : "",
              date: formatProjectChatDate(item.createdAt),
            },
          ] as const;
        }),
      );
      if (!cancelled) {
        setPreviews(Object.fromEntries(entries));
      }
    }

    void loadPreviews();
    return () => {
      cancelled = true;
    };
  }, [items]);

  useEffect(() => {
    const previewsReady = items.every((item) => previews[item.id] !== undefined);
    if (
      !dataLoaded ||
      !runtimeReady ||
      !previewsReady ||
      reloadReadySent.current
    ) {
      return;
    }
    reloadReadySent.current = true;
    signalReady();
  }, [dataLoaded, items, previews, runtimeReady, signalReady]);

  return (
    <>
      {pendingNewThreadId ? (
        <SingleContent threadId={pendingNewThreadId} />
      ) : (
        <div
          ref={syncThreadScroll}
          data-wallpaper-reading-surface=""
          data-header-fade-scroller=""
          className="relative flex min-h-0 min-w-0 flex-1 basis-0 overflow-y-auto px-5"
          style={
            {
              ["--thread-max-width" as string]: "var(--custom-chat-max-width, 48rem)",
              ["--thread-content-max-width" as string]: "var(--custom-chat-max-width, 46rem)",
            } as CSSProperties
          }
        >
          <div className="mx-auto flex w-full max-w-[var(--custom-chat-max-width,calc(44rem*var(--ui-space-scale,1)))] flex-col self-start pt-[calc(120px*var(--ui-space-scale,1))] pb-20">
            <div className="mb-12 flex items-center gap-4">
              <span className="flex size-13 shrink-0 items-center justify-center rounded-lg bg-muted text-foreground/80">
                <HugeiconsIcon
                  icon={Folder02Icon}
                  strokeWidth={1.75}
                  className="size-6.5"
                />
              </span>
              <div className="flex min-w-0 flex-1 flex-col items-start gap-0.5">
                <h1 className="max-w-full truncate font-sans text-ui-30 font-medium leading-tight tracking-normal text-foreground">
                  {projectName}
                </h1>
                {currentProject && (
                  <div className="-ml-2.5 flex max-w-full min-w-0">
                    <ProjectFolderChip
                      project={currentProject}
                      onChange={() => openProjectSettings(projectId, true)}
                    />
                  </div>
                )}
              </div>
              <NonModalDropdownMenu
                side="bottom"
                align="end"
                sideOffset={6}
                className="unsloth-plus-menu menu-flat-destructive w-52"
                trigger={(triggerRef) => (
                  <button
                    ref={triggerRef}
                    type="button"
                    aria-label={t("projectsPage.projectOptions")}
                    className="inline-flex size-9 shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring data-[state=open]:bg-muted data-[state=open]:text-foreground"
                  >
                    <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={1.75} className="size-5" />
                  </button>
                )}
              >
                <ProjectMenuItems
                  project={{ id: projectId, name: projectName }}
                  chatCount={items.length}
                  onEdit={() => openProjectSettings(projectId)}
                  onDelete={() => openProjectDelete()}
                  onNewSection={() => setCreatingSection(true)}
                  subClassName="unsloth-plus-menu"
                />
              </NonModalDropdownMenu>
            </div>

            <ProjectComposer
              disabled={Boolean(pendingNewThreadId)}
              placeholder={t("chatPage.project.newChatIn", { name: projectName })}
            />

            <div className="mt-9 flex flex-wrap items-center gap-2 max-sm:gap-1">
              <button
                type="button"
                onClick={() => setProjectTab("chats")}
                data-active={projectTab === "chats"}
                className="h-10 rounded-full px-5 max-sm:px-4 text-ui-14 font-semibold transition-colors data-[active=true]:bg-muted data-[active=true]:text-foreground data-[active=false]:text-muted-foreground data-[active=false]:hover:bg-nav-surface-hover"
              >
                {t("chatPage.project.chats")}
              </button>
              <button
                type="button"
                onClick={() => setProjectTab("sources")}
                data-active={projectTab === "sources"}
                className="h-10 rounded-full px-5 max-sm:px-4 text-ui-14 font-semibold transition-colors data-[active=true]:bg-muted data-[active=true]:text-foreground data-[active=false]:text-muted-foreground data-[active=false]:hover:bg-nav-surface-hover"
              >
                {t("chatPage.project.sources")}
              </button>
              <button
                type="button"
                onClick={() => setProjectTab("files")}
                data-active={projectTab === "files"}
                className="h-10 rounded-full px-5 max-sm:px-4 text-ui-14 font-semibold transition-colors data-[active=true]:bg-muted data-[active=true]:text-foreground data-[active=false]:text-muted-foreground data-[active=false]:hover:bg-nav-surface-hover"
              >
                {t("chatPage.project.files")}
              </button>
              <button
                type="button"
                onClick={() => setProjectTab("settings")}
                data-active={projectTab === "settings"}
                className="h-10 rounded-full px-5 max-sm:px-4 text-ui-14 font-semibold transition-colors data-[active=true]:bg-muted data-[active=true]:text-foreground data-[active=false]:text-muted-foreground data-[active=false]:hover:bg-nav-surface-hover"
              >
                {t("shell.navigation.settings")}
              </button>
            </div>

            {projectTab === "sources" ? (
              <Suspense
                fallback={
                  <div className="mt-8 rounded-2xl bg-muted px-6 py-10 dark:bg-muted/30 text-center text-sm text-muted-foreground">
                    {t("chatPage.project.loadingSources")}
                  </div>
                }
              >
                <ProjectSourcesPanel projectId={projectId} />
              </Suspense>
            ) : projectTab === "files" ? (
              <Suspense
                fallback={
                  <div className="mt-8 rounded-2xl bg-muted px-6 py-10 dark:bg-muted/30 text-center text-sm text-muted-foreground">
                    {t("chatPage.project.loadingFiles")}
                  </div>
                }
              >
                <ProjectFilesPanel
                  key={`${currentProject?.workingFolder ?? ""}|${currentProject?.workingFolderStatus ?? ""}`}
                  projectId={projectId}
                />
              </Suspense>
            ) : projectTab === "settings" ? (
              <Suspense
                fallback={
                  <div className="mt-8 flex justify-center rounded-2xl bg-muted/30 px-6 py-10">
                    <Spinner className="size-4" />
                  </div>
                }
              >
                {currentProject && (
                  <ProjectSettingsPanel
                    project={currentProject}
                    className="mt-8 pb-16"
                    onDelete={openProjectDelete}
                  />
                )}
              </Suspense>
            ) : (
              <div className="mt-8 flex flex-col gap-1">
                {items.map((item) => {
                  const preview = previews[item.id];
                  const displayTitle =
                    pendingRename?.id === item.id
                      ? pendingRename.title
                      : item.title;
                  if (renamingId === item.id) {
                    return (
                      <div
                        key={`${item.type}:${item.id}`}
                        className="flex min-h-[calc(58px*var(--ui-space-scale,1))] w-full items-center rounded-md px-4 py-2"
                      >
                        <div className="min-w-0 flex-1">
                          <input
                            autoFocus
                            value={renameDraft}
                            onChange={(event) =>
                              setRenameDraft(event.target.value)
                            }
                            onKeyDown={(event) => {
                              // Ignore keydowns mid-IME-composition, Escape included.
                              if (
                                event.nativeEvent.isComposing ||
                                event.keyCode === 229
                              )
                                return;
                              if (event.key === "Enter") {
                                event.preventDefault();
                                skipRenameBlurRef.current = true;
                                void commitRename(item);
                              } else if (event.key === "Escape") {
                                event.preventDefault();
                                skipRenameBlurRef.current = true;
                                setRenamingId(null);
                              }
                            }}
                            onBlur={() => {
                              if (skipRenameBlurRef.current) {
                                skipRenameBlurRef.current = false;
                                return;
                              }
                              void commitRename(item);
                            }}
                            onFocus={(event) => event.currentTarget.select()}
                            maxLength={120}
                            aria-label={t("projectsPage.renameChat")}
                            className="w-full border-0 bg-transparent text-ui-15 leading-5 text-foreground outline-none"
                          />
                        </div>
                      </div>
                    );
                  }
                  return (
                    <div
                      key={`${item.type}:${item.id}`}
                      className="group relative flex min-h-[calc(58px*var(--ui-space-scale,1))] w-full items-center rounded-md transition-colors hover:bg-nav-surface-hover has-[[data-state=open]]:bg-nav-surface-hover has-[[data-state=open]]:[--row-date-opacity:0]"
                    >
                      <button
                        type="button"
                        onClick={() => {
                          navigate({
                            to: "/chat",
                            search:
                              item.type === "single"
                                ? { thread: item.id, project: projectId }
                                : { compare: item.id, project: projectId },
                          });
                        }}
                        className="flex min-h-[calc(58px*var(--ui-space-scale,1))] min-w-0 flex-1 items-center gap-4 rounded-md px-4 py-2 text-left"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-ui-15 leading-5 text-foreground">
                            {displayTitle}
                          </div>
                        </div>
                        <span className="shrink-0 text-ui-14 text-muted-foreground opacity-[var(--row-date-opacity,1)] transition-opacity max-md:opacity-0 pointer-coarse:opacity-0 group-hover:opacity-0">
                          {preview?.date ??
                            formatProjectChatDate(item.createdAt)}
                        </span>
                      </button>
                      <NonModalDropdownMenu
                        side="bottom"
                        align="end"
                        sideOffset={4}
                        className="unsloth-plus-menu menu-flat-destructive w-56"
                        trigger={(triggerRef) => (
                          <button
                            ref={triggerRef}
                            type="button"
                            onClick={(event) => event.stopPropagation()}
                            aria-label={t("projectsPage.chatOptions")}
                            className="absolute right-3 top-1/2 inline-flex size-8 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full text-muted-foreground outline-none transition-opacity hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] md:pointer-fine:opacity-0 md:pointer-fine:pointer-events-none focus-visible:opacity-100 focus-visible:pointer-events-auto group-hover:opacity-100 group-hover:pointer-events-auto data-[state=open]:opacity-100 data-[state=open]:pointer-events-auto"
                          >
                            <HugeiconsIcon
                              icon={MoreVerticalIcon}
                              strokeWidth={1.75}
                              className="size-icon"
                            />
                          </button>
                        )}
                      >
                        <DropdownMenuItem onSelect={() => openRename(item)}>
                          <HugeiconsIcon
                            icon={Edit03Icon}
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                          <span>{t("common.rename")}</span>
                        </DropdownMenuItem>
                        <DropdownMenuItem
                          onSelect={() => togglePinnedChat(item.id)}
                        >
                          <HugeiconsIcon
                            icon={
                              pinnedChatIdSet.has(item.id)
                                ? PinOffIcon
                                : PinIcon
                            }
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                          <span>
                            {pinnedChatIdSet.has(item.id)
                              ? t("projectsPage.unpinChat")
                              : t("projectsPage.pinChat")}
                          </span>
                        </DropdownMenuItem>
                        <DropdownMenuSub>
                          <DropdownMenuSubTrigger>
                            <HugeiconsIcon
                              icon={FolderExportIcon}
                              strokeWidth={1.75}
                              className="size-icon"
                            />
                            <span>{t("chatPage.project.moveToProject")}</span>
                          </DropdownMenuSubTrigger>
                          <DropdownMenuSubContent className="unsloth-plus-menu w-52">
                            <DropdownMenuItem
                              disabled={item.projectId !== projectId}
                              onSelect={() =>
                                void handleMoveToProject(item, null)
                              }
                            >
                              <span>{t("projectsPage.recents")}</span>
                            </DropdownMenuItem>
                            {projects.map((p) => (
                              <DropdownMenuItem
                                key={p.id}
                                disabled={item.projectId === p.id}
                                onSelect={() =>
                                  void handleMoveToProject(item, p.id)
                                }
                              >
                                <HugeiconsIcon
                                  icon={ProjectIcon}
                                  strokeWidth={1.75}
                                  className="size-icon"
                                />
                                <span className="truncate">{p.name}</span>
                              </DropdownMenuItem>
                            ))}
                          </DropdownMenuSubContent>
                        </DropdownMenuSub>
                        <DropdownMenuSub>
                          <DropdownMenuSubTrigger>
                            <HugeiconsIcon
                              icon={Download01Icon}
                              strokeWidth={1.75}
                              className="size-icon"
                            />
                            <span>{t("common.export")}</span>
                          </DropdownMenuSubTrigger>
                          <DropdownMenuSubContent className="unsloth-plus-menu w-52">
                            <ExportFormatItems
                              options={projectChatExportOptions(t).map(
                                ({ label, format }) => ({ key: format, label }),
                              )}
                              onSelect={(format) =>
                                void handleExport(item, format)
                              }
                              subContentClassName="unsloth-plus-menu w-48"
                            />
                          </DropdownMenuSubContent>
                        </DropdownMenuSub>
                        <DropdownMenuItem
                          onSelect={() => void handleSaveAsSource(item)}
                        >
                          <HugeiconsIcon
                            icon={FolderAttachmentIcon}
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                          <span>{t("chatPage.project.projectSources")}</span>
                        </DropdownMenuItem>
                        <DropdownMenuSeparator />
                        <DropdownMenuItem
                          onSelect={() => void handleArchive(item)}
                        >
                          <HugeiconsIcon
                            icon={ArchiveIcon}
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                          <span>{t("projectsPage.archive")}</span>
                        </DropdownMenuItem>
                        <DropdownMenuItem
                          variant="destructive"
                          onSelect={() => handleDelete(item)}
                        >
                          <HugeiconsIcon
                            icon={TrashIcon}
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                          <span>{t("common.delete")}</span>
                        </DropdownMenuItem>
                      </NonModalDropdownMenu>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}
      <AlertDialog
        open={active && confirmingDelete !== null}
        onOpenChange={(open) => {
          if (!open) setConfirmingDelete(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("projectsPage.deleteChat")}</AlertDialogTitle>
            <AlertDialogDescription>
              {t("chatPage.project.deleteChatDescription", { name: confirmingDelete?.title })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <DeleteChatFilesSwitch
            id="chat-landing-delete-files"
            checked={deleteFilesOnDelete}
            onCheckedChange={setDeleteFilesOnDelete}
          />
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                const target = confirmingDelete;
                const deleteFiles = deleteFilesOnDelete;
                setConfirmingDelete(null);
                if (target) void runDelete(target, deleteFiles);
              }}
            >
              {t("common.delete")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <SectionNameDialog
        open={active && creatingSection}
        mode="create"
        onOpenChange={(open) => !open && setCreatingSection(false)}
        onSubmit={(name) => {
          const sectionId = createCustomSection(name);
          if (sectionId) {
            fileProjectInSection({ id: projectId, name: projectName }, sectionId, normalizeSectionName(name));
          }
        }}
      />
      <AlertDialog
        open={active && deletingProject}
        onOpenChange={(open) => {
          if (!open) setDeletingProject(false);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("projectsPage.deleteProject")}</AlertDialogTitle>
            <AlertDialogDescription>
              {t("chatPage.project.deleteProjectDescription", { name: projectName })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <DeleteChatFilesSwitch
            id="chat-landing-delete-project-files"
            checked={deleteFilesOnDelete}
            onCheckedChange={setDeleteFilesOnDelete}
            description={
              currentProject?.rootPath ??
              t("projectsPage.deleteProjectFiles")
            }
          />
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={() => void commitProjectDelete()}>
              {deleteFilesOnDelete ? t("projectsPage.deleteAll") : t("common.delete")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}

/** The Engram table the load will ask for, so a staged download fetches it instead of the quant's own. */
function stagedEngramPrecision(selection: SelectedModelInput): string | null {
  if (!selection.ggufVariant) return null;
  const config =
    selection.config ?? resolveInitialConfig(selection.id, selection.ggufVariant).config;
  // A managed engine never reads the table, so staging it would download it for nothing.
  if (ggufOnManagedEngine(true, config.engine)) return null;
  return config.engramPrecision ?? null;
}

// Bounds the readiness probe: an unreachable Hub leaves the switch to the load, which bounds its own reads.
const ENGRAM_READINESS_TIMEOUT_MS = 15_000;

/** Whether the pick asks for a standalone Engram table that is not downloaded yet. */
async function engramSwitchNeedsDownload(selection: SelectedModelInput): Promise<boolean> {
  const precision = stagedEngramPrecision(selection);
  if (!engramSwitchCandidate(selection, precision)) {
    return false;
  }
  try {
    const listing = await listGgufVariants(selection.id, hfApiToken(getHfToken()), {
      signal: AbortSignal.timeout(ENGRAM_READINESS_TIMEOUT_MS),
    });
    const variant = listing.variants.find(
      (v) => v.quant.toLowerCase() === (selection.ggufVariant ?? "").toLowerCase(),
    );
    return engramTableNeedsDownload(selection, precision, variant);
  } catch {
    return false;
  }
}

type PendingHubAutoLoad = {
  selection: SelectedModelInput;
  contextKey: string;
  originCheckpoint: string;
  originGgufVariant: string | null;
  intent: number;
};

const ContextPanel = lazy(() =>
  import("@/components/assistant-ui/context-report").then((module) => ({
    default: module.ContextPanel,
  })),
);

// Voice off lets go of the listening models; the speech detector and decision model have no idle unload.
function releaseVoiceModels(): void {
  void unloadSttModel().catch(() => {});
  void unloadVadModel();
  void unloadTurnModel();
  const store = useChatRuntimeStore.getState();
  store.setVadSlotLoaded(false);
  store.setSttSlotLoaded(false);
  store.setSttSlotDownload(null);
  void releaseVoiceDecision();
}

// `search` comes from RootLayout so ChatPage stays mounted off-route; `active` is false there.
/** The switch of a connected model: the user's answer, else what the server's template does by itself. */
function connectionPreserveThinking(
  provider: ExternalProviderConfig | null | undefined,
  modelId: string | null | undefined,
) {
  const supported = providerSupportsPreserveThinking(provider?.providerType);
  return {
    supportsPreserveThinking: supported,
    preserveThinking: resolvePreserveThinkingOnLoad({
      supports_preserve_thinking: supported,
      preserve_thinking_default: resolveModelCatalogEntry(
        provider?.providerType,
        modelId,
        provider ?? undefined,
      )?.preserveThinking,
    }),
  };
}

export function ChatPage({
  search,
  active,
}: { search: ChatSearch; active: boolean }): ReactElement {
  const t = useT();
  const [contextMeterHost, setContextMeterHost] = useState<HTMLDivElement | null>(null);
  const showContextWindowUsage = useChatPreferencesStore(
    (s) => s.showContextWindowUsage,
  );
  const navigate = useNavigate();

  // Mobile only; elsewhere it is a browser tab.
  const [editorPreviewOpen, setEditorPreviewOpen] = useState(false);
  const closeEditorPreview = useCallback(() => setEditorPreviewOpen(false), []);
  const settingsOpen = useChatRuntimeStore((s) => s.settingsPanelOpen);
  const setSettingsOpen = useChatRuntimeStore((s) => s.setSettingsPanelOpen);
  const isCompactLayout = useIsCompact();
  // The header's cast button: opens the run settings on the Characters section, or closes them.
  const toggleCastPanel = () => {
    if (settingsOpen) {
      setSettingsOpen(false);
      return;
    }
    useResearchRunStore.getState().closePanel();
    requestCastReveal();
    setSettingsOpen(true);
  };
  const incognito = useChatRuntimeStore((s) => s.incognito);
  const setIncognito = useChatRuntimeStore((s) => s.setIncognito);
  const toggleIncognito = useCallback(() => {
    const store = useChatRuntimeStore.getState();
    const wasIncognito = store.incognito;
    store.setIncognito(!store.incognito);
    // On an empty scratch chat flip in place: navigating would remount the thread. Otherwise start a
    // clean chat so the temporary session cannot inherit or leave a persisted thread.
    const onEmptyScratchChat =
      !search.thread &&
      !search.compare &&
      !search.project &&
      store.activeThreadId == null;
    if (wasIncognito) {
      requestTemporaryPromptQueueStop();
    }
    if (onEmptyScratchChat) return;
    store.setActiveThreadId(null);
    store.setActiveProjectId(null);
    navigate({ to: "/chat", search: { new: crypto.randomUUID() } });
  }, [navigate, search]);
  const hydratePersistedSettings = useChatRuntimeStore(
    (s) => s.hydratePersistedSettings,
  );
  const settingsHydrated = useChatRuntimeStore((s) => s.settingsHydrated);
  const externalProviders = useExternalProvidersStore((s) => s.providers);
  const chatModelRequest = useExternalProvidersStore((s) => s.chatModelRequest);
  const connectionsEnabled = useExternalProvidersStore(
    (s) => s.connectionsEnabled,
  );
  const setExternalProviders = useExternalProvidersStore((s) => s.setProviders);
  const externalProvidersForChat = connectionsEnabled ? externalProviders : [];

  useEffect(() => {
    void hydratePersistedSettings();
  }, [hydratePersistedSettings]);

  useEffect(() => {
    // Off-route ChatPage stays mounted; toast+navigate would yank the user back to chat.
    if (!active) return;
    const threadId = search.thread;
    if (!threadId) return;

    let canceled = false;
    void getStoredChatThread(threadId)
      .then((thread) => {
        if (canceled || thread) return;
        useChatRuntimeStore.getState().setActiveThreadId(null);
        applyTemporaryChatDefault();
        toast.info(translate("chatPage.toast.chatNotFound"), {
          description: translate("chatPage.toast.chatNotFoundDescription"),
        });
        navigate({
          to: "/chat",
          search: search.project
            ? { project: search.project }
            : { new: crypto.randomUUID() },
          replace: true,
        });
      })
      .catch(() => {
        if (useChatRuntimeStore.getState().activeThreadId === threadId) {
          useChatRuntimeStore.getState().setActiveThreadId(null);
        }
      });

    return () => {
      canceled = true;
    };
  }, [active, navigate, search.thread]);

  const [modelSelectorOpen, setModelSelectorOpen] = useState(false);
  const [projectPickerOpen, setProjectPickerOpen] = useState(false);
  const [modelSelectorLocked, setModelSelectorLocked] = useState(false);
  const modelConfigRequest = useModelConfigHandoffStore((state) =>
    modelConfigHandoffForDestination(state.request, {
      active,
      newChatId: search.new,
      threadId: search.thread,
      compareId: search.compare,
      projectId: search.project,
    }),
  );
  // Held until the picker closes: a composer mounting meanwhile (first visit, or a new chat's
  // dock-to-centre remount) would otherwise steal focus or drop the settings.
  const [ownedConfigRequest, setOwnedConfigRequest] =
    useState<typeof modelConfigRequest>(null);
  const handoffOwnsPicker = ownedConfigRequest !== null;
  const latestConfigRequestRef = useRef(modelConfigRequest);
  latestConfigRequestRef.current = modelConfigRequest;
  const handleModelConfigRequestAdopted = useCallback(
    (requestId: string) => {
      const request = latestConfigRequestRef.current;
      setOwnedConfigRequest((owned) =>
        request?.requestId === requestId ? request : owned,
      );
      setSettingsOpen(false);
      setModelSelectorLocked(false);
      setModelSelectorOpen(true);
      clearModelConfigHandoff(requestId);
    },
    [setSettingsOpen],
  );
  // During render, so the composer is focusable again in the commit that closes the picker.
  if (handoffOwnsPicker && !modelSelectorOpen) setOwnedConfigRequest(null);
  const viewBeforeCompareRef = useRef<ChatSearch | null>(null);
  // Fallback for compare opened from a path that does not set viewBeforeCompareRef.
  const lastNonCompareViewRef = useRef<ChatSearch | null>(null);
  useEffect(() => {
    if (!search.compare) {
      lastNonCompareViewRef.current = { ...search };
    }
  }, [search]);
  const inferenceCheckpoint = useChatRuntimeStore(
    (state) => state.params.checkpoint,
  );
  const activeGgufVariant = useChatRuntimeStore(
    (state) => state.activeGgufVariant,
  );
  const residentCheckpoint = useChatRuntimeStore(
    (state) => state.residentCheckpoint,
  );
  const loadedModels = useChatRuntimeStore((state) => state.loadedModels);
  const loadedContextLength = useChatRuntimeStore(
    (state) => state.loadedContextLength,
  );
  const nativeContextLength = useChatRuntimeStore(
    (state) => state.nativeContextLength,
  );
  const contextUsage = useChatRuntimeStore((state) => state.contextUsage);
  const contextBreakdown = useContextReportStore((state) => state.breakdown);
  const contextBreakdownKey = useContextReportStore((state) => state.breakdownKey);
  const breakdownScope = useChatRuntimeStore(contextBreakdownScope);
  const loadedEngine = useChatRuntimeStore((state) => state.loadedEngine);
  const usageRows = useMemo(
    () =>
      contextUsageRows(
        contextUsage,
        isExternalModelId(contextUsage?.modelId) || loadedEngine !== "auto",
      ),
    [contextUsage, loadedEngine],
  );
  const loadedIsGguf = useChatRuntimeStore((state) => state.loadedIsGguf);
  const loadedContextUnboundedWhenBatched = useChatRuntimeStore(
    (state) => state.loadedContextUnboundedWhenBatched,
  );
  const loadedParallelSlots = useChatRuntimeStore(
    (state) => state.loadedParallelSlots,
  );
  const loadedContextBudget = useChatRuntimeStore(
    (state) => state.loadedContextBudget,
  );
  const loadedContextEnforced = useChatRuntimeStore(
    (state) => state.loadedContextEnforced,
  );
  const platformDeviceType = usePlatformStore((state) => state.deviceType);
  const platformChatOnlyReason = usePlatformStore(
    (state) => state.chatOnlyReason,
  );
  const platformMlxInference = usePlatformStore((state) => state.mlxInference);
  const modelsFromStore = useChatRuntimeStore((state) => state.models);
  const lorasFromStore = useChatRuntimeStore((state) => state.loras);
  const modelsError = useChatRuntimeStore((state) => state.modelsError);
  const failedModelLoad = useChatRuntimeStore((state) => state.failedModelLoad);
  const modelLoading = useChatRuntimeStore((state) => state.modelLoading);
  const clearCheckpoint = useChatRuntimeStore((state) => state.clearCheckpoint);
  const activeThreadId = useChatRuntimeStore((state) => state.activeThreadId);
  const [compactionSnapshot, setCompactionSnapshot] = useState<{
    threadId: string;
    count: number;
  } | null>(null);
  const handleCompactionCountChange = useCallback(
    (threadId: string, count: number) => {
      setCompactionSnapshot((current) =>
        current?.threadId === threadId && current.count === count
          ? current
          : { threadId, count },
      );
    },
    [],
  );
  const compactionCount =
    compactionSnapshot?.threadId === activeThreadId
      ? compactionSnapshot.count
      : 0;
  const latestResearchRunId = useResearchRunStore((state) =>
    activeThreadId ? state.latestRunByThreadId[activeThreadId] : undefined,
  );
  // Status, not the run: a run selector here re-rendered the page on every research delta.
  const latestResearchRunStatus = useResearchRunStore((state) =>
    latestResearchRunId
      ? state.sessions[latestResearchRunId]?.run.status
      : undefined,
  );
  const openResearchPanel = useResearchRunStore((state) => state.openPanel);
  const openResearchRunId = useResearchRunStore((state) => state.openRunId);
  const closeResearchPanel = useResearchRunStore((state) => state.closePanel);
  const researchTabId = useSurfaceTabId(
    latestResearchRunId ? { surface: "research", runId: latestResearchRunId } : null,
  );
  const researchTabShown = useBrowserStore(
    (state) => researchTabId !== null && state.open && state.activeTabId === researchTabId,
  );
  const [currentProjectId, setCurrentProjectId] = useState<string | null>(
    search.project ?? null,
  );
  const {
    projects,
    isLoading: projectsLoading,
    loadFailed: projectsLoadFailed,
  } = useChatProjects();
  const currentProject = currentProjectId
    ? (projects.find((project) => project.id === currentProjectId) ?? null)
    : null;
  const { items: currentProjectItems, loaded: currentProjectItemsLoaded } =
    useChatSidebarItems({
      projectId: currentProjectId ?? "__no_project_selected__",
      enabled: Boolean(currentProjectId),
    });
  const currentChatTitle = activeThreadId
    ? currentProjectItems.find((item) => item.id === activeThreadId)?.title
    : undefined;
  const openProjectLanding = useCallback(
    (projectId: string) => {
      useChatRuntimeStore.getState().setActiveThreadId(null);
      useChatRuntimeStore.getState().setActiveProjectId(projectId);
      navigate({ to: "/chat", search: { project: projectId } });
    },
    [navigate],
  );

  const handleDesktopNewChat = useCallback(() => {
    const runtime = useChatRuntimeStore.getState();
    runtime.setActiveThreadId(null);
    runtime.setActiveProjectId(currentProjectId);
    runtime.setIncognito(!currentProjectId && newChatsStartTemporary());
    navigate({
      to: "/chat",
      search: currentProjectId
        ? { project: currentProjectId }
        : { new: crypto.randomUUID() },
    });
  }, [currentProjectId, navigate]);
  const openProjectsList = useCallback(() => {
    navigate({ to: "/projects" });
  }, [navigate]);
  const persistedActiveThreadId = isAssistantLocalThreadId(activeThreadId)
    ? null
    : activeThreadId;
  // ?new=<nonce> lacks a URL thread; wait for ThreadNewChatSwitch to clear stale activeThreadId.
  const newChatBlankedRef = useRef<string | null>(null);
  if (
    search.new &&
    (activeThreadId === null || isAssistantLocalThreadId(activeThreadId))
  ) {
    newChatBlankedRef.current = search.new;
  }
  const newChatThreadId =
    search.new && newChatBlankedRef.current === search.new
      ? persistedActiveThreadId
      : null;
  // leaving Chat clears activeThreadId and restores it later, so the shown thread id is latched.
  const newChatIdentityBlankedRef = useRef<string | null>(null);
  if (search.new && activeThreadId === null) {
    newChatIdentityBlankedRef.current = search.new;
  }
  // re-latch after every blank: a nonce whose chat was deleted while hidden comes back on a fresh thread.
  const newChatRef = useRef<{ nonce: string; threadId: string } | null>(null);
  if (search.new && activeThreadId && newChatIdentityBlankedRef.current === search.new) {
    newChatRef.current = { nonce: search.new, threadId: activeThreadId };
    newChatIdentityBlankedRef.current = null;
  }
  const modelOperationInProgress = useChatRuntimeStore(
    (state) => state.modelLoading,
  );
  const {
    refresh,
    cancelLoadingForReplacement,
    invalidatePendingModelSelection,
    discardExternalReplacement,
    restoreConfigForExternalReplacement,

    isModelSelectionIntentCurrent,
    readModelLoadEpochs,
    selectModel,
    loadNpuModel,
    ejectModel,
    ejectAllModels,
    cancelLoading,
    loadingModel,
    loadProgress,
    loadToastDismissed,
  } = useChatModelRuntime();
  const voiceMode = useChatRuntimeStore((s) => s.voiceMode);
  const selectedVoiceModelId = useChatRuntimeStore(
    (s) => s.selectedVoiceModelId,
  );
  const selectedVoiceVariant = useChatRuntimeStore((s) => s.selectedVoiceVariant);
  const pickedVoice = voiceRef(selectedVoiceModelId, selectedVoiceVariant);
  const [voiceSlot] = useState(() =>
    createVoiceSlotOwner({
      api: loadVoiceMode,
      pickedVoice: () => {
        const s = useChatRuntimeStore.getState();
        return voiceRef(s.selectedVoiceModelId, s.selectedVoiceVariant);
      },
      pickVoice: (id) => useChatRuntimeStore.getState().setSelectedVoiceModelId(id),
      hasChatModel: () => Boolean(useChatRuntimeStore.getState().params.checkpoint),
      chatModelVoice: {
        is: isChatModelVoice,
        fallback: VOICE_DEFAULT_TTS_MODEL,
        busy: () => {
          const s = useChatRuntimeStore.getState();
          return !s.params.checkpoint || s.modelLoading;
        },
        cannotSpeak: () =>
          toast.info(translate(chatModelCannotSpeakKey(useChatRuntimeStore.getState().params.checkpoint))),
      },
      voiceOff: () => useChatRuntimeStore.getState().voiceMode !== "active",
      setLoaded: (loaded) =>
        useChatRuntimeStore.getState().setVoiceSlotLoaded(loaded),
      setLoading: (loading) =>
        useChatRuntimeStore.getState().setVoiceSlotLoading(loading),
      onError: (error) =>
        toast.error(translate("voiceControls.loadFailed"), {
          description: error instanceof Error ? error.message : undefined,
        }),
    }),
  );

  useEffect(() => {
    const register = useChatRuntimeStore.getState().setEnsureVoiceSlotLoaded;
    register(voiceSlot.ensure);
    return () => register(null);
  }, [voiceSlot]);

  const hasChatCheckpoint = useChatRuntimeStore((s) => Boolean(s.params.checkpoint));
  const voiceFollowsChat = useChatRuntimeStore((s) =>
    isChatModelVoice(s.selectedVoiceModelId) ? `${s.params.checkpoint}|${s.modelLoading}` : "",
  );
  useEffect(() => {
    if (voiceMode !== "active" || !hasChatCheckpoint) return;
    if (voiceSlot.loadedId !== pickedVoice) {
      useChatRuntimeStore.getState().setVoiceSlotLoaded(false);
    }
    void voiceSlot.ensureAfterPending();
  }, [voiceMode, pickedVoice, hasChatCheckpoint, voiceFollowsChat, voiceSlot]);

  const prevVoiceModeRef = useRef(voiceMode);

  useEffect(() => {
    const was = prevVoiceModeRef.current;
    prevVoiceModeRef.current = voiceMode;
    if (voiceMode !== "off") return;
    voiceSlot.unloadOwn();
    if (was !== "off") releaseVoiceModels();
  }, [voiceMode, voiceSlot]);

  // Off the chat route a running voice pauses and resumes on return, unless the user paused it.
  const pausedOffRouteRef = useRef(false);
  useEffect(() => {
    const mode = getVoiceMode();
    if (mode === "configuring") {
      if (!active) requestVoiceToggle();
      return;
    }
    if (mode !== "active") {
      pausedOffRouteRef.current = false;
      return;
    }
    const paused = useChatRuntimeStore.getState().voicePaused;
    if (!active && !paused) {
      pausedOffRouteRef.current = true;
      requestVoicePauseToggle();
    } else if (active && pausedOffRouteRef.current) {
      pausedOffRouteRef.current = false;
      if (paused) requestVoicePauseToggle();
    }
  }, [active]);

  useEffect(() => {
    voiceSlot.open();
    return () => {
      voiceSlot.close();
      if (prevVoiceModeRef.current !== "off") {
        releaseVoiceModels();
        endVoiceOnSignOut();
        useChatRuntimeStore.getState().setVoiceMode("off");
      }
    };
  }, [voiceSlot]);

  const prevConnectionsEnabledRef = useRef(connectionsEnabled);
  useEffect(() => {
    const turnedOff = prevConnectionsEnabledRef.current && !connectionsEnabled;
    if (!connectionsEnabled && isExternalModelId(inferenceCheckpoint)) {
      clearCheckpoint();
      if (turnedOff) {
        toast.info(translate("chatPage.toast.connectionsDisabled"), {
          description: translate("chatPage.toast.connectionsDisabledDescription"),
        });
      }
    }
    prevConnectionsEnabledRef.current = connectionsEnabled;
  }, [
    clearCheckpoint,
    connectionsEnabled,
    inferenceCheckpoint,
  ]);
  const pendingNativeModelIntent = useNativeIntentStore(
    (state) => state.pendingModelIntent,
  );
  const nativePathLeasesSupported = useNativePathLeasesSupported();
  const refreshRef = useRef(refresh);
  const selectModelRef = useRef(selectModel);

  useEffect(() => {
    refreshRef.current = refresh;
    selectModelRef.current = selectModel;
  }, [refresh, selectModel]);
  const rememberedConfigFor = useCallback(
    (selection: {
      id: string;
      ggufVariant?: string | null;
      source?: string;
    }) => {
      if (selection.source === "external") return null;
      const resolved = resolveResidentInitialConfig(
        selection.id,
        selection.ggufVariant,
      );
      return resolved.remembered ? resolved.config : null;
    },
    [],
  );
  const isExternalModel = useMemo(
    () => isExternalModelId(inferenceCheckpoint),
    [inferenceCheckpoint],
  );
  const contextWindowKnown = hasKnownContextWindow({
    loadedContextLength,
    modelLoading,
    isExternalModel,
    residentCheckpoint,
  });
  const {
    checkpoint: runtimeCheckpoint,
    isGgufModel: runtimeModelIsGguf,
    config: activeModelConfig,
  } = useActiveModelConfig();
  const activeModelIsGguf =
    runtimeCheckpoint != null && !isExternalModel && runtimeModelIsGguf;
  const activeModelIsDiffusion = useChatRuntimeStore(
    (s) => s.loadedIsDiffusion,
  );
  const activeModelIsLora = useMemo(() => {
    const checkpoint = inferenceCheckpoint;
    if (!checkpoint || isExternalModel) return false;
    const model = modelsFromStore.find((entry) => entry.id === checkpoint);
    if (model) return model.isLora;
    const lora = lorasFromStore.find((entry) => entry.id === checkpoint);
    return lora?.exportType === "lora";
  }, [inferenceCheckpoint, isExternalModel, modelsFromStore, lorasFromStore]);
  const reasoningEnabled = useChatRuntimeStore((s) => s.reasoningEnabled);
  const reasoningStyle = useChatRuntimeStore((s) => s.reasoningStyle);
  const reasoningEffort = useChatRuntimeStore((s) => s.reasoningEffort);
  const supportsReasoningOff = useChatRuntimeStore(
    (s) => s.supportsReasoningOff,
  );
  const activeExternalProvider = useMemo(() => {
    const selection = parseExternalModelId(inferenceCheckpoint);
    if (!selection) return null;
    return (
      externalProvidersForChat.find((p) => p.id === selection.providerId) ??
      null
    );
  }, [externalProvidersForChat, inferenceCheckpoint]);
  const activeExternalProviderType =
    activeExternalProvider?.providerType ?? null;
  const autoCompactEnabled = useChatRuntimeStore((s) => s.autoCompactEnabled);
  const ownAutoCompactPercent = useChatRuntimeStore((s) =>
    chatAutoCompactPercent(s, s.activeThreadId),
  );
  const defaultAutoCompactPercent = useChatRuntimeStore((s) => s.autoCompactPercent);
  const modelDefaultAutoCompactPercent = useChatRuntimeStore((s) =>
    modelAutoCompactPercent(s, s.params.checkpoint),
  );
  const chatMaxTokens = useRunSettingsStore((s) => s.params.maxTokens);
  const reportedExternalWindow = useChatRuntimeStore((s) =>
    inferenceCheckpoint ? s.externalContextWindows[inferenceCheckpoint] : undefined,
  );
  const cloudContextWindow = useMemo(() => {
    const selection = parseExternalModelId(inferenceCheckpoint);
    if (!selection || !activeExternalProviderType) return null;
    return (
      reportedExternalWindow?.window ||
      (resolveModelCatalogEntry(activeExternalProviderType, selection.modelId)
        ?.contextLength ?? null)
    );
  }, [activeExternalProviderType, inferenceCheckpoint, reportedExternalWindow]);
  const connectionAutoCompactPercent = isExternalModel
    ? autoCompactPercentForModel(
        activeExternalProvider,
        parseExternalModelId(inferenceCheckpoint)?.modelId,
      )
    : undefined;
  const chatAutoCompactPercentInEffect = effectiveAutoCompactPercent(
    ownAutoCompactPercent,
    modelDefaultAutoCompactPercent,
    connectionAutoCompactPercent,
    defaultAutoCompactPercent,
  );
  const cloudTriggerWindow = reportedExternalWindow?.displayOnly ? null : cloudContextWindow;
  const cloudCompactionThreshold =
    isExternalModel && autoCompactEnabled
      ? cloudCompactionTrigger({
          contextLength: cloudTriggerWindow,
          autoCompactTokens: activeExternalProvider?.autoCompactTokens,
          autoCompactPercent: chatAutoCompactPercentInEffect,
        })
      : null;
  const localCompactAt =
    !isExternalModel && autoCompactEnabled && loadedIsGguf
      ? localCompactionTrigger({
          contextLength: loadedContextLength,
          maxTokens: chatMaxTokens,
          percent: chatAutoCompactPercentInEffect,
        })
      : null;
  const memoryCompactionPercent =
    isExternalModel && autoCompactEnabled
      ? (chatAutoCompactPercentInEffect ?? AUTO_COMPACT_PERCENT_DEFAULT)
      : null;
  const memoryConnection = useMemo(() => {
    const modelId = parseExternalModelId(inferenceCheckpoint)?.modelId ?? null;
    return {
      providerType: toExternalBackendProviderType(activeExternalProviderType),
      providerId: activeExternalProvider?.id ?? null,
      model: modelId,
      compactionPercent: memoryCompactionPercent,
      contextWindow:
        memoryCompactionPercent && activeExternalProviderType && modelId
          ? (resolveModelCatalogEntry(activeExternalProviderType, modelId)
              ?.contextLength ?? null)
          : null,
    };
  }, [
    activeExternalProviderType,
    activeExternalProvider?.id,
    inferenceCheckpoint,
    memoryCompactionPercent,
  ]);
  const activeProviderCapabilities = useMemo(() => {
    const selection = parseExternalModelId(inferenceCheckpoint);
    if (!selection) return null;
    const provider = externalProvidersForChat.find(
      (p) => p.id === selection.providerId,
    );
    const baseCapabilities = getProviderCapabilities(
      provider?.providerType,
      provider?.apiType,
      selection.modelId,
      provider?.baseUrl,
    );
    if (!baseCapabilities) return baseCapabilities;
    const anthropicThinkingEnabled =
      provider?.providerType === "anthropic" &&
      reasoningStyle === "reasoning_effort" &&
      (supportsReasoningOff ? reasoningEnabled : true) &&
      reasoningEffort !== "none";
    if (!anthropicThinkingEnabled) return baseCapabilities;
    return {
      ...baseCapabilities,
      temperature: false,
      topK: false,
    };
  }, [
    externalProvidersForChat,
    inferenceCheckpoint,
    reasoningEnabled,
    reasoningStyle,
    reasoningEffort,
    supportsReasoningOff,
  ]);
  // Opening a chat that adopts its connected model keeps its restored pills, not fresh-pick defaults.
  const adoptedExternalCheckpointRef = useRef<string | null>(null);
  useEffect(() => {
    const selection = parseExternalModelId(inferenceCheckpoint);
    // Consumed only by its own checkpoint: an adoption can land before this effect runs for the previous one.
    const adopted = adoptedExternalCheckpointRef.current === inferenceCheckpoint;
    if (adopted) adoptedExternalCheckpointRef.current = null;
    if (!selection) return;
    const provider = externalProvidersForChat.find(
      (p) => p.id === selection.providerId,
    );
    const reasoningCaps = getExternalReasoningCapabilities(
      provider?.providerType,
      selection.modelId,
      {
        id: provider?.id,
        isReasoningProvider: provider?.isReasoningModel === true,
        baseUrl: provider?.baseUrl ?? null,
        apiType: provider?.apiType,
        reasoningConfig: provider?.reasoningConfig,
      },
    );
    const state = useChatRuntimeStore.getState();
    const effortLevels = reasoningCaps.reasoningEffortLevels;
    // Resolve with the pin: without it a resync put the provider default over the pinned level.
    const pinnedEffort = externalReasoningTakesEffort(reasoningCaps)
      ? pinnedReasoningEffort(inferenceCheckpoint, effortLevels)
      : null;
    const nextReasoningEffort = resolveExternalReasoningEffort({
      caps: reasoningCaps,
      providerType: provider?.providerType,
      apiType: provider?.apiType,
      current:
        !pinnedEffort && pinHoldsLiveEffort()
          ? (takeEffortDisplacedByPin() ?? state.reasoningEffort)
          : state.reasoningEffort,
      pinned: pinnedEffort,
      restore: pinnedEffort === null,
      chosen: reasoningEffortSaved(),
    });
    // Remember the chat's own level so clearing the pin can restore it.
    if (pinnedEffort && nextReasoningEffort !== state.reasoningEffort) {
      noteEffortDisplacedByPin(state.reasoningEffort);
    }
    const supportsBuiltinWebSearch = providerSupportsBuiltinWebSearch(
      provider?.providerType,
      selection.modelId,
      provider?.baseUrl,
    );
    const supportsBuiltinCodeExecution = providerSupportsBuiltinCodeExecution(
      provider?.providerType,
      selection.modelId,
      provider?.baseUrl,
      provider?.apiType,
    );
    const supportsBuiltinImageGeneration =
      providerSupportsBuiltinImageGeneration(
        provider?.providerType,
        selection.modelId,
        provider?.baseUrl,
        provider?.apiType,
      );
    const supportsBuiltinWebFetch = providerSupportsBuiltinWebFetch(
      provider?.providerType,
    );
    // Kimi's k2.6/k2.5 default to thinking enabled server-side, so the Think pill comes up clicked. Search stays
    // off; the composer's mutual-exclusion handlers flip the two. Per https://platform.kimi.ai/docs/models.
    const isKimi =
      !adopted &&
      kimiSearchExcludesThinking(provider?.providerType, selection.modelId);
    // The chat's saved Thinking: the outgoing model may have constrained the live flag.
    const adoptedThinking = adopted
      ? (threadScopedOverride("reasoningEnabled") ?? state.reasoningEnabled)
      : state.reasoningEnabled;
    // Web search on by default only for Anthropic and OpenAI, both with structured citations.
    // OpenRouter and Kimi work on opt-in but are less reliable.
    const searchOnByDefault =
      supportsBuiltinWebSearch &&
      (provider?.providerType === "anthropic" ||
        provider?.providerType === "openai");
    // Open chat's pills, then New chat's remembered ones; else a model switch reverts to global.
    const storedToolsEnabled =
      threadScopedOverride("toolsEnabled") ??
      rememberedModelPill("toolsEnabled", inferenceCheckpoint) ??
      loadOptionalBool(CHAT_TOOLS_ENABLED_KEY);
    const storedCodeToolsEnabled =
      threadScopedOverride("codeToolsEnabled") ??
      rememberedModelPill("codeToolsEnabled", inferenceCheckpoint) ??
      loadOptionalBool(CHAT_CODE_TOOLS_ENABLED_KEY);
    const storedWebFetchToolsEnabled =
      threadScopedOverride("webFetchToolsEnabled") ??
      rememberedModelPill("webFetchToolsEnabled", inferenceCheckpoint) ??
      loadOptionalBool(CHAT_WEB_FETCH_TOOLS_ENABLED_KEY);
    // Unsloth runs Search and Code itself for any capable provider, so a self-hosted connection has no
    // hosted flag to key off; keying on those alone dropped the saved preference.
    const supportsStudioToolsHere =
      providerModelSupportsStudioTools(
        provider?.providerType,
        selection.modelId,
      ) === true;
    const canSearch = supportsBuiltinWebSearch || supportsStudioToolsHere;
    const canRunCode = codeToolCanRun({
      hostedCodeExecutionForThisTurn: supportsBuiltinCodeExecution,
      providerHostsCodeExecution: providerHostsCodeExecution(
        provider?.providerType,
        provider?.baseUrl,
        provider?.apiType,
      ),
      supportsStudioTools: supportsStudioToolsHere,
    });
    const nextToolsEnabled = canSearch
      ? isKimi
        ? false
        : (storedToolsEnabled ?? searchOnByDefault)
      : false;
    useChatRuntimeStore.setState({
      supportsReasoning: reasoningCaps.supportsReasoning,
      reasoningAlwaysOn: reasoningCaps.reasoningAlwaysOn,
      reasoningStyle: reasoningCaps.reasoningStyle,
      supportsReasoningOff: reasoningCaps.supportsReasoningOff,
      reasoningEffortLevels: effortLevels,
      reasoningEffortDefault: reasoningCaps.fallbackEffort ?? null,
      reasoningEffort: nextReasoningEffort,
      reasoningEnabled: reasoningCaps.supportsReasoning
        ? reasoningCaps.supportsReasoningOff
          ? isKimi
            ? true
            : adoptedThinking
          : true
        : adoptedThinking,
      ...connectionPreserveThinking(provider, selection.modelId),
      supportsTools: supportsStudioToolsHere,
      deepResearchEnabled: resolveToolsEnabledOnLoad(supportsStudioToolsHere)
        .deepResearchEnabled,
      supportsBuiltinWebSearch,
      supportsBuiltinCodeExecution,
      supportsBuiltinImageGeneration,
      supportsBuiltinWebFetch,
      toolsEnabled: nextToolsEnabled,
      codeToolsEnabled: canRunCode ? (storedCodeToolsEnabled ?? false) : false,
      // Default Fetch off (Anthropic bills per fetch); deliberate opt-in.
      webFetchToolsEnabled: supportsBuiltinWebFetch
        ? (storedWebFetchToolsEnabled ?? false)
        : false,
    });
    // Reruns once settings hydrate: this normalization reads the stored pills and clamps them to the
    // model, and hydration refreshes what it reads, so it has to be applied last.
  }, [externalProvidersForChat, inferenceCheckpoint, settingsHydrated]);
  useEffect(() => checkHardwareOnTyping(), []);
  // Re-read media readiness on activation, load settle, eject, and after an image tool restores chat.
  useEffect(() => {
    let disposed = false;
    let controller: AbortController | null = null;
    const refresh = () => {
      controller?.abort();
      const current = new AbortController();
      controller = current;
      void Promise.allSettled([
        getDiffusionStatus(current.signal),
        getVideoStatus(current.signal),
      ]).then(([image, video]) => {
        if (disposed || current.signal.aborted) return;
        useChatRuntimeStore
          .getState()
          .setLocalMediaModelsReady(
            localMediaReadyFromStatus(
              image.status === "fulfilled" ? image.value : null,
              video.status === "fulfilled" ? video.value : null,
            ),
          );
      });
    };
    if (active) refresh();
    const unsubscribers = [
      subscribeModelLifecycle(({ loading }) => {
        if (!loading) refresh();
      }),
      subscribeModelEjected("image", refresh),
      subscribeModelEjected("video", refresh),
      subscribeChatImageToolSettled(refresh),
    ];
    // An idle unload, another tab or an MCP client changes them with no event in this tab.
    window.addEventListener("focus", refresh);
    unsubscribers.push(() => window.removeEventListener("focus", refresh));
    return () => {
      disposed = true;
      controller?.abort();
      for (const unsubscribe of unsubscribers) unsubscribe();
    };
  }, [active]);
  // Another tab can change the active model's pin (the pin store listens for the storage event),
  // and the normalization above reads the pin through a getState helper without subscribing, so
  // the composer kept the old level until a switch. Only the effort here: the pills and the rest
  // of that block are not this one's to rerun.
  const activePinnedEffort = useModelReasoningEffortStore(
    (state) => state.effortByModel[inferenceCheckpoint],
  );
  const appliedPinnedEffort = useRef(activePinnedEffort);
  useEffect(() => {
    if (appliedPinnedEffort.current === activePinnedEffort) return;
    appliedPinnedEffort.current = activePinnedEffort;
    const selection = parseExternalModelId(inferenceCheckpoint);
    if (!selection) return;
    const provider = externalProvidersForChat.find(
      (p) => p.id === selection.providerId,
    );
    const caps = getExternalReasoningCapabilities(
      provider?.providerType,
      selection.modelId,
      {
        id: provider?.id,
        isReasoningProvider: provider?.isReasoningModel === true,
        baseUrl: provider?.baseUrl ?? null,
        apiType: provider?.apiType,
        reasoningConfig: provider?.reasoningConfig,
      },
    );
    reconcilePinnedReasoningEffort({
      checkpoint: inferenceCheckpoint,
      caps,
      providerType: provider?.providerType,
      apiType: provider?.apiType,
    });
  }, [activePinnedEffort, externalProvidersForChat, inferenceCheckpoint]);
  // A catalog that lands after selection refreshes only the stored reasoning fields (the effort shortcut reads them),
  // never the selection defaults above, so a chosen effort and the pills survive the refresh.
  const modelCatalogChange = useSyncExternalStore(
    subscribeModelCatalog,
    modelCatalogVersion,
  );
  const appliedCatalogChange = useRef(modelCatalogChange);
  useEffect(() => {
    if (appliedCatalogChange.current === modelCatalogChange) return;
    appliedCatalogChange.current = modelCatalogChange;
    const selection = parseExternalModelId(inferenceCheckpoint);
    if (!selection) return;
    const { providers, connectionsEnabled: enabled } = useExternalProvidersStore.getState();
    const provider = enabled
      ? providers.find((p) => p.id === selection.providerId)
      : undefined;
    const caps = getExternalReasoningCapabilities(
      provider?.providerType,
      selection.modelId,
      {
        id: provider?.id,
        isReasoningProvider: provider?.isReasoningModel === true,
        baseUrl: provider?.baseUrl ?? null,
        apiType: provider?.apiType,
        reasoningConfig: provider?.reasoningConfig,
      },
    );
    useChatRuntimeStore.setState(
      reasoningFieldsAfterCatalogRefresh(
        useChatRuntimeStore.getState(),
        caps,
        reasoningEffortSaved(),
      ),
    );
    useChatRuntimeStore.setState(connectionPreserveThinking(provider, selection.modelId));
    // After the levels: a pin applies only while the catalog calls it legal.
    reconcilePinnedReasoningEffort({
      checkpoint: inferenceCheckpoint,
      caps,
      providerType: provider?.providerType,
      apiType: provider?.apiType,
    });
  }, [modelCatalogChange, inferenceCheckpoint]);
  const canCompare = useMemo(() => {
    return Boolean(inferenceCheckpoint) && !isExternalModel;
  }, [inferenceCheckpoint, isExternalModel]);

  const leftChat = useRef<string | null>(null);
  useEffect(() => {
    const chat = search.thread ?? search.compare ?? "";
    if (!active) {
      leftChat.current = chat;
      return;
    }
    // Another chat opened from another page must not show the project left behind.
    if (leftChat.current !== null && leftChat.current !== chat && !search.project) {
      setCurrentProjectId(null);
    }
    leftChat.current = null;
    let canceled = false;

    async function resolveProjectId(): Promise<void> {
      if (search.project) {
        setCurrentProjectId(search.project);
        useChatRuntimeStore.getState().setActiveProjectId(search.project);
      }

      if (search.thread) {
        const thread = await getStoredChatThread(search.thread).catch(
          () => null,
        );
        // Back can return to an address from before the chat moved.
        if (!canceled && (thread || !search.project)) {
          const projectId = thread?.projectId ?? null;
          setCurrentProjectId(projectId);
          useChatRuntimeStore.getState().setActiveProjectId(projectId);
        }
        return;
      }

      if (search.compare) {
        const threads = await listStoredChatThreads({
          pairId: search.compare,
          includeArchived: true,
        }).catch(() => []);
        if (!canceled && (threads.length > 0 || !search.project)) {
          const projectId = threads[0]?.projectId ?? null;
          setCurrentProjectId(projectId);
          useChatRuntimeStore.getState().setActiveProjectId(projectId);
        }
        return;
      }

      if (search.project) return;
      setCurrentProjectId(null);
      useChatRuntimeStore.getState().setActiveProjectId(null);
    }

    void resolveProjectId();
    return () => {
      canceled = true;
    };
  }, [active, search.compare, search.project, search.thread]);

  const chatSearch = useRef(search);
  chatSearch.current = search;
  useEffect(
    () =>
      useChatRuntimeStore.subscribe((now, before) => {
        const { thread, compare, new: draft, project } = chatSearch.current;
        if (
          !active ||
          now.activeProjectId === before.activeProjectId ||
          now.activeThreadId === null ||
          now.activeThreadId !== before.activeThreadId ||
          compare ||
          (project && !thread && !draft)
        ) {
          return;
        }
        setCurrentProjectId(now.activeProjectId);
        if (project && project !== now.activeProjectId) {
          void navigate({
            to: "/chat",
            search: { ...chatSearch.current, project: now.activeProjectId ?? undefined },
            replace: true,
          });
        }
      }),
    [active, navigate],
  );

  const view = useMemo<ChatView>(() => {
    if (search.compare) {
      return {
        mode: "compare",
        pairId: search.compare,
        projectId: currentProjectId,
      };
    }
    if (search.thread) {
      return {
        mode: "single",
        threadId: search.thread,
        projectId: currentProjectId,
      };
    }
    if (search.new) {
      return {
        mode: "single",
        newThreadNonce: search.new,
        projectId: currentProjectId,
      };
    }
    if (search.project) {
      return {
        mode: "project",
        projectId: search.project,
      };
    }
    if (persistedActiveThreadId) {
      return {
        mode: "single",
        threadId: persistedActiveThreadId,
        projectId: currentProjectId,
      };
    }
    return { mode: "single", projectId: currentProjectId };
  }, [
    search.thread,
    search.compare,
    search.new,
    search.project,
    persistedActiveThreadId,
    currentProjectId,
  ]);

  const [projectNewThreadNonce, setProjectNewThreadNonce] = useState(() =>
    createThreadNonce(),
  );
  const rotateProjectNewThreadNonce = useCallback(() => {
    const nonce = createThreadNonce();
    setProjectNewThreadNonce(nonce);
    return nonce;
  }, []);

  useEffect(() => {
    const onFreshSingleChat = view.mode === "single" && !view.threadId;
    if (incognito && !onFreshSingleChat) {
      setIncognito(false);
    }
  }, [view, incognito, setIncognito]);

  // A comparison first renders with the last chat's tabs, whose pages must not be drawn in both panels.
  const browserOpen = useBrowserStore(
    (state) => state.open && (view.mode !== "compare" || state.chat === `compare:${view.pairId}`),
  );
  const browserOpenSequence = useBrowserStore((state) => state.openSequence);
  const [projectBrowserBaseline, setProjectBrowserBaseline] = useState<number | null>(null);
  const projectViewId = view.mode === "project" ? view.projectId : null;
  useEffect(() => {
    setProjectBrowserBaseline(projectViewId ? useBrowserStore.getState().openSequence : null);
  }, [projectViewId, projectNewThreadNonce]);
  const nativeAttachmentScopesByThread = useRef(new Map<string, string>());
  const artifactViewKey =
    view.mode === "single"
      ? `single:${view.threadId ?? view.newThreadNonce ?? "new"}`
      : view.mode === "compare"
        ? `compare:${view.pairId}`
        : `project:${view.projectId}`;

  // Bare /chat has no nonce. Give each draft a private drop target and
  // carry it over as soon as history assigns an ID, even before navigation.
  const implicitDropTarget = useRef<string | null>(null);
  if (view.mode === "single" && !search.thread && !view.newThreadNonce) {
    if (!view.threadId) {
      implicitDropTarget.current ??= `single:implicit:${createThreadNonce()}`;
    } else if (implicitDropTarget.current) {
      if (!nativeAttachmentScopesByThread.current.has(view.threadId)) {
        nativeAttachmentScopesByThread.current.set(view.threadId, implicitDropTarget.current);
      }
      implicitDropTarget.current = null;
    }
  } else if (view.mode !== "compare") {
    implicitDropTarget.current = null;
  }

  const nativeAttachmentTargetKey =
    view.mode === "compare"
      ? artifactViewKey
      : view.mode === "project"
        ? `project:${view.projectId}:${projectNewThreadNonce}`
        : view.threadId
          ? nativeAttachmentScopesByThread.current.get(view.threadId) ?? artifactViewKey
          : implicitDropTarget.current ?? artifactViewKey;
  const attachmentScope = nativeAttachmentTargetKey;

  // Kept mounted behind compare: unmounting detaches the runtime and the backend cancels the run.
  const keptBaseViewRef = useRef<{
    view: Exclude<ChatView, { mode: "compare" }>;
    attachmentTargetKey: string;
  } | null>(null);
  if (view.mode !== "compare") {
    keptBaseViewRef.current = {
      view,
      attachmentTargetKey: nativeAttachmentTargetKey,
    };
  }
  const baseView = keptBaseViewRef.current?.view ?? null;
  const baseAttachmentTargetKey =
    keptBaseViewRef.current?.attachmentTargetKey ?? nativeAttachmentTargetKey;
  const baseBackgrounded = view.mode === "compare";
  // Sidebar rows, links and Back reach compare without enterCompare; the hidden chat is not the open one.
  const comparePairId = view.mode === "compare" ? view.pairId : null;
  useLayoutEffect(() => {
    if (!active || comparePairId === null) return;
    const store = useChatRuntimeStore.getState();
    store.setActiveThreadId(null);
    store.setContextUsage(null);
  }, [active, comparePairId]);

  // Keyed by project, not a boolean: the hoisted provider is not remounted on project change.
  const projectLandingId =
    baseView?.mode === "project" ? baseView.projectId : null;
  const [projectRuntimeReadyFor, setProjectRuntimeReadyFor] = useState<
    string | null
  >(null);
  const markProjectRuntimeReady = useCallback(() => {
    setProjectRuntimeReadyFor(projectLandingId);
  }, [projectLandingId]);
  const projectRuntimeReady =
    projectLandingId !== null && projectRuntimeReadyFor === projectLandingId;

  // biome-ignore lint/correctness/useExhaustiveDependencies: a new view is the reset
  useEffect(() => {
    clearAutoOpenedArtifacts();
  }, [artifactViewKey]);

  const newChat = newChatRef.current;
  const newChatShownId =
    newChat && view.mode === "single" && view.newThreadNonce === newChat.nonce ? newChat.threadId : null;
  const previewScopeRef = useRef<ReturnType<typeof editorPreviewScope> | null>(null);
  if (!baseBackgrounded) {
    previewScopeRef.current = editorPreviewScope(
      previewScopeRef.current,
      search.new,
      search.thread ??
        (search.new ? newChatThreadId : persistedActiveThreadId) ??
        (previewScopeRef.current?.threadId === activeThreadId ? activeThreadId : null),
      Boolean(search.thread),
    );
  }
  const previewChatKey = previewScopeRef.current?.key ?? "implicit:";
  const previewThreadId = previewScopeRef.current?.threadId;
  const projectChatBlankedRef = useRef<{ projectId: string; nonce: string } | null>(null);
  if (view.mode === "project" && activeThreadId === null) {
    projectChatBlankedRef.current = { projectId: view.projectId, nonce: projectNewThreadNonce };
  }
  const projectChatRef = useRef<{ projectId: string; nonce: string; threadId: string } | null>(null);
  const projectChatBlanked = projectChatBlankedRef.current;
  if (
    view.mode === "project" &&
    activeThreadId &&
    projectChatBlanked?.projectId === view.projectId &&
    projectChatBlanked.nonce === projectNewThreadNonce &&
    (projectChatRef.current?.projectId !== view.projectId ||
      projectChatRef.current.nonce !== projectNewThreadNonce)
  ) {
    projectChatRef.current = {
      projectId: view.projectId,
      nonce: projectNewThreadNonce,
      threadId: activeThreadId,
    };
  }
  const projectChat = projectChatRef.current;
  const projectChatShownId =
    projectChat &&
    view.mode === "project" &&
    projectChat.projectId === view.projectId &&
    projectChat.nonce === projectNewThreadNonce
      ? projectChat.threadId
      : null;
  const unroutedThreadId =
    view.mode === "project"
      ? projectChatShownId
      : view.mode === "single" && !search.thread
        ? search.new
          ? newChatShownId
          : activeThreadId
        : null;
  useEffect(() => {
    // Temporary export creates the row before attachments and messages are
    // saved. Wait for saveTemporaryChat to clear incognito on success.
    if (!active || incognito || !unroutedThreadId) return;
    let routed = false;
    const routeToThread = () => {
      if (routed) return;
      routed = true;
      // Storage confirmed this ID even if it still has the assistant's local
      // prefix. Keep the paired editor mounted when the URL becomes explicit.
      if (previewScopeRef.current?.threadId === null) {
        previewScopeRef.current = { ...previewScopeRef.current, threadId: unroutedThreadId };
      }
      // Native drops can finish registering after the URL changes. Keep this
      // draft's unique target so both callbacks and the composer use it.
      if (view.mode === "single" && !view.threadId) {
        nativeAttachmentScopesByThread.current.set(unroutedThreadId, nativeAttachmentTargetKey);
      }
      navigate({
        to: "/chat",
        search: (prev) => ({ ...prev, new: undefined, thread: unroutedThreadId }),
        replace: true,
      });
    };
    // A code execution container can create a thread before the first send.
    // Wait for a message write, including a save that finished before mount.
    const unsubscribe = subscribeChatHistoryUpdated(({ savedMessageThreadId }) => {
      if (savedMessageThreadId === unroutedThreadId) routeToThread();
    });
    void batchCountChatMessages([unroutedThreadId])
      .then(async (counts) => {
        if (routed) return;
        const count = counts
          ? counts.get(unroutedThreadId) ?? 0
          : (await listStoredChatMessages(unroutedThreadId)).length;
        if (count > 0) routeToThread();
      })
      .catch(() => undefined);
    return () => {
      routed = true;
      unsubscribe();
    };
  }, [active, incognito, navigate, unroutedThreadId, view, nativeAttachmentTargetKey]);
  const hubChatKey = hubAutoLoadChatKey(search, {
    implicitKey: implicitDropTarget.current,
    projectNonce: projectNewThreadNonce,
  });
  const hubPickChatRef = useRef<string | null>(null);
  const shownDraftRef = useRef<{ key: string; threadId: string | null } | null>(null);
  useEffect(() => {
    const next = stepShownDraft(hubPickChatRef.current, shownDraftRef.current, {
      key: hubChatKey,
      threadId: unroutedThreadId,
      active,
    });
    hubPickChatRef.current = next.pickKey;
    shownDraftRef.current = next.shown;
  }, [active, hubChatKey, unroutedThreadId]);
  // Remembered per saved chat, so a revisit after another project cannot adopt that project's files.
  if (projectChatShownId) {
    nativeAttachmentScopesByThread.current.set(
      projectChatShownId,
      nativeAttachmentTargetKey,
    );
  }
  const baseAttachmentOwnerScope =
    baseView?.mode === "project"
      ? baseAttachmentTargetKey
      : nativeAttachmentScopesByThread.current.get(
          baseView?.mode === "single" ? baseView.threadId ?? "" : "",
        ) ?? null;
  const shownChatKey =
    view.mode === "single"
      ? `single:${view.threadId ?? newChatShownId ?? activeThreadId ?? view.newThreadNonce ?? "new"}`
      : view.mode === "project"
        ? projectChatShownId
          ? `single:${projectChatShownId}`
          : `project:${view.projectId}:${projectNewThreadNonce}`
        : artifactViewKey;
  // Each chat keeps its own browser tabs, so a run in another chat keeps its page. A new chat's key
  // changes on its first save, and its tabs go with it.
  const unsavedChatKey =
    view.mode === "single"
      ? `single:${view.newThreadNonce ?? "new"}`
      : view.mode === "project"
        ? `project:${view.projectId}:${projectNewThreadNonce}`
        : null;
  const browserChatRef = useRef<string | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: only another chat on screen moves the tabs
  useLayoutEffect(() => {
    const previous = browserChatRef.current;
    browserChatRef.current = shownChatKey;
    const store = useBrowserStore.getState();
    if (previous !== null && previous === unsavedChatKey && activeThreadId && shownChatKey === chatKeyOfThread(activeThreadId)) {
      if (view.mode === "project") {
        const openedFromProject = projectBrowserBaseline !== null && store.openSequence > projectBrowserBaseline;
        if (!openedFromProject) {
          store.closePanel();
        } else {
          if (store.fullView) store.setFullView(false);
          if (store.floating) store.setFloating(false);
        }
      } else {
        store.closeChatPages();
      }
      store.adoptChat(previous, shownChatKey);
    } else {
      store.closeChatPages();
      store.showChat(shownChatKey);
    }
  }, [shownChatKey]);

  const hasActiveModel = Boolean(inferenceCheckpoint);
  const chatContextKey = `${view.mode}|${activeThreadId ?? ""}|${search.new ?? ""}|${search.project ?? ""}`;
  const [pendingHubAutoLoad, setPendingHubAutoLoad] =
    useState<PendingHubAutoLoad | null>(null);
  const stagePickRef = useRef(0);
  const userPickCountRef = useRef(0);
  const stageOrLoad = useCallback(
    async (pick: SelectedModelInput & { engramStaged?: boolean }) => {
      const { engramStaged, ...selection } = pick;
      const stagePick = ++stagePickRef.current;
      let wantManagerStaging = wantsDownloadManagerStaging(selection);
      // A table the load would fetch itself downloads like a fresh pick; once staged, it loads.
      // Adopt-only opens download nothing.
      if (!wantManagerStaging && !engramStaged && !selection.adoptOnly) {
        const intentBefore = readModelLoadEpochs().intent;
        const userPicksBefore = userPickCountRef.current;
        wantManagerStaging = await engramSwitchNeedsDownload(selection);
        // Any later pick supersedes this one, a no-op reselect of the loaded model included.
        if (
          stagePickRef.current !== stagePick ||
          userPickCountRef.current !== userPicksBefore ||
          readModelLoadEpochs().intent !== intentBefore
        ) {
          return;
        }
      }
      const store = useChatRuntimeStore.getState();

      if (wantManagerStaging) {
        dismissStartToastsForModelSelection();
      }
      if (store.modelLoading) {
        const isLoadingThisPick =
          !!loadingModel &&
          normalizeModelRef(loadingModel.id) ===
            normalizeModelRef(selection.id) &&
          (loadingModel.ggufVariant ?? null) === (selection.ggufVariant ?? null);
        if (isLoadingThisPick) {
          toast.info(translate("chatPage.toast.alreadyLoading"), {
            description: translate("chatPage.toast.alreadyLoadingDescription"),
          });
          // The duplicate click is the only pick this guard refuses.
          return;
        }
        if (wantManagerStaging) {
          const outcome = await downloadManager.requestStart({
            kind: DOWNLOAD_KIND.MODEL,
            repoId: selection.id,
            variant: selection.ggufVariant ?? null,
            engramPrecision: stagedEngramPrecision(selection),
            expectedBytes: selection.expectedBytes ?? 0,
            presentation: selection.downloadPresentation,
            // Handed over so one start makes one toast.
            callerToast: {
              title: translate("chatPage.toast.downloadingInBackground"),
              description:
                translate("chatPage.toast.downloadingInBackgroundDescription"),
            },
          });
          if (outcome === "conflict") {
            toast.info(translate("chatPage.toast.resumeFromModels"), {
              description:
                translate("chatPage.toast.resumeFromModelsDescription"),
            });
          } else if (outcome === "busy") {
            toast.info(translate("chatPage.toast.downloadInProgress"), {
              description:
                translate("chatPage.toast.downloadInProgressDescription"),
            });
          }
          return;
        }
        // A different pick falls through: selectModel cancels the pending load and keeps the rollback target.
      }
      if (wantManagerStaging) {
        const intent = readModelLoadEpochs().intent;
        setPendingHubAutoLoad((current) =>
          current &&
          current.intent === intent &&
          current.selection.id === selection.id &&
          (current.selection.ggufVariant ?? null) ===
            (selection.ggufVariant ?? null) &&
          current.contextKey === chatContextKey &&
          current.originCheckpoint === store.params.checkpoint &&
          current.originGgufVariant === store.activeGgufVariant
            ? current
            : {
                selection,
                contextKey: chatContextKey,
                originCheckpoint: store.params.checkpoint,
                originGgufVariant: store.activeGgufVariant,
                intent,
              },
        );
        return;
      }
      setPendingHubAutoLoad(null);
      const previousConfig = currentRuntimePerModelConfig({
        includeMaxSeqLength: true,
      });
      const loadConfig =
        selection.config ?? rememberedConfigFor(selection);
      await selectModel({
        ...selection,
        ...(loadConfig ? { config: loadConfig, keepSpeculative: true } : {}),
        previousConfig,
      });
    },
    [selectModel, loadingModel, rememberedConfigFor, chatContextKey, readModelLoadEpochs],
  );
  const runHubAutoLoad = useCallback(
    (pending: PendingHubAutoLoad) => {
      const store = useChatRuntimeStore.getState();
      if (
        !hubAutoLoadStillWanted(pending, {
          checkpoint: store.params.checkpoint,
          ggufVariant: store.activeGgufVariant,
          intent: readModelLoadEpochs().intent,
        })
      ) {
        return;
      }
      void stageOrLoad({ ...pending.selection, isDownloaded: true, engramStaged: true });
    },
    [stageOrLoad, readModelLoadEpochs],
  );
  // Finished while Chat was hidden: decided on the next show, and loaded only in the chat that picked it.
  const heldHubAutoLoadRef = useRef<PendingHubAutoLoad | null>(null);
  const replayingHubAutoLoadRef = useRef<PendingHubAutoLoad | null>(null);
  useEffect(
    () =>
      subscribeModelDeleted((repoId) => {
        heldHubAutoLoadRef.current = heldPickAfterDelete(heldHubAutoLoadRef.current, repoId);
        replayingHubAutoLoadRef.current = heldPickAfterDelete(replayingHubAutoLoadRef.current, repoId);
      }),
    [],
  );
  const hubShownRef = useRef({ active, key: hubChatKey });
  useEffect(() => {
    hubShownRef.current = { active, key: hubChatKey };
  }, [active, hubChatKey]);
  // Nothing polls /status, so sync it first: an API client may have replaced the origin model meanwhile.
  const replayHubAutoLoad = useCallback(
    async (pending: PendingHubAutoLoad) => {
      const picks = userPickCountRef.current;
      replayingHubAutoLoadRef.current = pending;
      await refresh({ includeLoras: false, preserveIdleUnloaded: true }).catch(() => undefined);
      if (replayingHubAutoLoadRef.current !== pending || userPickCountRef.current !== picks) return;
      replayingHubAutoLoadRef.current = null;
      const shown = hubShownRef.current;
      if (!shown.active) {
        heldHubAutoLoadRef.current ??= pending;
        return;
      }
      if (hubPickChatRef.current !== shown.key || useChatRuntimeStore.getState().modelLoading) return;
      runHubAutoLoad(pending);
    },
    [refresh, runHubAutoLoad],
  );
  useEffect(() => {
    const held = heldHubAutoLoadRef.current;
    if (!active || !held) return;
    heldHubAutoLoadRef.current = null;
    if (hubPickChatRef.current === hubChatKey) void replayHubAutoLoad(held);
  }, [active, hubChatKey, replayHubAutoLoad]);
  useRepoDownload({
    kind: DOWNLOAD_KIND.MODEL,
    repoId: pendingHubAutoLoad?.selection.id ?? "__hub_autoload_idle__",
    activeVariant: pendingHubAutoLoad?.selection.ggufVariant ?? null,
    onComplete: (variant) => {
      const pending = pendingHubAutoLoad;
      if (
        !pending ||
        (pending.selection.ggufVariant ?? null) !== (variant ?? null)
      ) {
        return;
      }
      setPendingHubAutoLoad(null);
      if (!active) {
        heldHubAutoLoadRef.current = pending;
        return;
      }
      if (hubPickChatRef.current === hubChatKey) void replayHubAutoLoad(pending);
    },
    onError: (variant) => {
      if (
        pendingHubAutoLoad &&
        (pendingHubAutoLoad.selection.ggufVariant ?? null) === (variant ?? null)
      ) {
        setPendingHubAutoLoad(null);
      }
    },
    onCancelled: (variant) => {
      if (
        pendingHubAutoLoad &&
        (pendingHubAutoLoad.selection.ggufVariant ?? null) === (variant ?? null)
      ) {
        setPendingHubAutoLoad(null);
      }
    },
  });
  const pendingAutoLoadKeyRef = useRef<string | null>(null);
  const chatContextKeyRef = useRef(chatContextKey);
  useEffect(() => {
    chatContextKeyRef.current = chatContextKey;
  }, [chatContextKey]);
  useEffect(() => {
    const pending = pendingHubAutoLoad;
    if (!pending) {
      pendingAutoLoadKeyRef.current = null;
      return;
    }
    const pendingKey = jobKeyOf(
      DOWNLOAD_KIND.MODEL,
      pending.selection.id,
      pending.selection.ggufVariant ?? null,
    );
    pendingAutoLoadKeyRef.current = pendingKey;
    let active = true;
    void (async () => {
      const outcome = await downloadManager.requestStart({
        kind: DOWNLOAD_KIND.MODEL,
        repoId: pending.selection.id,
        variant: pending.selection.ggufVariant ?? null,
        engramPrecision: stagedEngramPrecision(pending.selection),
        expectedBytes: pending.selection.expectedBytes ?? 0,
        presentation: pending.selection.downloadPresentation,
        // Notice-only: the toast was removed and must not return on an HTTP start or once notices are spent.
        callerToast: {
          title: translate("chatPage.toast.downloadingModel"),
          description: translate("chatPage.toast.downloadingModelDescription"),
          noticeOnly: true,
          // A raise still in flight would promise an auto-load that onComplete then refuses.
          stillValid: () => chatContextKeyRef.current === pending.contextKey,
        },
      });
      if (!active) return;
      if (outcome === "started") {
        return;
      }
      if (outcome === "conflict") {
        // Keep pendingHubAutoLoad bound so cleanup does not wipe the conflict requestStart recorded.
        toast.info(translate("chatPage.toast.resumeFromModels"), {
          description:
            translate("chatPage.toast.resumeFromModelsDescription"),
        });
        return;
      }
      if (outcome === "busy") {
        toast.info(translate("chatPage.toast.downloadInProgress"), {
          description:
            translate("chatPage.toast.downloadInProgressDescription"),
        });
      }
      setPendingHubAutoLoad((current) => (current === pending ? null : current));
    })();
    return () => {
      active = false;
      dismissStartToast(pendingKey);
    };
  }, [pendingHubAutoLoad]);
  // Thread/project switches keep the pathname, so neither sweep above runs.
  useEffect(() => {
    return () => {
      const pendingKey = pendingAutoLoadKeyRef.current;
      if (pendingKey) dismissStartToast(pendingKey);
    };
  }, [chatContextKey]);
  const loadNativeModelIntent = useCallback(
    async (intent: NativeIntent, loadingDescription: string) => {
      const label =
        intent.path.displayLabel || intent.displayLabel || translate("chatPage.localGgufModel");
      // A user pick, so an older one still reading its saved settings yields.
      userPickCountRef.current += 1;
      await stageOrLoad({
        id: label,
        nativePathToken: intent.path.token,
        nativePathExpiresAtMs: intent.path.expiresAtMs ?? null,
        isDownloaded: true,
        loadingDescription,
        forceReload: true,
        throwOnError: true,
      });
      useNativeIntentStore.getState().clearModelIntent(intent.id);
    },
    [stageOrLoad],
  );
  const handleNativeModelDropAutoLoad = useCallback(
    (intent: NativeIntent) =>
      loadNativeModelIntent(
        intent,
        hasActiveModel
          ? translate("chatPage.replacingWithDroppedGguf")
          : translate("chatPage.loadingDroppedGguf"),
      ),
    [hasActiveModel, loadNativeModelIntent],
  );
  const handleNativeImageDrop = useCallback(
    (intents: NativeIntent[]) => {
      useNativeIntentStore
        .getState()
        .addImageAttachments(nativeAttachmentTargetKey, intents);
    },
    [nativeAttachmentTargetKey],
  );
  const handleNativeDocumentDrop = useCallback(
    (intents: NativeIntent[]) => {
      useNativeIntentStore
        .getState()
        .addOpenDocumentAttachments(nativeAttachmentTargetKey, intents);
    },
    [nativeAttachmentTargetKey],
  );
  const handleNativeAudioDrop = useCallback(
    (intents: NativeIntent[]) => {
      useNativeIntentStore
        .getState()
        .addAudioAttachments(nativeAttachmentTargetKey, intents);
    },
    [nativeAttachmentTargetKey],
  );
  const handleNativeVideoDrop = useCallback(
    (intents: NativeIntent[]) => {
      useNativeIntentStore
        .getState()
        .addVideoAttachments(nativeAttachmentTargetKey, intents);
    },
    [nativeAttachmentTargetKey],
  );
  const nativeModelDropState = useNativeModelDrop({
    // Stay enabled in compare and refuse drops out loud; disabling made them vanish silently.
    enabled: active,
    dropsUnsupportedReason:
      view.mode === "compare"
        ? t("chatCompare.droppedFilesNeedSingleChat")
        : undefined,
    attachmentScope,
    attachmentTargetKey: nativeAttachmentTargetKey,
    nativePathLeasesSupported,
    hasActiveModel,
    isModelLoading: Boolean(loadingModel) || modelLoading,
    onAutoLoad: handleNativeModelDropAutoLoad,
    onAttachImages: handleNativeImageDrop,
    onAttachDocuments: handleNativeDocumentDrop,
    onAttachAudio: handleNativeAudioDrop,
    onAttachVideo: handleNativeVideoDrop,
  });

  // Every user pick, staged and no-op included: an automatic switch dispatched earlier must not land after it.
  const localPicksInFlightRef = useRef(0);
  const noticeOpenKey =
    active && view.mode === "single"
      ? (view.threadId ?? newChatThreadId ?? null)
      : null;
  const chatOwnsModel =
    active && (view.mode === "compare" || Boolean(noticeOpenKey ?? projectChatShownId));
  useLayoutEffect(() => {
    useChatRuntimeStore.setState({ chatOwnsModel });
    return () => useChatRuntimeStore.setState({ chatOwnsModel: false });
  }, [chatOwnsModel]);
  const picksAtOpenRef = useRef(0);
  // Layout effect: runs before the notice's passive auto-switch effect in the same commit.
  useLayoutEffect(() => {
    picksAtOpenRef.current = userPickCountRef.current;
  }, [noticeOpenKey]);
  const handleCheckpointChange = useCallback(
    (
      value: string,
      // Partial: the switch-back carries only what the resolver cannot recover.
      meta?: Partial<ModelSelectorChangeMeta> & {
        adoptOnly?: boolean;
        stillWanted?: () => boolean;
      },
    ) => {
      const store = useChatRuntimeStore.getState();
      const currentCheckpoint = store.params.checkpoint;
      const currentVariant = store.activeGgufVariant;
      if (!meta?.adoptOnly) userPickCountRef.current += 1;
      if (!value) return;
      // NPU has no adopt path: loadNpuModel always reaches /load. An external switch would cancel a load.
      if (
        meta?.adoptOnly &&
        (isNpuModelId(value) ||
          (isExternalModelId(value) &&
            (modelOperationInProgress ||
              loadingModel ||
              meta.stillWanted?.() === false)))
      ) {
        return;
      }
      setPendingHubAutoLoad(null);
      // Opening a chat adopts and is not a pick. Recorded before any await, so a save meanwhile moves it.
      if (!meta?.adoptOnly) {
        heldHubAutoLoadRef.current = null;
        hubPickChatRef.current = hubChatKey;
      }
      const isExternalSelection =
        meta?.source === "external" || isExternalModelId(value);
      const isActiveModelLoad = modelOperationInProgress || loadingModel;
      const isSameLoadedModel =
        value === currentCheckpoint &&
        (meta?.ggufVariant ?? null) === (currentVariant ?? null);
      if (isSameLoadedModel && !meta?.forceReload) {
        if (!isExternalSelection) return;
        // With only a preflight in flight, invalidate it here even though no loading flag is published.
        if (!isActiveModelLoad) {
          invalidatePendingModelSelection();
          return;
        }
      }
      if (isNpuModelId(value)) {
        void loadNpuModel(value, {
          forceReload: meta?.forceReload,
          config: meta?.config,
        });
        return;
      }
      if (isExternalSelection) {
        const externalIntentId = invalidatePendingModelSelection();
        let externalCapabilityPatch: Partial<ReturnType<typeof useChatRuntimeStore.getState>> | null = null;
        // Stop a local load in flight: it pins modelLoading and its completion would overwrite these
        // capability fields. Invalidate first so a preflight-parked run yields.
        if (isActiveModelLoad) {
          void cancelLoadingForReplacement(externalIntentId).then((stopped) => {
            if (!isModelSelectionIntentCurrent(externalIntentId)) return;
            if (!stopped) {
              // Backend state is uncertain after a failed stop, so drop the rollback marker.
              discardExternalReplacement(externalIntentId);
              return;
            }
            restoreConfigForExternalReplacement(externalIntentId);
            // The cancelled run may have cleared the checkpoint; put the external pick back.
            const live = useChatRuntimeStore.getState();
            if (live.params.checkpoint !== value) {
              live.setCheckpoint(value, null, { pickedInChat: store.chatOwnsModel });
            }
            // Cancellation can finish after clearCheckpoint; reapply the full external capability state.
            if (externalCapabilityPatch) {
              useChatRuntimeStore.setState(externalCapabilityPatch);
            }
          });
        }
        const selectedExternal = parseExternalModelId(value);
        const selectedProvider = selectedExternal
          ? externalProvidersForChat.find(
              (p) => p.id === selectedExternal.providerId,
            )
          : null;
        const reasoningCaps = getExternalReasoningCapabilities(
          selectedProvider?.providerType,
          selectedExternal?.modelId,
          {
            id: selectedProvider?.id,
            isReasoningProvider: selectedProvider?.isReasoningModel === true,
            baseUrl: selectedProvider?.baseUrl ?? null,
            apiType: selectedProvider?.apiType,
            reasoningConfig: selectedProvider?.reasoningConfig,
          },
        );
        const effortLevels = reasoningCaps.reasoningEffortLevels;
        const pinnedEffort = externalReasoningTakesEffort(reasoningCaps)
          ? pinnedReasoningEffort(value, effortLevels)
          : null;
        const nextReasoningEffort = resolveExternalReasoningEffort({
          caps: reasoningCaps,
          providerType: selectedProvider?.providerType,
          apiType: selectedProvider?.apiType,
          // An unpinned target resolves from the chat's own effort, not the outgoing model's pin.
          current:
            !pinnedEffort && pinHoldsLiveEffort()
              ? (takeEffortDisplacedByPin() ?? store.reasoningEffort)
              : store.reasoningEffort,
          pinned: pinnedEffort,
          restore: meta?.adoptOnly === true,
        });
        if (pinnedEffort && nextReasoningEffort !== store.reasoningEffort) {
          noteEffortDisplacedByPin(store.reasoningEffort);
        }
        // Clear the cached router pick unless staying on openrouter/free, or the chip keeps a stale suffix.
        const stillOnOpenRouterFree =
          selectedProvider?.providerType === "openrouter" &&
          selectedExternal?.modelId === "openrouter/free";
        store.setCheckpoint(value, null);
        const supportsBuiltinWebSearch = providerSupportsBuiltinWebSearch(
          selectedProvider?.providerType,
          selectedExternal?.modelId,
          selectedProvider?.baseUrl,
        );
        const supportsBuiltinCodeExecution =
          providerSupportsBuiltinCodeExecution(
            selectedProvider?.providerType,
            selectedExternal?.modelId,
            selectedProvider?.baseUrl,
            selectedProvider?.apiType,
          );
        const supportsBuiltinImageGeneration =
          providerSupportsBuiltinImageGeneration(
            selectedProvider?.providerType,
            selectedExternal?.modelId,
            selectedProvider?.baseUrl,
            selectedProvider?.apiType,
          );
        const supportsBuiltinWebFetch = providerSupportsBuiltinWebFetch(
          selectedProvider?.providerType,
        );
        // See sibling useEffect: Kimi's k2.x default to thinking enabled. Search stays off; the
        // composer's mutual exclusion flips them.
        const isKimi =
          !meta?.adoptOnly &&
          kimiSearchExcludesThinking(
            selectedProvider?.providerType,
            selectedExternal?.modelId,
          );
        adoptedExternalCheckpointRef.current = meta?.adoptOnly ? value : null;
        const adoptedThinking = meta?.adoptOnly
          ? (threadScopedOverride("reasoningEnabled") ?? store.reasoningEnabled)
          : store.reasoningEnabled;
        // Mirror of sibling useEffect: Anthropic/OpenAI get Search on by default; others stay off.
        const searchOnByDefault =
          supportsBuiltinWebSearch &&
          (selectedProvider?.providerType === "anthropic" ||
            selectedProvider?.providerType === "openai");
        const storedToolsEnabled =
          threadScopedOverride("toolsEnabled") ??
          loadOptionalBool(CHAT_TOOLS_ENABLED_KEY);
        const storedCodeToolsEnabled =
          threadScopedOverride("codeToolsEnabled") ??
          loadOptionalBool(CHAT_CODE_TOOLS_ENABLED_KEY);
        const storedWebFetchToolsEnabled =
          threadScopedOverride("webFetchToolsEnabled") ??
          loadOptionalBool(CHAT_WEB_FETCH_TOOLS_ENABLED_KEY);
        const supportsStudioToolsHere =
          providerModelSupportsStudioTools(
            selectedProvider?.providerType,
            selectedExternal?.modelId,
          ) === true;
        const canSearch = supportsBuiltinWebSearch || supportsStudioToolsHere;
        const canRunCode = codeToolCanRun({
          hostedCodeExecutionForThisTurn: supportsBuiltinCodeExecution,
          providerHostsCodeExecution: providerHostsCodeExecution(
            selectedProvider?.providerType,
            selectedProvider?.baseUrl,
            selectedProvider?.apiType,
          ),
          supportsStudioTools: supportsStudioToolsHere,
        });
        const nextToolsEnabled = canSearch
          ? isKimi
            ? false
            : (storedToolsEnabled ?? searchOnByDefault)
          : false;
        externalCapabilityPatch = {
          activeGgufVariant: null,
          ...loadedContextFields(null),
          activeNativePathToken: null,
          activeNativePathExpiresAtMs: null,
          // Clear previous-model counters, including per-thread copies, or stale stats show.
          contextUsage: null,
          contextUsageByThreadId: {},
          supportsReasoning: reasoningCaps.supportsReasoning,
          reasoningAlwaysOn: reasoningCaps.reasoningAlwaysOn,
          reasoningStyle: reasoningCaps.reasoningStyle,
          supportsReasoningOff: reasoningCaps.supportsReasoningOff,
          reasoningEffortLevels: effortLevels,
          reasoningEffortDefault: reasoningCaps.fallbackEffort ?? null,
          reasoningEffort: nextReasoningEffort,
          reasoningEnabled: reasoningCaps.supportsReasoning
            ? reasoningCaps.supportsReasoningOff
              ? isKimi
                ? true
                : adoptedThinking
              : true
            : adoptedThinking,
          ...connectionPreserveThinking(selectedProvider, selectedExternal?.modelId),
          supportsTools: supportsStudioToolsHere,
          supportsBuiltinWebSearch,
          supportsBuiltinCodeExecution,
          supportsBuiltinImageGeneration,
          supportsBuiltinWebFetch,
          toolsEnabled: nextToolsEnabled,
          codeToolsEnabled: canRunCode
            ? (storedCodeToolsEnabled ?? false)
            : false,
          webFetchToolsEnabled: supportsBuiltinWebFetch
            ? (storedWebFetchToolsEnabled ?? false)
            : false,
          ...(stillOnOpenRouterFree ? {} : { lastOpenRouterChosenModel: null }),
        };
        useChatRuntimeStore.setState(externalCapabilityPatch);
        return;
      }
      useChatRuntimeStore.setState({ lastOpenRouterChosenModel: null });
      const userPick = !meta?.adoptOnly;
      if (userPick) localPicksInFlightRef.current += 1;
      const picksAtStart = userPickCountRef.current;
      const intentAtStart = readModelLoadEpochs().intent;
      // Settings saved from another client live only on the server; started now to overlap the thread reads.
      const pickConfig =
        meta?.config || meta?.adoptOnly
          ? null
          : resolvePickConfig(
              meta?.loadId ?? value,
              value,
              meta?.ggufVariant,
              () => rememberedConfigFor({ id: value, ggufVariant: meta?.ggufVariant }),
            );
      // Restore the chat's own effort where the load applies its fields: anything after can abort.
      void (async () => {
        let showImageCompatibilityWarning = false;
        if (view.mode === "single" && activeThreadId) {
          const thread = await getStoredChatThread(activeThreadId);
          if (thread?.modelId && thread.modelId !== value) {
            const messages = await listStoredChatMessages(activeThreadId);
            if (messages.length > 0) {
              const hasImage = messages.some(messageHasImage);
              const targetModel = modelsFromStore.find(
                (model) => model.id === value,
              );
              showImageCompatibilityWarning =
                hasImage &&
                isKnownTextOnlySelection(
                  { isVision: meta?.isVision, isGguf: meta?.isGguf },
                  targetModel,
                );
            }
          }
        }

        if (showImageCompatibilityWarning) {
          toast.warning(translate("chatPage.toast.earlierImages"), {
            description:
              translate("chatPage.toast.earlierImagesDescription"),
            duration: 6000,
          });
        }
        const selection = {
          id: value,
          loadId: meta?.loadId,
          source: meta?.source,
          isLora: meta?.isLora,
          ggufVariant: meta?.ggufVariant,
          isDownloaded: meta?.isDownloaded || isSameLoadedModel,
          expectedBytes: meta?.expectedBytes,
          downloadPresentation: meta?.downloadPresentation,
          isGguf: meta?.isGguf,
          isVision: meta?.isVision,
          isDiffusion: meta?.isDiffusion,
          config: meta?.config ?? (pickConfig ? await pickConfig : null) ?? undefined,
          nativePathToken: meta?.nativePathToken,
          nativePathExpiresAtMs: meta?.nativePathExpiresAtMs,
          forceReload: meta?.forceReload ?? (isSameLoadedModel || undefined),
          pickedInChat: store.chatOwnsModel,
          adoptOnly: meta?.adoptOnly,
          stillWanted: meta?.stillWanted,
        };
        // A later pick, the API page's included, owns the load.
        if (
          userPick &&
          (userPickCountRef.current !== picksAtStart ||
            readModelLoadEpochs().intent !== intentAtStart)
        ) {
          return;
        }
        await stageOrLoad(selection);
      })().finally(() => {
        if (userPick) localPicksInFlightRef.current -= 1;
      });
    },
    [
      activeThreadId,
      externalProvidersForChat,
      loadNpuModel,
      modelsFromStore,
      readModelLoadEpochs,
      rememberedConfigFor,
      stageOrLoad,
      view,
      modelOperationInProgress,
      loadingModel,
      cancelLoadingForReplacement,
      invalidatePendingModelSelection,
      discardExternalReplacement,
      restoreConfigForExternalReplacement,

      isModelSelectionIntentCurrent,
      hubChatKey,
    ],
  );

  const handleModelPickerChange = useCallback(
    (value: string, meta: ModelSelectorChangeMeta) => {
      const store = useChatRuntimeStore.getState();
      const currentCheckpoint = store.params.checkpoint;
      const currentVariant = store.activeGgufVariant;
      const shownThreadId =
        view.mode === "single"
          ? (view.threadId ??
            newChatShownId ??
            (view.newThreadNonce ? newChatThreadId : activeThreadId) ??
            undefined)
          : (projectChatShownId ?? undefined);
      if (value && shownThreadId) {
        const variant =
          meta.ggufVariant !== undefined
            ? meta.ggufVariant
            : value === currentCheckpoint
              ? (currentVariant ?? null)
              : null;
        void persistChatModelSelection(
          shownThreadId,
          withoutNamedQuant(value, variant),
          variant,
        );
      }
      handleCheckpointChange(value, meta);
    },
    [
      activeThreadId,
      handleCheckpointChange,
      newChatShownId,
      newChatThreadId,
      projectChatShownId,
      view,
    ],
  );

  useEffect(() => {
    if (!active || !settingsHydrated || !chatModelRequest || search.new !== chatModelRequest.newChat) return;
    const store = useExternalProvidersStore.getState();
    if (store.chatModelRequest !== chatModelRequest) return;
    store.setChatModelRequest(null);
    handleCheckpointChange(chatModelRequest.checkpoint, { source: "external" });
  }, [active, chatModelRequest, handleCheckpointChange, search.new, settingsHydrated]);

  const handleReloadActiveModel = useCallback(
    (config: PerModelConfig) => {
      const checkpoint = inferenceCheckpoint;
      if (!checkpoint) return;
      const runtime = useChatRuntimeStore.getState();
      const activeLoadId = runtime.activeLoadId;
      const nativeToken = runtime.activeNativePathToken;
      const nativeExpiry = runtime.activeNativePathExpiresAtMs;
      // Native path tokens expire on the desktop host; an expired one fails opaquely, so re-select.
      if (nativeToken && nativeExpiry != null && Date.now() >= nativeExpiry) {
        toast.error(translate("chatPage.toast.modelAccessExpired"), {
          description: translate("chatPage.toast.modelAccessExpiredDescription"),
        });
        return;
      }
      handleCheckpointChange(checkpoint, {
        source: "local",
        isLora: activeModelIsLora,
        loadId: activeLoadId,
        ggufVariant: activeGgufVariant ?? undefined,
        // Without the token the reload treats the display label as a repo id and fails.
        nativePathToken: nativeToken ?? undefined,
        nativePathExpiresAtMs: nativeExpiry,
        isGguf: activeModelIsGguf,
        isDiffusion: activeModelIsDiffusion,
        isDownloaded: true,
        config,
        forceReload: true,
      });
    },
    [
      inferenceCheckpoint,
      activeGgufVariant,
      activeModelIsLora,
      activeModelIsGguf,
      activeModelIsDiffusion,
      handleCheckpointChange,
    ],
  );
  const handleLoadFailedModel = useCallback(
    (config: PerModelConfig, isDiffusion?: boolean) => {
      if (!failedModelLoad) return;
      handleModelPickerChange(failedModelLoad.id, {
        ...failedModelLoad.meta,
        config,
        isDiffusion,
        forceReload: true,
      });
    },
    [failedModelLoad, handleModelPickerChange],
  );
  const runSettingsOpen = active && modelConfigRequest === null && settingsOpen;
  const handleEject = useCallback(
    (modelId?: string) => {
      void ejectModel(modelId);
    },
    [ejectModel],
  );

  // Pinned open for tour steps so a stray click cannot dismiss it.
  const openModelSelector = useCallback(() => {
    if (!composerModelChipShown()) return;
    setModelSelectorLocked(true);
    setModelSelectorOpen(true);
  }, []);

  const closeModelSelector = useCallback(() => {
    setModelSelectorLocked(false);
    setModelSelectorOpen(false);
  }, []);

  const toggleModelSelector = useCallback(() => {
    if (modelSelectorLocked) return;
    setModelSelectorOpen((open) => !open && composerModelChipShown());
  }, [modelSelectorLocked]);

  const handleModelSelectorOpenChange = useCallback(
    (open: boolean) => {
      if (!open && modelSelectorLocked) return;
      setModelSelectorOpen(open);
    },
    [modelSelectorLocked],
  );
  const openSettings = useCallback(
    () => setSettingsOpen(true),
    [setSettingsOpen],
  );
  const closeSettings = useCallback(
    () => setSettingsOpen(false),
    [setSettingsOpen],
  );

  // Compare drops the header pickers, so the chord would toggle state nothing renders.
  const headerPickersShown = active && view.mode !== "compare";
  // This page stays mounted under a dialog, so `enabled` still says yes while the header is inert; without a
  // press-time check the chord opens a popover on the covered surface. Backgrounded, not "not in the foreground":
  // an unrendered layout is not a covered one. A claim, so a covered press still reaches the dialog.
  const chatUncovered = () => !isSurfaceBackgrounded(COMPOSER_INPUT_SELECTOR);
  useShortcut("openModelPicker", toggleModelSelector, {
    enabled: headerPickersShown,
    claims: chatUncovered,
  });
  // The same condition the switcher renders by, so the chord cannot open a control that is not there.
  const projectSwitcherShown = headerPickersShown && Boolean(currentProjectId);
  useShortcut("openProjectPicker", () => setProjectPickerOpen(true), {
    enabled: projectSwitcherShown,
    claims: chatUncovered,
  });
  // A picker left open would come back on the next visit as a ghost. Off-route is one way to leave it (this page
  // stays mounted), and so is entering Compare or a standalone chat taking the project away. Adjusted during
  // render, as React prescribes for derived state.
  if (!projectSwitcherShown && projectPickerOpen) {
    setProjectPickerOpen(false);
  }

  const shiftReasoningEffort = useCallback(
    (delta: number, wrap: boolean) => {
      const state = useChatRuntimeStore.getState();
      const levels = state.reasoningEffortLevels;
      // enable_thinking models keep levels populated but drop the effort; same test as the effort menu.
      const isEffort =
        state.reasoningStyle === "reasoning_effort" ||
        state.reasoningStyle === "enable_thinking_effort";
      if (!state.supportsReasoning || !isEffort || levels.length === 0) {
        toast.info(translate("chatPage.toast.noReasoningEffort"));
        return;
      }
      const current = levels.indexOf(
        levels.includes(state.reasoningEffort)
          ? state.reasoningEffort
          : (state.reasoningEffortDefault ?? state.reasoningEffort),
      );
      // The level in force may be gone after a load (indexOf -1); the first press picks the lowest.
      if (current === -1) {
        state.setReasoningEffort(levels[0]);
        return;
      }
      const from = current;
      const next = wrap
        ? (from + delta + levels.length) % levels.length
        : Math.min(Math.max(from + delta, 0), levels.length - 1);
      if (levels[next] === state.reasoningEffort) return;
      state.setReasoningEffort(levels[next]);
    },
    [],
  );
  useShortcut("cycleReasoningEffort", () => shiftReasoningEffort(1, true), {
    enabled: active,
    claims: chatUncovered,
  });
  useShortcut("increaseReasoningEffort", () => shiftReasoningEffort(1, false), {
    enabled: active,
    claims: chatUncovered,
  });
  useShortcut(
    "decreaseReasoningEffort",
    () => shiftReasoningEffort(-1, false),
    { enabled: active, claims: chatUncovered },
  );

  const { isMobile, pinned } = useSidebar();
  const researchShown = isMobile
    ? openResearchRunId === latestResearchRunId
    : researchTabShown;
  // After the chat key effect, so the tab lands in the chat on screen.
  useEffect(() => {
    if (!active || !search.live) return;
    if (isMobile) setEditorPreviewOpen(true);
    else useBrowserStore.getState().openInternal("editor");
  }, [active, search.live, isMobile]);
  // The tour hold is never persisted, so a tour cannot rewrite the user's pin.
  const showSidebarForTour = holdSidebarPinned;
  const restoreSidebarAfterTour = releaseSidebarPinned;

  const enterCompare = useCallback(() => {
    viewBeforeCompareRef.current = { ...search };
    useChatRuntimeStore.getState().setActiveThreadId(null);
    useChatRuntimeStore.getState().setContextUsage(null);
    navigate({
      to: "/chat",
      search: {
        compare: crypto.randomUUID(),
        ...(currentProjectId ? { project: currentProjectId } : {}),
      },
    });
  }, [currentProjectId, navigate, search]);

  const exitCompare = useCallback(() => {
    // the composer and menu exit paths rely on the last non-compare view.
    const saved = viewBeforeCompareRef.current ?? lastNonCompareViewRef.current;
    if (!saved?.thread && !saved?.project) applyTemporaryChatDefault();
    // direct compare URLs have no saved view, so return to a fresh chat.
    if (!saved) {
      navigate({ to: "/chat" });
      return;
    }
    viewBeforeCompareRef.current = null;
    navigate({ to: "/chat", search: saved });
    const threadId =
      saved.thread ?? useChatRuntimeStore.getState().activeThreadId;
    if (threadId) {
      void listStoredChatMessages(threadId)
        .then((messages) => {
          const store = useChatRuntimeStore.getState();
          const branch = orderBySelectedBranch(
            messages,
            savedBranchHead(threadId, messages),
          );
          const checkpoint = store.params.checkpoint;
          const localWindow =
            checkpoint && !isExternalModelId(checkpoint) ? store.loadedContextLength : null;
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
          // key usage by the restored thread because this read can outlast a thread switch.
          store.setThreadContextUsage(threadId, usage);
          if (store.activeThreadId === threadId) {
            store.setContextUsage(usage);
            if (usage.estimated) void refreshContextUsage({ threadId });
          }
        })
        .catch((error) => {
          if (!isExpectedBackgroundChatStorageError(error)) {
            throw error;
          }
        });
    }
  }, [navigate]);

  const models = useMemo<ModelOption[]>(
    () =>
      modelsFromStore.map((model) => ({
        id: model.id,
        name: model.name,
        description: model.description,
        isGguf: model.isGguf,
      })),
    [modelsFromStore],
  );
  const lastOpenRouterChosenModel = useChatRuntimeStore(
    (s) => s.lastOpenRouterChosenModel,
  );
  const claudeAgentNames = useClaudeAgentModelNames((s) => s.names);
  const modelNamesVersion = useModelDisplayNamesVersion();
  const externalModels = useMemo<ExternalModelOption[]>(
    () =>
      externalProvidersForChat
        .filter((provider) => !isDecisionConnection(provider))
        .sort(
          (a, b) =>
            getExternalProviderDropdownRank(a.providerType) -
            getExternalProviderDropdownRank(b.providerType),
        )
        .flatMap((provider) =>
          provider.models.map((model) => {
            // OpenRouter free router: show `openrouter:<chosen>` minus `/free` and the org prefix.
            let displayName = connectionModelLabel(
              provider.providerType,
              model,
              claudeAgentNames,
            );
            if (
              provider.providerType === "openrouter" &&
              model === "openrouter/free" &&
              lastOpenRouterChosenModel
            ) {
              const lastSlash = lastOpenRouterChosenModel.lastIndexOf("/");
              const shortChosen =
                lastSlash >= 0
                  ? lastOpenRouterChosenModel.slice(lastSlash + 1)
                  : lastOpenRouterChosenModel;
              displayName = `openrouter:${shortChosen}`;
            }
            return {
              id: buildExternalModelId(provider.id, model),
              name: displayName,
              providerId: provider.id,
              providerName: provider.name,
              providerType: provider.providerType,
            };
          }),
        ),
    [
      externalProvidersForChat,
      lastOpenRouterChosenModel,
      claudeAgentNames,
      modelNamesVersion,
    ],
  );
  // An unticked model looks like a withdrawn one; the connection's cached catalog tells them apart.
  const externalConnections = useMemo<ExternalConnectionRef[]>(
    () =>
      connectionsEnabled
        ? externalProviders.map((provider) => ({
            id: provider.id,
            name: provider.name,
            providerType: provider.providerType,
            availableModels: provider.availableModels,
          }))
        : [],
    [connectionsEnabled, externalProviders],
  );

  const localModelInventory = useDeviceInventorySources(["localModels"], {
    enabled: active,
  });
  const localModels = useMemo<LoraModelOption[]>(
    () => chatLocalModelOptions(localModelInventory.localModels.rows),
    [localModelInventory.localModels.rows],
  );

  const refreshLocalModels = useCallback(() => {
    void localModelInventory.refresh();
  }, [localModelInventory.refresh]);

  const refreshModelLists = useCallback(
    (deletedModel?: DeletedModelRef) => {
      const { checkpoint } = useChatRuntimeStore.getState().params;
      const activeGgufVariant =
        useChatRuntimeStore.getState().activeGgufVariant;
      if (
        modelMatchesDeleted(
          { id: checkpoint, ggufVariant: activeGgufVariant },
          deletedModel,
        )
      ) {
        useChatRuntimeStore.getState().clearCheckpoint();
      }
      void refresh();
      refreshLocalModels();
    },
    [refresh, refreshLocalModels],
  );

  const loraModels = useMemo<LoraModelOption[]>(() => {
    const fromLoras = lorasFromStore.map((lora) => ({
      id: lora.id,
      name: lora.name,
      baseModel: lora.baseModel,
      updatedAt: lora.updatedAt,
      source: lora.source,
      exportType: lora.exportType,
      sizeBytes: lora.sizeBytes,
      audioType: lora.audioType,
      ggufBase: lora.ggufBase,
    }));
    return [...fromLoras, ...localModels];
  }, [lorasFromStore, localModels]);

  const composerPickerSource = useMemo<ComposerModelPickerSource>(
    () => ({
      models,
      loraModels,
      lorasFromChatStore: true,
      externalModels,
      onPick: handleModelPickerChange,
      eject: handleEject,
      ejectAll: () => void ejectAllModels(),
      externalConnections,
      // Chat has no header picker: the shortcut, tour and Hub's Run open this one.
      // Not under Compare, whose hidden base view keeps this composer mounted.
      open:
        active &&
        view.mode !== "compare" &&
        (modelSelectorOpen || modelConfigRequest !== null),
      onOpenChange: handleModelSelectorOpenChange,
      configRequest: modelConfigRequest ?? ownedConfigRequest,
      onConfigRequestAdopted: handleModelConfigRequestAdopted,
      onFoldersChange: refreshLocalModels,
      onModelsChange: refreshModelLists,
      deleteDisabled: modelOperationInProgress,
      activeModelConfig: activeModelConfig ?? null,
      loadedContextLength: loadedContextLength ?? null,
      loaded: chatModelLoaded({
        checkpoint: inferenceCheckpoint,
        isExternalModel: isExternalModelId(inferenceCheckpoint),
        residentCheckpoint,
      }),
    }),
    [
      models,
      loraModels,
      externalModels,
      handleModelPickerChange,
      handleEject,
      ejectAllModels,
      externalConnections,
      active,
      view.mode,
      modelSelectorOpen,
      modelConfigRequest,
      ownedConfigRequest,
      handleModelSelectorOpenChange,
      handleModelConfigRequestAdopted,
      refreshLocalModels,
      refreshModelLists,
      modelOperationInProgress,
      activeModelConfig,
      loadedContextLength,
      inferenceCheckpoint,
      residentCheckpoint,
    ],
  );

  const selectableModelIds = useMemo(
    () =>
      new Set<string>([
        ...models.map((model) => model.id),
        ...loraModels.map((model) => model.id),
        ...externalModels.map((model) => model.id),
      ]),
    [models, loraModels, externalModels],
  );

  // Pass the row metadata as the picker does: local/fine-tuned rows are in no list, so the bare id
  // loads with different arguments.
  const handleSwitchBackToChatModel = useCallback(
    (target: ChatModelSwitchTarget) => {
      handleCheckpointChange(
        target.modelId,
        chatModelSwitchMeta(target, loraModels),
      );
    },
    [handleCheckpointChange, loraModels],
  );
  // Opening a chat may only take a slot that already serves its model as is: a reload stays a click.
  const handleAutoSwitchToChatModel = useCallback(
    (target: ChatModelSwitchTarget, stillWanted: () => boolean) => {
      const picks = picksAtOpenRef.current;
      const openThreadId = noticeOpenKey;
      if (openThreadId && persistChatModelSelection.isPending(openThreadId)) {
        return persistChatModelSelection.whenSettled(openThreadId);
      }
      handleCheckpointChange(target.modelId, {
        ...chatModelSwitchMeta(target, loraModels),
        isDownloaded: true,
        adoptOnly: true,
        stillWanted: () =>
          stillWanted() &&
          userPickCountRef.current === picks &&
          localPicksInFlightRef.current === 0 &&
          !(openThreadId && persistChatModelSelection.isPending(openThreadId)),
      });
      return null;
    },
    [handleCheckpointChange, loraModels, noticeOpenKey],
  );

  const restoreNewChatModel = useCallback(() => {
    const store = useChatRuntimeStore.getState();
    const { modelId, ggufVariant, loadId, nativePathToken, nativePathExpiresAtMs } =
      store.newChatModel;
    if (isOnNewChatModel(store)) return;
    if (selectableModelIds.has(modelId) && isExternalModelId(modelId)) {
      handleCheckpointChange(modelId, { source: "external", adoptOnly: true });
      return;
    }
    const previous = {
      checkpoint: store.params.checkpoint,
      ggufVariant: store.activeGgufVariant,
    };
    useChatRuntimeStore.setState({
      activeLoadId: loadId,
      activeNativePathToken: nativePathToken,
      activeNativePathExpiresAtMs: nativePathExpiresAtMs,
      lastOpenRouterChosenModel: null,
    });
    if (modelId && !isExternalModelId(modelId)) {
      store.setCheckpoint(modelId, ggufVariant);
    } else {
      forgetNewChatModel();
      store.clearCheckpoint({ persist: false, preserveChatRuns: true });
    }
    void refresh({ includeLoras: false, preserveIdleUnloaded: true, previous });
  }, [handleCheckpointChange, refresh, selectableModelIds]);
  const onNewChatModel = useChatRuntimeStore(isOnNewChatModel);
  const restoresNewChatModel =
    active &&
    !chatOwnsModel &&
    !modelOperationInProgress &&
    !onNewChatModel &&
    (activeThreadId === null || isAssistantLocalThreadId(activeThreadId));
  useEffect(() => {
    if (restoresNewChatModel) restoreNewChatModel();
  }, [restoresNewChatModel, restoreNewChatModel]);
  const restoreNewChatModelRef = useRef(restoreNewChatModel);
  useEffect(() => {
    restoreNewChatModelRef.current = restoreNewChatModel;
  }, [restoreNewChatModel]);
  useEffect(() => {
    if (!noticeOpenKey || modelOperationInProgress) return;
    let open = true;
    void getStoredChatThread(noticeOpenKey)
      .then((thread) => {
        const picked = userPickCountRef.current !== picksAtOpenRef.current;
        if (open && thread && !thread.modelId && !picked) restoreNewChatModelRef.current();
      })
      .catch(() => undefined);
    return () => {
      open = false;
    };
  }, [noticeOpenKey, modelOperationInProgress]);

  const inventoryRefreshStartedRef = useRef(false);
  const refreshDeferredModelInventories = useCallback(() => {
    inventoryRefreshStartedRef.current = true;
    void refresh({ includeLoras: true });
    void localModelInventory.refreshIfOlderThan(INVENTORY_FRESHNESS_WINDOW_MS);
  }, [refresh, localModelInventory.refreshIfOlderThan]);

  useEffect(() => {
    if (getTrainingCompareHandoff()) return;
    const controller = new AbortController();
    // Models and status only: a hanging LoRA scan would empty the picker via Promise.all.
    void refresh({
      includeLoras: false,
      signal: controller.signal,
      waitForServerModel: !useChatRuntimeStore.getState().params.checkpoint,
    });
    const timeoutId = window.setTimeout(() => {
      if (!inventoryRefreshStartedRef.current) {
        refreshDeferredModelInventories();
      }
    }, 1200);
    return () => {
      controller.abort();
      window.clearTimeout(timeoutId);
    };
  }, [refresh, refreshDeferredModelInventories]);

  useEffect(() => {
    if (!active || !modelSelectorOpen) return;
    refreshDeferredModelInventories();
  }, [active, modelSelectorOpen, refreshDeferredModelInventories]);

  useEffect(() => {
    // ChatPage no longer remounts on navigation, so re-check the handoff on return.
    if (!active) return;
    const handoff = getTrainingCompareHandoff();
    if (!handoff) return;
    console.info("[chat-handoff] received", handoff);
    function clearHandoff(): void {
      clearTrainingCompareHandoff();
    }

    let canceled = false;
    void (async () => {
      try {
        console.info("[chat-handoff] refreshing models+loras");
        await refreshRef.current();
        if (canceled) return;

        const state = useChatRuntimeStore.getState();
        const target = pickTrainingCompareTarget(state.loras, handoff);
        const selectWithConfig = async (
          selection: Pick<
            SelectedModelInput,
            "id" | "isLora" | "isDownloaded"
          >,
        ) => {
          const previousConfig = currentRuntimePerModelConfig({
            includeMaxSeqLength: true,
          });
          const remembered = rememberedConfigFor(selection);
          const hasAppliedConfig = applyModelLoadConfigToRuntime(remembered);
          await selectModelRef.current({
            ...selection,
            ...(hasAppliedConfig ? { keepSpeculative: true } : {}),
            previousConfig,
            // The runtime mirror carries no launch flags, so /load has nothing to inherit them from.
            ...(remembered ? { config: remembered } : {}),
          });
        };
        if (target) {
          const selection = trainingCompareSelection(target);
          console.info("[chat-handoff] loading trained model", {
            ...selection,
            baseModel: target.baseModel,
          });
          await selectWithConfig(selection);
          if (canceled) return;
          useChatRuntimeStore.getState().setActiveThreadId(null);
          useChatRuntimeStore.getState().setContextUsage(null);
          navigate({ to: "/chat", search: { compare: crypto.randomUUID() } });
          clearHandoff();
          console.info("[chat-handoff] loaded trained model + opened compare");
          return;
        }

        if (
          handoff.baseModel &&
          state.models.some((model) => model.id === handoff.baseModel)
        ) {
          console.info("[chat-handoff] no lora match, loading base", {
            id: handoff.baseModel,
          });
          await selectWithConfig({ id: handoff.baseModel, isLora: false });
          if (canceled) return;
        } else {
          console.warn("[chat-handoff] no lora/base match found", {
            requestedBaseModel: handoff.baseModel,
            loraCount: state.loras.length,
            modelCount: state.models.length,
          });
        }
        clearHandoff();
        console.info("[chat-handoff] completed");
      } catch (error) {
        console.error("[chat-handoff] failed", error);
        clearHandoff();
      }
    })();

    return () => {
      canceled = true;
    };
  }, [active, navigate, rememberedConfigFor]);

  const tourSteps = useMemo(
    () =>
      // eslint-disable-next-line react-hooks/refs -- buildChatTourSteps stores callbacks without invoking them during render.
      buildChatTourSteps({
        canShowNav: !isMobile,
        canCompare,
        openModelSelector,
        closeModelSelector,
        openSettings,
        closeSettings,
        enterCompare,
        exitCompare,
      }).map((step) =>
        step.target === "navbar"
          ? {
              ...step,
              onEnter: showSidebarForTour,
              onExit: restoreSidebarAfterTour,
            }
          : step,
      ),
    [
      canCompare,
      closeModelSelector,
      closeSettings,
      enterCompare,
      exitCompare,
      isMobile,
      openModelSelector,
      openSettings,
      restoreSidebarAfterTour,
      showSidebarForTour,
    ],
  );

  const tour = useGuidedTourController({
    id: "chat",
    steps: tourSteps,
    enabled: active,
  });

  useEffect(() => {
    if (tour.open) return;
    if (!modelSelectorLocked) return;
    const timeoutId = window.setTimeout(() => {
      setModelSelectorLocked(false);
      setModelSelectorOpen(false);
    }, 0);
    return () => window.clearTimeout(timeoutId);
  }, [modelSelectorLocked, tour.open]);

  const projectOverview = view.mode === "project" && projectChatShownId === null;
  const hasConversationLayout = view.mode === "single" || projectChatShownId !== null;
  const showBrowserOverlay =
    active &&
    browserOpen &&
    (view.mode === "compare" ||
      isMobile ||
      (projectOverview &&
        projectBrowserBaseline !== null &&
        browserOpenSequence > projectBrowserBaseline));
  const panelToggle =
    view.mode === "single" || view.mode === "project" ? (
      <BrowserToggleButton
        active={active}
        besideChat={hasConversationLayout}
        overlaid={showBrowserOverlay}
      />
    ) : null;
  const settingsDockTaken = useRunSettingsDock((state) => state.slot !== null);
  const activityDocked = useActivityDocked() && active && hasConversationLayout;
  const showContextMeter =
    showContextWindowUsage &&
    (view.mode === "single" ||
      (view.mode === "project" && activeThreadId != null)) &&
    Boolean(contextUsage || contextWindowKnown);
  const actionsInSettings = runSettingsOpen && !isCompactLayout && !settingsDockTaken;
  const panelOnRight = useBrowserPrefsStore((state) => state.chatSide !== "right");
  const panelDocked = useBrowserStore((state) => state.open && !state.floating);
  const headerActions = (
    <>
      {view.mode === "single" && incognito ? (
        <SaveTemporaryChatMenu
          className="mr-[calc(6px*var(--ui-space-scale,1))]"
          onDiscard={toggleIncognito}
        />
      ) : null}
      {view.mode === "single" ||
      (view.mode === "project" && projectChatShownId != null) ? (
        <ChatFilesMenu />
      ) : null}
      {view.mode === "single" ? <ChatViewMenu threadId={activeThreadId} /> : null}
      {view.mode === "single" && (
        <ChatHeaderMenu temporary={incognito} onToggleTemporary={toggleIncognito} />
      )}
    </>
  );
  const researchToggle =
    view.mode === "single" &&
    latestResearchRunId &&
    latestResearchRunStatus ? (
      <Tooltip>
        <TooltipPrimitive.Trigger asChild={true}>
          <button
            type="button"
            onClick={() => {
              if (researchShown) {
                if (researchTabId) useBrowserStore.getState().closeTab(researchTabId, true);
                closeResearchPanel();
                return;
              }
              setSettingsOpen(false);
              openResearchPanel(latestResearchRunId);
            }}
            className="relative flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-full text-nav-fg transition-colors hover:bg-nav-surface-hover hover:text-black focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:hover:text-white"
            aria-label={t("chatPage.openResearchActivity")}
            aria-pressed={researchShown}
          >
            <HugeiconsIcon
              icon={Telescope02Icon}
              className="size-icon"
              strokeWidth={1.75}
            />
            {!['completed', 'failed', 'cancelled'].includes(latestResearchRunStatus) ? (
              <span className="absolute right-1 top-1 size-1.5 rounded-full bg-primary ring-2 ring-background" />
            ) : null}
          </button>
        </TooltipPrimitive.Trigger>
        <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
          {t("chatPage.researchActivity")}
        </TooltipContent>
      </Tooltip>
    ) : null;

  const modelInfoRepoId =
    view.mode !== "compare" && activeModelConfig && !modelLoading
      ? hubRepoIdFor(inferenceCheckpoint)
      : null;

  return (
    <ChatActiveContext.Provider value={active}>
    {/* Before adoption sets handoffOwnsPicker, the pending request is what holds the picker open. */}
    <ChatComposerFocusableContext.Provider
      value={modelConfigRequest === null && !handoffOwnsPicker}
    >
    <ComposerModelPickerContext.Provider value={composerPickerSource}>
    <div data-chat-page-root="" className="relative flex min-h-0 min-w-0 flex-1 basis-0 overflow-hidden bg-background">
      {/* Portaled surfaces escape the hidden wrapper, so gate them on `active`. */}
      {active && <GuidedTour {...tour.tourProps} />}
      {/* One app-level mount driven by global state, or Compare's composers each render a copy. */}
      {active && <BypassPermissionsConfirmDialog />}
      {active && <RootSandboxSetupDialog />}
      <AppsPageShortcut />
      <div
        ref={trackThreadScroll}
        data-thread-scroll-host=""
        data-chat-content-root=""
        className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden"
      >
        <NativeModelDropOverlay state={nativeModelDropState} />
        {view.mode !== "compare" && (
          <div
            aria-hidden
            data-side-panel-inset=""
            className="chat-header-fade pointer-events-none absolute left-[var(--studio-side-panel-left,0px)] right-[calc(var(--thread-scrollbar-gutter,10px)+var(--studio-side-panel-width,0px))] top-[var(--studio-content-top-inset,0px)] z-20 h-[calc(var(--studio-chat-header-height,48px)+var(--chat-header-fade-tail))]"
          />
        )}
        <div
          data-side-panel-inset=""
          className={cn(
            "pointer-events-none absolute top-[var(--studio-content-top-inset,0px)] left-[var(--studio-side-panel-left,0px)] right-[calc(var(--thread-scrollbar-gutter,10px)+var(--studio-side-panel-width,0px))] z-40 flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-start pt-[var(--studio-chat-header-padding-top,11px)] pr-[calc(max(0px,var(--studio-top-bar-end)-var(--thread-scrollbar-gutter,10px))+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))]",
            isMobile
              ? "pl-12"
              : pinned
                ? "pl-2"
                : isTauri
                  ? "pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]"
                  : "pl-[calc(0.5rem*var(--ui-space-scale,1)+max(0px,var(--studio-mac-traffic-light-inset,0px)-var(--sidebar-width-icon,3rem)))]",
            view.mode === "compare" &&
              "right-[var(--thread-scrollbar-gutter,10px)] left-auto w-auto pl-0",
          )}
        >
          <div data-wallpaper-chrome-controls="" data-chat-model-controls="" className={cn("group/chat-model-controls pointer-events-auto flex min-w-0 items-center gap-1", activityDocked && "max-w-[45%]")}>
            {isTauri && !isMobile && !pinned && view.mode !== "compare" && (
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                title={t("chatPage.newChat")}
                aria-label={t("chatPage.newChat")}
                data-chat-new-chat=""
                onClick={handleDesktopNewChat}
                className="!size-[calc(30px*var(--ui-space-scale,1))] shrink-0 rounded-full text-muted-foreground"
              >
                <HugeiconsIcon
                  icon={PencilEdit02Icon}
                  strokeWidth={1.75}
                  className="size-icon"
                />
              </Button>
            )}
            {view.mode === "single" && !currentProjectId && !incognito && (
              <ChatTitleMenu threadId={activeThreadId} />
            )}
            {/* Beside the title, so the portraits read as part of it. */}
            {view.mode === "single" && !currentProjectId ? (
              <CastChip
                threadId={activeThreadId}
                expanded={settingsOpen}
                onToggle={toggleCastPanel}
              />
            ) : null}
            {view.mode === "single" && (
              <ChatModelNotice
                active={active}
                threadId={view.threadId ?? newChatThreadId ?? undefined}
                checkpoint={inferenceCheckpoint}
                activeGgufVariant={activeGgufVariant}
                selectableModelIds={selectableModelIds}
                loadedModels={loadedModels}
                onSwitch={handleSwitchBackToChatModel}
                onAutoSwitch={handleAutoSwitchToChatModel}
              />
            )}
            <Suspense fallback={null}>
              {view.mode !== "compare" && voiceMode === "active" && (
                <VoicePanel />
              )}
            </Suspense>
            {view.mode !== "compare" && currentProjectId && (
              <nav
                aria-label={t("chatPage.projectLocation")}
                className="flex h-[var(--studio-chat-control-height,34px)] min-w-0 items-center gap-1.5 self-center text-ui-13p5 tracking-nav text-muted-foreground"
              >
                <ProjectSwitcher
                  currentProject={currentProject}
                  projects={projects}
                  isLoading={projectsLoading}
                  loadFailed={projectsLoadFailed}
                  onSelectProject={openProjectLanding}
                  onViewAllProjects={openProjectsList}
                  open={projectPickerOpen}
                  onOpenChange={setProjectPickerOpen}
                />
                {currentProject && activeThreadId ? (
                  <ChatTitleMenu
                    threadId={incognito ? null : activeThreadId}
                    fallback={
                      <span className="min-w-0 truncate">
                        {currentChatTitle ?? t("chatPage.newChat")}
                      </span>
                    }
                  />
                ) : null}
              </nav>
            )}
            {view.mode === "single" && currentProjectId ? (
              <CastChip
                threadId={activeThreadId}
                expanded={settingsOpen}
                onToggle={toggleCastPanel}
              />
            ) : null}
            {pendingNativeModelIntent && view.mode !== "compare" ? (
              <NativeModelChip
                intent={pendingNativeModelIntent}
                nativeReadsDisabled={!nativePathLeasesSupported}
                onLoad={() =>
                  loadNativeModelIntent(
                    pendingNativeModelIntent,
                    translate("chatPage.loadingSelectedGguf"),
                  )
                }
              />
            ) : null}
            {loadingModel && loadToastDismissed ? (
              <ModelLoadInlineStatus
                label={
                  loadProgress?.phase === "starting"
                    ? t("chatPage.startingModel")
                    : loadingModel.isDownloaded || loadingModel.isCachedLora
                      ? t("chatPage.loadingModel")
                      : t("chatPage.downloadingModel")
                }
                title={
                  loadingModel.isDownloaded
                    ? t("chatPage.loadingFromCache", { model: loadingModel.displayName })
                    : loadingModel.isCachedLora
                      ? t("chatPage.loadingIntoMemory", { model: loadingModel.displayName })
                      : t("chatPage.loadingMayDownload", { model: loadingModel.displayName })
                }
                progressPercent={loadProgress?.percent}
                progressLabel={loadProgress?.label}
                onStop={cancelLoading}
              />
            ) : null}
            {!loadingModel && modelsError ? (
              <div
                className="relative top-0.5 pl-0.5"
                role="status"
                aria-live="polite"
              >
                <CopyableErrorChip message={modelsError} />
              </div>
            ) : null}
          </div>
          <div data-wallpaper-chrome-controls="" data-chat-header-actions="" className="pointer-events-auto ml-auto flex min-w-min max-w-max grow basis-0 items-center gap-1 *:shrink-0">
            {showContextMeter && !activityDocked ? (
              <div ref={setContextMeterHost} className="contents" />
            ) : null}
            {actionsInSettings ? null : headerActions}
            {settingsOpen && !isCompactLayout && !settingsDockTaken ? null : (
            <Tooltip>
              <TooltipPrimitive.Trigger asChild={true}>
                <button
                  type="button"
                  onClick={() => {
                    if (settingsOpen) {
                      setSettingsOpen(false);
                      return;
                    }
                    useResearchRunStore.getState().closePanel();
                    setSettingsOpen(true);
                  }}
                  className="flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-full text-nav-fg transition-colors hover:bg-nav-surface-hover hover:text-black dark:hover:text-white focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring aria-pressed:bg-nav-surface-hover aria-pressed:text-foreground"
                  aria-label={t("chatPage.runSettingsButton")}
                  aria-pressed={settingsOpen}
                  data-run-settings-toggle=""
                >
                  <HugeiconsIcon
                    icon={FilterHorizontalCircleIcon}
                    strokeWidth={1.75}
                    className="size-icon"
                  />
                </button>
              </TooltipPrimitive.Trigger>
              <TooltipContent
                side="bottom"
                sideOffset={6}
                className="tooltip-compact"
              >
                {t("chatPage.runSettingsButton")}
              </TooltipContent>
            </Tooltip>
            )}
            {actionsInSettings ? null : researchToggle}
            {panelToggle && !actionsInSettings ? (
              <span
                aria-hidden={true}
                className="-ms-1 w-[max(0px,calc(34px*var(--ui-space-scale,1)-var(--studio-side-panel-width,0px)))]"
              />
            ) : null}
          </div>
        </div>

        {/* One provider shared by the project and single views, never keyed on thread / nonce / project,
            so switching between them reattaches the live run instead of remounting the runtime and
            aborting generation (#8908). Any key here brings the bug back. Compare renders as a
            sibling so it hides this rather than unmounting it, since ComparePane builds its own
            providers and nesting throws. */}
        <LibraryAttachmentTargetContext.Provider value={active ? shownChatKey : null}>
        {baseView ? (
          <div
            className={
              baseBackgrounded
                ? "hidden"
                : "flex min-h-0 min-w-0 flex-1 basis-0 overflow-hidden"
            }
            inert={baseBackgrounded || undefined}
          >
            <div className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden">
            {activityDocked ? (
              <div className="absolute left-0 right-[var(--thread-scrollbar-gutter,10px)] top-[var(--studio-content-top-inset,0px)] z-20 flex h-[var(--studio-chat-header-height,48px)] items-start justify-end bg-background pr-[max(0px,calc(var(--spacing)*4-var(--thread-scrollbar-gutter,10px)))] pt-[var(--studio-chat-header-padding-top,11px)]">
                {showContextMeter ? (
                  <div ref={setContextMeterHost} className="contents" />
                ) : null}
              </div>
            ) : null}
            <BrowserOverlaidContext.Provider value={baseBackgrounded}>
            <ChatActiveContext.Provider value={active && !baseBackgrounded}>
              <ChatRuntimeProvider
                modelType="base"
                projectId={baseView.projectId}
                initialThreadId={
                  baseView.mode === "single" ? baseView.threadId : undefined
                }
                newThreadNonce={
                  baseView.mode === "project"
                    ? projectNewThreadNonce
                    : baseView.newThreadNonce
                }
                listThreads={false}
                backgrounded={baseBackgrounded}
                onInitialHistoryReady={
                  baseView.mode === "project"
                    ? markProjectRuntimeReady
                    : undefined
                }
                onCompactionCountChange={handleCompactionCountChange}
              >
                <NativeAttachmentDragContext.Provider
                  value={nativeModelDropState.status === "attach"}
                >
                  <NativeAttachmentTargetContext.Provider
                    value={baseAttachmentTargetKey}
                  >
                    <NativeAttachmentOwnerScopeContext.Provider
                      value={baseAttachmentOwnerScope}
                    >
                      {contextMeterHost && active && !baseBackgrounded && createPortal(
                        <LiveContextUsageBar
                          // Keyed like the adapter's run (resolvedThreadId || "__default"), local ids included.
                          liveThreadKey={activeThreadId ?? "__default"}
                          key={JSON.stringify([activeThreadId, inferenceCheckpoint])}
                          renderPanel={(renderUsage) => (
                            <Suspense fallback={renderUsage()}>
                              <ContextPanel
                                cloud={isExternalModel}
                                renderUsage={renderUsage}
                                memoryContextLength={isExternalModel ? cloudCompactionThreshold : (loadedContextLength ?? 4096)}
                                memoryConnection={isExternalModel ? memoryConnection : null}
                                compactAt={isExternalModel ? cloudCompactionThreshold : localCompactAt}
                                autoCompact={
                                  isExternalModel
                                    ? cloudCompactionThreshold !== null
                                      ? {
                                          window: cloudTriggerWindow,
                                          connectionPercent: connectionAutoCompactPercent,
                                          used: contextUsage?.recountedTokens ?? contextUsage?.contextTokens ?? contextUsage?.totalTokens ?? null,
                                        }
                                      : null
                                    : localCompactAt !== null
                                      ? {
                                          window: loadedContextLength ?? null,
                                          used: contextUsage?.recountedTokens ?? contextUsage?.contextTokens ?? contextUsage?.totalTokens ?? null,
                                        }
                                      : null
                                }
                              />
                            </Suspense>
                          )}
                          compactUnknownAsIcon={view.mode === "single"}
                          used={contextUsage?.recountedTokens ?? contextUsage?.contextTokens ?? contextUsage?.totalTokens ?? null}
                          total={isExternalModel ? cloudContextWindow : loadedContextLength}
                          cloud={isExternalModel}
                          compactAt={isExternalModel ? cloudCompactionThreshold : localCompactAt}
                          cached={usageRows.cached}
                          cacheWrites={usageRows.cacheWrites}
                          promptTokens={usageRows.promptTokens}
                          // A tool turn's completionTokens sums every pass; the context holds only the last one.
                          completionTokens={usageRows.completionTokens}
                          compactionCount={compactionCount}
                          isMlx={isServedByMlx(
                            Boolean(loadedIsGguf),
                            platformDeviceType,
                            platformChatOnlyReason,
                            platformMlxInference,
                          )}
                          contextEnforced={loadedContextEnforced}
                          contextUnboundedWhenBatched={loadedContextUnboundedWhenBatched}
                          parallelSlots={loadedParallelSlots}
                          contextBudget={loadedContextBudget}
                          estimated={contextUsage?.estimated}
                          onOpen={refreshContextBreakdown}
                          onClose={cancelContextBreakdownRefresh}
                          breakdown={
                            contextBreakdown &&
                            breakdownInScope(contextBreakdownKey, breakdownScope) &&
                            contextBreakdown.used ===
                              (contextUsage?.recountedTokens ?? contextUsage?.contextTokens ?? contextUsage?.totalTokens ?? null) &&
                            contextBreakdown.window === (isExternalModel ? cloudContextWindow : loadedContextLength)
                              ? contextBreakdown
                              : null
                          }
                          // The 30px of the header's icon buttons: the 33px control height centred them
                          // on a half pixel, which WebKit snaps a pixel low.
                          className="h-[calc(30px*var(--ui-space-scale,1))]"
                        />,
                        contextMeterHost,
                      )}
                      <ChatFilesBridge />
                      <WorkspaceBridges />
                      {baseView.mode === "project" ? (
                        <ProjectLanding
                          key={baseView.projectId}
                          projectId={baseView.projectId}
                          projectName={currentProject?.name ?? t("chatPage.projectFallback")}
                          items={currentProjectItems}
                          newThreadNonce={projectNewThreadNonce}
                          rotateNewThreadNonce={rotateProjectNewThreadNonce}
                          dataLoaded={currentProjectItemsLoaded && !projectsLoading}
                          runtimeReady={projectRuntimeReady}
                        />
                      ) : (
                        <>
                          <TemporaryChatSaveBridge />
                          <SingleContent threadId={baseView.threadId} />
                        </>
                      )}
                    </NativeAttachmentOwnerScopeContext.Provider>
                  </NativeAttachmentTargetContext.Provider>
                </NativeAttachmentDragContext.Provider>
              </ChatRuntimeProvider>
            </ChatActiveContext.Provider>
            </BrowserOverlaidContext.Provider>
            </div>
            {activityDocked ? <ActivitySidebar /> : null}
          </div>
        ) : null}
        {view.mode === "compare" ? (
          <CompareContent
            key={view.pairId}
            pairId={view.pairId}
            projectId={view.projectId}
            models={models}
            loraModels={loraModels}
            externalModels={externalModels}
            externalConnections={externalConnections}
            onFoldersChange={refreshLocalModels}
            onModelsChange={refreshModelLists}
            deleteDisabled={modelOperationInProgress}
            onExitCompare={exitCompare}
            loadPaneModel={selectModel}
            cancelPaneModelLoad={cancelLoading}
          />
        ) : null}
        <SideChatHost active={active} projectId={view.projectId} />
        </LibraryAttachmentTargetContext.Provider>
        {showBrowserOverlay ? <BrowserOverlay allowFullView={!projectOverview} /> : null}
        {active && isMobile && view.mode === "single" && editorPreviewOpen ? (
          <Sheet open onOpenChange={(open) => { if (!open) closeEditorPreview(); }}>
            <SheetContent
              side="right"
              showCloseButton={false}
              className="max-w-none p-0 data-[side=right]:w-full data-[side=right]:border-l-0 data-[side=right]:sm:max-w-none"
            >
              <SheetHeader className="sr-only">
                <SheetTitle>{t("chatPage.editorPreview")}</SheetTitle>
              </SheetHeader>
              <EditorPreviewPanel key={previewChatKey} threadId={previewThreadId} onClose={closeEditorPreview} />
            </SheetContent>
          </Sheet>
        ) : null}
      </div>

      <ChatProjectScopeContext.Provider value={view.projectId ?? null}>
      <ChatSettingsPanel
        open={runSettingsOpen}
        chatKey={nativeAttachmentTargetKey}
        actionsBefore={actionsInSettings ? headerActions : null}
        actionsAfter={
          actionsInSettings ? (
            <>
              {researchToggle}
              {panelToggle ? <span aria-hidden={true} className="size-[calc(30px*var(--ui-space-scale,1))]" /> : null}
            </>
          ) : null
        }
        onOpenChange={(open) => {
          setSettingsOpen(open);
        }}
        modelConfig={
          view.mode !== "compare" && activeModelConfig && !modelLoading ? (
            <SidebarModelConfig
              modelId={inferenceCheckpoint}
              ggufVariant={activeGgufVariant ?? null}
              isGguf={activeModelIsGguf}
              isLora={activeModelIsLora}
              isDiffusion={activeModelIsDiffusion}
              nativeContextLength={nativeContextLength}
              loadedContextLength={loadedContextLength}
              loadedConfig={activeModelConfig}
              onReload={handleReloadActiveModel}
            />
          ) : view.mode !== "compare" &&
            runSettingsOpen &&
            failedModelLoad &&
            !modelLoading &&
            !isExternalModel ? (
            <SidebarFailedLoadConfig
              id={failedModelLoad.id}
              displayName={failedModelLoad.displayName}
              meta={failedModelLoad.meta}
              onLoad={handleLoadFailedModel}
            />
          ) : null
        }
        modelInfo={
          modelInfoRepoId ? <ModelInfo repoId={modelInfoRepoId} /> : null
        }
        isExternalModel={isExternalModel}
        providerCapabilities={activeProviderCapabilities}
        activeExternalProvider={activeExternalProvider}
        onExternalProviderChange={(updatedProvider) => {
          setExternalProviders(
            externalProviders.map((provider) =>
              provider.id === updatedProvider.id ? updatedProvider : provider,
            ),
          );
        }}
        externalProviderType={activeExternalProviderType}
      />
      </ChatProjectScopeContext.Provider>
      {panelToggle ? (
        <div
          data-wallpaper-chrome-controls=""
          data-chat-header-actions={actionsInSettings || (panelDocked && panelOnRight) ? undefined : ""}
          className="pointer-events-none absolute top-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-padding-top,11px))] right-[calc(var(--studio-top-bar-end)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))] z-50 flex *:pointer-events-auto"
        >
          {panelToggle}
        </div>
      ) : null}
    </div>
    </ComposerModelPickerContext.Provider>
    </ChatComposerFocusableContext.Provider>
    </ChatActiveContext.Provider>
  );
}
