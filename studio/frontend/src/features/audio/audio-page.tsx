// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Stays mounted across tab switches (__root.tsx), so `active` gates polling, popovers and the recorder.

import {
  COMPOSER_CARD,
  COMPOSER_CHIPS,
  COMPOSER_MODEL,
  COMPOSER_MODEL_CHOOSE,
  ComposerModel,
  type AddChoice,
  AddMenu,
  TRAIN_TOOL,
  IdeasButton,
  IdeasLine,
  useOverPictures,
  usePromptIdeas,
  promptKindOf,
  COMPOSER_ROW,
  ComposerChipsSlot,
  CreateDock,
  CreateHeader,
  CreatePanel,
  MediaWall,
  WallViewer,
  TOOL_RAIL_PANE,
  ToolBar,
  ToolRail,
  WallControls,
  DictateButton,
  type WallPending,
  fileIdOf,
  useCreateView,
  wallPrompt,
  CREATE_PANEL_BODY,
} from "@/features/create";
import type { LibraryItem } from "@/features/library";
import { fullPrompt } from "@/features/library/api";
import { Copy01Icon } from "@/lib/copy-icon";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { HugeiconsIcon } from "@hugeicons/react";
import { Button } from "@/components/ui/button";
import { RailAdvancedSlot } from "./components/rail-advanced";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { MEDIA_RAIL_ROOT_ATTR, useMediaRailWidth } from "@/hooks/use-media-rail-width";
import { GuidedTour, useGuidedTourController } from "@/features/tour";
import { buildAudioTourSteps } from "./tour";
import { usePlatformStore } from "@/config/env";
import {
  type InferenceStatusResponse,
  buildExternalModelId,
  getInferenceStatus,
  servesMediaRequests,
  syncKeepModelsLoaded,
  useExternalProvidersStore,
} from "@/features/chat";
import { useHubInventory } from "@/features/hub";
import { useInventoryVersion } from "@/features/hub/stores/inventory-events";
import { ModelSelector } from "@/features/model-picker/components/model-selector";
import { ggufQuantLabel } from "@/features/model-picker/model-config/model-identity";
import { AUDIO_CATALOG } from "@/features/model-picker/components/model-selector/model-catalog";
import type {
  ExternalModelOption,
  ModelOption,
} from "@/features/model-picker/components/model-selector/types";
import { useVoiceSettingsStore } from "@/features/settings";
import {
  sttModelBytes,
  sttModelSize,
} from "@/features/settings/stores/stt-model-catalog";
import { usePersistedChoice } from "@/hooks/use-persisted-choice";
import {
  subscribeModelDeleted,
  subscribeModelLifecycle,
} from "@/lib/model-lifecycle-events";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { useShallow } from "zustand/react/shallow";

import {
  type AudioGalleryClip,
  audioInputAlive,
  fetchAudioBlob,
  setAudioSlotModel,
  uploadAudioInput,
} from "./api";
import {
  type AudioBusy,
  type AudioGenerationPhase,
  audioEjectAvailable,
  audioGenerationPresentation,
  audioLoadedSelection,
  deleteCoversRememberedModel,
  describeAudioSlot,
  rememberedModelIsGone,
  rememberedModelUnavailable,
  settledDeleteMarkers,
} from "./audio-page-policy";
import { type AudioSourceSelection, clipReference } from "./audio-run-request";
import { AUDIO_ACCEPT, AudioActiveProvider } from "./components/audio-source-input";
import {
  audioModelLabel,
  type CreateMode,
  spokenLength,
} from "./audio-workspace-utils";
import {
  audioCapabilityLine,
  audioModelsForTask,
  isMusicGenerationModel,
  musicGenerationRequiresCuda,
} from "./catalog";
import { audioFailureActions } from "./audio-failure-actions";
import { useLlamaUpdateCheck } from "@/hooks/use-llama-update-check";
import { ClipCard, type ClipSendHandlers } from "./components/clip-card";
import { sendClipToMusic } from "./components/music-send-to";
import { SaveVoiceDialog } from "./components/save-voice-dialog";
import { WithClip } from "./components/with-clip";
import { galleryCache, useAudioGallery, useWorkflowHistory } from "./hooks/use-audio-gallery";
import { RecommendedModelPicks } from "./components/recommended-model-picks";
import { useAudioHandoff } from "./hooks/use-audio-handoff";
import { useAudioModelSlot } from "./hooks/use-audio-model-slot";
import { useCloneGeneration } from "./hooks/use-clone-generation";
import { useConvertGeneration } from "./hooks/use-convert-generation";
import { adoptEditSource, useEditGeneration } from "./hooks/use-edit-generation";
import { useSeparateGeneration } from "./hooks/use-separate-generation";
import { useSpeakConnection } from "./hooks/use-speak-connection";
import { useSpeechGeneration } from "./hooks/use-speech-generation";
import { useSttSidecar } from "./hooks/use-stt-sidecar";
import { useTranscription } from "./hooks/use-transcription";
import {
  CloneFooter,
  CloneOutput,
  CloneRail,
  adoptReference,
} from "./pages/clone-page";
import { ConvertFooter, ConvertOutput, ConvertRail } from "./pages/convert-page";
import { EditFooter, EditOutput, EditRail } from "./pages/edit-page";
import { useMusicGeneration } from "./hooks/use-music-generation";
import { MusicRail } from "./pages/music-page";
import {
  SeparateFooter,
  SeparateOutput,
  SeparateRail,
} from "./pages/separate-page";
import {
  SpeakConnectionRail,
  SpeakRail,
} from "./pages/speak-page";
import { ClipMenuItems, type GenerateBlocker, TtsFooter } from "./pages/tts-workspace";
import { TranscribeFooter, TranscribeOutput, TranscribeRail } from "./pages/transcribe-page";
import type { SendTarget } from "./components/stem-mixer-types";
import { AUDIO_CPP_REPO, audioCppModelFor } from "./audio-cpp-catalog";
import { AUDIO_DEVICE_KEY } from "./audio-workspace-constants";
import { selectionExpired } from "./audio-run-request";
import type { AudioSourceInputHandle } from "./components/audio-source-input";
import type { AudioSourceStatus } from "./hooks/audio-source-state";
import { useAlignerDownload } from "./hooks/use-aligner-download";
import { useTranscribeCapabilities } from "./hooks/use-transcribe-capabilities";
import { useAddedRecording } from "./stores/added-recording";
import { useAudioTranscribeStore } from "./stores/audio-transcribe-store";
import {
  SPEAKERS_MODEL_NAME,
  connectionTranscribeModels,
  connectionTranscribeSwitches,
  transcribeSwitches,
} from "./transcribe-capabilities";
import {
  transcribeLanguageFor,
  transcribeLanguagesFor,
} from "./transcribe-languages";
import {
  type PageModelPrefs,
  type PageModelRow,
  pageModels,
  emptyStateModels,
  pickLabel,
  rowOnPage,
} from "./page-models";
import {
  catalogModelOption,
  catalogMoreRows,
  withCatalogPipelineTag,
} from "./audio-catalog-rows";
import { useAudioCatalog } from "./hooks/use-audio-catalog";
import {
  referenceTranscript,
  useAudioCloneStore,
} from "./stores/audio-clone-store";
import { useAudioConvertStore } from "./stores/audio-convert-store";
import { useAudioEditStore } from "./stores/audio-edit-store";
import { useAudioMusicStore } from "./stores/audio-music-store";
import { useAudioSeparateStore } from "./stores/audio-separate-store";
import { useAudioVoicesStore } from "./stores/audio-voices-store";
import { useAudioWorkspaceStore } from "./stores/audio-workspace-store";
import { clipSendTargets, transcriptSendTargets } from "./send-targets";
import { AudioToolPanels } from "./tools/tool-panel-host";
import type { TranscriptSource } from "./transcript-model";
import {
  AUDIO_WORKFLOWS,
  type AudioWorkflowId,
  audioWorkflowTab,
  clipWorkflow,
  loadedModelRunsWorkflow,
  slotForWorkflow,
  workflowForLoadedModel,
} from "./workflows";

const SPEAKERS_MODEL_REPO = `${AUDIO_CPP_REPO}/MOSS-Transcribe-Diarize-GGUF`;

const MODELS_BY_MODE: Record<CreateMode, ModelOption[]> = {
  speak: audioModelsForTask("tts"),
  transcribe: audioModelsForTask("stt"),
};

// Music GGUFs carry text-to-audio. The Hub rows it adds still pass the speech runtime gate.
const HUB_TASKS_BY_MODE = {
  speak: ["text-to-speech", "text-to-audio"],
  transcribe: ["automatic-speech-recognition"],
} as const;

let reuseSeq = 0;
const EXPIRED_AT = new Date(0).toISOString();

function reuseConvertInputs(clip: AudioGalleryClip) {
  const store = useAudioConvertStore.getState();
  const sourceId = clip.source_clip_id ?? clip.source_input_id ?? null;
  const name = clip.source_name ?? "Recording";
  const kept = sourceId
    ? {
        kind: clip.source_clip_id ? ("clip" as const) : ("input" as const),
        id: sourceId,
        name,
        durationS: null,
      }
    : null;
  // An upload expires within a day; re-upload the clip's kept copy. Empty until the live id lands.
  reuseSeq += 1;
  if (!clip.source_clip_id && clip.source_saved && sourceId) {
    const seq = reuseSeq;
    const untouched = () => seq === reuseSeq && useAudioConvertStore.getState().source === null;
    store.setSource(null);
    void fetchAudioBlob(
      `/api/inference/audio/gallery/${encodeURIComponent(clip.id)}/source/file`,
    )
      .then((blob) => uploadAudioInput(blob, name))
      .then(
        (record) => {
          if (!untouched()) return;
          store.setSource({
            kind: "input",
            id: record.id,
            name,
            durationS: record.duration_s,
            expiresAt: record.expires_at,
          });
        },
        () => {
          // The re-upload can fail for a transient reason: the kept id is expired only on a 404.
          if (!untouched() || !kept) return;
          void audioInputAlive(kept.id).then((alive) => {
            if (untouched())
              store.setSource(alive ? kept : { ...kept, expiresAt: EXPIRED_AT });
          });
        },
      );
  } else if (kept) {
    store.setSource(kept);
  }
  const target = clip.voice_id
    ? { kind: "voice" as const, id: clip.voice_id }
    : clip.target_clip_id
      ? { kind: "clip" as const, id: clip.target_clip_id }
      : clip.target_input_id
        ? { kind: "input" as const, id: clip.target_input_id }
        : null;
  if (target?.kind === "input") {
    // No kept copy to re-upload: check it still exists, else it reads as ready until a 404.
    const seq = reuseSeq;
    const named = { ...target, name: clip.reference_name ?? "Target voice", durationS: null };
    store.setTarget(null);
    void audioInputAlive(target.id).then((alive) => {
      if (seq !== reuseSeq || useAudioConvertStore.getState().target !== null) return;
      store.setTarget(alive ? named : { ...named, expiresAt: EXPIRED_AT });
    });
  } else if (target) {
    store.setTarget({
      ...target,
      name: clip.reference_name ?? "Target voice",
      durationS: null,
    });
  } else if (clip.target_builtin) {
    store.setBuiltinVoice(clip.target_builtin);
  }
}

const SPOKEN: ReadonlySet<string> = new Set(["speak", "clone", "music", "edit"]);
const TYPED: ReadonlySet<string> = new Set(["speak", "clone", "music"]);
const isSpoken = (item: LibraryItem) => promptKindOf(item) === "audio";

export function AudioPage({
  active = true,
  onInitialReady,
}: {
  active?: boolean;
  onInitialReady?: () => void;
}) {
  const initialReadySent = useRef(false);
  const [mode, setMode] = useState<CreateMode>("speak");
  const workflow = useAudioWorkspaceStore((state) => state.workflow);
  const pageWorkflow: AudioWorkflowId =
    slotForWorkflow(workflow) === mode
      ? workflow
      : mode === "transcribe"
        ? "transcribe"
        : "speak";
  const ttsWorkflow = pageWorkflow === "transcribe" ? "speak" : pageWorkflow;
  const workflowTab = audioWorkflowTab(pageWorkflow);
  const { rootStyle: railRootStyle } = useMediaRailWidth("audio");
  const tourSteps = useMemo(
    () => buildAudioTourSteps({ workflow: pageWorkflow }),
    [pageWorkflow],
  );
  const tour = useGuidedTourController({
    id: "audio",
    steps: tourSteps,
    enabled: active,
  });
  const [selectorOpen, setSelectorOpen] = useState(false);
  const [busy, setBusy] = useState<AudioBusy>(null);
  const busyRef = useRef<AudioBusy>(busy);
  busyRef.current = busy;
  const [generationPhase, setGenerationPhase] =
    useState<AudioGenerationPhase>(null);
  const generationPhaseRef = useRef<AudioGenerationPhase>(generationPhase);
  const updateGenerationPhase = useCallback(
    (nextPhase: AudioGenerationPhase) => {
      generationPhaseRef.current = nextPhase;
      setGenerationPhase(nextPhase);
    },
    [],
  );

  const [status, setStatus] = useState<InferenceStatusResponse | null>(null);
  const generateAbort = useRef<AbortController | null>(null);
  const handleStopGeneration = useCallback(() => {
    const controller = generateAbort.current;
    if (!controller || controller.signal.aborted) return;
    updateGenerationPhase("stopping");
    controller.abort();
  }, [updateGenerationPhase]);
  const ttsStatusRefreshGeneration = useRef(0);
  const selectedSpeaker = useRef<string | null>(null);
  const activeRef = useRef(active);
  activeRef.current = active;
  const modeRef = useRef(mode);
  modeRef.current = mode;

  const setAdvancedOpen = useCreateView((s) => s.setPanelOpen);
  const setViewing = useCreateView((s) => s.setViewing);
  const [advancedSlot, setAdvancedSlot] = useState<HTMLElement | null>(null);
  const [chipsSlot, setChipsSlot] = useState<HTMLElement | null>(null);
  // Read at load time; the handler below ejects so a change takes effect.
  const [audioDevice, setAudioDeviceState] = usePersistedChoice(
    AUDIO_DEVICE_KEY,
    "auto",
  );

  const refreshStatus = useCallback(async () => {
    const generation = ++ttsStatusRefreshGeneration.current;
    try {
      const next = await getInferenceStatus();
      if (generation !== ttsStatusRefreshGeneration.current) return;
      syncKeepModelsLoaded(next.multi_model_mode);
      const view = await describeAudioSlot(
        next,
        (model) => getInferenceStatus(undefined, model),
        selectedSpeaker.current,
      );
      if (generation !== ttsStatusRefreshGeneration.current) return;
      setAudioSlotModel(view.slotModel, view.slotLabel);
      setStatus(view.status);
    } catch {
      if (generation !== ttsStatusRefreshGeneration.current) return;
      setAudioSlotModel(null);
      // Do not leave Generate enabled against residency the backend can no longer confirm. A later
      // refresh adopts the recovered runtime.
      setStatus(null);
    }
  }, []);

  const isMac = usePlatformStore((s) => s.deviceType) === "mac";
  const cannotTrain = usePlatformStore((s) => s.isTrainUnavailable() && !s.capabilitiesUnknown());
  const audioCatalog = useAudioCatalog(active);
  const pagePrefs = useMemo<PageModelPrefs>(
    () => ({ isMac, catalog: audioCatalog.byId }),
    [isMac, audioCatalog.byId],
  );

  const {
    lastSttRepo,
    selectedSttRepo,
    setSelectedSttRepo,
    sttLoadedModel,
    sttLoadedEngine,
    downloadedSttArtifacts,
    selectedSttRepoRef,
    sttStatusRefreshGeneration,
    audioCppRuntime,
    sttLoadGeneration,
    sttGgufVariants,
    sttEngines,
    sttEngineFor,
    setLastSttRepo,
    sttLoadingGeneration,
    sttLoadAbort,
    deferredSttLoad,
    refreshSttStatus,
    sttSelected,
    sttReady,
    releaseTranscribeSelection,
    ejectTranscribeModel,
    readSttResidency,
    ensureSttLoaded,
  } = useSttSidecar({ setBusy, activeRef });

  const {
    transcript,
    transcribedName,
    transcriptModel,
    transcriptRecord,
    transcriptExported,
    transcriptionStartedAt,
    transcriptionFinishedAt,
    transcriptionStopping,
    setTranscriptionStopping,
    transcriptionProgress,
    transcriptError,
    transcriptDetails,
    speakerNames,
    transcriptionAbort,
    clearTranscript,
    confirmTranscriptReplacement,
    runTranscription,
    selectRecord,
    renameSpeaker,
    handleCopyTranscript,
    handleDownloadTranscript,
  } = useTranscription({
    activeRef,
    busyRef,
    setBusy,
    lastSttRepo,
    selectedSttRepoRef,
    setSelectedSttRepo,
    sttLoadedModel,
    sttLoadedEngine,
    ensureSttLoaded,
    setLastSttRepo,
    refreshSttStatus,
    sttEngineFor,
    readSttResidency,
    sttLoadGeneration,
  });

  const {
    fallbackClip,
    setFallbackClip,
    loadingMoreRef,
    clips,
    hasMore,
    selectedId,
    setSelectedId,
    srcById,
    peaksById,
    ensureClipSrc,
    retryClipSrc,
    refreshGallery,
    loadMore,
    selectClip,
    handleDeleteClip,
    handleDeleteGroup,
    handleArchiveClip,
    historyReorder,
    handleClearGallery,
    handleDownloadClip,
    handleDownloadFallbackClip,
    handleDownloadClipById,
    handleCopyPrompt,
  } = useAudioGallery({ active });

  // A Clone run, even a stopped one, can restart audio.cpp under another task: re-read it on arriving.
  useEffect(() => {
    if (active && ttsWorkflow === "convert" && initialReadySent.current) {
      void refreshStatus();
    }
  }, [active, ttsWorkflow, refreshStatus]);

  // Resync on activation: another tab may have loaded/unloaded models meanwhile.
  useEffect(() => {
    if (!active) return;
    if (initialReadySent.current) {
      void refreshStatus();
      void refreshSttStatus();
      void refreshGallery(undefined, galleryCache.clips.length);
      return;
    }
    let cancelled = false;
    void (async () => {
      const [initialClips] = await Promise.all([
        refreshGallery(),
        refreshStatus(),
        refreshSttStatus(),
      ]);
      const initialSelection =
        initialClips.find((clip) => clip.id === galleryCache.selectedId) ??
        initialClips[0];
      if (initialSelection) await ensureClipSrc(initialSelection);
      if (cancelled || initialReadySent.current) return;
      initialReadySent.current = true;
      onInitialReady?.();
    })();
    return () => {
      cancelled = true;
    };
  }, [
    active,
    ensureClipSrc,
    onInitialReady,
    refreshGallery,
    refreshStatus,
    refreshSttStatus,
  ]);

  // The loaded-models indicator can eject the model while the page stays active.
  useEffect(() => {
    if (!active) return;
    return subscribeModelLifecycle(({ runtime, loading }) => {
      if (loading) return;
      if (runtime === "chat") void refreshStatus();
      if (runtime === "stt") void refreshSttStatus();
    });
  }, [active, refreshStatus, refreshSttStatus]);

  // Transcribe lists On Device from the STT status, not the picker inventory: refresh it on cache changes.
  const inventoryVersion = useInventoryVersion();
  const seenInventoryVersion = useRef(inventoryVersion);
  useEffect(() => {
    if (!active || seenInventoryVersion.current === inventoryVersion) return;
    seenInventoryVersion.current = inventoryVersion;
    void refreshSttStatus();
  }, [active, inventoryVersion, refreshSttStatus]);

  const {
    replayQueuedTtsPick,
    transitionWorkflow,
    pendingTranscribeRelease,
    handleModelSelect,
    pickRecommendedModel,
    pickModelVariant,
    reloadOnCpu,
    setLoadFailureHandlers,
    handleEject,
    invalidatePendingTtsSelection,
    trainedTtsModels,
  } = useAudioModelSlot({
    selectedSpeaker,
    active,
    activeRef,
    busy,
    busyRef,
    setBusy,
    mode,
    setMode,
    modeRef,
    generationPhaseRef,
    handleStopGeneration,
    refreshStatus,
    audioDevice,
    isMac,
    status,
    releaseTranscribeSelection,
    ejectTranscribeModel,
    ensureSttLoaded,
    sttGgufVariants,
    sttEngines,
    sttEngineFor,
    refreshSttStatus,
    sttLoadedModel,
    selectedSttRepoRef,
    setSelectedSttRepo,
    deferredSttLoad,
    sttLoadingGeneration,
    sttLoadGeneration,
    sttLoadAbort,
    audioCppRuntime,
    selectedSttRepo,
    sttReady,
    sttStatusRefreshGeneration,
  });

  const [freshClipId, setFreshClipId] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const selectGeneratedClip = useCallback(
    (id: string, keepFallback?: boolean) => {
      selectClip(id, keepFallback);
      setFreshClipId(id);
      setAnnouncement("New clip ready.");
    },
    [selectClip],
  );
  const clearFreshClip = useCallback(() => setFreshClipId(null), []);
  useEffect(() => {
    if (busy === "generating") setAnnouncement("");
  }, [busy]);

  const speakConnection = useSpeakConnection(active && mode === "speak" && ttsWorkflow === "speak");
  const connection =
    mode === "speak" && ttsWorkflow === "speak"
      ? speakConnection.connection
      : null;

  const {
    prompt,
    setPrompt,
    audioInstructions,
    temperature,
    handleTemperatureChange,
    maxTokens,
    setMaxTokens,
    mossMaxSeconds,
    setMossMaxSeconds,
    setMinimaxMaxSeconds,
    mossFrameLimit,
    mossMaxSecondsLimit,
    ttsLoaded,
    musicGeneration,
    cudaMusicGeneration,
    musicNeedsDescription,
    lyricsOptional,
    musicRange,
    musicSeconds,
    samplingControls,
    audioOptionSpecs,
    audioOptionValues,
    handleAudioOptionChange,
    handleAudioOptionsReset,
    handleGenerate: handleSpeechGenerate,
    generationError,
    setGenerationError,
    toolContext,
    toolValues,
    handleToolValueChange,
    toolBlocker,
    claimedOptions,
    setAudioInstructions,
    advancedOptionSpecs,
    toolOptions,
  } = useSpeechGeneration({
    workflow: ttsWorkflow === "music" ? "music" : "speak",
    status,
    busyRef,
    setBusy,
    updateGenerationPhase,
    generateAbort,
    setMode,
    setAdvancedOpen,
    refreshStatus,
    activeRef,
    modeRef,
    refreshGallery,
    selectClip: selectGeneratedClip,
    setFallbackClip,
    setSelectedId,
    pendingTranscribeRelease,
    replayQueuedTtsPick,
    connection,
  });

  const music = useMusicGeneration({
    status,
    busyRef,
    setBusy,
    updateGenerationPhase,
    generateAbort,
    setMode,
    setAdvancedOpen,
    refreshStatus,
    activeRef,
    modeRef,
    refreshGallery,
    selectClip: selectGeneratedClip,
    setFallbackClip,
    setSelectedId,
    pendingTranscribeRelease,
    replayQueuedTtsPick,
    lyrics: prompt,
    description: audioInstructions,
    advancedOptionSpecs,
    audioOptionValues,
    toolOptions,
    toolBlocker,
    modelName: status?.active_model ? audioModelLabel(status.active_model) : null,
    musicLoaded: ttsLoaded && musicGeneration,
  });
  const musicStudio = ttsWorkflow === "music" && music.studio;
  const handleGenerate = musicStudio ? music.handleGenerate : handleSpeechGenerate;

  // Clone's Transcribe uses Transcribe's model, else one on disk, so it works without Settings.
  const lastSttDownloaded =
    lastSttRepo !== null &&
    downloadedSttArtifacts.some(
      (artifact) => artifact.repoId.toLowerCase() === lastSttRepo.toLowerCase(),
    );
  const cloneSttRepo =
    selectedSttRepo ??
    (lastSttDownloaded ? lastSttRepo : null) ??
    downloadedSttArtifacts[0]?.repoId ??
    lastSttRepo ??
    null;
  const cloneSttReady =
    cloneSttRepo !== null &&
    downloadedSttArtifacts.some(
      (artifact) => artifact.repoId.toLowerCase() === cloneSttRepo.toLowerCase(),
    );
  const clone = useCloneGeneration({
    status,
    busy,
    busyRef,
    setBusy,
    updateGenerationPhase,
    generateAbort,
    setMode,
    setAdvancedOpen,
    refreshStatus,
    activeRef,
    modeRef,
    refreshGallery,
    selectClip: selectGeneratedClip,
    setFallbackClip,
    setSelectedId,
    pendingTranscribeRelease,
    replayQueuedTtsPick,
    audioOptionValues,
    sttRepo: cloneSttRepo,
    sttReady: cloneSttReady,
    onClonePage: active && pageWorkflow === "clone",
  });
  const convert = useConvertGeneration({
    status,
    busyRef,
    setBusy,
    updateGenerationPhase,
    generateAbort,
    setMode,
    setAdvancedOpen,
    refreshStatus,
    activeRef,
    modeRef,
    refreshGallery,
    selectClip: selectGeneratedClip,
    setFallbackClip,
    setSelectedId,
    pendingTranscribeRelease,
    replayQueuedTtsPick,
    audioOptionValues,
    sttRepo: cloneSttRepo,
  });
  const edit = useEditGeneration({
    status,
    busyRef,
    setBusy,
    updateGenerationPhase,
    generateAbort,
    setMode,
    setAdvancedOpen,
    refreshStatus,
    activeRef,
    modeRef,
    refreshGallery,
    selectClip: selectGeneratedClip,
    setFallbackClip,
    setSelectedId,
    pendingTranscribeRelease,
    replayQueuedTtsPick,
    audioOptionValues,
    sttRepo: cloneSttRepo,
  });
  const separate = useSeparateGeneration({
    status,
    busyRef,
    setBusy,
    updateGenerationPhase,
    generateAbort,
    setMode,
    refreshStatus,
    activeRef,
    modeRef,
    audioDevice,
    refreshGallery,
    selectClip: selectGeneratedClip,
    setFallbackClip,
    setSelectedId,
    pendingTranscribeRelease,
    replayQueuedTtsPick,
    audioOptionValues,
  });
  const generationPresentation = audioGenerationPresentation(
    generationPhase,
    convert.runningNotice ?? undefined,
  );

  const { navigateSelf } = useAudioHandoff({
    active,
    busy,
    busyRef,
    handleModelSelect,
    transitionWorkflow,
    refreshGallery,
    loadMore,
    loadingMoreRef,
    selectClip,
    onItemOpened: useCallback(
      (clip: AudioGalleryClip) => {
        const made = clipWorkflow(clip);
        if (made === "speak" || made === "music") setViewing(`audio:${clip.id}`);
      },
      [setViewing],
    ),
  });

  const requestedWorkflow = useAudioWorkspaceStore(
    (state) => state.requestedWorkflow,
  );
  // A refused request stays pending (the commit clears it) and is retried when busy settles.
  useEffect(() => {
    // Switching would stop the run.
    if (!active || requestedWorkflow === null || busy === "generating") return;
    transitionWorkflow(requestedWorkflow);
  }, [active, busy, requestedWorkflow, transitionWorkflow]);

  // A failed Transcribe release puts `mode` back on Transcribe from inside the slot; the workflow follows.
  const syncedMode = useRef(mode);
  useEffect(() => {
    if (syncedMode.current === mode) return;
    syncedMode.current = mode;
    const store = useAudioWorkspaceStore.getState();
    if (slotForWorkflow(store.workflow) === mode) return;
    store.commitWorkflow(
      mode === "transcribe" ? "transcribe" : musicGeneration ? "music" : "speak",
    );
  }, [mode, musicGeneration]);

  const adoptedLoadedModel = useRef(false);
  useEffect(() => {
    if (adoptedLoadedModel.current || status === null) return;
    adoptedLoadedModel.current = true;
    // A reload opens the loaded model's page (HTDemucs opens Separate); a link or tab pick still wins.
    if (modeRef.current === "speak" && ttsLoaded) {
      const workspace = useAudioWorkspaceStore.getState();
      workspace.adoptWorkflow(
        workflowForLoadedModel({
          current: workspace.workflow,
          audioWorkflows: status.audio_workflows,
          music: musicGeneration,
        }),
      );
    }
  }, [status, ttsLoaded, musicGeneration]);

  const {
    visibleClips,
    selectedClip,
    selectedClipSrc,
    loadMoreVisible,
    fallbackClip: pageFallbackClip,
  } = useWorkflowHistory({
    workflow: ttsWorkflow,
    enabled: active && mode === "speak",
    clips,
    hasMore,
    selectedId,
    srcById,
    fallbackClip,
    loadMore,
    loadingMoreRef,
    selectClip,
  });
  const handleClearWorkflowGallery = useCallback(
    () => handleClearGallery(ttsWorkflow),
    [handleClearGallery, ttsWorkflow],
  );
  // Switching pages mid-run would stop the run in progress; wait for it instead.
  const runBusy = useCallback(() => {
    if (busyRef.current === null) return false;
    toast.info("Wait for the current audio task to finish, then send it.");
    return true;
  }, [busyRef]);
  const handleSendToConvert = useCallback(
    (clip: AudioGalleryClip, name = clip.prompt) => {
      if (!transitionWorkflow("convert")) return;
      useAudioConvertStore.getState().setSource({
        kind: "clip",
        id: clip.id,
        name,
        durationS: clip.duration_s ?? null,
      });
    },
    [transitionWorkflow],
  );
  const sendHandlersFor = useCallback(
    (clip: AudioGalleryClip): ClipSendHandlers => {
      const reference = () =>
        clipReference({ ...clip, workflow: clipWorkflow(clip) });
      const handlers: ClipSendHandlers = {
        clone: () => {
          if (transitionWorkflow("clone")) adoptReference(reference());
        },
        edit: () => {
          if (transitionWorkflow("edit")) adoptEditSource(reference());
        },
        convert: () => handleSendToConvert(clip),
        separate: () => {
          if (!transitionWorkflow("separate")) return;
          useAudioSeparateStore.getState().setSource({
            kind: "clip",
            id: clip.id,
            name: clip.prompt || "Generated clip",
            durationS: clip.duration_s,
          });
        },
        transcribe: () => {
          if (!transitionWorkflow("transcribe")) return;
          // The clip goes in by id, as "From history" does; the run keeps the page's own settings.
          useAudioTranscribeStore.setState({
            source: {
              kind: "clip",
              id: clip.id,
              name: clip.prompt || "Generated clip",
              durationS: clip.duration_s,
              transcript: clip.prompt || null,
              language: null,
            },
          });
        },
      };
      return Object.fromEntries(
        clipSendTargets(clip, ttsWorkflow).map((id) => [
          id,
          () => {
            if (!runBusy()) handlers[id]?.();
          },
        ]),
      );
    },
    [transitionWorkflow, runBusy, handleSendToConvert, ttsWorkflow],
  );
  const sendTranscriptHandlersFor = useCallback(
    (transcript: {
      text: string;
      source?: TranscriptSource | null;
      duration: number | null;
    }): ClipSendHandlers => {
      const { text, source, duration } = transcript;
      // Its transcript comes along, so Edit and Clone skip transcribing it again.
      const selection = source
        ? { ...source, durationS: duration, transcript: text, language: null }
        : null;
      const handlers: ClipSendHandlers = {
        speak: () => {
          if (transitionWorkflow("speak")) setPrompt(text);
        },
        edit: () => {
          if (!(selection && transitionWorkflow("edit"))) return;
          adoptEditSource(selection);
          useAudioEditStore
            .getState()
            .setTranscript(text.trim(), selection.id);
        },
        clone: () => {
          if (!(selection && transitionWorkflow("clone"))) return;
          adoptReference(selection);
          // Replaces typed text for an earlier reference; blank past 30 s (Clone sends only the start).
          useAudioCloneStore
            .getState()
            .applyTranscript(selection, referenceTranscript(selection).trim());
        },
      };
      return Object.fromEntries(
        transcriptSendTargets({ text, source, duration }).map((id) => [
          id,
          () => {
            if (!runBusy()) handlers[id]?.();
          },
        ]),
      );
    },
    [transitionWorkflow, runBusy, setPrompt],
  );
  const handleUseTextAgain = useCallback(
    (clip: AudioGalleryClip) => {
      const target = clipWorkflow(clip);
      if (target !== ttsWorkflow && runBusy()) return;
      if (!transitionWorkflow(target)) return;
      if (target === "clone") useAudioCloneStore.getState().setText(clip.prompt);
      else if (target === "convert") reuseConvertInputs(clip);
      else if (target === "edit") useAudioEditStore.getState().setEdited(clip.prompt);
      else setPrompt(clip.prompt);
    },
    [transitionWorkflow, runBusy, ttsWorkflow, setPrompt],
  );
  const handleReuseSeed = useCallback(
    (seed: number) => {
      const specs =
        ttsWorkflow === "clone" ? clone.audioOptionSpecs : audioOptionSpecs;
      if (!specs.some((spec) => spec.name === "seed")) {
        toast.info("This model doesn't take a seed.");
        return;
      }
      handleAudioOptionChange("seed", seed);
      setAdvancedOpen(true);
      toast.success(`Seed ${seed} set for the next take.`);
    },
    [
      ttsWorkflow,
      clone.audioOptionSpecs,
      audioOptionSpecs,
      handleAudioOptionChange,
      setAdvancedOpen,
    ],
  );
  const [voiceClip, setVoiceClip] = useState<{
    id: string;
    name: string;
    transcript: string;
  } | null>(null);
  const [savingVoice, setSavingVoice] = useState(false);
  useEffect(() => {
    if (!active) return;
    return () => setSavingVoice(false);
  }, [active]);
  const handleSaveVoice = useCallback((clip: AudioGalleryClip) => {
    setVoiceClip({
      id: clip.id,
      // A clip's text is no name; the voice it was made from is, when it has one.
      name: (clip.reference_name ?? "").replace(/\.[a-z0-9]{2,4}$/i, ""),
      transcript: referenceTranscript(
        clipReference({ ...clip, workflow: clipWorkflow(clip) }),
      ),
    });
    setSavingVoice(true);
  }, []);
  const handleSendStem = useCallback(
    async (target: SendTarget, clip: AudioGalleryClip, name: string) => {
      if (target.workflow === "voice") {
        setVoiceClip({ id: clip.id, name, transcript: "" });
        setSavingVoice(true);
        return;
      }
      if (runBusy()) return;
      if (target.workflow === "clone") {
        if (!transitionWorkflow("clone")) return;
        // Adopted like any other clip, so the old reference's transcript does not stay attached.
        useAudioCloneStore.getState().adoptReference({
          kind: "clip",
          id: clip.id,
          name,
          durationS: clip.duration_s,
        });
        return;
      }
      if (target.workflow === "convert") {
        handleSendToConvert(clip, name);
        return;
      }
      if (target.workflow === "music") {
        sendClipToMusic(clip, "edit", name);
        return;
      }
      if (target.workflow === "transcribe") {
        if (!transitionWorkflow("transcribe")) return;
        useAudioTranscribeStore.setState({
          source: {
            kind: "clip",
            id: clip.id,
            name,
            durationS: clip.duration_s,
            transcript: null,
            language: null,
          },
        });
      }
    },
    [transitionWorkflow, runBusy, handleSendToConvert],
  );

  const pageModelLoaded =
    connection !== null ||
    (ttsLoaded &&
      loadedModelRunsWorkflow({
        workflow: ttsWorkflow,
        audioWorkflows: status?.audio_workflows,
        music: musicGeneration,
      }));
  const rememberedModels = useAudioWorkspaceStore(
    (state) => state.lastModelByWorkflow,
  );
  const forgetModel = useAudioWorkspaceStore((state) => state.forgetModel);
  // Folder rows let a single audio.cpp folder delete show the folder is gone.
  const modelInventory = useHubInventory({
    kind: "models",
    includeUmbrellaFolders: true,
  });
  // Deleted repo -> delete time, kept until a Hub cache fetch sent after it has settled.
  const deletedModelsRef = useRef(new Map<string, number>());
  const [deletedModelsTick, setDeletedModelsTick] = useState(0);
  useEffect(
    () =>
      subscribeModelDeleted((repoId) => {
        deletedModelsRef.current.set(repoId.toLowerCase(), Date.now());
        setDeletedModelsTick((tick) => tick + 1);
      }),
    [],
  );
  useEffect(() => {
    const deleted = deletedModelsRef.current;
    if (deleted.size === 0) return;
    const inventory = {
      settled: modelInventory.inventorySettled,
      error: modelInventory.inventoryError,
      available: modelInventory.availableSet,
      refreshStartedAt: modelInventory.hubCacheRefreshStartedAt,
    };
    for (const id of new Set(Object.values(rememberedModels))) {
      if (
        !id ||
        ![...deleted.keys()].some((repoId) =>
          deleteCoversRememberedModel(repoId, id),
        )
      ) {
        continue;
      }
      if (rememberedModelIsGone(id, inventory)) forgetModel(id);
    }
    // A listing newer than the delete was just judged, so the marker is spent; kept, a package
    // marker would forget a folder downloaded again later.
    for (const repoId of settledDeleteMarkers(deleted, inventory)) {
      deleted.delete(repoId);
    }
  }, [
    deletedModelsTick,
    rememberedModels,
    modelInventory.inventorySettled,
    modelInventory.inventoryError,
    modelInventory.availableSet,
    modelInventory.hubCacheRefreshStartedAt,
    forgetModel,
  ]);
  const rememberedPageModel = rememberedModels[pageWorkflow] ?? null;
  const lastPageModel =
    rememberedPageModel &&
    !rememberedModelUnavailable(rememberedPageModel, {
      settled: modelInventory.inventorySettled,
      error: modelInventory.inventoryError,
      available: modelInventory.availableSet,
    })
      ? rememberedPageModel
      : null;
  // Where the loaded model runs, for the "open" action on pages it cannot run.
  const loadedModelHome = workflowForLoadedModel({
    current: "speak",
    audioWorkflows: status?.audio_workflows,
    music: musicGeneration,
  });
  const openLoadedModelHome = {
    label: `open ${loadedModelHome === "speak" ? "Speak" : audioWorkflowTab(loadedModelHome).label}`,
    onClick: () => transitionWorkflow(loadedModelHome),
  };
  const openSelector = useCallback(() => setSelectorOpen(true), []);
  const audioFailure = useAudioWorkspaceStore((state) => state.failure);
  const setAudioFailure = useAudioWorkspaceStore((state) => state.setFailure);
  const { status: runtimeUpdate, apply: applyRuntimeUpdate } =
    useLlamaUpdateCheck({ enabled: active });
  const handleUpdateRuntime = useCallback(async () => {
    const result = await applyRuntimeUpdate();
    if (result.ok) {
      toast.success("Audio runtime updated. Load the model again.");
      setAudioFailure(null);
      await refreshStatus();
    } else {
      toast.error(`Update failed: ${result.error ?? "unknown error"}`);
    }
  }, [applyRuntimeUpdate, refreshStatus, setAudioFailure]);
  const handleUseCpu = useCallback(() => {
    setAudioDeviceState("cpu");
    if (!reloadOnCpu()) openSelector();
  }, [setAudioDeviceState, reloadOnCpu, openSelector]);
  const canUpdateRuntime = runtimeUpdate?.audio?.update_available === true;
  const onUpdateRuntime = () => void handleUpdateRuntime();
  useEffect(() => {
    setLoadFailureHandlers({
      canUpdateRuntime,
      onUpdateRuntime,
      onChooseModel: openSelector,
      selectCpuDevice: () => setAudioDeviceState("cpu"),
    });
  });
  const chooseModelAction = { label: "Select model", onClick: openSelector, primary: true };
  const handlePickRecommended = useCallback(
    (id: string) => void pickRecommendedModel(id),
    [pickRecommendedModel],
  );
  const recommendedActions = (page: AudioWorkflowId) =>
    emptyStateModels(page, MODELS_BY_MODE.speak, pagePrefs).map(
      (model) => ({
        label: `use ${pickLabel(model.name)}`,
        onClick: () => handlePickRecommended(model.id),
      }),
    );
  const recommendedMusicActions = recommendedActions("music");
  const recommendedCloneActions = recommendedActions("clone");
  const recommendedConvertActions = recommendedActions("convert");
  const recommendedEditActions = recommendedActions("edit");
  const recommendedSeparateActions = recommendedActions("separate");
  // RVC, Seed-VC and MeanVC2 only convert; Speak must not send their users to Clone.
  const loadedConvertsOnly =
    !!status?.audio_workflows?.includes("convert") &&
    !status.audio_workflows.includes("clone");
  const loadedSeparates =
    status?.audio_workflows?.includes("separate") === true;
  const generateBlocker: GenerateBlocker | null =
    busy === "loading"
      ? { reason: "Waiting for the model to finish loading." }
      : busy !== null
        ? null
        : connection
          ? prompt.trim()
            ? null
            : { reason: "Type the text to speak." }
        : !ttsLoaded
          ? {
              quiet: true,
              reason:
                ttsWorkflow === "music"
                  ? "Load a music model to generate."
                  : ttsWorkflow === "clone"
                    ? "Load a model that can clone a voice."
                    : ttsWorkflow === "edit"
                      ? "Load a model that can edit speech."
                      : ttsWorkflow === "convert"
                        ? "Load a model that can convert a voice."
                      : ttsWorkflow === "separate"
                        ? "Load a model that can separate audio."
                      : "Load a speech model to generate.",
              actions:
                ttsWorkflow === "clone"
                  ? [chooseModelAction, ...recommendedCloneActions]
                  : ttsWorkflow === "edit"
                    ? [chooseModelAction, ...recommendedEditActions]
                    : ttsWorkflow === "convert"
                      ? [chooseModelAction, ...recommendedConvertActions]
                    : ttsWorkflow === "separate"
                      ? [chooseModelAction, ...recommendedSeparateActions]
                    : ttsWorkflow === "music"
                      ? [chooseModelAction, ...recommendedMusicActions]
                    : [chooseModelAction],
            }
          : !pageModelLoaded && ttsWorkflow === "edit"
            ? {
                reason: "The loaded model cannot edit speech.",
                actions: [
                  { label: "Select model", onClick: openSelector, primary: true },
                  ...recommendedEditActions,
                  openLoadedModelHome,
                ],
              }
          : !pageModelLoaded && ttsWorkflow === "separate"
            ? {
                reason: "The loaded model cannot separate audio.",
                actions: [
                  { label: "Select model", onClick: openSelector, primary: true },
                  ...recommendedSeparateActions,
                ],
              }
          : !pageModelLoaded && loadedSeparates
            ? {
                reason: "The loaded model separates audio.",
                actions: [
                  { label: "Select model", onClick: openSelector, primary: true },
                  {
                    label: "open Separate",
                    onClick: () => transitionWorkflow("separate"),
                  },
                ],
              }
          : !pageModelLoaded && ttsWorkflow === "clone"
            ? {
                reason: "The loaded model cannot clone a voice.",
                actions: [
                  { label: "Select model", onClick: openSelector, primary: true },
                  ...recommendedCloneActions,
                  openLoadedModelHome,
                ],
              }
            : !pageModelLoaded && ttsWorkflow === "convert"
              ? {
                  reason: "The loaded model cannot convert a voice.",
                  actions: [
                    { label: "Select model", onClick: openSelector, primary: true },
                    ...recommendedConvertActions,
                  ],
                }
            : !pageModelLoaded
            ? musicGeneration
              ? {
                  reason: "The loaded model makes music.",
                  actions: [
                    { label: "Select model", onClick: openSelector, primary: true },
                    {
                      label: "open Music",
                      onClick: () => transitionWorkflow("music"),
                    },
                  ],
                }
              : ttsWorkflow === "speak" && loadedConvertsOnly
                ? {
                    reason: "The loaded model converts recordings.",
                    actions: [
                      { label: "Select model", onClick: openSelector, primary: true },
                      {
                        label: "open Convert",
                        onClick: () => transitionWorkflow("convert"),
                      },
                    ],
                  }
              : ttsWorkflow === "speak"
                ? {
                    reason: "The loaded model needs a voice to clone.",
                    actions: [
                      { label: "Select model", onClick: openSelector, primary: true },
                      {
                        label: "open Clone",
                        onClick: () => transitionWorkflow("clone"),
                      },
                    ],
                  }
                : {
                    reason: "The loaded model makes speech.",
                    actions: [
                      { label: "Select model", onClick: openSelector, primary: true },
                      ...recommendedMusicActions,
                      openLoadedModelHome,
                    ],
                  }
            : ttsWorkflow === "separate"
              ? separate.blocker
            : ttsWorkflow === "clone"
              ? clone.blocker
              : ttsWorkflow === "edit"
              ? edit.blocker
              : ttsWorkflow === "convert"
                ? convert.blocker
              : musicStudio
              ? music.blocker
              : !prompt.trim() && !lyricsOptional
              ? {
                  reason:
                    ttsWorkflow === "music"
                      ? "Write the lyrics to generate."
                      : "Type the text to speak.",
                }
              : musicNeedsDescription && !audioInstructions.trim()
                ? {
                    reason:
                      "Add a music description. This model needs one beside the lyrics.",
                  }
                : toolBlocker
                  ? { reason: toolBlocker }
                  : null;
  const pageGenerationError =
    ttsWorkflow === "separate"
      ? separate.generationError
      : ttsWorkflow === "clone"
        ? clone.generationError
        : ttsWorkflow === "edit"
          ? edit.generationError
          : ttsWorkflow === "convert"
            ? convert.generationError
        : musicStudio
          ? music.generationError
        : generationError;
  const activeModel = status?.active_model;
  const generateFailure: GenerateBlocker | null = pageGenerationError
    ? {
        reason: /[.!?]$/.test(pageGenerationError)
          ? pageGenerationError
          : `${pageGenerationError}.`,
        actions: audioFailureActions(
          audioFailure?.message === pageGenerationError
            ? audioFailure.failure
            : null,
          {
            canUpdateRuntime,
            onUpdateRuntime,
            onChooseModel: openSelector,
            deviceIsCpu: audioDevice === "cpu",
            cpuUnsupported: musicGenerationRequiresCuda(activeModel, status?.audio_type),
            onUseCpu: handleUseCpu,
            onUseVariant: (variant) => {
              if (activeModel) void pickModelVariant(activeModel, variant);
            },
          },
        ),
      }
    : null;
  const setCloneGenerationError = clone.setGenerationError;
  const setEditGenerationError = edit.setGenerationError;
  const setConvertGenerationError = convert.setGenerationError;
  const setSeparateGenerationError = separate.setGenerationError;
  const setMusicGenerationError = music.setGenerationError;
  useEffect(() => {
    setAudioFailure(null);
    setGenerationError(null);
    setCloneGenerationError(null);
    setEditGenerationError(null);
    setConvertGenerationError(null);
    setSeparateGenerationError(null);
    setMusicGenerationError(null);
  }, [
    status?.active_model,
    setAudioFailure,
    setGenerationError,
    setCloneGenerationError,
    setEditGenerationError,
    setConvertGenerationError,
    setSeparateGenerationError,
    setMusicGenerationError,
  ]);
  useEffect(() => {
    if (busy === "generating") setAudioFailure(null);
    if (busy === "generating") setGenerationError(null);
    if (busy === "generating") setCloneGenerationError(null);
    if (busy === "generating") setEditGenerationError(null);
    if (busy === "generating") setConvertGenerationError(null);
    if (busy === "generating") setSeparateGenerationError(null);
    if (busy === "generating") setMusicGenerationError(null);
  }, [
    busy,
    setAudioFailure,
    setGenerationError,
    setCloneGenerationError,
    setEditGenerationError,
    setConvertGenerationError,
    setSeparateGenerationError,
    setMusicGenerationError,
  ]);
  const [elapsedSeconds, setElapsedSeconds] = useState<number | null>(null);
  useEffect(() => {
    if (busy !== "generating") {
      setElapsedSeconds(null);
      return;
    }
    const startedAt = Date.now();
    setElapsedSeconds(0);
    const timer = window.setInterval(
      () => setElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000)),
      1000,
    );
    return () => window.clearInterval(timer);
  }, [busy]);
  const transcribeSource = useAudioTranscribeStore((state) => state.source);
  const transcribePrefs = useAudioTranscribeStore(
    useShallow((state) => ({
      language: state.language,
      speakerAccent: state.speakerAccent,
      timestamps: state.timestamps,
      speakers: state.speakers,
    })),
  );
  const transcribeSourceHandle = useRef<AudioSourceInputHandle | null>(null);
  const [transcribeSourceStatus, setTranscribeSourceStatus] =
    useState<AudioSourceStatus>({ phase: "idle" });
  const [expiredTranscribeSourceId, setExpiredTranscribeSourceId] = useState<
    string | null
  >(null);
  const transcribeRepo = (selectedSttRepo ?? lastSttRepo) || null;
  const connections = useExternalProvidersStore((s) => s.providers);
  const connectionsEnabled = useExternalProvidersStore(
    (s) => s.connectionsEnabled,
  );
  const dictationProviderId = useVoiceSettingsStore((s) => s.sttProviderId);
  const dictationModel = useVoiceSettingsStore((s) => s.sttProviderModel);
  const transcribeExternalModels = useMemo<ExternalModelOption[]>(
    () =>
      connectionsEnabled
        ? connections
            .filter((c) => servesMediaRequests(c))
            .flatMap((c) =>
              connectionTranscribeModels(
                c,
                c.id === dictationProviderId ? dictationModel.trim() : undefined,
              ).map((model) => ({
                id: buildExternalModelId(c.id, model),
                name: model,
                providerId: c.id,
                providerName: c.name,
                providerType: c.providerType,
              })),
            )
        : [],
    [connections, connectionsEnabled, dictationProviderId, dictationModel],
  );
  const connectionModel = useAudioTranscribeStore(
    (state) => state.connectionModel,
  );
  const transcribeConnection =
    transcribeExternalModels.find((model) => model.id === connectionModel) ??
    null;
  const transcribeCaps = useTranscribeCapabilities(
    transcribeConnection ? null : transcribeRepo,
    transcribeRepo ? sttEngineFor(transcribeRepo) : null,
  );
  const transcribeOptions = transcribeConnection
    ? connectionTranscribeSwitches(transcribePrefs, transcribeConnection.name)
    : transcribeSwitches(transcribeCaps.caps, transcribePrefs, {
        loading: transcribeCaps.loading,
        hasModel: transcribeRepo !== null,
      });
  const transcribeModelName =
    transcribeConnection?.name ?? transcribeRepo?.split("/").pop() ?? "";
  const transcribeLoadsFirst = Boolean(
    !transcribeConnection && transcribeRepo && !(sttSelected && sttReady),
  );
  const transcribeNotice = !transcribeLoadsFirst
    ? transcribeOptions.notice
    : transcribeOptions.request.timestamps &&
        transcribeCaps.caps?.aligner?.downloaded
      ? `Loads ${transcribeModelName} with its timing aligner first.`
      : [`Loads ${transcribeModelName} first.`, transcribeOptions.notice]
          .filter(Boolean)
          .join(" ");
  const transcribeLanguages = transcribeLanguagesFor(
    transcribeConnection ? null : audioCppModelFor(transcribeRepo)?.languages,
  );
  const transcribeLanguage = transcribeLanguageFor(
    transcribePrefs.language,
    transcribeLanguages,
  );
  const transcribeSourceExpired =
    transcribeSourceStatus.phase === "expired" ||
    selectionExpired(transcribeSource, Date.now()) ||
    (transcribeSource !== null &&
      transcribeSource.id === expiredTranscribeSourceId);
  const addAudioActions = [
    {
      label: "Add audio",
      onClick: () => transcribeSourceHandle.current?.focus(),
    },
  ];
  const recommendedSttActions = [
    { id: `${AUDIO_CPP_REPO}/Qwen3-ASR-0.6B-GGUF`, name: "Qwen3-ASR 0.6B" },
    { id: SPEAKERS_MODEL_REPO, name: SPEAKERS_MODEL_NAME },
  ].map((model) => ({
    label: `use ${model.name}`,
    onClick: () => void pickRecommendedModel(model.id),
  }));
  const alignerDownload = useAlignerDownload(
    transcribeCaps.caps,
    transcribeCaps.refresh,
    transcribeOptions.request.timestamps,
  );
  // A connection never uses the local aligner, so its download does not hold Transcribe.
  const alignerBlocks =
    !transcribeConnection &&
    alignerDownload.staging &&
    transcribeOptions.request.timestamps;
  const transcribeBlocker: GenerateBlocker | null = alignerBlocks
    ? { reason: "Downloading the timing aligner…" }
    : busy === "loading"
      ? { reason: "Waiting for the model to finish loading." }
      : busy !== null
        ? null
        : !transcribeRepo && !transcribeConnection
          ? {
              quiet: true,
              reason: "Pick a speech-to-text model to transcribe.",
              actions: [chooseModelAction, ...recommendedSttActions],
            }
          : !transcribeSource
            ? transcribeSourceStatus.phase === "recording"
              ? { reason: "Stop recording to transcribe it." }
              : transcribeSourceStatus.phase === "uploading"
                ? { reason: "Wait for the upload to finish." }
                : transcribeSourceStatus.phase === "error"
                  ? {
                      reason: transcribeSourceStatus.message,
                      actions: addAudioActions,
                    }
                  : {
                      reason: "Add audio to transcribe.",
                      actions: addAudioActions,
                    }
            : transcribeSourceExpired
              ? {
                  reason: "This upload expired.",
                  actions: [
                    {
                      label: "Add it again",
                      onClick: () => {
                        useAudioTranscribeStore.setState({ source: null });
                        transcribeSourceHandle.current?.browse();
                      },
                    },
                  ],
                }
              : transcribeSourceStatus.phase === "uploading" ||
                  transcribeSourceStatus.phase === "loading"
                ? { reason: "Wait for the upload to finish." }
                : null;
  const canTranscribe =
    mode === "transcribe" && busy === null && transcribeBlocker === null;
  const startTranscription = (source: AudioSourceSelection) => {
    const request = {
      ...transcribeOptions.request,
      connection: transcribeConnection && {
        providerId: transcribeConnection.providerId,
        modelId: transcribeConnection.name,
      },
    };
    void runTranscription(
      source,
      { language: transcribeLanguage, ...request },
      () => {
        setExpiredTranscribeSourceId(source.id);
        transcribeSourceHandle.current?.markExpired();
      },
    ).then(() => {
      if (request.timestamps) transcribeCaps.refresh();
    });
  };
  const startTranscriptionRef = useRef(startTranscription);
  const transcribeTarget = transcribeConnection?.id ?? transcribeRepo;
  const transcribeTargetRef = useRef(transcribeTarget);
  useEffect(() => {
    startTranscriptionRef.current = startTranscription;
    transcribeTargetRef.current = transcribeTarget;
  });
  const handleTranscribe = () => {
    const source = useAudioTranscribeStore.getState().source;
    if (!source) return;
    const target = transcribeTarget;
    alignerDownload.runWithAligner(transcribeOptions.request.timestamps, () => {
      // The download can outlast the click: run only while Transcribe still shows the same audio
      // and model, so a connection picked meanwhile never receives audio nobody sent it.
      if (
        !activeRef.current ||
        modeRef.current !== "transcribe" ||
        useAudioTranscribeStore.getState().source?.id !== source.id ||
        transcribeTargetRef.current !== target
      )
        return;
      // A run would be refused while a model loads or another task runs: say so instead of dropping it.
      if (busyRef.current !== null) {
        toast.info("The timing aligner is ready", {
          description: "Press Transcribe again once the current task finishes.",
        });
        return;
      }
      startTranscriptionRef.current(source);
    });
  };
  const [transcribeAnnouncement, setTranscribeAnnouncement] = useState("");
  const lastTranscribeFinish = useRef<number | null>(transcriptionFinishedAt);
  useEffect(() => {
    if (
      transcriptionFinishedAt === null ||
      transcriptionFinishedAt === lastTranscribeFinish.current
    )
      return;
    lastTranscribeFinish.current = transcriptionFinishedAt;
    const failed = transcriptError || transcribeSourceExpired;
    setTranscribeAnnouncement(
      transcriptError
        ? `Transcription failed. ${transcriptError}`
        : transcribeSourceExpired
          ? "This upload expired. Add it again."
          : transcript
            ? "Transcript ready."
            : "No speech was heard in that audio.",
    );
    if (transcript && !failed && activeRef.current)
      document.getElementById("transcribe-result")?.focus();
  }, [
    transcriptionFinishedAt,
    transcriptError,
    transcript,
    activeRef,
    transcribeSourceExpired,
  ]);

  const canGenerate =
    mode === "speak" &&
    busy === null &&
    !generationPresentation &&
    pageModelLoaded &&
    generateBlocker === null;
  const shortcutLabel = isMac ? "⌘ Enter" : "Ctrl+Enter";
  const pageRootRef = useRef<HTMLDivElement | null>(null);
  const generateShortcut = useRef<() => void>(() => {});
  const handlePageGenerate =
    ttsWorkflow === "separate" ? separate.handleGenerate :
    ttsWorkflow === "clone" ? clone.handleGenerate :
    ttsWorkflow === "edit" ? edit.handleGenerate :
    ttsWorkflow === "convert" ? convert.handleGenerate : handleGenerate;
  generateShortcut.current = () => {
    if (canTranscribe) handleTranscribe();
    else if (canGenerate && !useCreateView.getState().dictating) void handlePageGenerate();
  };
  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== "Enter" ||
        !(event.metaKey || event.ctrlKey) ||
        event.isComposing ||
        !(event.target instanceof Node) ||
        !pageRootRef.current?.contains(event.target)
      )
        return;
      event.preventDefault();
      generateShortcut.current();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [active]);
  // Transcribe lists its seed unfiltered; Edit has no spec task, so it gets no catalog rows.
  const selectorModels =
    mode === "speak"
      ? pageModels(ttsWorkflow, MODELS_BY_MODE.speak, pagePrefs)
      : MODELS_BY_MODE[mode];
  const emptyStatePicks =
    mode === "speak"
      ? emptyStateModels(ttsWorkflow, MODELS_BY_MODE.speak, pagePrefs)
      : [];
  const selectorMoreModels = useMemo(
    () =>
      pageWorkflow === "edit"
        ? undefined
        : {
            label: "More models",
            models: pageModels(
              pageWorkflow,
              catalogMoreRows(
                audioCatalog.rows,
                audioCatalog.runtimeSpecs,
              ).map(catalogModelOption),
              pagePrefs,
            ),
          },
    [audioCatalog.rows, audioCatalog.runtimeSpecs, pageWorkflow, pagePrefs],
  );
  const selectorRowFilter = useCallback(
    (row: PageModelRow) => rowOnPage(pageWorkflow, row, pagePrefs),
    [pageWorkflow, pagePrefs],
  );
  const setSpeakConnectionId = speakConnection.setModelId;
  const selectModel = useCallback(
    (id: string, meta: Parameters<typeof handleModelSelect>[1]) => {
      if (meta.source === "external") {
        if (busyRef.current === null) {
          if (modeRef.current === "transcribe") {
            useAudioTranscribeStore.setState({ connectionModel: id });
          } else {
            invalidatePendingTtsSelection();
            setSpeakConnectionId(id);
          }
        }
        return;
      }
      if (modeRef.current === "speak") setSpeakConnectionId(null);
      return handleModelSelect(id, withCatalogPipelineTag(audioCatalog.byId, id, meta));
    },
    [
      audioCatalog.byId,
      handleModelSelect,
      invalidatePendingTtsSelection,
      setSpeakConnectionId,
    ],
  );
  const sttOnDeviceModels = downloadedSttArtifacts.map((artifact) => {
    const catalogModel = MODELS_BY_MODE.transcribe.find(
      (model) => model.id.toLowerCase() === artifact.repoId.toLowerCase(),
    );
    return {
      ...(catalogModel ?? {
        id: artifact.repoId,
        name: artifact.repoId.split("/").pop() || artifact.repoId,
        description: "Speech-to-text",
      }),
      isGguf: artifact.engine !== "transformers",
      deviceQuant:
        artifact.engine === "mtmd"
          ? "Q8_0"
          : artifact.engine === "gguf"
            ? "F16"
            : undefined,
      deviceSize: sttModelSize(artifact.sidecarKey) || undefined,
      deviceSizeBytes: sttModelBytes(artifact.sidecarKey),
      deviceLoaded:
        artifact.sidecarKey === sttLoadedModel &&
        artifact.engine === sttLoadedEngine,
    } satisfies ModelOption;
  });
  // Arriving on a page never loads: the picker shows the page's last model, unloaded, to re-pick.
  const speakLoaded = audioLoadedSelection(status, ggufQuantLabel);
  const showLastPageModel =
    mode === "speak" && !pageModelLoaded && lastPageModel !== null;
  const selectorValue =
    mode === "speak"
      ? showLastPageModel
        ? lastPageModel
        : (speakLoaded.id ?? undefined)
      : (transcribeRepo ?? undefined);

  const capabilityLine =
    mode === "speak"
      ? connection
        ? `Speaks through ${connection.providerName}, a saved connection.`
        : showLastPageModel
        ? `${lastPageModel.split("/").pop()} is not loaded. Pick it again to load it.`
        : ttsLoaded
        ? pageModelLoaded
          ? audioCapabilityLine(
              musicGeneration
                ? "music"
                : ttsWorkflow === "separate"
                  ? "separate"
                  : ttsWorkflow === "clone" || ttsWorkflow === "edit" || ttsWorkflow === "convert"
                    ? ttsWorkflow
                    : "tts",
              status?.audio_type,
            )
          : ttsWorkflow === "separate"
            ? "The loaded model cannot separate audio."
          : loadedSeparates
            ? "The loaded model separates audio. Open Separate to use it."
          : ttsWorkflow === "clone"
            ? "The loaded model cannot clone a voice."
            : ttsWorkflow === "edit"
            ? "The loaded model cannot edit speech."
            : ttsWorkflow === "convert"
              ? "The loaded model cannot convert a voice."
            : musicGeneration
            ? "The loaded model makes music. Pick a speech model."
            : ttsWorkflow === "speak" && loadedConvertsOnly
              ? "The loaded model converts recordings. Pick a speech model."
            : ttsWorkflow === "speak"
              ? "The loaded model needs a voice to clone. Pick a speech model."
              : "The loaded model is not a music model."
        : status?.active_model
          ? "The loaded model is not a TTS audio model."
          : // Nothing loaded: the note under Generate already says so, with the fix beside it.
            null
      : transcribeConnection
        ? `Transcribes through ${transcribeConnection.providerName}.`
        : sttSelected
          ? audioCapabilityLine("stt", sttReady ? "ready" : "loading")
          : transcribeRepo
            ? `${transcribeModelName} is not loaded. It loads when you transcribe.`
            : null;

  // Options belong to the loaded model; when it can't run this page (a music model on Text to speech), they're not shown.
  const pageAudioOptionSpecs = pageModelLoaded ? audioOptionSpecs : [];
  // A ready model's line only repeats the title and the picker ("Text-to-speech · GGUF"), so it shows only when it has news.
  const capabilityReady =
    mode === "speak"
      ? !connection && !showLastPageModel && ttsLoaded && pageModelLoaded
      : !transcribeConnection && sttSelected && sttReady;

  const openTraining = () => {
    if (!workflowTab.createTrain) {
      toast.info(
        `Training isn't available for ${workflowTab.label} yet. Unsloth trains text-to-speech and speech-to-text models on the Train page.`,
      );
      return;
    }
    toast.info(
      "Audio fine-tuning lives on the Train page. Unsloth trains TTS and STT models there. Pick an audio model and appropriate dataset.",
      { duration: 8000 },
    );
    void navigateSelf({ to: "/studio" });
  };
  // Edit has nothing to type in before a recording is there.
  const editing = useAudioEditStore((s) => s.source !== null);
  const stageShown = pageWorkflow !== "speak" && pageWorkflow !== "music";
  const showWall = () => {
    if (!runBusy()) void transitionWorkflow("speak");
  };
  const cloneText = useAudioCloneStore((s) => s.text);
  const setCloneText = useAudioCloneStore((s) => s.setText);
  const described = ttsWorkflow === "music";
  // Sound effects and edits have a box of their own.
  const musicDraft = described && (music.rule?.id === "sfx" || music.rule?.id === "edit") ? music.rule.id : null;
  const [ideasPrompt, setIdeasPrompt] = musicDraft
    ? ([music[musicDraft].prompt, (text: string) => useAudioMusicStore.getState().patchDraft(musicDraft, { prompt: text })] as const)
    : described
      ? ([audioInstructions, setAudioInstructions] as const)
      : ttsWorkflow === "clone"
        ? ([cloneText, setCloneText] as const)
        : ([prompt, setPrompt] as const);
  useOverPictures(active);
  const ideas = usePromptIdeas({
    kind: described ? "music" : "audio",
    active: active && mode === "speak",
    generating: busy === "generating",
    tool: musicDraft ?? ttsWorkflow,
    prompt: ideasPrompt,
    setPrompt: setIdeasPrompt,
  });
  const choosing = Boolean(
    (mode === "transcribe" ? transcribeBlocker : generateBlocker)?.actions?.some(({ primary }) => primary),
  );
  const modelPicker = (
    <ComposerModel choosing={choosing} className="order-2">
    <ModelSelector
      triggerDataTour="audio-model"
      models={selectorModels}
      additionalOnDeviceModels={
        mode === "transcribe"
          ? sttOnDeviceModels
          : // Trained speech checkpoints only speak (or make music); no other page loads them.
            ttsWorkflow !== "speak" && ttsWorkflow !== "music"
            ? []
            : trainedTtsModels.filter(
              (model) =>
                isMusicGenerationModel(model.id, model.audioType) ===
                (ttsWorkflow === "music"),
            )
      }
      externalModels={
        mode === "transcribe"
          ? transcribeExternalModels
          : mode === "speak" && ttsWorkflow === "speak"
            ? speakConnection.models
            : undefined
      }
      rowFilter={selectorRowFilter}
      moreModels={selectorMoreModels}
      loadedModelIdOverride={
        mode === "transcribe" && sttReady
          ? (selectedSttRepo ?? undefined)
          : mode === "speak"
            ? (speakLoaded.id ?? "")
            : undefined
      }
      loadedGgufVariantOverride={
        mode === "speak" ? speakLoaded.variant : undefined
      }
      loaded={
        mode === "transcribe"
          ? sttReady
          : showLastPageModel
            ? false
            : undefined
      }
      value={
        mode === "transcribe" && transcribeConnection
          ? transcribeConnection.id
          : (connection && speakConnection.modelId) || selectorValue
      }
      onValueChange={selectModel}
      onEject={
        !connection &&
        audioEjectAvailable({
          mode,
          busy,
          hasValue: Boolean(selectorValue),
          showLastPageModel,
          sttReady,
        })
          ? handleEject
          : undefined
      }
      variant="ghost"
      className={choosing ? COMPOSER_MODEL_CHOOSE : COMPOSER_MODEL}
      triggerLabel={choosing ? "Select model" : undefined}
      align="end"
      task={HUB_TASKS_BY_MODE[mode]}
      // Separate's models are folders of one repo tagged text-to-speech, so no Hub task filter finds them.
      hubRepo={pageWorkflow === "separate" ? AUDIO_CPP_REPO : undefined}
      catalog={AUDIO_CATALOG}
      cpuLoad={audioDevice === "cpu"}
      // TTS/ASR use the checkpoint's own tokenizer, so any publisher's audio repo loads.
      communityModelPolicy="search-only"
      hubCapability="audio"
      placeholder="Select model"
      open={active && selectorOpen}
      onOpenChange={(o) => setSelectorOpen(active && o)}
    />
    </ComposerModel>
  );
  const tools = {
    label: "Tools",
    apart: {
      ...TRAIN_TOOL,
      blocked: cannotTrain ? "This install cannot train. Point at Train in the main sidebar to see why." : undefined,
      onOpen: openTraining,
    },
    value: pageWorkflow,
    onPick: (id: string) => transitionWorkflow(id as AudioWorkflowId),
    tools: AUDIO_WORKFLOWS.map(({ id, label, icon }) => ({
      id,
      label: id === "speak" ? "Speech" : label,
      icon,
    })),
  };
  const addRecording = (tool: AudioWorkflowId, card: string, label: string): AddChoice => ({
    id: tool,
    label,
    icon: audioWorkflowTab(tool).icon,
    file: {
      accept: AUDIO_ACCEPT,
      onFile: (file) => {
        if (runBusy() || (tool !== pageWorkflow && !transitionWorkflow(tool))) return;
        useAddedRecording.setState({ pending: { card, file } });
      },
    },
  });
  const addChoices = [
    addRecording("clone", "clone-reference", "Clone its voice"),
    addRecording("edit", "edit-recording", "Edit what it says"),
    addRecording("convert", "convert-source", "Change its voice"),
    addRecording("separate", "separate-source", "Separate its sounds"),
    addRecording("transcribe", "transcribe-source", "Transcribe it"),
  ];
  const wallPending: WallPending[] =
    busy === "generating" && generationPresentation
      ? [{ id: "pending-audio", ratio: 2.3, label: generationPresentation.status, progress: null }]
      : [];

  return (
    <div
      {...{ [MEDIA_RAIL_ROOT_ATTR]: "" }}
      style={railRootStyle}
      ref={pageRootRef}
      className="diffusion-surface @container/page relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden pt-[var(--studio-content-top-inset,0px)]"
    >
      {/* Portals to body, and this page stays mounted off-route, so gate it like the composer. */}
      {active && <GuidedTour {...tour.tourProps} />}
      <SaveVoiceDialog
        open={active && savingVoice}
        onOpenChange={setSavingVoice}
        mode="create"
        initial={{
          name: voiceClip?.name ?? "",
          transcript: voiceClip?.transcript ?? "",
          language: "",
        }}
        onSubmit={async (details) => {
          if (!voiceClip) return;
          const voice = await useAudioVoicesStore.getState().save({
            source: { clip_id: voiceClip.id },
            name: details.name,
            transcript: details.transcript || null,
            language: details.language || null,
          });
          toast.success(`Saved ${voice.name}. Pick it under Saved voice next time.`);
        }}
      />
      <CreateHeader kind="audio" tools={tools} onHome={stageShown ? showWall : undefined}
      >
        <WallControls kind="audio" wall={!stageShown} settings={mode !== "transcribe"} />
      </CreateHeader>
      <RailAdvancedSlot.Provider value={advancedSlot}>
      <ComposerChipsSlot.Provider value={chipsSlot}>
      <div className="relative flex min-h-0 w-full min-w-0 flex-1">
        <div data-tour="audio-output" className={cn("relative flex min-w-0 flex-1 flex-col overflow-hidden", TOOL_RAIL_PANE)}>
          <ToolRail {...tools} dataTour="audio-mode" />
          <WallViewer
            active={active}
            kind="audio"
            tools={(item) => (
              <WithClip id={fileIdOf(item.id)} clips={clips}>
                {(clip) => (
                  <div
                    className="contents"
                    onClick={(event) =>
                      !(event.target as Element).closest("[aria-haspopup]") && setViewing(null)
                    }
                  >
                    <ClipMenuItems
                      clip={clip}
                      handlers={sendHandlersFor(clip)}
                      onSaveVoice={handleSaveVoice}
                      onUseTextAgain={handleUseTextAgain}
                      onReuseSeed={handleReuseSeed}
                    />
                  </div>
                )}
              </WithClip>
            )}
            more={(item) => (
              <DropdownMenuItem onClick={() =>
                  void fullPrompt(item).then(
                    (text) => handleCopyPrompt(text || wallPrompt(item)),
                    () => toast.error("Could not read the whole text"),
                  )
                }
              >
                <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} className="size-icon" />
                Copy text
              </DropdownMenuItem>
            )}
          />
          {!stageShown && (
            <output aria-live="polite" aria-atomic="true" className="sr-only">
              {announcement}
            </output>
          )}
          <div className={cn("flex min-h-0 flex-1 flex-col", stageShown && "hidden")} inert={stageShown || undefined}>
            <MediaWall
              active={active && !stageShown}
              kind="audio"
              pending={wallPending}
              empty={
                <div className="flex flex-col items-center gap-8 pt-[max(2rem,10vh)] text-center">
                  <h1 className="text-balance font-heading text-3xl font-medium">What do you want to make?</h1>
                  {!pageModelLoaded && busy === null && (
                    <RecommendedModelPicks models={emptyStatePicks} onPick={(id) => void pickRecommendedModel(id)} />
                  )}
                </div>
              }
            />
          </div>
          <div
            className={cn(
              "flex min-h-0 flex-1 flex-col overflow-y-auto mt-(--create-top) pb-[var(--create-dock-height,180px)] pl-[var(--tool-rail,0px)]",
              !stageShown && "hidden",
            )}
          >
            {mode === "transcribe" ? (
              <div
                data-reload-snapshot-sensitive={
                  transcript || transcribedName ? "" : undefined
                }
                className="hover-scrollbar flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto"
              >
                <div className="mx-auto flex min-h-full w-full max-w-[calc(880px*var(--ui-space-scale,1))] flex-col gap-3 px-10 pt-7 pb-6 max-sm:px-5"
              >
                <TranscribeOutput
                  transcriptionStartedAt={transcriptionStartedAt}
                  transcriptionFinishedAt={transcriptionFinishedAt}
                  transcriptionStopping={transcriptionStopping}
                  transcriptionProgress={transcriptionProgress}
                  setTranscriptionStopping={setTranscriptionStopping}
                  transcriptionAbort={transcriptionAbort}
                  transcript={transcript}
                  handleCopyTranscript={handleCopyTranscript}
                  handleDownloadTranscript={handleDownloadTranscript}
                  transcribedName={transcribedName}
                  transcriptModel={transcriptModel}
                  transcriptRecord={transcriptRecord}
                  transcriptExported={transcriptExported}
                  transcriptError={transcriptError}
                  busy={busy}
                  active={active}
                  mode={mode}
                  confirmTranscriptReplacement={confirmTranscriptReplacement}
                  clearTranscript={clearTranscript}
                  transcriptDetails={transcriptDetails}
                  speakerNames={speakerNames}
                  renameSpeaker={renameSpeaker}
                  selectRecord={selectRecord}
                  sendHandlersFor={sendTranscriptHandlersFor}
                />
                <output aria-live="polite" aria-atomic="true" className="sr-only">
                  {transcribeAnnouncement}
                </output>
                </div>
              </div>
            ) : (
              <div className="flex min-h-0 flex-1 flex-col gap-4 mx-auto w-full max-w-[calc(880px*var(--ui-space-scale,1))] px-10 pt-7 pb-6 max-sm:px-5">
                {(() => {
                  const outputProps = {
                    workflow: ttsWorkflow,
                    peaksById,
                    sendHandlersFor,
                    onSaveVoice: handleSaveVoice,
                    pending:
                      busy === "generating" && generationPresentation
                        ? {
                            title:
                              prompt.trim() ||
                              audioInstructions.trim() ||
                              (ttsWorkflow === "music" ? "New track" : "New clip"),
                            status: generationPresentation.status,
                            elapsedSeconds,
                            canStop: generationPresentation.canStop,
                            onStop: handleStopGeneration,
                          }
                        : null,
                    clips: visibleClips,
                    selectedClip,
                    selectedClipSrc,
                    retryClipSrc,
                    srcById,
                    handleDownloadClip,
                    handleDeleteClip,
                    fallbackClip: pageFallbackClip,
                    handleDownloadFallbackClip,
                    handleClearGallery: handleClearWorkflowGallery,
                    historyReorder,
                    hasMore,
                    loadMore: loadMoreVisible,
                    selectedId,
                    selectClip,
                    active,
                    handleArchiveClip,
                    handleDownloadClipById,
                    onUseTextAgain: handleUseTextAgain,
                    onReuseSeed: handleReuseSeed,
                    handleCopyPrompt,
                    freshClipId,
                    onFreshClipFocused: clearFreshClip,
                    announcement,
                  };
                  return ttsWorkflow === "edit" ? (
                    <EditOutput
                      {...outputProps}
                      modelReady={pageModelLoaded}
                      recommendedModels={emptyStatePicks}
                      onPickModel={pickRecommendedModel}
                    />
                  ) : ttsWorkflow === "separate" ? (
                    <SeparateOutput
                      {...outputProps}
                      modelReady={pageModelLoaded}
                      recommendedModels={emptyStatePicks}
                      onPickModel={pickRecommendedModel}
                      separate={separate}
                      onSendStem={handleSendStem}
                      handleDeleteGroup={handleDeleteGroup}
                    />
                  ) : ttsWorkflow === "clone" ? (
                    <CloneOutput
                      {...outputProps}
                      modelReady={pageModelLoaded}
                      recommendedModels={emptyStatePicks}
                      onPickModel={pickRecommendedModel}
                    />
                  ) : ttsWorkflow === "convert" ? (
                    <ConvertOutput
                      {...outputProps}
                      useAgainLabel="Use these inputs again"
                      modelReady={pageModelLoaded}
                      recommendedModels={emptyStatePicks}
                      onPickModel={pickRecommendedModel}
                    />
                  ) : null;
                })()}
              </div>
            )}
          </div>
          <CreateDock>
            {!stageShown && pageFallbackClip?.saved === false && (
              <div
                role="status"
                className="create-rise create-notice w-full max-w-lg rounded-xl bg-white shadow-[var(--composer-shadow)] dark:bg-card"
              >
                <ClipCard
                  title={pageFallbackClip.prompt}
                  model={pageFallbackClip.model}
                  durationS={null}
                  src={pageFallbackClip.url}
                  peaks={null}
                  status="Not saved. Download to keep."
                  onDownload={handleDownloadFallbackClip}
                  menu={
                    <Button
                      variant="ghost"
                      size="icon-sm"
                      title="Dismiss"
                      aria-label="Dismiss unsaved clip"
                      onClick={() => setFallbackClip(null)}
                      className="rounded-full text-muted-foreground"
                    >
                      <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-4" />
                    </Button>
                  }
                />
              </div>
            )}
            <ToolBar {...tools} dataTour="audio-mode" />
            <div data-tour="audio-settings" data-testid="audio-composer" className={COMPOSER_CARD}>
              <IdeasLine ideas={ideas} />
              <div className="hover-scrollbar -mx-1 flex max-h-[min(48dvh,32rem)] flex-col gap-2 overflow-y-auto px-1">
                {capabilityReady || capabilityLine === null || generateBlocker?.reason === capabilityLine ? null : (
                  <p className="px-1.5 text-ui-12 leading-normal text-muted-foreground">
                    {capabilityLine}
                  </p>
                )}
                {mode === "speak" ? (
                  (() => {
                    const railProps = {
                      prompt,
                      setPrompt,
                      toolPanels: (
                        <AudioToolPanels
                          workflow={ttsWorkflow === "music" ? "music" : "speak"}
                          ctx={toolContext}
                          values={toolValues}
                          onChange={handleToolValueChange}
                          specs={pageAudioOptionSpecs}
                          disabled={busy === "generating"}
                          core={{ text: prompt }}
                        />
                      ),
                      audioDevice,
                      busy,
                      status,
                      setAudioDeviceState,
                      ttsLoaded,
                      handleEject,
                      samplingControls: pageModelLoaded && samplingControls,
                      audioOptionSpecs: pageAudioOptionSpecs,
                      claimedOptions,
                      temperature,
                      mossFrameLimit,
                      handleTemperatureChange,
                      musicSeconds,
                      musicRange,
                      setMinimaxMaxSeconds,
                      cudaMusicGeneration,
                      mossMaxSeconds,
                      mossMaxSecondsLimit,
                      setMossMaxSeconds,
                      maxTokens,
                      setMaxTokens,
                      audioOptionValues,
                      handleAudioOptionChange,
                      handleAudioOptionsReset,
                    };
                    return ttsWorkflow === "music" ? (
                      <AudioActiveProvider value={active}>
                        <MusicRail
                          {...railProps}
                          music={music}
                          historyClips={clips}
                          description={audioInstructions}
                          setDescription={setAudioInstructions}
                        />
                      </AudioActiveProvider>
                    ) : ttsWorkflow === "separate" ? (
                      <AudioActiveProvider value={active}>
                        <SeparateRail
                          {...railProps}
                          separate={separate}
                          historyClips={clips}
                          pageModelLoaded={pageModelLoaded}
                          pageModelId={lastPageModel}
                          audioOptionSpecs={pageModelLoaded ? separate.audioOptionSpecs : []}
                        />
                      </AudioActiveProvider>
                    ) : ttsWorkflow === "clone" ? (
                      <AudioActiveProvider value={active}>
                        <CloneRail
                          {...railProps}
                          audioOptionSpecs={pageModelLoaded ? clone.audioOptionSpecs : []}
                          clone={clone}
                          historyClips={clips}
                        />
                      </AudioActiveProvider>
                    ) : ttsWorkflow === "edit" ? (
                      <AudioActiveProvider value={active}>
                        <EditRail
                          {...railProps}
                          audioOptionSpecs={pageModelLoaded ? edit.audioOptionSpecs : []}
                          edit={edit}
                          historyClips={clips}
                        />
                      </AudioActiveProvider>
                    ) : ttsWorkflow === "convert" ? (
                      <AudioActiveProvider value={active}>
                        <ConvertRail
                          {...railProps}
                          convert={convert}
                          historyClips={clips}
                        />
                      </AudioActiveProvider>
                    ) : connection ? (
                      <SpeakConnectionRail
                        connection={connection}
                        prompt={prompt}
                        setPrompt={setPrompt}
                        instructions={audioInstructions}
                        setInstructions={setAudioInstructions}
                        setVoice={speakConnection.setVoice}
                        setSpeed={speakConnection.setSpeed}
                        disabled={busy === "generating"}
                      />
                    ) : (
                      <SpeakRail {...railProps} />
                    );
                  })()
                ) : (
                  <AudioActiveProvider value={active}>
                    <TranscribeRail
                      historyClips={clips}
                      disabled={busy === "transcribing"}
                      sourceHandle={transcribeSourceHandle}
                      onSourceStatusChange={setTranscribeSourceStatus}
                      switches={transcribeOptions}
                      languages={transcribeLanguages}
                      onUseSpeakersModel={() =>
                        void pickRecommendedModel(SPEAKERS_MODEL_REPO)
                      }
                    />
                  </AudioActiveProvider>
                )}
              </div>
              <div className={COMPOSER_ROW}>
                <div className={COMPOSER_CHIPS}>
                  <AddMenu active={active} title="Open a recording to" choices={addChoices} />
                  <div ref={setChipsSlot} className="contents" />
                  {mode === "speak" && TYPED.has(ttsWorkflow) && <IdeasButton ideas={ideas} again={!described && isSpoken} />}
                </div>
                  {modelPicker}
                  {mode === "speak" && SPOKEN.has(ttsWorkflow) && (ttsWorkflow !== "edit" || editing) && <DictateButton active={active} className="order-2" />}
                  {mode === "speak" ? (
                    <>
                      {ttsWorkflow === "edit" ? (
                        <EditFooter
                          busy={busy}
                          generationPresentation={
                            generationPresentation && edit.phaseLabel && generationPresentation.canStop
                              ? { ...generationPresentation, status: `${edit.phaseLabel}…` }
                              : generationPresentation
                          }
                          handleStopGeneration={handleStopGeneration}
                          ttsLoaded={pageModelLoaded}
                          blocker={generateBlocker}
                          shortcutLabel={shortcutLabel}
                          error={generateFailure}
                          elapsedSeconds={elapsedSeconds}
                          edit={edit}
                        />
                      ) : ttsWorkflow === "separate" ? (
                        <SeparateFooter
                          busy={busy}
                          generationPresentation={generationPresentation}
                          generationPhase={generationPhase}
                          handleStopGeneration={handleStopGeneration}
                          ttsLoaded={pageModelLoaded}
                          blocker={generateBlocker}
                          shortcutLabel={shortcutLabel}
                          error={generateFailure}
                          elapsedSeconds={elapsedSeconds}
                          separate={separate}
                        />
                      ) : ttsWorkflow === "clone" ? (
                        <CloneFooter
                          busy={busy}
                          generationPresentation={generationPresentation}
                          handleStopGeneration={handleStopGeneration}
                          ttsLoaded={pageModelLoaded}
                          blocker={generateBlocker}
                          shortcutLabel={shortcutLabel}
                          error={generateFailure}
                          elapsedSeconds={elapsedSeconds}
                          clone={clone}
                        />
                      ) : ttsWorkflow === "convert" ? (
                        <ConvertFooter
                          busy={busy}
                          generationPresentation={generationPresentation}
                          handleStopGeneration={handleStopGeneration}
                          ttsLoaded={pageModelLoaded}
                          blocker={generateBlocker}
                          shortcutLabel={shortcutLabel}
                          error={generateFailure}
                          elapsedSeconds={elapsedSeconds}
                          convert={convert}
                        />
                      ) : (
                        <TtsFooter
                          busy={busy}
                          generationPresentation={
                            musicStudio && music.runStatus && generationPresentation?.canStop
                              ? { ...generationPresentation, status: music.runStatus }
                              : generationPresentation
                          }
                          handleStopGeneration={handleStopGeneration}
                          handleGenerate={handleGenerate}
                          ttsLoaded={pageModelLoaded}
                          prompt={prompt}
                          lyricsOptional={musicStudio || lyricsOptional}
                          musicNeedsDescription={
                            !musicStudio && !connection && musicNeedsDescription
                          }
                          audioInstructions={audioInstructions}
                          blocker={generateBlocker}
                          shortcutLabel={shortcutLabel}
                          error={generateFailure}
                          elapsedSeconds={elapsedSeconds}
                          note={ttsWorkflow === "speak" && prompt.trim() ? spokenLength(prompt) : null}
                        />
                      )}
                    </>
                  ) : (
                    <>
                      <TranscribeFooter
                        busy={busy}
                        blocker={transcribeBlocker}
                        notice={transcribeNotice}
                        modelName={transcribeModelName}
                        progress={transcriptionProgress}
                        shortcutLabel={shortcutLabel}
                        stopping={transcriptionStopping}
                        onTranscribe={handleTranscribe}
                        onStop={() => {
                          setTranscriptionStopping(true);
                          transcriptionAbort.current?.abort();
                        }}
                      />
                    </>
                  )}
              </div>
            </div>
          </CreateDock>
        </div>
        <CreatePanel kind="audio" title="Audio settings" empty={mode === "transcribe"}>
          <div ref={setAdvancedSlot} className={CREATE_PANEL_BODY} />
        </CreatePanel>
      </div>
      </ComposerChipsSlot.Provider>
      </RailAdvancedSlot.Provider>
    </div>
  );
}
