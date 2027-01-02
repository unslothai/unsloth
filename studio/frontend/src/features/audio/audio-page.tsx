// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Stays mounted across tab switches (__root.tsx), so `active` gates polling, popovers and the recorder.

import {
  COMPOSER_MODEL,
  type CreateTool,
  TRAIN_TOOL,
  useTrainBlocked,
  useTrainNeedsPyTorch,
  useTrainUnchecked,
  useOverPictures,
  CreateHeader,
  CreateNews,
  CreatePanel,
  MediaWall,
  ToolBar,
  ToolRail,
  useToolRailPane,
  WallControls,
  type WallPending,
  WallViewer,
  fileIdOf,
  usePictures,
  useCreateView,
  useLeaveFavorites,
  useOnlyFavorites,
  CREATE_PANEL_BODY,
} from "@/features/create";
import { SettingsSlot } from "./components/settings-slot";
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
import { publicModelId, useHubInventory } from "@/features/hub";
import { useInventoryVersion } from "@/features/hub/stores/inventory-events";
import { ModelSelector } from "@/features/model-picker/components/model-selector";
import { ggufQuantLabel } from "@/features/model-picker/model-config/model-identity";
import { AUDIO_CATALOG } from "@/features/model-picker/components/model-selector/model-catalog";
import type {
  ExternalModelOption,
  ModelDownloadFootprintResolver,
  ModelOption,
} from "@/features/model-picker/components/model-selector/types";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { useSettingsDialogStore, useVoiceSettingsStore } from "@/features/settings";
import { requestSttDownload } from "@/features/settings/stores/stt-download-prompt-store";
import {
  sttModelBytes,
  sttModelSize,
} from "@/features/settings/stores/stt-model-catalog";
import { usePersistedChoice } from "@/hooks/use-persisted-choice";
import { useOnReturn } from "@/hooks/use-on-return";
import { useSteadyActions } from "@/hooks/use-steady-actions";
import { isImeKey } from "@/lib/ime-key";
import {
  subscribeModelDeleted,
  subscribeModelLifecycle,
} from "@/lib/model-lifecycle-events";
import { toast } from "@/lib/toast";
import { readLastPrompt } from "@/lib/last-prompt";
import { cn } from "@/lib/utils";
import { useShallow } from "zustand/react/shallow";

import {
  type AudioGalleryClip,
  type AudioVoice,
  audioInputAlive,
  fetchAudioBlob,
  onAudioModelRefused,
  setAudioSlotModel,
  uploadAudioInput,
  getAudioDownloadPlan,
} from "./api";
import {
  type AudioBusy,
  type AudioGenerationPhase,
  audioEjectAvailable,
  audioGenerationPresentation,
  audioLoadedSelection,
  canTransitionAudioMode,
  deleteCoversRememberedModel,
  describeAudioSlot,
  rememberedModelIsGone,
  rememberedModelUnavailable,
  settledDeleteMarkers,
} from "./audio-page-policy";
import { type AudioSourceSelection, clipReference } from "./audio-run-request";
import {
  audioModelLabel,
  type CreateMode,
  spokenTime,
} from "./audio-workspace-utils";
import {
  audioModelsForTask,
  isMusicGenerationModel,
  musicGenerationRequiresCuda,
  sttSidecarKeyFor,
} from "./catalog";
import { audioFailureActions } from "./audio-failure-actions";
import { useLlamaUpdateCheck } from "@/hooks/use-llama-update-check";
import type { ClipSendHandlers } from "./components/clip-card";
import { sendClipToMusic } from "./components/music-send-to";
import { ListeningSettings } from "./components/listening-settings";
import { SaveVoiceDialog } from "./components/save-voice-dialog";
import { useAudioGallery } from "./hooks/use-audio-gallery";
import { useAudioHandoff } from "./hooks/use-audio-handoff";
import { useAudioModelSlot } from "./hooks/use-audio-model-slot";
import { useCloneGeneration } from "./hooks/use-clone-generation";
import { useConvertGeneration } from "./hooks/use-convert-generation";
import { useDesignGeneration } from "./hooks/use-design-generation";
import {
  EDIT_CHANGES_FIELD_ID,
  adoptEditSource,
  useEditGeneration,
} from "./hooks/use-edit-generation";
import { type RunGeneration, useGenerationRun } from "./hooks/use-generation-run";
import { useSeparateGeneration } from "./hooks/use-separate-generation";
import { useSpeakConnection } from "./hooks/use-speak-connection";
import { ttsDraftKey, useSpeechGeneration } from "./hooks/use-speech-generation";
import { voiceNamed } from "./records/use-record";
import { useSttArriving } from "./hooks/use-stt-arriving";
import { useSttSidecar } from "./hooks/use-stt-sidecar";
import { useTranscription } from "./hooks/use-transcription";
import { useMusicGeneration } from "./hooks/use-music-generation";
import { editUsesRanges, nameChanges } from "./music/music-edit-rules";
import type { GenerateBlocker } from "./generate-blocker";
import {
  AudioClipsProvider,
  AudioPageShownProvider,
  type AudioSourceInputHandle,
  useSourceRecording,
} from "./simple/source-context";
import { separatePresentation } from "./separate-policy";
import { useMarkMenu } from "./components/mark-menu";
import { useConnectionVoices } from "./hooks/use-connection-voices";
import { firstVoice } from "./speak-connection-models";
import { ClipMenuItems } from "./components/clip-menu-items";
import { ConnectionRunSettings, ConnectionVoiceFields, RunSettings } from "./components/run-settings";
import { TranscribePage } from "./pages/transcribe-page";
import { AUDIO_CPP_REPO, audioCppModelFor, isAudioCppFolderId } from "./audio-cpp-catalog";
import { AUDIO_DEVICE_KEY } from "./audio-workspace-constants";
import { selectionExpired } from "./audio-run-request";
import { type AudioSourceStatus, sourceLost } from "./hooks/audio-source-state";
import { useAlignerDownload } from "./hooks/use-aligner-download";
import { useTranscribeCapabilities } from "./hooks/use-transcribe-capabilities";
import { useAudioTranscribeStore } from "./stores/audio-transcribe-store";
import {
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
  pickLabel,
  rowOnPage,
} from "./page-models";
import {
  catalogModelOption,
  catalogMoreRows,
  searchModelOption,
} from "./audio-catalog-rows";
import {
  catalogKey,
  singsLyrics,
  speaksInCopiedVoices,
  toolForLoaded,
  toolsOf,
  toolsOfLoaded,
} from "./model-tools";
import { searchAudioAgain, useAudioCatalog, useAudioSearch } from "./hooks/use-audio-catalog";
import {
  referenceTranscript,
  useAudioCloneStore,
} from "./stores/audio-clone-store";
import { useAudioConvertStore } from "./stores/audio-convert-store";
import { replaceEditDraft, useAudioEditStore } from "./stores/audio-edit-store";
import { clipTitle, isLyrics, songRecipe } from "./records/record-name";
import { type VoiceCard, readyMade } from "./records/voice-cards";
import { leadOf, withGender, withLead } from "./records/voice-gender";
import { optionVoiceLabel } from "./audio-options";
import { languageOf } from "./text-language";
import type { SpeakVoiceValue } from "./tools/panel-logic";
import { greetNewClip } from "./records/when-ready";
import { replaceText } from "./replace-text";
import { clipRecipe, convertRecipe, editRecipe } from "./reuse-clip";
import { useExampleElsewhere } from "@/features/create/library-examples";
import { IMAGE_EXAMPLES } from "@/features/images/examples";
import { StoryStage, type StoryWay } from "./story/story-stage";
import { useStoryNews } from "./story/story-news";
import { storyModelIs } from "./story/story-run";
import { storyWayFor } from "./story/story-text";
import { useRunQueue, useRunQueueStore } from "./hooks/use-run-queue";
import { type GettingReady, modelLabel, useGettingReady } from "./records/getting-ready";
import { Box, type BoxFrame, MAIN_FIELD } from "./simple/box";
import type { Waiting } from "./simple/clip-list";
import {
  DESIGN_LINE,
  JOB_WORKFLOW,
  type SimpleJob,
  type SimpleTool,
  isJob,
  jobOfTools,
  workflowOfTool,
} from "./simple/jobs";
import { LINK } from "./simple/look";
import { formatSeconds } from "./components/waveform-peaks";
import { musicDurationFor } from "./music/music-policy";
import { SimpleFilterMenu } from "./simple/filter";
import {
  CloneOptions,
  ConvertOptions,
  MusicOptions,
  ToolOptions,
} from "./simple/options";
import { GenderPick } from "./simple/gender-pick";
import { IntentStrip } from "./simple/intent-strip";
import { AddButton, RecordButton } from "./simple/row-buttons";
import { SettingsAhead } from "./components/settings-ahead";
import { SimplePage } from "./simple/simple-page";
import { PickSound } from "./simple/source-box";
import { STORY_FILES, readStoryFile } from "./story/story-document";
import {
  CloneBox,
  ConvertBox,
  DesignBox,
  EditBox,
  BARE,
  EditChips,
  LengthChip,
  LyricsChip,
  SpeechHintBanner,
  MoodsChip,
  MannerChip,
  MusicBox,
  SeparateBox,
  type SimpleVoice,
  SpeechBox,
  VoiceChip,
  useLyrics,
} from "./simple/tool-boxes";
import { ToolJump } from "./simple/tool-jump";
import {
  type AudioIntentId,
  type AudioPillarId,
  PILLAR_SIDES,
  type PageTool,
  SEARCHES,
  SIMPLE_TOOLS,
  VERBS,
  clipGroupOf,
  tabOf,
} from "./simple/tools";
import { SimpleVoices, UnsavedClip } from "./simple/voices";
import { useSimpleMode } from "./stores/simple-mode";
import {
  JOB_STARTERS,
  STARTERS,
  type Starter,
  readStarterSizesAgain,
  sizeText,
  starterSizeKnown,
  useStarterSizes,
} from "./records/starter-models";
import { partSteps, recordSteps } from "./records/record-steps";
import type { RecordPage } from "./records/record-page";
import { stemLabel, voicePart } from "./separation-stems";
import { downloadLibraryItem } from "@/features/library/actions";
import { useLibraryStore } from "@/features/library/store";
import { subscribeGalleryChanged } from "@/lib/gallery-flags";
import { useAudioMusicStore } from "./stores/audio-music-store";
import { useAudioSeparateStore } from "./stores/audio-separate-store";
import { useAudioVoicesStore, voiceIsGone } from "./stores/audio-voices-store";
import { useAudioWorkspaceStore } from "./stores/audio-workspace-store";
import { showVoices, useVoicesPage } from "./stores/voices-page";
import { clipSendTargets, transcriptSendTargets } from "./send-targets";
import { VoiceList } from "./components/voice-list";
import { audioToolPanelsFor, isInstructionPanel } from "./tools/registry";
import { toolValueKey, panelValue } from "./tools/select";
import type { TranscriptSource } from "./transcript-model";
import {
  type AudioWorkflowId,
  audioWorkflowTab,
  clipWorkflow,
  slotForWorkflow,
} from "./workflows";


const MODELS: ModelOption[] = [...audioModelsForTask("stt"), ...audioModelsForTask("tts")];

// Music GGUFs carry text-to-audio. The Hub rows it adds still pass the speech runtime gate.
const HUB_TASKS_BY_MODE = {
  speak: ["text-to-speech", "text-to-audio"],
  transcribe: ["automatic-speech-recognition"],
} as const;

let reuseSeq = 0;
const EXPIRED_AT = new Date(0).toISOString();

function reuseConvertInputs(clip: AudioGalleryClip) {
  useAudioConvertStore.setState(convertRecipe(clip));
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

const VOICES = "voices";
const NOT_MAKING: readonly WallPending[] = [];
const READY_MADE = STARTERS.speak[0];
const ANY_LANGUAGE_STT = `${AUDIO_CPP_REPO}/Qwen3-ASR-0.6B-GGUF`;
const SPOKEN: ReadonlySet<string> = new Set(["speak", "clone", "music", "edit"]);
const keepSide = (tool: SimpleTool) => {
  const pillar = tabOf(tool);
  if (PILLAR_SIDES[pillar]?.includes(tool))
    useSimpleMode.setState(({ sides }) => ({ sides: { ...sides, [pillar]: tool } }));
};
const focusText = (tool: AudioWorkflowId) =>
  setTimeout(() => {
    const id = tool === "edit" ? EDIT_CHANGES_FIELD_ID : MAIN_FIELD;
    const field = document.getElementById(id) as HTMLTextAreaElement | null;
    if (!field || matchMedia("(pointer: coarse)").matches) return;
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
  }, 120);

type ModelAsk = "choose" | "run" | { script: string; accepted: boolean };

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
  const keptJob = useSimpleMode((state) => state.job);
  const musicPick = useAudioMusicStore((state) => state.mode);
  const job: SimpleJob | null = pageWorkflow === "music"
      ? musicPick === "sfx"
        ? "sounds"
        : null
      : keptJob && JOB_WORKFLOW[keptJob] === pageWorkflow
        ? keptJob
        : null;
  const toolKey: SimpleTool = job ?? pageWorkflow;
  const [asks, setAsks] = useState<Partial<Record<SimpleTool, ModelAsk>>>({});
  const speechAsk = toolKey === "speak" && typeof asks.speak === "object" ? asks.speak : null;
  const jobRef = useRef(job);
  jobRef.current = job;
  const toolRef = useRef(toolKey);
  toolRef.current = toolKey;
  const transcriptWaits = useRef(false);
  const sttFetchStopped = useRef(() => {});
  const voicesOpen = useVoicesPage(({ open }) => open);
  const [storyOpen, setStoryOpen] = useState<StoryWay | null>(null);
  const storyReturnRef = useRef<SimpleTool | null>(null);
  const chosen = useAudioWorkspaceStore((state) => state.workflowChosen);
  useEffect(() => {
    // The page starts on speak and Voices/Story run on it: none is a side anyone picked.
    if (chosen && !voicesOpen && storyOpen === null) keepSide(toolKey);
  }, [toolKey, voicesOpen, chosen, storyOpen]);
  const { rootStyle: railRootStyle } = useMediaRailWidth("audio");
  const tourSteps = useMemo(
    () => buildAudioTourSteps(pageWorkflow === "transcribe"),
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
  const [generationPhase, updateGenerationPhase] =
    useState<AudioGenerationPhase>(null);

  const [status, setStatus] = useState<InferenceStatusResponse | null>(null);
  const generateAbort = useRef<AbortController | null>(null);
  const handleStopGeneration = useCallback(() => {
    const controller = generateAbort.current;
    if (!controller || controller.signal.aborted) return;
    updateGenerationPhase("stopping");
    controller.abort();
  }, []);
  const ttsStatusRefreshGeneration = useRef(0);
  const selectedSpeaker = useRef<string | null>(null);
  const activeRef = useRef(active);
  activeRef.current = active;
  const modeRef = useRef(mode);
  modeRef.current = mode;

  const setSettingsOpen = useCreateView((s) => s.setPanelOpen);
  const setViewing = useCreateView((s) => s.setViewing);
  const viewing = useCreateView((s) => s.viewing);
  useEffect(() => {
    if (viewing) setStoryOpen(null);
  }, [viewing]);
  const [settingsSlot, setSettingsSlot] = useState<HTMLElement | null>(null);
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
      setAudioSlotModel(view.slotModel, view.slotLabel, view.status.model_ref ?? null);
      storyModelIs(view.status.active_model ?? null);
      setStatus(view.status);
    } catch {
      if (generation !== ttsStatusRefreshGeneration.current) return;
      setAudioSlotModel(null);
      storyModelIs(null);
      // Never leave Generate enabled on unconfirmed residency.
      setStatus(null);
    }
  }, []);

  useOnReturn(active && busy === null, refreshStatus);
  useEffect(() => onAudioModelRefused(() => void refreshStatus()), [refreshStatus]);

  const isMac = usePlatformStore((s) => s.deviceType) === "mac";
  const trainBlocked = useTrainBlocked("audio");
  const trainNeedsPyTorch = useTrainNeedsPyTorch("audio");
  const trainUnchecked = useTrainUnchecked("audio");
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
    sttReady,
    releaseTranscribeSelection,
    ejectTranscribeModel,
    readSttResidency,
    ensureSttLoaded,
    sttFetch,
    sttFetching,
    stopSttFetch,
  } = useSttSidecar({ setBusy, activeRef, onFetchStopped: sttFetchStopped });

  const transcription = useTranscription({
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
    transcript,
    transcriptionFinishedAt,
    transcriptError,
    runTranscription,
    takeSource: takeTranscribeSource,
  } = transcription;

  const {
    fallbackClip,
    setFallbackClip,
    clips,
    setSelectedId,
    refreshGallery,
    selectClip,
    handleDownloadFallbackClip,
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
      void refreshGallery();
      return;
    }
    let cancelled = false;
    void (async () => {
      await Promise.all([refreshGallery(), refreshStatus(), refreshSttStatus()]);
      if (cancelled || initialReadySent.current) return;
      initialReadySent.current = true;
      onInitialReady?.();
    })();
    return () => {
      cancelled = true;
    };
  }, [
    active,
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
    transitionWorkflow: openWorkflow,
    pendingTranscribeRelease,
    handleModelSelect,
    pickRecommendedModel,
    pickModelVariant,
    ttsNext,
    ttsOpening,
    ttsFor,
    stopOpening,
    keepOpenModel,
    ttsDownload,
    cancelTtsDownload,
    reloadOnCpu,
    setLoadFailureHandlers,
    handleEject,
    invalidatePendingTtsSelection,
    trainedTtsModels,
  } = useAudioModelSlot({
    selectedSpeaker,
    toolRef,
    transcriptWaits,
    onFetchStopped: (tool) => setAsk(tool, null),
    active,
    activeRef,
    busy,
    busyRef,
    setBusy,
    mode,
    setMode,
    modeRef,
    sttFetching,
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

  const transitionWorkflow = useCallback(
    (next: AudioWorkflowId, nextJob: SimpleJob | null = null) => {
      if (!openWorkflow(next)) return false;
      toolRef.current = nextJob ?? next;
      showVoices(false);
      if (next !== "speak") setStoryOpen(null);
      useSimpleMode.getState().setJob(nextJob);
      return true;
    },
    [openWorkflow],
  );

  const [announcement, setAnnouncement] = useState("");
  const selectGeneratedClip = useCallback(
    (id: string, keepFallback?: boolean) => {
      selectClip(id, keepFallback);
      setAnnouncement("New clip ready.");
      const made = useRunQueueStore.getState().current;
      void greetNewClip(
        id,
        () =>
          activeRef.current &&
          (!made || made.tool === toolRef.current || made.workflow === toolRef.current),
      );
    },
    [selectClip],
  );
  useEffect(() => {
    if (busy === "generating") setAnnouncement("");
  }, [busy]);

  const generate = useGenerationRun({
    busyRef,
    setBusy,
    updateGenerationPhase,
    generateAbort,
    setMode,
    setSettingsOpen,
    refreshStatus,
    activeRef,
    modeRef,
    refreshGallery,
    selectClip: selectGeneratedClip,
    setFallbackClip,
    setSelectedId,
    pendingTranscribeRelease,
    replayQueuedTtsPick: useCallback(() => {
      if (useRunQueueStore.getState().waiting.length === 0) replayQueuedTtsPick();
    }, [replayQueuedTtsPick]),
  });
  const queueRun = useRunQueue({
    run: generate,
    busy,
    busyRef,
    model: status?.active_model ?? null,
    held: mode === "transcribe",
    onDropped: useCallback(() => {
      if (activeRef.current) replayQueuedTtsPick();
    }, [replayQueuedTtsPick]),
  });
  const [failedTool, setFailedTool] = useState<string | null>(null);
  const runGeneration = useCallback<RunGeneration>(
    (run) => {
      const now = jobRef.current;
      const tool =
        run.tool ??
        (now && JOB_WORKFLOW[now] === run.workflow ? now : (run.workflow ?? "speak"));
      return queueRun({
        ...run,
        tool,
        setError: (message) => {
          setFailedTool(tool);
          run.setError(message);
        },
      });
    },
    [queueRun],
  );
  const { waiting: queued, current: running, remove: removeQueued } = useRunQueueStore();

  const speakConnection = useSpeakConnection(active && mode === "speak" && ttsWorkflow === "speak");
  const connection =
    mode === "speak" && ttsWorkflow === "speak" && job === null && storyOpen === null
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
    setAudioInstructions,
    audioLanguage,
    setAudioLanguage,
    advancedOptionSpecs,
    toolOptions,
  } = useSpeechGeneration({
    submittedScript: speechAsk?.script,
    workflow: ttsWorkflow === "music" ? "music" : "speak",
    status,
    runGeneration,
    refreshGallery,
    selectClip: selectGeneratedClip,
    setFallbackClip,
    setSelectedId,
    connection,
  });

  const music = useMusicGeneration({
    status,
    runGeneration,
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
  const arrivingSttRepo = useSimpleMode((state) => state.picks.transcribe?.id);
  const cloneSttRepo =
    (selectedSttRepo !== arrivingSttRepo ? selectedSttRepo : null) ??
    (lastSttDownloaded ? lastSttRepo : null) ??
    downloadedSttArtifacts[0]?.repoId ??
    lastSttRepo ??
    null;
  const cloneSttReady =
    cloneSttRepo !== null &&
    downloadedSttArtifacts.some(
      (artifact) => artifact.repoId.toLowerCase() === cloneSttRepo.toLowerCase(),
    );
  const sttArriving = useSttArriving(() => void refreshSttStatus());
  const clone = useCloneGeneration({
    status,
    busy,
    busyRef,
    setBusy,
    runGeneration,
    audioOptionValues,
    sttRepo: cloneSttRepo,
    sttReady: cloneSttReady,
    onClonePage: active && pageWorkflow === "clone",
  });
  const convert = useConvertGeneration({
    status,
    runGeneration,
    audioOptionValues,
    sttRepo: cloneSttRepo,
  });
  const edit = useEditGeneration({
    status,
    runGeneration,
    audioOptionValues,
    sttRepo: cloneSttRepo,
    sttReady: cloneSttReady,
  });
  const separate = useSeparateGeneration({
    status,
    runGeneration,
    audioDevice,
    audioOptionValues,
  });
  const generationPresentation = audioGenerationPresentation(
    generationPhase,
    convert.runningNotice ?? undefined,
  );

  const openAddress = useCallback(
    (next: AudioWorkflowId, model?: string, asLeft = true) => {
      const kept = asLeft ? useSimpleMode.getState().job : null;
      const nextJob = model
        ? jobOfTools(toolsOf({ id: model }, audioCatalog.byId), next)
        : kept && JOB_WORKFLOW[kept] === next
          ? kept
          : null;
      const voices = asLeft && !model && next === "speak" && useVoicesPage.getState().open;
      if (!transitionWorkflow(next, nextJob)) return false;
      if (voices) showVoices();
      return true;
    },
    [transitionWorkflow, audioCatalog.byId],
  );
  const { navigateSelf } = useAudioHandoff({
    active,
    busy,
    busyRef,
    handleModelSelect,
    openAddress,
    selectClip,
    onItemOpened: useCallback(
      (clip: AudioGalleryClip) => {
        setStoryOpen(null);
        showVoices(false);
        setViewing(`audio:${clip.id}`);
      },
      [setViewing],
    ),
  });

  const requestedWorkflow = useAudioWorkspaceStore(
    (state) => state.requestedWorkflow,
  );
  // A refused request stays pending (the commit clears it) and is retried when busy settles.
  useEffect(() => {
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
      const home = toolForLoaded(status, toolRef.current);
      workspace.adoptWorkflow(workflowOfTool(home));
      if (home !== toolRef.current && !workspace.workflowChosen)
        useSimpleMode.getState().setJob(isJob(home) ? home : null);
    }
  }, [status, ttsLoaded]);

  const pageFallbackClip = fallbackClip?.workflow === ttsWorkflow ? fallbackClip : null;
  const runBusy = useCallback(() => {
    if (canTransitionAudioMode(busyRef.current)) return false;
    toast.info("Wait for the current audio task to finish, then send it.");
    return true;
  }, [busyRef]);
  const arriving = useRef<"choose" | "run" | null>(null);
  const [arrivals, setArrivals] = useState(0);
  const arrive = useCallback((how: "choose" | "run") => {
    arriving.current = how;
    setArrivals((n) => n + 1);
  }, []);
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
  const undoEdit = useAudioEditStore((state) => state.undo);
  useEffect(() => {
    if (!undoEdit) return;
    const forget = () => {
      if (useAudioEditStore.getState().undo === undoEdit)
        useAudioEditStore.setState({ undo: null });
    };
    const id = toast("Your word edits were replaced", {
      duration: 10000,
      action: { label: "Undo", onClick: undoEdit },
      onDismiss: forget,
      onAutoClose: forget,
    });
    return () => { toast.dismiss(id); };
  }, [undoEdit]);
  const sendHandlersFor = useCallback(
    (clip: AudioGalleryClip): ClipSendHandlers => {
      const reference = () =>
        clipReference({ ...clip, workflow: clipWorkflow(clip) });
      const handlers: ClipSendHandlers = {
        clone: () => {
          if (transitionWorkflow("clone")) useAudioCloneStore.getState().adoptReference(reference());
        },
        edit: () => {
          if (transitionWorkflow("edit"))
            replaceEditDraft(() => adoptEditSource(reference()));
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
          takeTranscribeSource(reference());
        },
      };
      return Object.fromEntries(
        clipSendTargets(clip, ttsWorkflow).map((id) => [
          id,
          () => {
            if (runBusy()) return;
            handlers[id]?.();
            if (id !== "transcribe") arrive(id === "separate" ? "run" : "choose");
          },
        ]),
      );
    },
    [transitionWorkflow, runBusy, handleSendToConvert, takeTranscribeSource, ttsWorkflow, arrive],
  );
  const writeInCreate = useCallback(
    (text: string, before = readLastPrompt(ttsDraftKey("prompt", "speak"))) =>
      replaceText({
        before,
        text,
        put: (words) => setPrompt(words, "speak"),
      }),
    [setPrompt],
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
          if (transitionWorkflow("speak")) writeInCreate(text);
        },
        edit: () => {
          if (!(selection && transitionWorkflow("edit"))) return;
          replaceEditDraft(() => {
            adoptEditSource(selection);
            useAudioEditStore.getState().setTranscript(text.trim(), selection.id);
          });
        },
        clone: () => {
          if (!(selection && transitionWorkflow("clone"))) return;
          useAudioCloneStore.getState().adoptReference(selection);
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
    [transitionWorkflow, runBusy, writeInCreate],
  );
  const restoreRecipe = useRef<((clip: AudioGalleryClip, withScript?: boolean) => void) | null>(null);
  const [remaking, setRemaking] = useState<{
    clip: AudioGalleryClip;
    withScript?: boolean;
    asked?: true | "sent";
  } | null>(null);
  const handleUseTextAgain = useCallback(
    (clip: AudioGalleryClip) => {
      const target = clipWorkflow(clip);
      if (target !== ttsWorkflow && runBusy()) return;
      if (!transitionWorkflow(target)) return;
      setAsk(target, null);
      setRemaking(null);
      if (target === "convert") reuseConvertInputs(clip);
      else if (target === "edit")
        replaceEditDraft(() => useAudioEditStore.setState(editRecipe(clip)));
      else if (target === "music") {
        const store = useAudioMusicStore.getState();
        const { lyrics, about, durationS } = songRecipe(clip);
        if (clip.settings?.mode === "sfx") {
          store.setMode("sfx");
          store.patchDraft("sfx", { durationS });
          replaceText({
            before: store.sfx.prompt,
            text: clip.prompt,
            put: (prompt) => store.patchDraft("sfx", { prompt }),
          });
        } else {
          store.setMode("song");
          store.patchDraft("song", { durationS });
          replaceText(
            {
              before: readLastPrompt(ttsDraftKey("prompt", "music")),
              text: lyrics,
              put: (words) => setPrompt(words, "music"),
            },
            {
              before: readLastPrompt(ttsDraftKey("instructions", "music")),
              text: about,
              put: (words) => setAudioInstructions(words, "music"),
            },
          );
        }
      } else if (clip.prompt === DESIGN_LINE && typeof clip.settings?.instructions === "string") {
        const { voice, setVoice } = useSimpleMode.getState();
        useSimpleMode.setState({ job: "design" });
        replaceText({ before: voice, text: clip.settings.instructions, put: setVoice });
        return focusText("speak");
      } else if (
        target === "speak" &&
        status?.active_model === clip.model &&
        busy !== "loading" &&
        !["story", "talk", "long"].includes(clip.role ?? "")
      ) {
        if (ttsWorkflow === "speak") {
          takeOpenModel.current();
          restoreRecipe.current?.(clip, true);
        } else {
          setRemaking({ clip, withScript: true });
        }
        return focusText(target);
      } else writeInCreate(clip.prompt);
      if (["story", "talk", "long"].includes(clip.role ?? ""))
        setStoryOpen(clip.role === "talk" ? "podcast" : "story");
      else {
        if (target === "speak") setRemaking({ clip });
        focusText(target);
      }
    },
    [transitionWorkflow, runBusy, ttsWorkflow, writeInCreate, setPrompt, setAudioInstructions, status?.active_model, busy],
  );
  useEffect(() => {
    if (!remaking || toolKey !== "speak" || busy === "loading") return;
    const { clip, withScript, asked } = remaking;
    if (status?.active_model === clip.model) {
      setAsk("speak", null);
      takeOpenModel.current();
      restoreRecipe.current?.(clip, withScript);
      setRemaking(null);
    } else if (!asked) {
      setRemaking(null);
      if (withScript) writeInCreate(clip.prompt);
      if (!MODELS.some(({ id }) => id === clip.model)) return;
      toast.info(`Made with ${pickLabel(audioModelLabel(clip.model))}`, {
        description: "Load it to get the same voice and settings back.",
        action: {
          label: "Load it",
          onClick: () => {
            setRemaking({ clip, asked: true });
            void Promise.resolve(pickRecommendedModel(clip.model)).finally(() =>
              window.setTimeout(
                () =>
                  setRemaking((now) =>
                    now?.clip.id === clip.id ? { ...now, asked: "sent" } : now,
                  ),
                3000,
              ),
            );
          },
        },
      });
    } else if (
      asked === "sent" &&
      busy === null &&
      ttsDownload === null &&
      ttsNext === null
    )
      setRemaking(null);
  }, [
    remaking,
    toolKey,
    busy,
    ttsDownload,
    ttsNext,
    status?.active_model,
    pickRecommendedModel,
    writeInCreate,
  ]);
  const sayMoreAs = useRef<((voice: { id: string; name: string }) => void) | null>(null);
  const handleSayMore = useCallback(
    (clip: AudioGalleryClip) => {
      if (runBusy()) return;
      if (clip.voice_id) {
        sayMoreAs.current?.({ id: clip.voice_id, name: clip.reference_name ?? "Saved voice" });
        return;
      }
      if (!transitionWorkflow("clone")) return;
      const { text, setText, adoptReference } = useAudioCloneStore.getState();
      replaceText({ before: text, text: "", put: setText });
      adoptReference(clipReference({ ...clip, workflow: clipWorkflow(clip) }));
      arrive("choose");
      focusText("clone");
    },
    [transitionWorkflow, runBusy, arrive],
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
      setSettingsOpen(true);
      toast.success(`Seed ${seed} set for the next take.`);
    },
    [
      ttsWorkflow,
      clone.audioOptionSpecs,
      audioOptionSpecs,
      handleAudioOptionChange,
      setSettingsOpen,
    ],
  );
  const [voiceClip, setVoiceClip] = useState<{
    id: string;
    name: string;
    transcript: string;
    description?: string;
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
      description:
        typeof clip.settings?.instructions === "string"
          ? clip.settings.instructions
          : "",
    });
    setSavingVoice(true);
  }, []);
  const changeSong = (song: AudioGalleryClip, how: "edit" | "extend") => {
    if (runBusy() || !transitionWorkflow("music")) return false;
    sendClipToMusic(song, how);
    arrive("choose");
    return true;
  };
  const stepActions = useSteadyActions({
    leave: () => setViewing(null),
    again: handleUseTextAgain,
    sayMore: handleSayMore,
    longer: (song: AudioGalleryClip) => changeSong(song, "extend"),
    saveVoice: handleSaveVoice,
  });
  const clipSteps = useCallback<RecordPage["steps"]>(
    (_item, clip) =>
      clip ? recordSteps(voicePart(clip, clips), { ...stepActions, send: sendHandlersFor }) : [],
    [clips, stepActions, sendHandlersFor],
  );
  const clipById = useMemo(() => new Map(clips.map((clip) => [clip.id, clip])), [clips]);
  const rowSteps = useCallback(
    (item: Parameters<RecordPage["steps"]>[0]) => clipSteps(item, clipById.get(fileIdOf(item.id)) ?? null),
    [clipById, clipSteps],
  );
  const recordPage: RecordPage = {
    steps: clipSteps,
    menu: (_item, clip) =>
      clip && (
        <div className="contents" onClick={() => setViewing(null)}>
          <ClipMenuItems
            clip={voicePart(clip, clips)}
            handlers={sendHandlersFor(voicePart(clip, clips))}
            onReuseSeed={handleReuseSeed}
            onCopyText={handleCopyPrompt}
          />
        </div>
      ),
    onRedo: (song, range) => {
      setViewing(null);
      if (!changeSong(song, "edit")) return;
      useAudioMusicStore
        .getState()
        .patchDraft("edit", { action: null, ranges: [range] });
    },
    partSteps: (part) =>
      partSteps(
        () => void downloadLibraryItem(part),
        () => {
          setViewing(null);
          setVoiceClip({
            id: fileIdOf(part.id),
            name: stemLabel(part.audio?.role ?? ""),
            transcript: "",
          });
          setSavingVoice(true);
        },
      ),
  };

  const openTools = useMemo(
    () => (ttsLoaded && status ? toolsOfLoaded(status) : []),
    [ttsLoaded, status],
  );
  const pageModelLoaded =
    connection !== null ||
    openTools.some((tool) => workflowOfTool(tool) === ttsWorkflow);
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
    // A kept marker would forget a package folder downloaded again later.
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
  const openSelector = useCallback(() => {
    setSelectorOpen(true);
  }, []);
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
  const transcribeRepo = (selectedSttRepo ?? lastSttRepo) || null;
  const connectionModel = useAudioTranscribeStore((state) => state.connectionModel);
  const connections = useExternalProvidersStore((s) => s.providers);
  const dictationProviderId = useVoiceSettingsStore((s) => s.sttProviderId);
  const dictationModel = useVoiceSettingsStore((s) => s.sttProviderModel);
  const transcribeExternalModels = useMemo<ExternalModelOption[]>(
    () =>
      connections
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
        ),
    [connections, dictationProviderId, dictationModel],
  );
  const transcribeConnection =
    transcribeExternalModels.find((model) => model.id === connectionModel) ??
    null;
  const sttHere =
    transcribeConnection !== null ||
    (transcribeRepo !== null &&
      downloadedSttArtifacts.some(
        ({ repoId }) => repoId.toLowerCase() === transcribeRepo.toLowerCase(),
      ));
  useEffect(() => {
    if (active && mode === "transcribe") void refreshSttStatus();
  }, [active, mode, refreshSttStatus]);
  const firstHere = downloadedSttArtifacts[0]?.repoId;
  useEffect(() => {
    if (!transcribeRepo && firstHere) setLastSttRepo(firstHere);
  }, [transcribeRepo, firstHere, setLastSttRepo]);
  const setVoicesOpen = showVoices;
  const [voiceLine, setVoiceLine] = useState("");
  const setAsk = useCallback(
    (tool: SimpleTool, how: ModelAsk | null) => {
      setAsks((now) => {
        if ((now[tool] ?? null) === how) return now;
        const next = { ...now };
        if (how) next[tool] = how;
        else delete next[tool];
        return next;
      });
    },
    [],
  );
  const choosingModel = asks[toolKey] !== undefined;
  const waiting = choosingModel && asks[toolKey] !== "choose";
  transcriptWaits.current = asks.transcribe === "run";
  const setPick = useSimpleMode((state) => state.setPick);
  const [getting, beginGetting, dropGetting] = useGettingReady({
    loading: busy === "loading",
    download: ttsDownload,
    onStop: () => {
      setAsk(toolKey, null);
      cancelTtsDownload();
    },
    onStopOpening: () => {
      setAsk(toolKey, null);
      setLater(null);
      setPick(toolKey, null);
      stopOpening();
    },
  });
  const [gettingFor, setGettingFor] = useState<SimpleTool | null>(null);
  const [laters, setLaters] = useState<
    Partial<Record<SimpleTool, { id: string; meta: Parameters<typeof handleModelSelect>[1] }>>
  >({});
  const later = laters[toolKey] ?? null;
  sttFetchStopped.current = () => {
    if (!laters.transcribe) setAsk("transcribe", null);
  };
  const setLater = (next: typeof later) =>
    setLaters((now) => ({ ...now, [toolKey]: next ?? undefined }));
  const pickedModel = useSimpleMode((state) =>
    mode === "transcribe" ? undefined : state.picks[toolKey],
  );
  const openedModel = useSimpleMode((state) => state.models[toolKey]);
  const keptModel = pickedModel ?? openedModel;
  const anyFailure = useSimpleMode((state) => state.failed);
  const openFailure =
    anyFailure && (anyFailure.tool ?? toolKey) === toolKey ? anyFailure : null;
  useEffect(() => {
    // Drop the failed script once. The failure can stay visible while the retry opens.
    if (anyFailure && (anyFailure.tool ?? toolRef.current) === "speak") {
      setAsks((now) => typeof now.speak === "object" ? { ...now, speak: "run" } : now);
    }
  }, [anyFailure]);
  const idle = getting === null;
  useEffect(() => {
    if (idle) setGettingFor(null);
  }, [idle]);
  const gettingTool =
    gettingFor ?? (ttsOpening !== null || ttsDownload !== null ? ttsFor : null);
  const gettingHere =
    gettingTool !== null && gettingTool !== toolKey ? null : getting;
  const fetching = ttsDownload !== null || sttFetch !== null;
  const wasFetching = useRef(false);
  useEffect(() => {
    if (wasFetching.current && !fetching) readStarterSizesAgain();
    wasFetching.current = fetching;
  }, [fetching]);
  const [tried, setTried] = useState(false);
  const [openedOnce, setOpenedOnce] = useState(false);
  const wasOpening = useRef(false);
  useEffect(() => {
    if (wasOpening.current && ttsOpening === null && ttsFor === toolKey) setOpenedOnce(true);
    wasOpening.current = ttsOpening !== null;
  }, [ttsOpening, ttsFor, toolKey]);
  useEffect(() => {
    if (active) setTried(false);
  }, [active]);
  const askForModel = () => {
    setTried(false);
    setOpenedOnce(false);
    if (!inputsThere) return setAsk(toolKey, "choose");
    if (toolKey !== "speak") return setAsk(toolKey, "run");
    const accepted = gettingHere !== null || nextModel !== null || later !== null;
    setAsk("speak", { script: prompt, accepted });
  };
  const takeScript = (script = prompt) => {
    if (waiting && toolKey === "speak" && !speechAsk?.accepted)
      setAsk("speak", { script, accepted: true });
  };
  const pickStarter = (id: string, script = prompt) => {
    takeScript(script);
    if (busy === "loading") {
      setTried(false);
      if (!choosingModel) setAsk(toolKey, "choose");
      return;
    }
    if (inputsThere && (ttsWorkflow === "separate" || ttsWorkflow === "convert")) setAsk(toolKey, "run");
    setGettingFor(toolKey);
    if (mode === "transcribe") useAudioTranscribeStore.setState({ connectionModel: null });
    else if (toolKey === "speak") speakConnection.setModelId(null);
    useSimpleMode.setState({ failed: null });
    beginGetting(
      id,
      Promise.resolve(
        keptModel?.id !== id
          ? pickRecommendedModel(id)
          : keptModel.file
            ? pickModelVariant(id, keptModel.file, true)
            : handleModelSelect(id, {
                source: "hub",
                isLora: false,
                isGguf: false,
                isDownloaded: true,
                loadId: keptModel.loadId ?? undefined,
                audioType: keptModel.audioType ?? undefined,
              }),
      ),
    );
  };
  // biome-ignore lint/correctness/useExhaustiveDependencies: another tool asks for its own model
  useEffect(() => {
    const how = arriving.current;
    arriving.current = null;
    setTried(false);
    setOpenedOnce(false);
    if (how) setAsk(toolKey, how);
  }, [toolKey, arrivals]);
  const musicDraftEdit = useAudioMusicStore((state) => state.edit);
  const changesSong =
    ttsWorkflow === "music" && music.rule?.id === "edit" && musicDraftEdit.source !== null;
  const speaksSaved = openTools.includes("speak") && openTools.includes("clone");
  const [voiceToUse, setVoiceToUse] = useState<SpeakVoiceValue | null>(null);
  const needsCopy =
    toolKey === "speak" && connection === null && voiceToUse?.source === "saved" && !speaksSaved;
  const wantsSinging =
    toolKey === "music" && !changesSong && prompt.trim() !== "";
  const openFits =
    pageModelLoaded &&
    !needsCopy &&
    !(wantsSinging && music.rule?.id === "song" && music.rule.lyrics === "unused") &&
    (changesSong
      ? music.changesThis
      : (connection !== null && job === null) || openTools.includes(toolKey));
  const copiesVoices = (id: string) => speaksInCopiedVoices({ id }, audioCatalog.byId);
  const suits = (id: string) =>
    (toolsOf({ id }, audioCatalog.byId)?.includes(toolKey) ?? job === null) &&
    (!needsCopy || copiesVoices(id)) &&
    (!wantsSinging || singsLyrics(id, audioCatalog.byId)) &&
    (!changesSong || nameChanges(id, musicDraftEdit));
  const starters = job
    ? JOB_STARTERS[job]
    : STARTERS[pageWorkflow].filter(({ id }) => suits(id));
  const usual = mode === "transcribe"
    ? sttHere && !transcribeConnection
      ? transcribeRepo
      : (downloadedSttArtifacts[0]?.repoId ?? null)
    : keptModel && suits(keptModel.id)
      ? keptModel.id
      : lastPageModel && suits(lastPageModel)
        ? lastPageModel
        : (pageModels(toolKey, MODELS, pagePrefs).find(
            ({ id }) =>
              modelInventory.availableSet.has(id.toLowerCase()) &&
              audioCatalog.byId.get(catalogKey(id))?.downloaded_tools?.includes(toolKey) !== false &&
              suits(id),
          ) ??
          audioCatalog.rows.find(
            ({ id, downloaded_tools: here }) => here?.includes(toolKey) && suits(id),
          ))?.id ?? null;
  const candidates: readonly Starter[] = [
    ...(usual && !starters.some(({ id }) => id.toLowerCase() === usual.toLowerCase())
      ? [{ id: usual, title: "", name: modelLabel(usual) ?? usual }]
      : []),
    ...starters.filter(({ id }) => id.toLowerCase() === usual?.toLowerCase()),
    ...starters.filter(({ id }) => id.toLowerCase() !== usual?.toLowerCase()),
  ];
  const keptApart =
    mode === "speak" &&
    connection === null &&
    openFits &&
    keptModel !== undefined &&
    suits(keptModel.id) &&
    !(openedOnce && !pickedModel) &&
    !(
      !pickedModel &&
      toolKey === "speak" &&
      (voiceToUse ?? (toolValues["speak-voice"] as SpeakVoiceValue | undefined))
        ?.source === "saved" &&
      !copiesVoices(keptModel.id)
    ) &&
    ![keptModel.id, keptModel.as, keptModel.loadId].some(
      (name) => name && name.toLowerCase() === status?.active_model?.toLowerCase(),
    );
  const starterSizes = useStarterSizes(
    candidates,
    toolKey,
    active && status !== null && (mode === "transcribe" ? !sttHere : !openFits || keptApart),
  );
  const ahead = mode === "transcribe" ? 0 : queued.length;
  const isHere = (id: string) =>
    mode === "transcribe"
      ? downloadedSttArtifacts.some(({ repoId }) => repoId.toLowerCase() === id.toLowerCase())
      : starterSizes(id)?.here === true ||
        (keptModel?.id === id &&
          keptModel.file === null &&
          (modelInventory.availableSet.has(id.toLowerCase()) ||
            trainedTtsModels.some((model) => model.id === id)));
  const nextModel = ttsNext !== null && suits(ttsNext) ? ttsNext : null;
  const modelFits =
    openFits &&
    gettingHere === null &&
    nextModel === null &&
    later === null &&
    !(keptApart && keptModel && (pickedModel !== undefined || isHere(keptModel.id)));
  const modelThere = mode === "transcribe" ? sttHere : modelFits;
  useEffect(() => {
    if (modelThere && asks[toolKey] === "choose") setAsk(toolKey, null);
  }, [modelThere, asks, toolKey, setAsk]);
  const easy =
    candidates.find(({ id }) => id.toLowerCase() === pickedModel?.id.toLowerCase()) ??
    candidates.find(({ id }) => isHere(id)) ??
    candidates.find(({ id }) => id === keptModel?.id) ??
    starters[0] ??
    STARTERS[pageWorkflow][0];
  const easyHere = isHere(easy.id);
  const opensItself =
    choosingModel && !modelThere && easyHere &&
    (usual === null || starterSizeKnown(usual)) && getting === null && busy === null &&
    ttsNext === null && later === null && openFailure === null && sttFetch === null &&
    ahead === 0;
  // biome-ignore lint/correctness/useExhaustiveDependencies: once a request
  useEffect(() => {
    if (!opensItself || tried) return;
    setTried(true);
    pickStarter(easy.id, speechAsk?.script);
  }, [opensItself, tried, easy.id, speechAsk?.script]);
  const generateBlocker: GenerateBlocker | null =
    busy === "loading"
      ? { reason: "Waiting for the model to finish loading." }
      : busy !== null && busy !== "generating"
        ? null
        : connection
          ? prompt.trim()
            ? null
            : { reason: "Type the text to speak." }
        : !pageModelLoaded
          ? { reason: "Choose a model first." }
            : job === "design"
              ? null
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
  const failedHere = failedTool === null || failedTool === toolKey;
  const generateFailure: GenerateBlocker | null = pageGenerationError && failedHere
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
    ? { reason: "Downloading what the times for subtitles need…" }
    : busy === "loading"
      ? { reason: "Waiting for the model to finish loading." }
      : busy !== null
        ? null
        : !transcribeRepo && !transcribeConnection
          ? { reason: "Choose a model first." }
          : !transcribeSource
            ? transcribeSourceStatus.phase === "recording"
              ? { reason: "Stop recording to transcribe it." }
              : transcribeSourceStatus.phase === "uploading"
                ? { reason: "Wait for the upload to finish." }
                : transcribeSourceStatus.phase === "error"
                  ? { reason: transcribeSourceStatus.message }
                  : { reason: "Add a recording first." }
            : transcribeSourceExpired
              ? { reason: "That recording is no longer kept here. Add it again." }
              : transcribeSourceStatus.phase === "error" && transcribeSourceStatus.gone
                ? { reason: transcribeSourceStatus.message }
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
      // The download can outlast the click: run only if Transcribe shows the same audio and model.
      if (
        modeRef.current !== "transcribe" ||
        useAudioTranscribeStore.getState().source?.id !== source.id ||
        transcribeTargetRef.current !== target
      )
        return;
      // A run would be refused while a model loads or another task runs: say so instead of dropping it.
      if (!activeRef.current || busyRef.current !== null) {
        toast.info("Times for subtitles are ready", {
          description: activeRef.current
            ? "Press Transcribe again once the current task finishes."
            : "Open Audio and press Transcribe again.",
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

  const runElsewhere =
    busy === "generating" &&
    running !== null &&
    running.tool !== toolKey;
  const busyHere = runElsewhere ? null : busy;
  const busyIsOpening = busy !== null && busy !== "generating";
  const canGenerate =
    mode === "speak" &&
    busy === null &&
    !generationPresentation &&
    pageModelLoaded &&
    modelFits &&
    generateBlocker === null;
  const shortcutLabel = isMac ? "⌘ Enter" : "Ctrl+Enter";
  const pageRootRef = useRef<HTMLDivElement | null>(null);
  const generateShortcut = useRef<() => void>(() => {});
  const handleDesign = useDesignGeneration({
    status,
    runGeneration,
    advancedOptionSpecs,
    audioOptionValues,
    setGenerationError,
  });
  const handlePageGenerate =
    job === "design" ? handleDesign :
    ttsWorkflow === "separate" ? separate.handleGenerate :
    ttsWorkflow === "clone" ? clone.handleGenerate :
    ttsWorkflow === "edit" ? edit.handleGenerate :
    ttsWorkflow === "convert" ? convert.handleGenerate : handleGenerate;
  const convertsToOwn = convert.caps?.target === "builtin";
  const designed = useSimpleMode((state) => state.voice);
  const inputsThere =
    job === "design"
      ? designed.trim() !== ""
      : {
          speak: prompt.trim() !== "",
          music:
            job === "sounds" || music.rule?.id === "sfx"
              ? music.sfx.prompt.trim() !== ""
              : music.rule?.id === "edit"
                ? musicDraftEdit.source !== null &&
                  musicDraftEdit.prompt.trim() !== "" &&
                  (musicDraftEdit.ranges.length > 0 || !editUsesRanges(musicDraftEdit.action))
                : `${prompt}${audioInstructions}`.trim() !== "",
          clone: clone.reference !== null && clone.text.trim() !== "",
          edit: edit.inputsReady,
          convert: convert.source !== null && (convertsToOwn || convert.target !== null),
          separate: separate.blocker === null,
        }[ttsWorkflow];
  const press = () => {
    if (voicesOpen || !inputsThere || openFailure) return;
    if (!modelFits || busyIsOpening) return askForModel();
    if (generateBlocker === null) void handlePageGenerate();
  };
  const pressTranscribe = () => {
    if (sttHere && busy === null) return handleTranscribe();
    setTried(false);
    setAsk("transcribe", "run");
  };
  generateShortcut.current = () => {
    if (storyOpen || useCreateView.getState().dictating) return;
    if (mode === "transcribe") {
      if (transcribeSource && (!sttHere || busy === "generating")) pressTranscribe();
      else if (canTranscribe) handleTranscribe();
    } else press();
  };
  const wasReadied = useRef(new Set<SimpleTool>());
  useEffect(() => {
    if (!waiting) wasReadied.current.delete(toolKey);
    else if (busy !== null || getting !== null || queued.length > 0) wasReadied.current.add(toolKey);
  }, [toolKey, waiting, busy, getting, queued.length]);
  useEffect(() => {
    if (!waiting) return;
    if (mode === "transcribe") {
      if (!transcribeSource) return setAsk("transcribe", null);
      if (!active || openFailure || later || !sttHere || !canTranscribe) return;
      setAsk("transcribe", null);
      return handleTranscribe();
    }
    if (!inputsThere) return setAsk(toolKey, null);
    if (openFailure) return;
    if (voiceToUse && toolKey === "speak") return;
    const joinsQueue = toolKey === "speak" && busy === "generating" && modelFits && generateBlocker === null;
    if (!canGenerate && !joinsQueue) {
      // Not `busy`: Clone may have begun to transcribe in this update.
      if (modelFits && busyRef.current === null && generateBlocker) setAsk(toolKey, null);
      return;
    }
    setAsk(toolKey, null);
    if (wasReadied.current.has(toolKey)) void handlePageGenerate();
  }, [active, toolKey, waiting, canGenerate, inputsThere, mode, transcribeSource, sttHere, canTranscribe, voiceToUse, modelFits, busy, generateBlocker, openFailure, later]);
  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== "Enter" ||
        !(event.metaKey || event.ctrlKey) ||
        isImeKey(event) ||
        !(event.target instanceof Node) ||
        !pageRootRef.current?.contains(event.target)
      )
        return;
      event.preventDefault();
      if (!event.repeat) generateShortcut.current();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [active]);
  const selectorRowFilter = useCallback(
    (row: PageModelRow) => rowOnPage(toolKey, row, pagePrefs),
    [toolKey, pagePrefs],
  );
  const selectorModels = pageModels(toolKey, MODELS, pagePrefs);
  const [pickerQuery, setPickerQuery] = useState<string | null>(null);
  const audioSearch = useAudioSearch(active && selectorOpen ? pickerQuery : null);
  const selectorMoreModels = useMemo(() => {
    const listed = catalogMoreRows(audioCatalog.rows, audioCatalog.runtimeSpecs);
    const ids = new Set(audioCatalog.rows.map(({ id }) => catalogKey(id)));
    const found = audioSearch.rows.filter(({ id }) => !ids.has(catalogKey(id)));
    return {
      label: "More models",
      models: [
        ...pageModels(toolKey, listed.map(catalogModelOption), pagePrefs),
        ...pageModels(toolKey, found.map(searchModelOption), pagePrefs),
      ],
      onSearch: setPickerQuery,
      searching: audioSearch.searching,
      error: audioSearch.error,
      onRetry: () => {
        if (pickerQuery !== null) searchAudioAgain(pickerQuery);
      },
    };
  }, [
    audioCatalog.rows,
    audioCatalog.runtimeSpecs,
    audioSearch.rows,
    audioSearch.searching,
    audioSearch.error,
    pickerQuery,
    toolKey,
    pagePrefs,
  ]);
  const resolveDownloadFootprint = useCallback<ModelDownloadFootprintResolver>(async (repoId, meta) => {
    if (meta.isGguf) return null;
    const plan = await getAudioDownloadPlan(repoId, hfApiToken(getHfToken()));
    if (!plan.required_bytes) return null;
    return {
      requiredBytes: plan.required_bytes,
      checkpointBytes: plan.checkpoint_bytes ?? 0,
      downloadBytes: plan.total_bytes,
    };
  }, []);
  const setSpeakConnectionId = speakConnection.setModelId;
  const selectModel = useCallback(
    (id: string, meta: Parameters<typeof handleModelSelect>[1]) => {
      if (meta.source === "external") {
        if (modeRef.current === "transcribe") {
          useAudioTranscribeStore.setState({ connectionModel: id });
        } else {
          invalidatePendingTtsSelection();
          setVoiceToUse(null);
          setSpeakConnectionId(id);
        }
        return;
      }
      if (modeRef.current === "speak") setSpeakConnectionId(null);
      useSimpleMode.setState({ failed: null });
      return handleModelSelect(id, meta);
    },
    [
      handleModelSelect,
      invalidatePendingTtsSelection,
      setSpeakConnectionId,
    ],
  );
  const sttOnDeviceModels = downloadedSttArtifacts.map((artifact) => {
    const catalogModel = MODELS.find(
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


  // Options belong to the loaded model; when it can't run this page (a music model on Text to speech), they're not shown.
  const pageAudioOptionSpecs = pageModelLoaded ? audioOptionSpecs : [];
  // A ready model's line only repeats the title and the picker ("Text-to-speech · GGUF"), so it shows only when it has news.

  const openTraining = () => {
    if (!workflowTab.createTrain) {
      toast.info(
        `Training isn't available for ${workflowTab.label} yet. Unsloth trains text-to-speech and speech-to-text models on the Train page.`,
      );
      return;
    }
    toast.info(
      "Audio models are trained on the Train page. Pick a speech or transcription model there, and a dataset to match.",
      { duration: 8000 },
    );
    void navigateSelf({ to: "/studio" });
  };
  const editing = useAudioEditStore((s) => s.source !== null);
  const stageShown = pageWorkflow === "transcribe";
  const storedToolValues = useAudioCloneStore((s) => s.toolValues);
  const cloneText = useAudioCloneStore((s) => s.text);
  const setCloneText = useAudioCloneStore((s) => s.setText);
  const described = ttsWorkflow === "music";
  const musicDraft =
    job === "sounds"
      ? "sfx"
      : described && (music.rule?.id === "sfx" || music.rule?.id === "edit")
        ? music.rule.id
        : null;
  const [ideasPrompt, setIdeasPrompt] = musicDraft
    ? ([music[musicDraft].prompt, (text: string) => useAudioMusicStore.getState().patchDraft(musicDraft, { prompt: text })] as const)
    : described
      ? ([audioInstructions, (text: string) => setAudioInstructions(text, "music")] as const)
      : ttsWorkflow === "clone"
        ? ([cloneText, setCloneText] as const)
        : ([prompt, setPrompt] as const);
  const songWords = useLyrics({ rule: music.rule, lyrics: prompt, onLyrics: setPrompt });
  useOverPictures(active);
  const takeOpenModel = useRef(() => {});
  takeOpenModel.current = () => {
    const open = status?.active_model;
    if (!open || busy === "loading") return;
    const tool = toolRef.current;
    if (tool === "speak") setSpeakConnectionId(null);
    const { models, setModel } = useSimpleMode.getState();
    const known = Object.values(models).find((model) => model?.as === open || model?.id === open);
    setModel(tool, {
      ...(known ?? { id: speakLoaded.id ?? open, file: status.gguf_variant ?? null }),
      as: open,
    });
    setPick(tool, null);
    keepOpenModel();
    if (getting && (gettingTool === null || gettingTool === tool)) dropGetting();
  };
  const isOpen = (id: string, { ggufVariant }: Parameters<typeof selectModel>[1]) =>
    mode === "speak" &&
    ttsLoaded &&
    speakLoaded.id?.toLowerCase() === id.toLowerCase() &&
    (!ggufVariant || ggufVariant.toLowerCase() === speakLoaded.variant?.toLowerCase());
  const openPicked = (id: string, meta: Parameters<typeof selectModel>[1]) => {
    setLater(null);
    if (isOpen(id, meta)) {
      setSpeakConnectionId(null);
      useSimpleMode.setState({ failed: null });
      return takeOpenModel.current();
    }
    setTried(true);
    setGettingFor(toolKey);
    beginGetting(id, Promise.resolve(selectModel(id, meta)));
  };
  const pickSimple = (id: string, meta: Parameters<typeof selectModel>[1]) => {
    setFailedTool("");
    takeScript();
    const opening = busy === "loading" && stopOpening();
    if (meta.source === "external") {
      setLater(null);
      if (mode === "speak") {
        setPick(toolKey, null);
        keepOpenModel();
        dropGetting();
      }
      return void selectModel(id, meta);
    }
    if (mode === "transcribe" && sttFetch !== null && sttFetch.repoId !== id) {
      stopSttFetch();
      if (!isHere(id)) return setLater({ id, meta });
    }
    const name = pickLabel(audioModelLabel(id));
    if (
      toolKey === "speak" &&
      (voiceToUse ?? speakVoice)?.source === "saved" &&
      !copiesVoices(id)
    ) {
      setVoiceToUse(null);
      toast.info(`${name} cannot copy a voice, so it speaks in its own.`);
    }
    if (wantsSinging && !singsLyrics(id, audioCatalog.byId)) {
      const lyrics = prompt;
      songWords.toggle();
      toast.info(`${name} does not sing, so the lyrics are put away.`, {
        action: { label: "Bring them back", onClick: () => setPrompt(lyrics, "music") },
      });
    }
    const taken = busy !== null && (busy !== "generating" || mode === "transcribe");
    if (opening || taken) setLater({ id, meta });
    else openPicked(id, meta);
  };
  const laterTurn = useRef<() => void>(() => {});
  laterTurn.current = () => later && openPicked(later.id, later.meta);
  useEffect(() => {
    if (later && busy === null && (mode !== "transcribe" || sttFetch === null)) laterTurn.current();
  }, [later, busy, mode, sttFetch]);
  const throughConnection =
    mode === "transcribe" ? Boolean(transcribeConnection) : connection !== null && toolKey === "speak" && !voicesOpen;
  const simpleModel =
    mode === "transcribe"
      ? (transcribeConnection?.id ?? later?.id ?? sttFetch?.repoId ?? (sttHere ? transcribeRepo : null))
      : throughConnection
        ? speakConnection.modelId
        : (later?.id ??
          nextModel ??
          (gettingHere && (gettingHere.id ?? ttsOpening)) ??
          (modelFits
            ? (status?.active_model ?? null)
            : easyHere || easy.id === pickedModel?.id
              ? easy.id
              : usual && !starterSizeKnown(usual)
                ? usual
                : null));
  const modelOpen =
    mode === "transcribe" ? sttReady : modelFits && gettingHere === null;
  const modelSelector = (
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
          : ttsWorkflow === "speak" && job === null && !voicesOpen && storyOpen === null
            ? speakConnection.models
            : undefined
      }
      rowFilter={selectorRowFilter}
      moreModels={selectorMoreModels}
      resolveDownloadFootprint={resolveDownloadFootprint}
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
      loaded={modelOpen}
      value={simpleModel ?? ""}
      onValueChange={pickSimple}
      onEject={
        !connection &&
        audioEjectAvailable({
          mode,
          busy,
          hasValue: Boolean(simpleModel && (mode === "transcribe" || modelFits)),
          showLastPageModel,
          sttReady,
        })
          ? handleEject
          : undefined
      }
      variant="ghost"
      className={cn(
        COMPOSER_MODEL,
        "[&_.font-heading.text-ui-16]:font-sans! [&_.font-heading.text-ui-16]:text-ui-14! @max-[19rem]/composer:[&_.font-heading.text-ui-16]:text-ui-13! @max-[17rem]/composer:[&>span[data-empty]]:hidden [&_svg]:size-4!",
        modelOpen && "[&>span[data-empty]]:hidden",
      )}
      rowNote={(id) => starters.find((one) => one.id.toLowerCase() === id.toLowerCase())?.title}
      leadIds={starters.map(({ id }) => id)}
      triggerLabel={
        throughConnection
          ? undefined
          : simpleModel
            ? pickLabel(audioModelLabel(simpleModel))
            : "Select model"
      }
      align="end"
      task={HUB_TASKS_BY_MODE[mode]}
      audioTool={toolKey}
      catalog={AUDIO_CATALOG}
      cpuLoad={audioDevice === "cpu"}
      communityModelPolicy="search-only"
      hubCapability="audio"
      placeholder="Select model"
      open={active && selectorOpen}
      onOpenChange={(o) => setSelectorOpen(active && o)}
    />
  );
  useEffect(() => {
    if (active && !useAudioVoicesStore.getState().loaded)
      void useAudioVoicesStore.getState().refresh();
  }, [active]);
  const voiceOption = toolContext.voiceOption ?? null;
  restoreRecipe.current = (clip, withScript = false) => {
    const recipe = clipRecipe(clip, voiceOption);
    if (!recipe) {
      if (withScript) writeInCreate(clip.prompt, prompt);
      return;
    }
    if (withScript) {
      const voiceKey = (value?: SpeakVoiceValue) =>
        value?.source === "saved"
          ? value.voiceId
            ? `saved:${value.voiceId}`
            : null
          : (value?.builtin ?? null);
      const had = voiceKey(toolValues["speak-voice"] as SpeakVoiceValue | undefined);
      const next = voiceKey(recipe.voice);
      const panels =
        status?.audio_family === "supertonic"
          ? ([
              ["speak-voice", recipe.voice],
              ["supertonic-language", recipe.language],
            ] as const)
          : ([["speak-voice", recipe.voice]] as const);
      replaceText(
        {
          before: prompt,
          text: clip.prompt,
          put: (words) => setPrompt(words, "speak"),
          lostVoice: had !== null && had !== "" && had !== next,
          onUndo: () => {
            const store = useAudioCloneStore.getState();
            for (const [panel, used] of panels) {
              const key = toolValueKey(clip.model, "speak", panel);
              if (store.toolValues[key] === used) store.setToolValue(key, toolValues[panel]);
            }
            setAudioLanguage((now) => (now === recipe.language ? audioLanguage : now));
          },
        },
        {
          before: audioInstructions,
          text: recipe.instructions,
          put: (words) => setAudioInstructions(words, "speak"),
        },
      );
    } else setAudioInstructions(recipe.instructions, "speak");
    for (const { name } of advancedOptionSpecs)
      if (name !== "seed") handleAudioOptionChange(name, recipe.options[name]);
    handleToolValueChange("speak-voice", recipe.voice);
    setAudioLanguage(recipe.language);
    if (status?.audio_family === "supertonic") handleToolValueChange("supertonic-language", recipe.language);
    handleTemperatureChange(recipe.temperature);
  };
  const audioFamily = status?.audio_family;
  const readyVoices = useMemo(() => {
    const spec = audioOptionSpecs.find(({ name }) => name === voiceOption);
    return pageModelLoaded || ttsLoaded
      ? (spec?.values ?? []).map((id) =>
          readyMade(String(id), optionVoiceLabel(spec, String(id), audioFamily)),
        )
      : [];
  }, [audioOptionSpecs, voiceOption, pageModelLoaded, ttsLoaded, audioFamily]);
  useEffect(() => {
    if (!voiceToUse || ttsWorkflow !== "speak" || needsCopy) return;
    if (voiceToUse.source === "saved" && !modelFits) return;
    setVoiceToUse(null);
    handleToolValueChange("speak-voice", voiceToUse);
  }, [voiceToUse, ttsWorkflow, needsCopy, modelFits, handleToolValueChange]);
  const pickSavedVoice = (voice: { id: string; name: string } & Partial<AudioVoice>) => {
    if (!transitionWorkflow("speak")) return;
    setSpeakConnectionId(null);
    setVoiceToUse({ source: "saved", voiceId: voice.id, builtin: null });
    focusText("speak");
  };
  sayMoreAs.current = pickSavedVoice;
  const pickVoice = (voice: VoiceCard) => {
    setVoicesOpen(false);
    if (voice.saved) return pickSavedVoice(voice.saved);
    if (!transitionWorkflow("speak")) return;
    setSpeakConnectionId(null);
    takeScript();
    takeOpenModel.current();
    setVoiceToUse({ source: "builtin", voiceId: null, builtin: voice.option });
    focusText("speak");
  };
  // A story covers the box, which would write the whole text into its hidden field at every letter.
  const [covered, setCovered] = useState<string | null>(null);
  if ((storyOpen === null) !== (covered === null)) setCovered(storyOpen === null ? null : prompt);
  const boxText = storyOpen !== null && covered !== null ? covered : prompt;
  const spokenIn = useMemo(() => languageOf(boxText), [boxText]);
  const speakVoice = toolValues["speak-voice"] as SpeakVoiceValue | undefined;
  const nowVoice = readyVoices.find(({ option }) => option === speakVoice?.builtin);
  const speaks = (voice: VoiceCard, language: string) =>
    voice.tags.some((tag) => tag.includes(language));
  const savedVoices = useAudioVoicesStore();
  const pickIsGone =
    speakVoice?.source === "saved" && voiceIsGone(savedVoices, speakVoice.voiceId);
  useEffect(() => {
    if (pickIsGone)
      handleToolValueChange("speak-voice", { source: "builtin", voiceId: null, builtin: null });
  }, [pickIsGone, handleToolValueChange]);
  const voiceForText =
    modelFits && spokenIn && speakVoice?.source !== "saved" && !(nowVoice ? speaks(nowVoice, spokenIn) : spokenIn === "English")
      ? (readyVoices.find((voice) => speaks(voice, spokenIn)) ?? null)
      : null;
  const dialogueWay = useMemo(
    () => (ttsWorkflow === "speak" ? storyWayFor(boxText) : null),
    [ttsWorkflow, boxText],
  );
  const greetStory = useCallback(
    (id: string) => {
      void refreshGallery();
      void greetNewClip(id, () => activeRef.current);
    },
    [refreshGallery],
  );
  const openStory = useCallback(
    (way: StoryWay) => {
      if (transitionWorkflow("speak")) setStoryOpen(way);
    },
    [transitionWorkflow],
  );
  useStoryNews(active && storyOpen !== null, openStory);
  const storyHost = {
    model: pageModelLoaded ? (status?.active_model ?? null) : null,
    voiceOption,
    clones: status?.audio_workflows?.includes("clone") === true,
    ready: readyVoices,
    busy: busy !== null,
    onGetVoices: () =>
      pageModelLoaded ? setSelectorOpen(true) : pickStarter(easy.id),
  };
  const readyMadeSizes = useStarterSizes([READY_MADE], "speak", active && voicesOpen);
  const voicesHost = {
    model: status?.active_model ?? null,
    voiceOption,
    clones: status?.audio_workflows?.includes("clone") === true,
    ready: readyVoices,
    onUse: pickVoice,
    onGetReadyMade: () => pickStarter(READY_MADE.id),
    readyMade: readyMadeSizes(READY_MADE.id),
    clips,
  };
  const pageTool: PageTool = voicesOpen ? VOICES : toolKey;
  const favoritesOpen = useCreateView((state) => state.favorites);
  const wallOpen = useOnlyFavorites();
  useLeaveFavorites(active);
  const railPane = useToolRailPane();
  const takeExample = useExampleElsewhere();
  const listless = voicesOpen || toolKey === "transcribe";
  // biome-ignore lint/correctness/useExhaustiveDependencies: asked once, not at every drawing
  useEffect(() => {
    if (!(favoritesOpen && !wallOpen && listless)) return;
    if (transitionWorkflow("speak")) setVoicesOpen(false);
  }, [favoritesOpen, wallOpen, listless]);
  const simpleTools: CreateTool[] = SIMPLE_TOOLS.map((tool) => ({
    ...tool,
    busy:
      busy === "generating" &&
      running !== null &&
      tabOf(running.tool as SimpleTool) === tool.id &&
      tabOf(pageTool) !== tool.id,
  }));
  const openPage = (
    next: AudioWorkflowId,
    nextJob: SimpleJob | null = null,
    { voices = false, story = null }: { voices?: boolean; story?: StoryWay | null } = {},
  ) => {
    const from = storyOpen === null && !voicesOpen ? toolRef.current : storyReturnRef.current;
    if (!transitionWorkflow(next, nextJob)) return false;
    useCreateView.getState().setFavorites(false);
    storyReturnRef.current = story && from;
    setVoicesOpen(voices);
    setStoryOpen(story);
    setViewing(null);
    return true;
  };
  const openTool = (id: string) => {
    if (id === VOICES) {
      openPage("speak", null, { voices: true });
      return;
    }
    const nextJob = isJob(id) ? id : null;
    const next = nextJob ? JOB_WORKFLOW[nextJob] : (id as AudioWorkflowId);
    if (openPage(next, nextJob) && next === "music")
      useAudioMusicStore.getState().setMode(id === "sounds" ? "sfx" : "song");
  };
  const closeStory = () => {
    if (storyOpen === null) return;
    const back = storyReturnRef.current;
    storyReturnRef.current = null;
    setStoryOpen(null);
    if (back === "clone") openTool("clone");
  };
  const changingSong = pageTool === "music" && music.rule?.id === "edit";
  const activeIntent: AudioIntentId = storyOpen ?? (changingSong ? "remix" : pageTool);
  const openIntent = (id: AudioIntentId) => {
    if (id === "story" || id === "podcast") openPage("speak", null, { story: id });
    else if (id !== "remix") openTool(id);
    else if (openPage("music")) useAudioMusicStore.getState().setMode("edit");
  };
  const tools = {
    label: "Tools",
    page: "/audio" as const,
    apart: {
      ...TRAIN_TOOL,
      // The rest cannot be trained on any install, and openTraining says so.
      blocked: workflowTab.createTrain ? trainBlocked : undefined,
      needsPyTorch: trainNeedsPyTorch,
      unchecked: workflowTab.createTrain && trainUnchecked,
      onOpen: openTraining,
    },
    value: wallOpen ? "" : tabOf(activeIntent),
    workflow: activeIntent,
    making: busy === "generating",
    onPick: (id: string) => {
      const pillar = id as AudioPillarId;
      if (!voicesOpen && storyOpen === null) keepSide(toolKey);
      const sides = PILLAR_SIDES[pillar];
      const kept = useSimpleMode.getState().sides[pillar];
      const fresh = !kept || !sides?.includes(kept) || (pillar === "speak" && storyOpen !== null);
      openTool(fresh ? (sides?.[0] ?? pillar) : kept);
    },
    tools: simpleTools,
  };
  const intentStrip = (
    <IntentStrip
      value={activeIntent}
      label={`${SIMPLE_TOOLS.find(({ id }) => id === tabOf(activeIntent))?.label ?? "Audio"} modes`}
      onPick={openIntent}
    />
  );
  const nameOf = (title: string) => clipTitle(title, isLyrics(title));

  const pictures = usePictures(active, "audio");
  const simpleItems = useMemo(() => pictures.map(({ item }) => item), [pictures]);
  const refreshLibrary = useLibraryStore((state) => state.refresh);
  useEffect(() => {
    if (!active) return;
    void refreshLibrary();
    return subscribeGalleryChanged("audio", () => void refreshLibrary());
  }, [active, refreshLibrary]);

  const easySize = starterSizes(easy.id);
  const sttGetting: GettingReady | null = sttFetch && {
    id: sttFetch.repoId,
    since: sttFetch.since,
    opening: false,
    downloading: true,
    line: "Looking it up",
    onStop: () => {
      setAsk("transcribe", null);
      stopSttFetch();
    },
  };
  const clipFirst = busy === "generating" || ahead > 0;
  const otherFirst = mode !== "transcribe" && getting !== null && gettingHere === null;
  const looksForOne =
    choosingModel && !modelThere && gettingHere === null &&
    openFailure === null &&
    (otherFirst ||
      (mode === "transcribe" && clipFirst) ||
      (easyHere
        ? clipFirst || !tried
        : !candidates.every(({ id }) => starterSizeKnown(id))));
  const waitsForClip = waiting && modelThere && mode === "transcribe" && busy === "generating";
  const waitsForOther = waiting && modelThere && otherFirst;
  const itsTurn = later?.id ?? nextModel;
  const failure =
    gettingHere === null && itsTurn === null ? openFailure : null;
  const pickedVoice = voiceToUse
    ? voiceToUse.source === "saved"
      ? savedVoices.voices.find(({ id }) => id === voiceToUse.voiceId)
      : null
    : null;
  const frame: BoxFrame = {
    picker: storyOpen ? null : (
      <span
        className="flex min-w-0"
        title={simpleModel && !throughConnection ? pickLabel(audioModelLabel(simpleModel)) : undefined}
      >
        {modelSelector}
      </span>
    ),
    onPicker: () => setSelectorOpen(true),
    asked: failure
      ? {
          here: true,
          bytes: null,
          name: modelLabel(failure.id) ?? failure.id,
          why: failure.reason,
          action: failure.action,
        }
      : choosingModel && !modelThere && !looksForOne && itsTurn === null
        ? {
            here: easyHere,
            action: null,
            bytes: easySize && !easySize.here ? sizeText(easySize.bytes) : null,
            name: modelLabel(easy.id) ?? easy.name,
            why: needsCopy
              ? `${pickedVoice?.name ?? "This voice"} needs a model that copies voices`
              : wantsSinging
                ? "Lyrics need a model that sings"
                : null,
          }
        : null,
    getting:
      (mode === "transcribe" ? sttGetting : null) ??
      (gettingHere && { ...gettingHere, id: gettingHere.id ?? ttsOpening ?? simpleModel }) ??
      (itsTurn !== null
        ? {
            id: null,
            since: 0,
            opening: false,
            downloading: false,
            line: `${modelLabel(itsTurn)} opens ${busy === "generating" ? "after this clip" : busy === "transcribing" ? "once this is written down" : "next"}`,
            onStop: () => {
              setLater(null);
              setAsk(toolKey, null);
              setPick(toolKey, null);
              invalidatePendingTtsSelection();
            },
          }
        : null) ??
      (looksForOne || waitsForClip || waitsForOther
        ? {
            id: null,
            since: 0,
            opening: false,
            downloading: false,
            line: otherFirst
              ? busy === "loading"
                ? "Waiting for the other model to open"
                : "Waiting for the other download"
              : clipFirst
                ? "Waiting for the clip being made"
                : "Looking for a model",
            onStop: () => setAsk(toolKey, null),
          }
        : null),
    waits: waiting,
    onGet: () => {
      if (!failure) return pickStarter(easy.id);
      takeScript();
      setGettingFor(toolKey);
      beginGetting(failure.id, Promise.resolve(failure.retry()));
    },
    onNotNow: () => {
      useSimpleMode.setState({ failed: null });
      setAsk(toolKey, null);
    },
  };
  const withTool = (tool: string) =>
    clipGroupOf(tool as SimpleTool) === clipGroupOf(toolKey);
  const makingStatus = (
    (musicStudio && generationPresentation?.canStop ? music.runStatus : null) ??
    (generationPresentation?.canStop && edit.phaseLabel ? `${edit.phaseLabel}` : null) ??
    convert.runningNotice ??
    (running?.workflow === "separate"
      ? separatePresentation(generationPresentation, generationPhase, separate.reloading, separate.goal)?.status
      : generationPhase === "generating"
        ? "Making it"
        : generationPresentation?.status) ??
    "Saving it"
  ).replace(/…$/, "");
  const stopMaking = generationPresentation?.canStop ? handleStopGeneration : null;
  const rowName = (title: string) => nameOf(title.replace(/\.[a-z0-9]{2,4}$/i, ""));
  const simpleWaiting: Waiting[] = [
    ...(running && withTool(running.tool)
      ? [
          {
            id: running.id,
            title: rowName(running.title),
            startedAt: running.startedAt,
            status: makingStatus,
            onStop: stopMaking,
          },
        ]
      : []),
    ...queued
      .filter(({ tool }) => withTool(tool))
      .map(({ id, title }) => ({
        id,
        title: rowName(title),
        startedAt: null,
        status: "Waiting its turn",
        onStop: () => removeQueued(id),
      })),
  ];
  const listener = {
    ready: cloneSttReady,
    arriving: sttArriving,
    onGet: () =>
      requestSttDownload(sttSidecarKeyFor(cloneSttRepo || ANY_LANGUAGE_STT), {
        note: "It writes down what your recording says, on this computer. You only fetch it once.",
      }),
  };
  const [fixingHeard, setFixingHeard] = useState(false);
  const sourceRecording = useSourceRecording((state) => state.on);
  const documentInput = useRef<HTMLInputElement>(null);
  const openDocument = async (file: File | undefined) => {
    if (!file) return;
    try {
      const { text, note } = await readStoryFile(file);
      const before = readLastPrompt(ttsDraftKey("prompt", "speak"));
      setPrompt(text, "speak");
      if (toolRef.current === "speak") {
        storyReturnRef.current = "speak";
        setStoryOpen("story");
      }
      if (before.trim())
        toast(`Opened ${file.name}`, {
          description: note ?? undefined,
          action: { label: "Undo", onClick: () => setPrompt(before, "speak") },
        });
      else if (note) toast(note);
    } catch (error) {
      toast.error(`Could not open ${file.name}`, {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  };
  const speechField = useRef<HTMLTextAreaElement>(null);
  const marks = useMarkMenu({
    family: toolKey === "speak" && modelFits && !connection ? status?.audio_family : null,
    text: prompt,
    setText: setPrompt,
    box: speechField,
  });
  const providerVoices = useConnectionVoices(connection?.providerId ?? "", connection?.model ?? "");
  const nameless =
    connection !== null &&
    providerVoices.length > 0 &&
    (connection.voice === "" ||
      (connection.carried && !providerVoices.some(({ id }) => id === connection.voice)));
  const setProviderVoice = speakConnection.setVoice;
  useEffect(() => {
    if (nameless) setProviderVoice(firstVoice(providerVoices));
  }, [nameless, providerVoices, setProviderVoice]);
  const speechHint = dialogueWay
    ? {
        label: dialogueWay === "podcast" ? "Make a podcast" : "A voice for each",
        title:
          dialogueWay === "podcast"
            ? "Give each speaker their own voice"
            : "Give everyone in it their own voice",
        voice: null,
        run: () => {
          storyReturnRef.current = "speak";
          setStoryOpen(dialogueWay);
        },
      }
    : voiceForText
      ? {
          label: `Use ${voiceForText.name}`,
          title: `Speak it as ${voiceForText.name}, in ${voiceForText.language ?? spokenIn}`,
          voice: voiceForText.name,
          run: () => pickVoice(voiceForText),
        }
      : null;
  const simpleFields = {
    speak: <SpeechBox text={boxText} onText={setPrompt} box={speechField} marks={marks} />,
    clone: (
      <CloneBox
        clone={clone}
        text={cloneText}
        onText={setCloneText}
        listener={listener}
        clips={clips}
        active={active}
      />
    ),
    design: <DesignBox text={designed} onText={useSimpleMode.getState().setVoice} />,
    edit: (
      <EditBox
        edit={edit}
        listener={listener}
        fixing={fixingHeard}
        onFixing={setFixingHeard}
        clips={clips}
        active={active}
      />
    ),
    convert: <ConvertBox convert={convert} listener={listener} clips={clips} active={active} />,
    separate: <SeparateBox separate={separate} clean={false} clips={clips} active={active} />,
    clean: <SeparateBox separate={separate} clean={true} clips={clips} active={active} />,
    music: null,
    sounds: null,
    transcribe: null,
  }[toolKey] ?? (
    <MusicBox
      key={toolKey}
      music={music}
      text={ideasPrompt}
      onText={setIdeasPrompt}
      lyrics={job === "sounds" ? null : songWords}
      clips={clips}
      active={active}
    />
  );
  const voicePanel = audioToolPanelsFor("speak", toolContext).find(({ id }) => id === "speak-voice");
  const voiceValue = voicePanel && panelValue(voicePanel, toolValues, pageAudioOptionSpecs);
  const storedVoice =
    simpleModel === null
      ? null
      : ((storedToolValues[toolValueKey(simpleModel, "speak", "speak-voice")] as
          | SpeakVoiceValue
          | undefined) ?? null);
  const voiceNameOf = (voice: SpeakVoiceValue | null) =>
    voice?.source === "saved"
      ? (savedVoices.voices.find(({ id }) => id === voice.voiceId)?.name ?? null)
      : voice?.builtin
        ? voiceNamed(String(voice.builtin))
        : null;
  const simpleVoice: SimpleVoice | null =
    toolKey !== "speak"
      ? null
      : connection
        ? {
            name: connection.voice || firstVoice(providerVoices),
            list: (
              <ConnectionVoiceFields
                connection={connection}
                setVoice={speakConnection.setVoice}
                setSpeed={speakConnection.setSpeed}
              />
            ),
          }
        : modelFits
          ? voicePanel
            ? {
                name: voicePanel.summary?.(voiceValue, pageAudioOptionSpecs, toolContext) || null,
                list: (
                  <voicePanel.Component
                    value={voiceValue}
                    onChange={(next: unknown) => handleToolValueChange("speak-voice", next)}
                    specs={pageAudioOptionSpecs}
                    disabled={false}
                    ctx={toolContext}
                    core={{ text: prompt }}
                  />
                ),
              }
            : null
          : {
              name: pickedVoice?.name ?? voiceNameOf(voiceToUse ?? storedVoice),
              list: (
                <div className="grid gap-2">
                  <VoiceList
                    speaker={{ model: null, voiceOption: null, clones: true }}
                    ready={[]}
                    picked={(voiceToUse ?? storedVoice)?.voiceId ?? null}
                    disabled={false}
                    onPick={(voice) => {
                      if (voice?.saved)
                        return setVoiceToUse({ source: "saved", voiceId: voice.saved.id, builtin: null });
                      takeScript();
                      setVoiceToUse(null);
                      if (simpleModel)
                        useAudioCloneStore
                          .getState()
                          .setToolValue(toolValueKey(simpleModel, "speak", "speak-voice"), {
                            source: "builtin",
                            voiceId: null,
                            builtin: null,
                          });
                    }}
                  />
                  <p className="max-w-[calc(296px*var(--ui-space-scale,1))] px-2 pb-1 text-pretty text-ui-13 text-muted-foreground">
                    The ready-made voices come with the model.{" "}
                    <button type="button" onClick={() => pickStarter(easy.id)} className={LINK}>
                      {easyHere ? "Show them" : easySize ? `Get it, ${sizeText(easySize.bytes)}` : "Get it"}
                    </button>
                  </p>
                </div>
              ),
            };
  const generationOf = { clone, edit, convert, separate }[ttsWorkflow as "clone"];
  const optionsOf = {
    workflow: ttsWorkflow,
    ctx: generationOf?.toolContext ?? toolContext,
    specs:
      ttsWorkflow === "clone"
        ? clone.advancedOptionSpecs
        : ttsWorkflow === "edit"
          ? edit.advancedOptionSpecs
          : ttsWorkflow === "convert"
            ? convert.advancedOptionSpecs
            : ttsWorkflow === "separate"
              ? separate.audioOptionSpecs
              : advancedOptionSpecs,
    values: audioOptionValues,
  };
  const railSettings = {
    audioDevice,
    busy: busyHere,
    modelBusy: busy !== null,
    status,
    setAudioDeviceState,
    ttsLoaded,
    handleEject,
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
  const aheadModel = simpleModel ?? easy.id;
  const simpleSettings = connection ? (
    <ConnectionRunSettings
      connection={connection}
      style={audioInstructions}
      setStyle={setAudioInstructions}
      setVoice={speakConnection.setVoice}
      setSpeed={speakConnection.setSpeed}
    />
  ) : (
    <>
      {modelFits && job !== "design" && (
        <ToolOptions
          {...optionsOf}
          panelValues={generationOf?.toolValues ?? toolValues}
          onPanel={generationOf?.handleToolValueChange ?? handleToolValueChange}
          core={{ text: prompt, edit: edit.core }}
        >
          {ttsWorkflow === "convert" && <ConvertOptions convert={convert} />}
          {ttsWorkflow === "clone" && <CloneOptions clone={clone} />}
          {described && musicDraft !== "edit" && <MusicOptions music={music} />}
        </ToolOptions>
      )}
      {!modelFits ? (
        <SettingsAhead
          key={aheadModel}
          model={aheadModel}
          name={modelLabel(aheadModel) ?? aheadModel}
          workflow={ttsWorkflow}
          text={prompt}
          style={audioInstructions}
          onStyle={setAudioInstructions}
          described={job === "design"}
          music={music}
          rail={railSettings}
        />
      ) : (
      <RunSettings
        {...railSettings}
        musicGeneration={described && !music.studio}
        samplingControls={
          pageModelLoaded && samplingControls && !musicStudio && ttsWorkflow !== "separate" && job !== "design"
        }
        audioOptionSpecs={pageModelLoaded ? optionsOf.specs : []}
      />
      )}
    </>
  );
  const says = audioInstructions.trim();
  const saysHow =
    toolKey === "speak" &&
    says !== "" &&
    (connection !== null ||
      audioToolPanelsFor("speak", toolContext).some(({ id }) => isInstructionPanel(id)));
  const missing = inputsThere && modelFits && !busyIsOpening ? generateBlocker : null;
  const emptyCard = (picked: AudioSourceSelection | null, status: AudioSourceStatus) =>
    picked === null || sourceLost(status) || status.phase === "recording";
  const convertSourceEmpty = emptyCard(convert.source, convert.sourceStatus);
  const slot =
    toolKey === "clone"
      ? {
          handle: clone.referenceHandle,
          voices: true,
          empty: emptyCard(clone.reference, clone.referenceStatus),
        }
      : toolKey === "convert"
        ? !convertSourceEmpty && !convertsToOwn && emptyCard(convert.target, convert.targetStatus)
          ? { handle: convert.targetHandle, voices: true, empty: true }
          : { handle: convert.sourceHandle, voices: false, empty: convertSourceEmpty }
        : toolKey === "edit"
          ? {
              handle: edit.sourceHandle,
              voices: false,
              empty: emptyCard(edit.source, edit.sourceStatus),
            }
          : toolKey === "separate" || toolKey === "clean"
            ? {
                handle: separate.sourceHandle,
                voices: false,
                empty: emptyCard(separate.source, separate.sourceStatus),
              }
            : changingSong
              ? {
                  handle: music.sourceHandle,
                  voices: false,
                  empty: emptyCard(musicDraftEdit.source, music.sourceStatus),
                }
              : null;
  const genderPick = (className: string) =>
    job === "design" && (
      <GenderPick
        value={leadOf(designed)}
        onChange={(gender) => {
          useSimpleMode.getState().setVoice(withLead(designed, gender));
          focusText("speak");
        }}
        className={className}
      />
    );
  const slotWays = slot && (
    <>
      <AddButton
        label={slot.empty ? "Add a file" : "Use another file"}
        disabled={sourceRecording}
        onClick={() => slot.handle.current?.browse()}
      />
      {slot.empty && !sourceRecording && (
        <PickSound
          clips={clips}
          voices={slot.voices}
          className={BARE.narrow}
          onPick={(next) => slot.handle.current?.pick(next)}
        />
      )}
    </>
  );
  const simpleBox = mode === "speak" && !voicesOpen && (
    <Box
      {...frame}
      run={{
        verb: VERBS[toolKey],
        shortcut: shortcutLabel,
        ready: inputsThere && missing === null,
        why: inputsThere
          ? (missing?.reason ?? null)
          : modelFits
            ? (generateBlocker?.reason ?? null)
            : null,
        onRun: press,
        making: null,
      }}
      error={generateFailure ?? missing}
      note={
        toolKey !== "speak"
          ? described && music.lengthNote && music.rule?.duration
            ? music.rule.duration.self_ending_s
              ? "Ends by itself"
              : `Will be ${formatSeconds(musicDurationFor(music.rule, music[music.rule.id as "song"].durationS) ?? 0)}`
            : null
          : [connection && `goes to ${connection.providerName}`, boxText.trim() && spokenTime(boxText)]
              .filter(Boolean)
              .join(", ")
              .replace(/^./, (first) => first.toUpperCase())
      }
      left={
        toolKey === "speak" ? (
          <>
            <AddButton
              label="Open a document (PDF, EPUB, Word, Markdown, or text)"
              onClick={() => documentInput.current?.click()}
            />
            <input
              ref={documentInput}
              type="file"
              accept={STORY_FILES}
              hidden={true}
              onChange={(event) => {
                void openDocument(event.target.files?.[0]);
                event.target.value = "";
              }}
            />
            {simpleVoice && (
              <VoiceChip
                voice={simpleVoice}
                tight={saysHow || connection !== null}
              />
            )}
            {marks.toggle && <MoodsChip onPress={marks.toggle} />}
            {saysHow && <MannerChip says={says} onClear={() => setAudioInstructions("")} />}
          </>
        ) : described && musicDraft !== "edit" ? (
          <>
            <LengthChip music={music} disabled={false} />
            {job !== "sounds" && <LyricsChip lyrics={songWords} />}
          </>
        ) : slot ? (
          <>
            {slotWays}
            {toolKey === "edit" && edit.source && !(edit.adapter?.delivery && edit.mode === "delivery") && (
              <EditChips
                edit={edit}
                listener={listener}
                fixing={fixingHeard}
                onFixing={setFixingHeard}
              />
            )}
          </>
        ) : (
          genderPick("shrink-0 flex-nowrap @max-[34rem]/composer:hidden") || null
        )
      }
      mic={
        slot?.empty && (
          <RecordButton
            recording={sourceRecording}
            onStart={() => slot.handle.current?.record()}
            onStop={() => slot.handle.current?.stop()}
          />
        )
      }
      dictate={
        ttsWorkflow === "edit"
          ? editing && edit.mode === "words"
          : ttsWorkflow === "clone"
            ? clone.reference !== null
            : changingSong
              ? musicDraftEdit.source !== null
              : SPOKEN.has(ttsWorkflow)
      }
    >
      {toolKey === "speak" && <SpeechHintBanner hint={speechHint} />}
      {genderPick("[&>button]:px-3 @min-[34rem]/composer:hidden")}
      {simpleFields}
    </Box>
  );
  const settingsPanel = (
    <CreatePanel
      kind="audio"
      title="Audio settings"
      empty={storyOpen !== null}
      onApi={
        connection
          ? undefined
          : () =>
              useSettingsDialogStore.getState().openAudioApi({
                workflow: pageWorkflow,
                model: selectorValue
                  ? isAudioCppFolderId(selectorValue)
                    ? selectorValue
                    : publicModelId(selectorValue)
                  : null,
              })
      }
    >
      <div className={CREATE_PANEL_BODY}>
        {mode === "speak" && simpleSettings}
        <div ref={setSettingsSlot} />
        {mode === "speak" && (
          <ListeningSettings spoken={ttsWorkflow === "speak" || ttsWorkflow === "clone"} />
        )}
      </div>
    </CreatePanel>
  );

  const transcribePage = mode === "transcribe" && (
    <TranscribePage
      transcription={transcription}
      busy={busy}
      active={active}
      historyClips={clips}
      sourceHandle={transcribeSourceHandle}
      onSourceStatusChange={setTranscribeSourceStatus}
      switches={transcribeOptions}
      languages={transcribeLanguages}
      repo={transcribeRepo}
      connection={
        transcribeConnection && {
          providerId: transcribeConnection.providerId,
          modelId: transcribeConnection.name,
        }
      }
      modelName={transcribeModelName}
      onPickModel={(id) => void pickRecommendedModel(id)}
      blocker={transcribeBlocker}
      shortcutLabel={shortcutLabel}
      sendHandlersFor={sendTranscriptHandlersFor}
      frame={frame}
      onRun={pressTranscribe}
      note={transcribeConnection && `Goes to ${transcribeConnection.providerName}`}
      ready={
        transcribeSource !== null &&
        !transcribeSourceExpired &&
        (!sttHere || transcribeBlocker === null)
      }
    />
  );
  const story = (
    <StoryStage
      host={{
        ...storyHost,
        picker: modelSelector,
        getting: frame.getting,
        get: `${easyHere ? "Open" : "Get"} ${easy.name}${easySize && !easySize.here ? `, ${sizeText(easySize.bytes)}` : ""}`,
      }}
      way={storyOpen ?? "story"}
      text={prompt}
      intent={intentStrip}
      onText={(next) => setPrompt(next, "speak")}
      onClose={closeStory}
      onMade={greetStory}
    />
  );

  return (
    <AudioPageShownProvider value={active}>
      <AudioClipsProvider value={clips}>
        <div
          {...{ [MEDIA_RAIL_ROOT_ATTR]: "" }}
          style={railRootStyle}
          ref={pageRootRef}
          className="diffusion-surface @container/page relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden pt-[var(--studio-content-top-inset,0px)]"
        >
          {active && <GuidedTour {...tour.tourProps} />}
          <CreateNews kind="audio" active={active} />
          <SaveVoiceDialog
            open={active && savingVoice}
            onOpenChange={setSavingVoice}
            mode="create"
            initial={{
              name: voiceClip?.name ?? "",
              transcript: voiceClip?.transcript ?? "",
              language: "",
              description: voiceClip?.description ?? "",
            }}
            onSubmit={async (details) => {
              if (!voiceClip) return;
              const voice = await useAudioVoicesStore.getState().save({
                source: { clip_id: voiceClip.id },
                name: details.name,
                transcript: details.transcript || null,
                language: details.language || null,
                description: details.description || null,
                tags: withGender([], details.gender ?? null),
              });
              toast.success(`${voice.name} is in your voices`, {
                action: {
                  label: "Use it",
                  onClick: () => {
                    setViewing(null);
                    sayMoreAs.current?.(voice);
                  },
                },
              });
            }}
          />
          <CreateHeader
            kind="audio"
            tools={tools}
            search={!storyOpen}
            searchName={SEARCHES[pageTool]}
            onHome={closeStory}
          >
            <ToolJump active={active} current={activeIntent} onPick={openIntent} />
            {!storyOpen && (
                <WallControls
                  kind="audio"
                  menu={
                    favoritesOpen
                      ? undefined
                      : (className) => <SimpleFilterMenu tool={pageTool} className={className} />
                  }
                />
              )}
          </CreateHeader>
          <SettingsSlot.Provider value={settingsSlot}>
            <div className="relative flex min-h-0 w-full min-w-0 flex-1">
            <div
              className={cn(
                "relative flex min-h-0 min-w-0 flex-1 flex-col",
                railPane,
              )}
            >
              <ToolRail {...tools} menuKey="audioToolMenu" docked={false} dataTour="audio-mode" />
              {active && storyOpen && (
                <div className="mt-(--create-top) flex min-h-0 flex-1 flex-col pl-[var(--rail-end,0px)]">{story}</div>
              )}
              {wallOpen && (
                <div className={cn("flex min-h-0 flex-1 flex-col [--create-dock-height:4rem]", storyOpen && "hidden")}>
                  <MediaWall
                    active={active}
                    kind="audio"
                    pending={NOT_MAKING}
                    examples={IMAGE_EXAMPLES}
                    onExample={takeExample}
                    empty={null}
                  />
                  <WallViewer active={active} kind="audio" />
                </div>
              )}
              <div className={wallOpen || storyOpen ? "hidden" : "contents"}>
              <SimplePage
                active={active}
                tool={pageTool}
                favorite={favoritesOpen}
                tools={
                  <ToolBar
                    {...tools}
                    dataTour="audio-mode"
                    // The rail goes by the page's width, and this bar sits in a narrower container.
                    className="@min-[44rem]/page:tool-rail:hidden low:@min-[36rem]/page:tool-rail:hidden"
                  />
                }
                intent={intentStrip}
                box={
                  voicesOpen ? (
                    <SimpleVoices
                      {...voicesHost}
                      line={voiceLine}
                      onLine={setVoiceLine}
                      getting={frame.getting}
                      picker={frame.picker}
                      onDescribe={() => {
                        if (transitionWorkflow("speak", "design")) setVoicesOpen(false);
                      }}
                    />
                  ) : mode === "transcribe" ? (
                    transcribePage
                  ) : (
                    simpleBox
                  )
                }
                below={
                  pageFallbackClip?.saved === false && mode === "speak" && !voicesOpen ? (
                    <UnsavedClip
                      url={pageFallbackClip.url}
                      prompt={pageFallbackClip.prompt}
                      onDownload={handleDownloadFallbackClip}
                      onDismiss={() => setFallbackClip(null)}
                    />
                  ) : null
                }
                items={simpleItems}
                clips={clips}
                waiting={simpleWaiting}
                page={recordPage}
                steps={rowSteps}
                viewing={viewing}
                onView={setViewing}
                onUse={(text) => {
                  if (job === "design")
                    replaceText({ before: designed, text, put: useSimpleMode.getState().setVoice });
                  else if (ttsWorkflow === "speak") writeInCreate(text, prompt);
                  else replaceText({ before: ideasPrompt, text, put: setIdeasPrompt });
                  focusText(ttsWorkflow);
                }}
                changing={changingSong}
              />
              </div>
              <output aria-live="polite" aria-atomic="true" className="sr-only">
                {stageShown ? transcribeAnnouncement : announcement}
              </output>
            </div>
            {settingsPanel}
            </div>
          </SettingsSlot.Provider>
        </div>
      </AudioClipsProvider>
    </AudioPageShownProvider>
  );
}
