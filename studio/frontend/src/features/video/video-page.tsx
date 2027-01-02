// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cardForRow } from "@/lib/media-load-cards";
import { modelErrorParts } from "@/lib/model-error-message";
import {
  dismissLoadFailureToasts,
  LOAD_FAILURE_TOAST_DURATION,
  trackLoadFailureToast,
} from "@/lib/load-failure-toasts";
import { modelErrorToast } from "@/lib/model-error-toast";
import { generationFailureLogsAction } from "@/features/settings/lib/view-logs-action";
import {
  type ComponentProps,
  type DragEvent,
  type ReactNode,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  Alert02Icon,
  ArrowRight02Icon,
  Clock01Icon,
  Cancel01Icon,
  FlimSlateIcon,
  ImageAdd01Icon,
  ImageCropIcon,
  ImageIcon,
  InformationCircleIcon,
  MagicWand01Icon,
  Refresh01Icon,
  ScanImageIcon,
  MusicThreeIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";

import {
  type AddChoice,
  AddMenu,
  AdvancedSettings,
  COMPOSER_CARD,
  COMPOSER_CHIPS,
  COMPOSER_INPUT,
  COMPOSER_MODEL,
  COMPOSER_MODEL_CHOOSE,
  COMPOSER_NOTE,
  COMPOSER_ROW,
  COMPOSER_RUN,
  NARROW_HIDDEN,
  RUN_AWAY,
  PHONE_HIDDEN,
  COMPOSER_STOP,
  keepPlace,
  ComposerChip,
  ComposerDrop,
  ComposerModel,
  ComposerPictures,
  CreateDock,
  CreateHeader,
  CreateNews,
  CreatePanel,
  type DropTarget,
  type DroppedPicture,
  MediaWall,
  WallViewer,
  RatioGlyph,
  RatioTiles,
  ToolBar,
  ToolRail,
  useToolRailPane,
  WallControls,
  DictateButton,
  RunArrow,
  TRAIN_TOOL,
  PanelCount,
  PanelField,
  PanelGroup,
  PanelRow,
  PanelSeed,
  PanelSelect,
  PanelSlider,
  PanelSwitch,
  SizeBoxes,
  StopRing,
  type WallPending,
  wallMedia,
  ModelSettingsBar,
  announceModelSettings,
  dismissModelSettings,
  loadedModelRef,
  modelSettings,
  sameSettings,
  showComposer,
  useCreateView,
  usePromptHistory,
  useOverPictures,
  usePromptIdeas,
  IdeasButton,
  IdeasLine,
  useModelSettings,
  useTrainNeedsPyTorch,
  useTrainUnchecked,
  useVideoTrainBlocked,
  CREATE_PANEL_BODY,
  ComposerPrompt,
  ComposerSlot,
} from "@/features/create";
import type { LibraryItem } from "@/features/library";
import { useLibraryStore } from "@/features/library/store";
import { ArrivingNote, openPicture, usePressWhileArriving, type PictureSource } from "@/features/create/arriving-pictures";
import { referenceUploadSide } from "@/lib/image-fit";
import { flushSync } from "react-dom";
import {
  ReloadPendingNote,
} from "@/components/media-generate-bar";
import { MediaRailResizeHandle } from "@/components/media-rail-resize-handle";
import { ViewerPill } from "@/components/media-viewer";
import { useExampleElsewhere } from "@/features/create/library-examples";
import { IMAGE_EXAMPLES } from "@/features/images/examples";
import { useOnReturn } from "@/hooks/use-on-return";
import { MEDIA_RAIL_ROOT_ATTR, useMediaRailWidth } from "@/hooks/use-media-rail-width";
import { ImageDropzone } from "@/components/image-dropzone";
import {
  type AdapterDeployRequest,
  useImageWorkflowStore,
} from "@/features/images/stores/image-workflow-store";
import { type DiffusionLoraInfo, type LoraSpecInput, listDiffusionLoras } from "@/features/images/api";
import { FIRST_FAMILY } from "@/features/images/train/train-families";
import { DiffusionTrainPanel } from "@/features/images/train/diffusion-train-panel";
import {
  TrainBaseSelector,
  type TrainFamilyOption,
} from "@/features/images/train/train-base-selector";
import { translate } from "@/i18n";
import { GuidedTour, useGuidedTourController } from "@/features/tour";
import { useImageDownloadConsent } from "@/features/images/image-download-consent";
import { pickReleasedWhileNewest } from "@/features/images/lib/generate-gate";
import {
  readNativeAttachmentFile,
  registerNativeAttachmentPath,
  useNativeDropTarget,
} from "@/features/native-intents";
import { useVideoStartHandoffStore, type VideoStart } from "@/stores/video-start-handoff";
import { buildVideoTourSteps } from "./tour";
import { fixedRecipeNote, guidanceNote, negativePromptHint, usesNegativePrompt } from "./guidance-notes";
import {
  type ConnectedVideoSettings,
  connectedPhaseLabel,
  connectedRestoreNote,
  connectedVideoForRestore,
  connectedVideoId,
  connectedVideoRequest,
  findConnectedVideo,
  parseConnectedSettings,
} from "./connected-video";
import { OrderClipsDialog, type OrderAsk } from "./clip-dialogs";
import {
  isUnanswered,
  newRequestId,
  orderNotice,
  orderSummary,
  partlyTaken,
  requestToSend,
  sendClip,
} from "./clip-order";
import { isSecondClick, submitsOnEnter } from "@/lib/second-click";
import { LoadedModelDetails } from "./loaded-model-details";
import { JoinBeforeMenuItem } from "./join-clips-menu-item";
import { useConnectedVideoModels } from "./use-connected-video-models";
import { CloudVideoPicker, ConnectedVideoChips, ConnectedVideoFields, VideoRunOn, askForCloudVideo } from "./video-run-on";
import { type MoreClip, clipUnknown, runSeeds, watchForLoss } from "./more-clips";
import { useMoreClips } from "./use-more-clips";
import { useSetAside } from "./use-set-aside";
import { galleryVideoFrame } from "./video-frame-api";
import { VideoQueuePanel } from "./video-queue-panel";
import { StarterGallery } from "@/features/images/starter-gallery";
import {
  currentMediaCatalog,
  promptAfterStarter,
  type ModelRef,
  type Recipe,
  VIDEO_DEFAULT_GEN,
  recommendedSettingsFor,
  savedSettingsFor,
  videoDefaultsFor,
  videoDefaultsKeyFor,
  type StarterEntry,
  type StarterOption,
  type DownloadOffer,
  type OfferPlan,
  offerPickMeta,
  offersInstead,
  refusalOf,
  useDownloadOffers,
  useVideoCatalog,
} from "@/features/media-catalog";
import { type RestyleRecipe, VideoRestylePanel } from "./restyle-panel";
import { checkMediaCodecsOnce, desktopMissingMediaCodecPackages } from "./media-codec-notice";
import { FullInstallDialog } from "@/features/settings/components/full-install-dialog";
import { useFullInstallBringsVideo, usePyTorchCanBeAdded } from "@/hooks/use-full-install-upgrade";
import {
  notifyGalleryChanged,
  subscribeGalleryChanged,
} from "@/lib/gallery-flags";
import { readLastPrompt } from "@/lib/last-prompt";

import { NATIVE_GPU_HINT, useDiffusionGpuChoices } from "@/hooks/use-gpu-info";
import { useHardwareInfo } from "@/hooks/use-hardware-info";
import { useKeptPrompts } from "@/hooks/use-kept-prompts";
import { usePersistedToggle } from "@/hooks/use-persisted-toggle";
import { usePendingReload } from "@/hooks/use-pending-reload";
import { useOfferedPrecision } from "@/hooks/use-offered-precision";
import { useRestoredPrecision } from "@/hooks/use-restored-precision";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenuItem,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { readAfterUnload } from "@/lib/read-after-unload";
import { DeferredTextarea } from "@/components/deferred-textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { InfoHint } from "@/components/ui/info-hint";
import { NegativePromptField } from "@/components/negative-prompt-field";
import {
  editedNegative,
  type NegativeChoice,
  negativeFromRecord,
  negativeFromStored,
  requestedNegative,
  shownNegative,
  storedNegative,
} from "@/lib/negative-prompt-choice";
import {
  ASPECT_RATIOS,
  DimensionSelect,
  matchAspect,
} from "@/components/media-size-controls";
import {
  fitVideoSize,
  heldVideoSize,
  isPresetSize,
  snapVideoDim,
  trainedSizeValue,
  videoDimOptions,
  videoSizeAspect,
  videoSizeLimits,
} from "./video-size";
import { samplerToSend, VIDEO_SAMPLER_LABELS, type VideoSampler } from "./video-sampler";
import {
  type FpsPick,
  keptNumFrames,
  pickedFpsFor,
  presetFamilyKnown,
  resolvePresetFps,
  presetVideoFps,
  resolveVideoFps,
  restoredClipDuration,
  videoDurationOptions,
  videoFpsOptions,
} from "./video-fps";
import { useMediaLoadCards } from "@/hooks/use-media-load-cards";
import { usePersistedChoice } from "@/hooks/use-persisted-choice";
import { ModelSelector } from "@/features/model-picker/components/model-selector";
import {
  explicitFamily,
  resolvedFamilyOverrideSelection,
  useFamilyOverride,
} from "@/features/model-picker/components/model-selector/family-override";
import { VIDEO_GEN_TASKS } from "@/features/model-picker/components/model-selector/pickers";
import {
  hostOffersDensePrecision,
} from "@/features/model-picker/components/model-selector/host-artifact-policy";
import {
  catalogToModelOptions,
  downloadRepoIdFor,
  listedLoadOptions,
  loadSpecFor,
} from "@/features/model-picker/components/model-selector/model-catalog";
import {
  type MediaHost,
  useHostClass,
  useMediaHost,
  useNvfp4Diffusion,
  useNvfp4DiffusionKnown,
} from "@/hooks/use-host-class";
import { clipPrecisionSelection, clipTextEncoderPrecisionSelection } from "@/lib/clip-precision";
import { loadedCheckpointKey, otherH3Mode } from "@/lib/loaded-checkpoint";
import {
  type RestoredRecipe,
  pickKeepsRestored,
  recipeModelReloadNote,
  recipeModelToReload,
  restoredModelLanded,
} from "@/lib/recipe-precision";
import { ggufQuantLabel, h3TaskOfFile } from "@/features/model-picker";
import { MULTI_GPU_BATCH_NOTE, multiGpuPlacementRow } from "@/lib/multi-gpu-placement";
import { loadedSpeedControls } from "@/features/images/lib/loaded-controls";
import { loraFuseLabel } from "@/features/images/lib/lora-fuse";
import { reseedAction } from "@/lib/failed-load-reseed";
import {
  activeEncoderDenials,
  activePrecisionDenials,
  encoderChoiceHints,
  gpuSelectionKey,
  type PlannedPrecision,
  precisionResidentKey,
  withPrecisionDenials,
} from "@/lib/precision-denials";
import { nvfp4SelectionFallback, type SelectOption, withNvfp4Option } from "@/lib/nvfp4-options";
import type {
  ModelOption,
  ExternalModelOption,
  ModelSelectorChangeMeta,
} from "@/features/model-picker/components/model-selector/types";
import { ModelLoadCompactStatus, ModelLoadDescription } from "@/features/chat/components/model-load-status";
import {
  MediaGenerationPresetControl,
  type VideoGenerationPresetParams,
  closestDurationIndex,
  reloadedValue,
  shouldApplyModelDefaults,
  useMediaGenerationPresets,
} from "@/features/generation-presets";
import { publicModelId } from "@/features/hub";
import { keptMediaDownloadPlan } from "@/features/hub/lib/media-download-plan";
import { getInventoryVersion } from "@/features/hub/stores/inventory-events";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { formatBytes, formatEta } from "@/features/hub/lib/format";
import { looksLikeLocalPath } from "@/features/hub/lib/local-path";
import { generatePhaseLabel, sameGenerateProgress } from "@/lib/media-generate-phase";
import { useNavigate, useSearch } from "@tanstack/react-router";
import { confirmLinkedModel, modelLinkedFromOutside } from "@/lib/linked-model-arrival";
import { takeMediaPick, useHandedMediaPick } from "@/lib/media-pick-handoff";
import { useStagedDownload } from "@/features/hub/download-manager";
import { isTauri } from "@/lib/api-base";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { cn } from "@/lib/utils";
import { classifiedAttachmentFile } from "@/lib/video-utils";
import { resolveDiffusionGgufFilename } from "@/lib/diffusion-gguf-filename";
import { createPickGuard, runGgufRepoPick } from "@/lib/diffusion-gguf-pick";
import { diffusionRoutePick } from "@/lib/diffusion-route-pick";
import { useDiffusionPickToast } from "@/lib/use-diffusion-pick-toast";
import {
  INT8_OPTION,
  PRECISION_REFUSAL_TITLE,
  denseTextEncoderBuildLabel,
  denseTransformerBuildLabel,
  engagedAttentionBackend,
  formatResolvedValue,
  isPrecisionRefusal,
  resolvedBadge,
  resolvedRequestSelectValue,
  resolvedSeedKey,
  resolvedSelectValue,
} from "@/lib/resolved-precision";
import { loadedMediaName } from "@/lib/loaded-media-name";
import { loadedMediaVariant } from "@/lib/loaded-media-variant";
import {
  ATTENTION_SELECT_HINT,
  INT8_ATTENTION_HINT,
  INT8_ATTENTION_LABEL,
  INT8_ATTENTION_OPTIONS,
  int8AttentionSelection,
  type Int8AttentionChoice,
} from "@/lib/int8-attention";
import {
  askedModelName,
  diffusionPipelineLoadTarget,
  diffusionStagingEntries,
  needsOnlyAssets,
  pinnedPipelinePath,
  stagedDownloadRepoId,
} from "@/lib/diffusion-pipeline-load-target";
import {
  routedGgufFilename,
  routedGgufLabel,
} from "@/lib/diffusion-route-search";
import {
  downloadFile,
  downloadUrlStreaming,
  isDownloadCancelled,
} from "@/lib/native-files";
import { createMediaLoadToast } from "@/lib/media-load-toast";
import { type RunProgress, createRunProgress, useRunProgress } from "@/lib/run-progress";
import { remainingSeed } from "@/lib/remaining-seed";
import { showSlowerNotice } from "@/lib/slower-notice-toast";
import { toast } from "@/lib/toast";
import { ejectWithToast } from "@/lib/media-eject";
import { useLoadAnywayPrompt } from "@/components/load-anyway-dialog";
import { readAllowOversizedLoad, retryWhileCurrent, shouldOfferLoadAnyway } from "@/lib/unified-memory-load-refusal";
import { evictedSlotsFrom, evictedToastOptions, resyncEvicted, type EvictedSlot } from "@/lib/evicted-toast";
import { failureMessage, isLoadCancelled, isMultiModelRefusal, MULTI_MODEL_REFUSAL_TITLE, refusalHeadersOf } from "@/lib/multi-model-refusal";
import { WAITING_FOR_PREVIOUS_LOAD, watchSavingPhase } from "@/lib/swap-save-phase";
import { modelMemorySettingsAction } from "@/features/settings/lib/model-memory-action";
import { subscribeModelEjected } from "@/lib/model-lifecycle-events";

import { failureTold, rememberFailureTold, videoFailureToast } from "./generation-failure";
import {
  defaultVideoResolution,
  familyFirstRenderResolution,
  keyframeSelectsMatchSource,
  keyframeSupport,
  matchedCanvasAtSize,
  pictureShapeRefused,
  requestCanvas,
  stretchFactor,
} from "./keyframe-canvas";
import { REFERENCE_PICKER_ACCEPT, hasReferenceCapacity, readReferenceFile } from "./reference-budget";
import {
  applyReferenceImageCrop,
  referenceImageDataUrls,
  stageReferenceImage,
  type StagedReferenceImage,
} from "@/lib/image-crop";
import { ReferenceImageEditor } from "@/components/image-crop-editor";
import { type ReferenceMedia, ReferenceMediaPicker } from "./reference-picker";
import {
  CONTINUATION_KEEP_OPTIONS,
  continuationDurationWarning,
  continuationLengthError,
  continuationRequest,
  supportsVideoContinuation,
} from "./video-continuation";
import {
  defaultReferenceVideoTrim,
  H3_REFERENCE_MAX_SECONDS,
  referenceVideoTrimError,
  referenceVideoTrimFeedback,
} from "./reference-trim";
import { useVideoDeployStore } from "./video-deploy-store";
import {
  bakedVideoLoraLabels,
  clipLorasNotLoaded,
  heldVideoLoraSpecs,
  trainedLoraId,
  videoLoraCapable,
  videoLoraKind,
  videoLoraRefusal,
  videoLoraReloadNeeded,
  videoLoraMayStay,
  videoLoraStrengthOnly,
  videoLoraSpecs,
} from "./video-lora";
import { VideoLoraField } from "./video-lora-field";
import {
  type ConnectedVideoModel,
  type GalleryVideo,
  type VideoFileSettings,
  type VideoGenerateProgress,
  type VideoGenerateRequest,
  type VideoGenerateResponse,
  type VideoContinuationKeep,
  type VideoReferenceVideo,
  type VideoLoadProgress,
  type VideoLoadRequest,
  type VideoStatus,
  cancelVideoGeneration,
  fetchGalleryVideoExport,
  fetchGalleryVideoSignedUrl,
  generateVideo,
  getVideoGallery,
  getVideoGenerateProgress,
  readVideoSettings,
  getVideoLoadProgress,
  getVideoQueue,
  getVideoQueueState,
  getVideoDownloadPlan,
  getVideoStatus,
  loadVideoModel,
  unloadVideoModel,
  fetchCosmosGuardrailStatus,
  startCosmosGuardrailInstall,
} from "./api";
import { isGuardrailInstallRefusal, runGuardrailInstall } from "./cosmos-guardrail";
import { isAccountOwner } from "@/features/auth";
import { getAuthSessionMark } from "@/features/auth/session";
import { stopButtonLabel } from "@/features/images/lib/generation-stop";
import {
  type QueuedVideo,
  VIDEO_QUEUE_POLL_MS,
  oldestQueuedVideo,
  recoverVideoJob,
  progressIsForVideo,
  queuedVideoLabel,
  queuedVideoNext,
} from "./video-queue";
import { videoReapplyTarget } from "./video-reapply";

function useVideoModels({ hostClass, denseQuantSchemes, slowRows, mediaOffers }: MediaHost): ModelOption[] {
  const catalog = useVideoCatalog();
  const withPyTorchRows = usePyTorchCanBeAdded();
  return useMemo(
    () => catalogToModelOptions(catalog, hostClass, denseQuantSchemes, slowRows, mediaOffers, withPyTorchRows),
    [catalog, hostClass, denseQuantSchemes, slowRows, mediaOffers, withPyTorchRows],
  );
}

const FAILURE_WITH_REASON_TOAST_MS = 10_000;
const STATUS_RETRY_MS = 1000;

function showVideoFailureToast(
  error: string | null | undefined,
  tryAgain?: () => void,
  videoId?: string | null,
): boolean {
  const failure = videoFailureToast(error);
  if (!failure) return false;
  if (videoId) rememberFailureTold(videoId);
  const { title, errorType, detail } = failure;
  const hasReason = Boolean(errorType || detail);
  const reason = [errorType, detail].filter(Boolean).join(": ");
  const reasonParts = modelErrorParts(reason);
  const longReason = reasonParts.details !== null;
  modelErrorToast(
    title,
    {
      description: hasReason ? (
        <span className="[overflow-wrap:anywhere]">
          {longReason ? (
            reasonParts.summary
          ) : (
            <>
              {errorType && <code className="font-mono">{errorType}</code>}
              {errorType && detail ? ": " : null}
              {detail}
            </>
          )}
        </span>
      ) : undefined,
      duration: tryAgain
        ? Number.POSITIVE_INFINITY
        : hasReason || title === error?.trim()
          ? FAILURE_WITH_REASON_TOAST_MS
          : undefined,
      action: tryAgain ? { label: "Try again", onClick: tryAgain } : generationFailureLogsAction(title),
    },
    longReason ? reason : undefined,
  );
  return true;
}

const RUNS_MAX = 16;

const IMPORT_VIDEO_NAME = /\.(mp4|m4v|mov|webm)$/i;
const IMPORT_VIDEO_REFUSAL = "Drop a picture to start from, or an MP4, MOV or WebM video to load its settings";
const PICTURE_NAME = /\.(png|jpe?g|webp)$/i;

// Replaced by status.defaults.resolution_presets once loaded.
const FALLBACK_RESOLUTION_PRESETS: Array<[number, number]> = [
  [768, 512],
  [1216, 704],
  [704, 1216],
];

const MATCH_SOURCE = "match";

const FALLBACK_FRAME_STEP = 8;
const FALLBACK_FRAME_OFFSET = 1;
const FALLBACK_FPS = 24;
const FALLBACK_DURATION_TARGETS = [1, 2, 3, 5];

const galleryCache: { quant: string | null } = { quant: null };

type VideoExportFormat = "mp4" | "webm" | "gif";

function exportFilename(video: GalleryVideo, format: VideoExportFormat = "mp4"): string {
  const d = new Date(video.created_at);
  const p = (n: number) => String(n).padStart(2, "0");
  const stamp = Number.isNaN(d.getTime())
    ? "unknown"
    : `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}` +
      `-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
  return `Unsloth_video_${stamp}_${video.seed}.${format}`;
}

async function downloadVideo(
  src: string,
  video: GalleryVideo,
  format: VideoExportFormat = "mp4",
): Promise<string | undefined> {
  if (format === "mp4") {
    return downloadUrlStreaming(src, exportFilename(video, format));
  }
  const blob = await fetchGalleryVideoExport(video.id, format);
  return downloadFile(blob, exportFilename(video, format), blob.type);
}

function formatTimestamp(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

const CONDITIONING_LABELS: Record<string, string> = {
  i2va: "From start frame",
  l2va: "To end frame",
  fl2va: "Start to end frame",
  ref2va: "From references",
  v2v: "Continued a clip",
};

const CONDITIONING_INPUTS: Record<string, string> = {
  i2va: "the start frame",
  l2va: "the end frame",
  fl2va: "the start and end frames",
  ref2va: "the references",
  v2v: "the clip to continue",
};

function genStepLabel(p: VideoGenerateProgress, hasAudio: boolean): string {
  if (p.provider) return connectedPhaseLabel(p);
  return generatePhaseLabel(p, { hasAudio, formatEta });
}

const CLIP_LOST =
  "This clip has ended. Studio was restarted while making it, or it was archived or deleted.";

const wholeStep = (p: VideoGenerateProgress | null) => p;
const timeLeft = (p: VideoGenerateProgress | null) => (p?.eta_seconds ? formatEta(p.eta_seconds) : null);
const drawn = (p: VideoGenerateProgress | null) =>
  p && (p.phase === "denoise" || p.provider) && p.total > 0 ? p.step / p.total : null;

function RunWall({
  progress,
  running,
  queued,
  ratio,
  hasAudio,
  preview,
  ...wall
}: {
  progress: RunProgress<VideoGenerateProgress>;
  running: boolean;
  queued: QueuedVideo | null;
  ratio: number;
  hasAudio: boolean;
  preview: boolean;
} & Omit<ComponentProps<typeof MediaWall>, "pending">) {
  const step = useRunProgress(progress, wholeStep);
  const pending = useMemo<WallPending[]>(
    () =>
      running
        ? [
            {
              id: "pending-video",
              ratio,
              label: queued
                ? queuedVideoLabel(queued.position, queued.etaSeconds)
                : step
                  ? genStepLabel(step, hasAudio)
                  : "Starting…",
              progress: queued ? null : drawn(step),
              steps:
                !queued && step && !step.provider && drawn(step) !== null
                  ? [Math.min(step.step, step.total), step.total]
                  : undefined,
              left: queued ? undefined : (timeLeft(step) ?? undefined),
              preview: preview ? (step?.preview ?? undefined) : undefined,
            },
          ]
        : [],
    [running, queued, ratio, step, hasAudio, preview],
  );
  return <MediaWall {...wall} pending={pending} />;
}

function RunStopRing({ progress, queued }: { progress: RunProgress<VideoGenerateProgress>; queued: boolean }) {
  const part = useRunProgress(progress, drawn);
  return <StopRing progress={queued ? null : part} />;
}

const LOAD_TOAST_CLASSNAMES = {
  toast: "chat-model-load-toast items-center gap-2.5",
  content: "gap-0.5 flex-1 min-w-0",
  title: "leading-5",
  description: "mt-0 w-full",
} as const;

function loadFraction(p: VideoLoadProgress): number | null {
  if (!p.expected_bytes || p.expected_bytes <= 0) return null;
  return Math.min(1, p.downloaded_bytes / p.expected_bytes);
}


function loadStatus(p: VideoLoadProgress) {
  if (p.waiting_for_hub) {
    return {
      title: "Waiting for Hugging Face…",
      brief: "Waiting for Hugging Face",
      message: "Hugging Face does not answer. Trying again for up to two minutes.",
      progressPercent: null,
      progressLabel: null,
    };
  }
  if (p.phase === "saving_chat_context") {
    return {
      title: "Saving chat context…",
      brief: "Saving chat context",
      message: "Saving the chat model's context so it can resume after this load.",
      progressPercent: null,
      progressLabel: null,
    };
  }
  if (p.phase === WAITING_FOR_PREVIOUS_LOAD) {
    return {
      title: "Waiting for the previous load to stop…",
      brief: "Waiting for the previous load",
      message: "The load you stopped is still giving its memory back. This model loads right after that.",
      progressPercent: null,
      progressLabel: null,
    };
  }
  const frac = loadFraction(p);
  const downloading =
    p.phase === "downloading" && (frac === null || frac < 0.999);
  return {
    title: downloading
      ? "Downloading model…"
      : p.phase === "finalizing"
        ? "Loading to GPU…"
        : "Starting model…",
    brief: downloading ? "Downloading" : p.phase === "finalizing" ? "Loading to GPU" : "Starting",
    message: "Loading the model. This may include downloading its base model.",
    progressPercent: frac !== null ? frac * 100 : null,
    progressLabel:
      frac !== null
        ? `${formatBytes(p.downloaded_bytes)} of ${formatBytes(p.expected_bytes ?? 0)}`
        : p.downloaded_bytes > 0
          ? `${formatBytes(p.downloaded_bytes)} downloaded`
          : null,
  };
}

function LoadInlineStatus({ p }: { p: VideoLoadProgress }) {
  const s = loadStatus(p);
  return (
    <ModelLoadCompactStatus
      label={s.brief}
      title={[s.title, s.message, s.progressLabel].filter(Boolean).join(" ")}
      progressPercent={s.progressPercent}
    />
  );
}

function loadToastArgs(p: VideoLoadProgress, onCancel: () => void) {
  return {
    description: <ModelLoadDescription {...loadStatus(p)} />,
    duration: Infinity,
    closeButton: true,
    cancel: { label: "Cancel", onClick: onCancel },
    classNames: LOAD_TOAST_CLASSNAMES,
  };
}

const IDLE_PROGRESS: VideoLoadProgress = {
  phase: null,
  downloaded_bytes: 0,
  expected_bytes: null,
  error: null,
};

const SAVING_PROGRESS: VideoLoadProgress = { ...IDLE_PROGRESS, phase: "saving_chat_context" };

function ResolvedBadge({
  status,
  controlKey,
}: {
  status: VideoStatus | null;
  controlKey: string;
}) {
  const info = resolvedBadge(controlKey, status?.resolved?.[controlKey]);
  if (!info) return null;
  const badge = (
    <span
      className={cn(
        "shrink-0 text-ui-11",
        info.tone === "warn"
          ? "rounded-full px-1.5 bg-destructive/15 text-destructive"
          : "text-muted-foreground",
      )}
    >
      {info.label}
    </span>
  );
  if (!info.tooltip) return badge;
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>{badge}</TooltipTrigger>
      <TooltipContent>{info.tooltip}</TooltipContent>
    </Tooltip>
  );
}

function BuildRow({ label, value, badge }: { label: string; value: string; badge?: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3 text-ui-12">
      <span className="flex shrink-0 items-center gap-1 whitespace-nowrap text-muted-foreground">
        {label}
        {badge}
      </span>
      <span className="min-w-0 truncate text-foreground">{value}</span>
    </div>
  );
}

function LoadedBuildSummary({ status }: { status: VideoStatus | null }) {
  if (!status?.loaded) return null;
  const offload = status.offload_policy ?? "none";
  const loraFuse = loraFuseLabel(status.lora_fuse);
  const multiGpu = multiGpuPlacementRow(status.multi_gpu);
  return (
    <PanelGroup title="Loaded build" hint="What the loaded model is actually running, reported by the backend. A control whose requested value could not be used shows it next to that control, with the reason.">
      {status.engine_build ? (
        <BuildRow
          label="Engine"
          value={`Native (${status.engine_build.name})`}
          badge={<InfoHint>{status.engine_build.reason}</InfoHint>}
        />
      ) : null}
      <BuildRow
        label="Transformer"
        value={
          status.transformer_quant
            ? formatResolvedValue("transformer_quant", status.transformer_quant)
            : denseTransformerBuildLabel(status)
        }
        badge={<ResolvedBadge status={status} controlKey="transformer_quant" />}
      />
      <BuildRow
        label="Text encoder"
        value={
          status.text_encoder_quant
            ? formatResolvedValue("text_encoder_quant", status.text_encoder_quant)
            : denseTextEncoderBuildLabel(status)
        }
        badge={<ResolvedBadge status={status} controlKey="text_encoder_quant" />}
      />
      <BuildRow
        label="Memory"
        value={
          offload === "none"
            ? `${status.memory_mode ?? "auto"} · resident`
            : `${status.memory_mode ?? "auto"} · ${offload} offload`
        }
      />
      {multiGpu ? (
        <BuildRow
          label="Multi-GPU"
          value={multiGpu.label}
          badge={<InfoHint>{multiGpu.detail}</InfoHint>}
        />
      ) : null}
      {loraFuse ? (
        <BuildRow
          label="LoRA"
          value={loraFuse.label}
          badge={<InfoHint>{loraFuse.detail}</InfoHint>}
        />
      ) : null}
      <BuildRow
        label="Attention"
        value={
          engagedAttentionBackend(status)
            ? formatResolvedValue("attention_backend", engagedAttentionBackend(status))
            : "Native SDPA"
        }
      />
    </PanelGroup>
  );
}

function reportLoadFailure(failure: unknown, fallback: string): void {
  const text = failureMessage(failure).trim();
  if (isMultiModelRefusal(null, refusalHeadersOf(failure), text)) {
    trackLoadFailureToast(toast.error(MULTI_MODEL_REFUSAL_TITLE, {
      description: text || fallback,
      action: modelMemorySettingsAction(),
      duration: LOAD_FAILURE_TOAST_DURATION,
    }));
    return;
  }
  if (text && isPrecisionRefusal(text)) {
    trackLoadFailureToast(toast.error(PRECISION_REFUSAL_TITLE, { description: text, duration: LOAD_FAILURE_TOAST_DURATION }));
    return;
  }
  if (isGuardrailInstallRefusal(text)) {
    // Owner only: install writes to Studio's own environment.
    trackLoadFailureToast(toast.error(COSMOS_GUARDRAIL_TITLE, {
      description: text,
      action: isAccountOwner()
        ? { label: "Install guardrail", onClick: () => void installCosmosGuardrail() }
        : undefined,
      duration: LOAD_FAILURE_TOAST_DURATION,
    }));
    return;
  }
  trackLoadFailureToast(modelErrorToast(text || fallback, { duration: LOAD_FAILURE_TOAST_DURATION }));
}

const COSMOS_GUARDRAIL_TITLE = "The Cosmos safety checker needs cosmos-guardrail";

async function installCosmosGuardrail(): Promise<void> {
  const id = "cosmos-guardrail-install";
  toast.loading("Installing cosmos-guardrail", {
    id,
    description: "Adding NVIDIA's guardrail package to Studio's environment. Nothing already installed changes.",
  });
  try {
    const result = await runGuardrailInstall(
      startCosmosGuardrailInstall,
      fetchCosmosGuardrailStatus,
      (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
    );
    if (result.ok) toast.success("cosmos-guardrail installed", { id, description: result.message });
    else toast.error("Could not install cosmos-guardrail", { id, description: result.message });
  } catch (err) {
    toast.error("Could not install cosmos-guardrail", { id, description: failureMessage(err) });
  }
}

function ReferenceVideoTrimStatus({
  label,
  start,
  end,
  sourceDuration,
}: {
  label: string;
  start: number | null;
  end: number | null;
  sourceDuration?: number;
}) {
  const feedback = referenceVideoTrimFeedback(
    label,
    start,
    end,
    sourceDuration,
  );
  return (
    <p
      aria-live="polite"
      className={cn(
        "text-ui-11 leading-snug",
        feedback.invalid ? "text-destructive" : "text-muted-foreground/70",
      )}
    >
      {feedback.message}
    </p>
  );
}

async function videoRecord(id: string): Promise<GalleryVideo> {
  for (let offset = 0; ; ) {
    const { videos, has_more } = await getVideoGallery(offset, 100);
    const found = videos.find((video) => video.id === id);
    if (found) return found;
    if (!has_more || videos.length === 0) throw new Error("This video is no longer in the gallery");
    offset += videos.length;
  }
}

function ViewerRecipe({ id, onRestore }: { id: string; onRestore: (video: GalleryVideo) => void }) {
  const [video, setVideo] = useState<GalleryVideo | null>(null);
  useEffect(() => {
    let live = true;
    videoRecord(id).then(
      (found) => live && setVideo(found),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [id]);
  return video?.id === id ? <RecipePopover video={video} onRestore={onRestore} active={true} /> : null;
}

function RecipePopover({
  video,
  onRestore,
  active,
}: {
  video: GalleryVideo;
  onRestore: (video: GalleryVideo) => void;
  active: boolean;
}) {
  // PopoverContent portals to body, escaping the inert page wrapper.
  const [open, setOpen] = useState(() => useCreateView.getState().recipeOpen);
  useEffect(() => {
    if (!active) setOpen(false);
  }, [active]);
  return (
    <Popover open={active && open} onOpenChange={(o) => setOpen(active && o)}>
      <PopoverTrigger asChild>
        <ViewerPill icon={InformationCircleIcon} label="Recipe" extra={true} />
      </PopoverTrigger>
      <PopoverContent
        align="end"
        side="top"
        collisionPadding={12}
        onFocusOutside={(event) => {
          if ((event.target as HTMLElement).matches("[role=menu], [role=dialog]")) event.preventDefault();
        }}
        className="flex max-h-[var(--radix-popover-content-available-height)] w-80 flex-col gap-0 overflow-hidden p-0"
      >
        <div className="shrink-0 border-b border-border/60 px-4 py-2.5">
          <p className="text-sm font-semibold">Generation settings</p>
          <p className="text-ui-11 text-muted-foreground">{formatTimestamp(video.created_at)}</p>
        </div>
        <div className="flex min-h-0 flex-col gap-2 overflow-y-auto overscroll-contain px-4 py-3 text-xs">
          <RecipeRow label="Prompt" value={video.prompt} wrap />
          {video.negative_prompt ? (
            <RecipeRow label="Negative" value={video.negative_prompt} wrap />
          ) : null}
          {video.model ? <RecipeRow label="Model" value={video.model} /> : null}
          {video.provider ? <RecipeRow label="Made by" value={video.provider} /> : null}
          {CONDITIONING_LABELS[video.conditioning ?? ""] ? (
            <RecipeRow
              label="Source"
              value={CONDITIONING_LABELS[video.conditioning ?? ""]}
            />
          ) : null}
          {video.gguf_filename ? (
            <RecipeRow label="File" value={video.gguf_filename} mono />
          ) : null}
          {video.transformer_quant ? (
            <RecipeRow label="Quant" value={video.transformer_quant} />
          ) : null}
          {video.text_encoder_quant ? (
            <RecipeRow label="TE quant" value={video.text_encoder_quant} />
          ) : null}
          {video.baked_loras?.length ? (
            <RecipeRow label="Baked" value={video.baked_loras.join(", ")} wrap />
          ) : null}
          {video.memory_mode ? (
            <RecipeRow
              label="Memory"
              value={
                video.offload_policy && video.offload_policy !== "none"
                  ? `${video.memory_mode} (${video.offload_policy} offload)`
                  : video.memory_mode
              }
            />
          ) : null}
          <RecipeRow label="Size" value={`${video.width} × ${video.height}`} />
          <RecipeRow label="Frames" value={`${video.num_frames} @ ${video.fps} fps`} />
          <RecipeRow label="Duration" value={`${video.duration_s.toFixed(2)}s`} />
          {video.steps != null ? <RecipeRow label="Steps" value={String(video.steps)} /> : null}
          {video.guidance != null ? <RecipeRow label="Guidance" value={String(video.guidance)} /> : null}
          {Object.entries(video.connection_options ?? {}).map(([field, value]) => (
            <RecipeRow key={field} label={field.charAt(0).toUpperCase() + field.slice(1)} value={value} />
          ))}
          {video.flow_shift != null ? (
            <RecipeRow
              label="Shift"
              value={
                video.audio_flow_shift != null
                  ? `${video.flow_shift} video / ${video.audio_flow_shift} audio`
                  : String(video.flow_shift)
              }
            />
          ) : null}
          {video.sampler ? (
            <RecipeRow label="Sampler" value={VIDEO_SAMPLER_LABELS[video.sampler as VideoSampler] ?? video.sampler} />
          ) : null}
          {video.seed != null ? <RecipeRow label="Seed" value={String(video.seed)} mono /> : null}
        </div>
        {!video.joined_from && (
          <div className="shrink-0 border-t border-border/60 px-3 py-2.5">
            <Button size="sm" className="w-full gap-1.5" onClick={() => onRestore(video)}>
              Restore these settings
            </Button>
          </div>
        )}
      </PopoverContent>
    </Popover>
  );
}

function RecipeRow({
  label,
  value,
  wrap,
  mono,
}: {
  label: string;
  value: string;
  wrap?: boolean;
  mono?: boolean;
}) {
  return (
    <div className="flex gap-2">
      <span className="w-16 shrink-0 text-muted-foreground">{label}</span>
      <span
        className={cn(
          "min-w-0 flex-1 text-foreground",
          wrap ? "whitespace-pre-wrap break-words" : "truncate",
          mono && "font-mono",
        )}
      >
        {value}
      </span>
    </div>
  );
}

type Busy = "loading" | "unloading" | null;
type FollowedClip = { provider: string | null };
type ClipForm = {
  prompt: string;
  negativeChoice: NegativeChoice;
  seed: string;
  runs: number;
  steps: number;
  guidance: number;
  numFrames: number;
  fps: number;
  flowShift: number | null;
  audioFlowShift: number | null;
  referenceImageSize: "match" | "max";
  continuationKeep: VideoContinuationKeep;
  connectedSettings: ConnectedVideoSettings;
  livePreview: boolean;
};
const CONNECTED_SETTINGS_KEY = "unsloth_video_connected_settings";
const EMPTY_LORA_CATALOG: DiffusionLoraInfo[] = [];
type H3Task = NonNullable<VideoLoadRequest["h3_task"]>;
type VideoLoadOptions = {
  kind: "gguf" | "single_file" | "pipeline";
  filename?: string;
  h3Task?: H3Task;
  displayRepoId?: string;
  baseRepo?: string;
  // Baked into the denoiser at load; only a pipeline load sends them.
  loras?: LoraSpecInput[];
};
type PendingH3Load = {
  repoId: string;
  opts: VideoLoadOptions;
  source: ModelSelectorChangeMeta["source"];
  token: number;
  familyOverrideRequired: boolean;
  allowOversized?: boolean;
};

const H3_BF16_REPO = "MiniMaxAI/MiniMax-H3";

function isH3PipelinePick(repoId: string, kind: string | null | undefined, familyOverride?: string): boolean {
  if (kind !== "pipeline") return false;
  if (familyOverride?.trim().toLowerCase() === "minimax-h3") return true;
  const id = repoId.toLowerCase();
  if (id === H3_BF16_REPO.toLowerCase()) return true;
  const leaf = id.replace(/\\/g, "/").replace(/\/+$/, "").split("/").at(-1) ?? "";
  return leaf === H3_BF16_REPO.split("/")[1].toLowerCase();
}

// What a pick optimistically replaced, restored if the load never takes. Quant label and recipe roll back together.
type PickRevert = {
  prev: string | null;
  steps: number;
  guidance: number;
  commitRecipeClaim?: () => void;
  releaseRecipeClaim?: () => void;
  appliedSteps?: number;
  appliedGuidance?: number;
  modelSeeded?: boolean;
  familySeeded?: boolean;
  size?: { former: [number, number]; chosen: boolean; applied: [number, number]; showFormer: () => void };
};
// Compared by identity, so each load releases only its own.
type LoadHold = { notice: string };
const SWITCHING_MODELS = "Switching models";
const tellClipHere = () =>
  void toast.info("A clip is being made on this computer", {
    description: "Wait for it or cancel it, then pick another model.",
  });
type VideoLoadAdvanced = Pick<
  VideoLoadRequest,
  | "memory_mode"
  | "speed_mode"
  | "attention_backend"
  | "int8_attention"
  | "transformer_cache"
  | "transformer_quant"
  | "text_encoder_quant"
  | "family_override"
  | "gpu_ids"
  | "allow_oversized_load"
  | "local_files_only"
  | "download_dir"
>;

function VideoGate({ children }: { children: ReactNode }) {
  return (
    <div className="diffusion-surface flex h-full min-h-0 min-w-0 flex-1 flex-col items-center justify-center gap-3 pt-[var(--studio-content-top-inset,0px)] text-center text-sm text-muted-foreground">
      {children}
    </div>
  );
}

function tellLateClips(count: number): void {
  toast.info(count === 1 ? translate("clipStop.oneOrdered") : translate("clipStop.manyOrdered", { count }), {
    id: "clips-still-ordered",
    duration: 10_000,
  });
}

/** The root guard never bounces /video: Apple Silicon may be chat-only yet run video, so the
 * page decides from /api/system/hardware. */
export function VideoPage({
  active = true,
  onInitialReady,
}: {
  active?: boolean;
  onInitialReady?: () => void;
}) {
  const hardware = useHardwareInfo();
  const fullInstall = useFullInstallBringsVideo();
  const [fullInstallOpen, setFullInstallOpen] = useState(false);
  const [refusalRead, setRefusalRead] = useState(false);
  const connectedModels = useConnectedVideoModels(active);
  const offerFullInstall =
    fullInstall !== null &&
    hardware.videoUnsupportedReason === "pytorch_not_installed";

  useEffect(() => {
    if (!active || !isTauri) return;
    void checkMediaCodecsOnce(desktopMissingMediaCodecPackages, (command) => {
      toast.warning(translate("desktopShell.mediaCodecs.title"), {
        description: translate("desktopShell.mediaCodecs.description", { command }),
        duration: Infinity,
        action: {
          label: translate("desktopShell.mediaCodecs.copy"),
          onClick: () => void copyToClipboard(command),
        },
      });
    });
  }, [active]);

  if (!hardware.loaded) {
    return (
      <VideoGate>
        <Spinner className="size-5" />
        <span>Checking this machine for video support...</span>
      </VideoGate>
    );
  }

  const refusal = offerFullInstall
    ? "Video generation was left out of this install. Upgrade to the full install to add it."
    : (hardware.videoUnsupportedMessage ?? "Video generation is not supported on this machine.");

  // Only an explicit false means unsupported; older backends send null.
  const refused = hardware.videoSupported === false;
  return (
    <VideoGenerator
      active={active}
      notice={
        refused ? (
          !refusalRead && <div
            role="status"
            className="create-rise create-notice mx-auto flex w-fit max-w-full items-center gap-2 rounded-3xl bg-white px-4 py-2 text-ui-13 shadow-[var(--composer-shadow)] dark:bg-card"
          >
            <span className="min-w-0 text-balance">{refusal} You can still use a cloud model.</span>
            {offerFullInstall && (
              <>
                <Button size="sm" variant="ghost" className="shrink-0" onClick={() => setFullInstallOpen(true)}>
                  Upgrade to full install
                </Button>
                <FullInstallDialog
                  open={fullInstallOpen}
                  onOpenChange={setFullInstallOpen}
                  onConfirm={() => void fullInstall.upgradeToFull()}
                />
              </>
            )}
            <Button
              size="icon-sm"
              variant="ghost"
              aria-label="Dismiss"
              className="-mr-2 shrink-0 rounded-full text-muted-foreground"
              onClick={() => setRefusalRead(true)}
            >
              <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-3.5" />
            </Button>
          </div>
        ) : null
      }
      onInitialReady={onInitialReady}
      connectedModels={connectedModels}
      localRefusal={refused ? refusal : null}
      cpuExperimental={hardware.videoCpuExperimental}
      nativeOnly={hardware.videoNativeOnly}
      restyleNeedsPyTorch={hardware.videoRestyleNeedsPyTorch}
      restyleRefusal={hardware.videoRestyleRefusal}
    />
  );
}

function VideoCpuExperimentalBanner() {
  return (
    <div
      role="status"
      data-testid="video-cpu-experimental"
      className="relative z-40 flex shrink-0 items-start gap-2 border-b border-amber-500/30 bg-amber-500/10 px-4 py-1.5 text-xs leading-snug text-amber-700 dark:text-amber-300"
    >
      <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="mt-px size-3.5 shrink-0" />
      <span>
        <span className="font-medium">CPU (experimental).</span> No supported GPU was found, so
        Developer mode runs video on the CPU. A clip may take hours, use large amounts of RAM and
        freeze the system. Turn it off in Settings, General, Developer mode.
      </span>
    </div>
  );
}

function VideoGenerator({
  active = true,
  notice,
  onInitialReady,
  cpuExperimental = false,
  nativeOnly = false,
  restyleNeedsPyTorch = false,
  restyleRefusal = null,
  connectedModels,
  localRefusal,
}: {
  active?: boolean;
  notice?: ReactNode;
  onInitialReady?: () => void;
  cpuExperimental?: boolean;
  nativeOnly?: boolean;
  restyleNeedsPyTorch?: boolean;
  restyleRefusal?: string | null;
  connectedModels: ConnectedVideoModel[];
  localRefusal: string | null;
}) {
  const initialReadySent = useRef(false);
  const nvfp4Diffusion = useNvfp4Diffusion();
  const nvfp4DiffusionKnown = useNvfp4DiffusionKnown();
  const [quant, setQuant] = useState<string | null>(galleryCache.quant);
  const [prompt, setPrompt] = useState(() => readLastPrompt("video"));
  const [negativeChoice, setNegativeChoice] = useState<NegativeChoice>(null);
  const [negativeOpen, setNegativeOpen] = useState(false);
  const [steps, setSteps] = useState(VIDEO_DEFAULT_GEN.steps);
  const [guidance, setGuidance] = useState(VIDEO_DEFAULT_GEN.guidance);
  const modelSeeded = useRef(false);
  const familySeeded = useRef(false);
  // A preset chosen mid-download outlives the pick's defaults and rollback.
  const pickRecipeSuperseded = useRef<(() => boolean) | null>(null);
  const restoredClip = useRef<RestoredRecipe<VideoFileSettings & Pick<Partial<GalleryVideo>, "generator">> | null>(null);
  const [pickOnTrial, setPickOnTrial] = useState(false);
  // A local load before `busy`: looked up, planned or downloaded. pickOnTrial misses Reapply and Load anyway.
  const [pendingLoad, setPendingLoad] = useState<LoadHold | null>(null);
  const holdForLoad = useCallback((notice: string): LoadHold => {
    const hold = { notice };
    setPendingLoad(hold);
    return hold;
  }, []);
  const releaseLoad = useCallback((hold: LoadHold | undefined) => setPendingLoad((cur) => (cur === hold ? null : cur)), []);
  const [generator, setGenerator] = usePersistedChoice("unsloth_video_run_on", "");
  const cloudBeforePick = useRef("");
  // Chosen by hand: a pick taken back later must not undo it.
  const chooseRunOn = useCallback((id: string) => {
    cloudBeforePick.current = "";
    setGenerator(id);
  }, [setGenerator]);
  const leaveCloud = useCallback(() => {
    cloudBeforePick.current = generator || (quantRevert.current ? cloudBeforePick.current : "");
    setGenerator("");
  }, [generator, setGenerator]);
  const returnToCloud = useCallback(() => {
    if (cloudBeforePick.current) setGenerator(cloudBeforePick.current);
    cloudBeforePick.current = "";
  }, [setGenerator]);
  const revertPick = useCallback((r: PickRevert) => {
    returnToCloud();
    setQuant(r.prev);
    setPickOnTrial(false);
    if (restoredClip.current) restoredClip.current.step = "waiting";
    setPendingModelDefaults(null);
    // Equality cannot tell untouched from the same number chosen again.
    if (!pickRecipeSuperseded.current?.()) {
      setSteps((cur) => (cur === r.appliedSteps ? r.steps : cur));
      setGuidance((cur) => (cur === r.appliedGuidance ? r.guidance : cur));
      const [width, height] = resolutionIntentRef.current;
      if (r.size && width === r.size.applied[0] && height === r.size.applied[1]) r.size.showFormer();
    }
    if (r.modelSeeded != null) modelSeeded.current = r.modelSeeded;
    if (r.familySeeded != null) familySeeded.current = r.familySeeded;
    pickRecipeSuperseded.current = null;
    dismissModelSettings("video");
    r.releaseRecipeClaim?.();
    r.releaseRecipeClaim = undefined;
  }, [returnToCloud]);
  const [pendingModelDefaults, setPendingModelDefaults] = useState<{
    steps: number;
    guidance: number;
    model: ModelRef;
  } | null>(null);
  const [seed, setSeed] = useState("");
  const [runs, setRuns] = useState(1);
  const hosted = findConnectedVideo(connectedModels, generator);
  const [connectedSettings, setConnectedSettings] = useState<ConnectedVideoSettings>(() => {
    try {
      return parseConnectedSettings(localStorage.getItem(CONNECTED_SETTINGS_KEY));
    } catch {
      return parseConnectedSettings(null);
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(CONNECTED_SETTINGS_KEY, JSON.stringify(connectedSettings));
    } catch {
      // Storage can be disabled.
    }
  }, [connectedSettings]);
  const externalModels = useMemo<ExternalModelOption[]>(
    () =>
      connectedModels.map((m, order) => ({
        order,
        id: connectedVideoId(m),
        name: m.label,
        description: m.note,
        providerId: m.provider_id,
        providerName: m.provider_name,
        providerType: m.provider_type,
      })),
    [connectedModels],
  );
  const [addingRuns, setAddingRuns] = useState(false);
  const runsStopped = useRef(false);
  const allStopped = useRef(0);
  const runsQueued = useRef<Promise<void>>(Promise.resolve());
  const [sessionSeed, setSessionSeed] = useState<number | null>(null);
  const [matchSource, setMatchSource] = useState(false);
  const restoredSizeRef = useRef(false);
  // The clip last restored, for the sampler of the same clip made again.
  const lastRestored = useRef<VideoFileSettings | null>(null);
  const [resolutionIntent, setResolutionIntent] = useState<[number, number]>(
    FALLBACK_RESOLUTION_PRESETS[0]!,
  );
  const [aspect, setAspect] = useState(() => matchAspect(...FALLBACK_RESOLUTION_PRESETS[0]!).key);
  // A family's first-render size must not replace a chosen/restored one.
  const resolutionChosen = useRef(false);
  // The clip whose size the form holds, until another size is chosen.
  const sizeOfClip = useRef<Pick<VideoFileSettings, "model" | "conditioning"> | null>(null);
  // The size chosen by hand on the last visit: the stored form does not say who set its size.
  const [storedHandSize, storeHandSize] = usePersistedChoice("unsloth_video_hand_size", "");
  const handSize = useRef<string | null>(storedHandSize);
  const [storedHandLength, storeHandLength] = usePersistedChoice("unsloth_video_hand_length", "");
  const handLength = useRef<string | null>(storedHandLength);
  const durationChosen = useRef(false);
  const [sizePicked, setSizePicked] = useState(false);
  const resolutionIntentRef = useRef(resolutionIntent);
  useEffect(() => {
    resolutionIntentRef.current = resolutionIntent;
  }, [resolutionIntent]);
  const [portrait, setPortrait] = useState(false);
  const arriving = usePressWhileArriving<{ form: ClipForm; model: string; drawn: boolean }>("Your video is made");
  const { drop: dropArriving, pressed, press, forget: dropPress } = arriving;
  const referenceLanding = useRef<Promise<void>>(Promise.resolve());
  const [firstFrame, storeFirstFrame] = useState<string | null>(null);
  const [lastFrame, storeLastFrame] = useState<string | null>(null);
  const setFirstFrame = useCallback((next: string | null) => {
    dropArriving("start");
    storeFirstFrame(next);
  }, [dropArriving]);
  const setLastFrame = useCallback((next: string | null) => {
    dropArriving("end");
    storeLastFrame(next);
  }, [dropArriving]);
  const [continuationClip, setContinuationClip] = useState<ReferenceMedia | null>(null);
  const [continuationKeep, setContinuationKeep] = useState<VideoContinuationKeep>("last");
  const [keyframeAspect, setKeyframeAspect] = useState<[number, number] | null>(null);
  const [measuredSource, setMeasuredSource] = useState<string | null>(null);
  // Separate lists keep Ref2VA's request order: image, video, audio.
  const [referenceImages, setReferenceImages] = useState<StagedReferenceImage[]>([]);
  const [cropPictureIndex, setCropPictureIndex] = useState<number | null>(null);
  const [referenceVideos, setReferenceVideos] = useState<
    Array<{
      video: ReferenceMedia;
      audio: ReferenceMedia | null;
      trimStartSeconds: number | null;
      trimEndSeconds: number | null;
    }>
  >([]);
  const [referenceAudios, setReferenceAudios] = useState<ReferenceMedia[]>([]);
  const [referenceImageSize, setReferenceImageSize] = useState<"match" | "max">("match");
  // Remounting pickers on Restore drops files still being read.
  const [restoreGeneration, setRestoreGeneration] = useState(0);
  const [flowShift, setFlowShift] = useState<number | null>(null);
  const [audioFlowShift, setAudioFlowShift] = useState<number | null>(null);
  const [numFrames, setNumFrames] = useState(
    FALLBACK_FRAME_STEP * 3 + FALLBACK_FRAME_OFFSET,
  );
  const [durationIntentSeconds, setDurationIntentSeconds] = useState(
    numFrames / FALLBACK_FPS,
  );
  const [fpsPick, setFpsPick] = useState<FpsPick | null>(null);
  // Boxed so a null rate (family default) still waits for the family.
  const [pendingPresetFps, setPendingPresetFps] = useState<{ fps: number | null } | null>(null);
  const [loadProbed, setLoadProbed] = useState(false);
  const [recoveringVideo, setRecoveringVideo] = useState(true);
  const [livePreviewOff, setLivePreviewOff] = usePersistedToggle("unsloth_video_live_preview_off");
  const livePreview = !livePreviewOff;
  const [memoryMode, setMemoryMode] = useState<"auto" | "fast" | "balanced" | "low_vram">("auto");
  const [selectedGpu, setSelectedGpu] = usePersistedChoice(
    "unsloth_video_gpu_choice",
    "auto",
  );
  const gpuChoices = useDiffusionGpuChoices();
  const [speedMode, setSpeedMode] = useState<"auto" | "off" | "eager" | "default" | "max">("auto");
  const [attentionBackend, setAttentionBackend] = useState<
    "auto" | "native" | "cudnn" | "flash3" | "sage"
  >("auto");
  const [int8Attention, setInt8Attention] = useState<Int8AttentionChoice>("auto");
  const [transformerCache, setTransformerCache] = useState<"auto" | "off" | "fbcache" | "static">("auto");
  const [transformerQuant, setTransformerQuant] = useState<
    "auto" | "none" | "fp8" | "int8" | "nvfp4" | "mxfp8"
  >("auto");
  // "auto" is the family default encoder; "none" pins dense bf16.
  const [textEncoderQuant, setTextEncoderQuant] = useState<
    "auto" | NonNullable<VideoLoadAdvanced["text_encoder_quant"]>
  >("auto");
  useEffect(() => {
    setTransformerQuant((v) => nvfp4SelectionFallback(v, nvfp4DiffusionKnown, nvfp4Diffusion));
    setTextEncoderQuant((v) => nvfp4SelectionFallback(v, nvfp4DiffusionKnown, nvfp4Diffusion));
  }, [nvfp4Diffusion, nvfp4DiffusionKnown, transformerQuant, textEncoderQuant]);
  const [loraSelection, setLoraSelection] = useState<LoraSpecInput[]>([]);
  const [loraCatalog, setLoraCatalog] = useState<DiffusionLoraInfo[]>([]);

  const [busy, setBusy] = useState<Busy>(null);
  const [followed, setFollowed] = useState<FollowedClip | null>(null);
  const generating = followed !== null;
  const [stopping, setStopping] = useState(false);
  useEffect(() => {
    if (!generating) setStopping(false);
  }, [generating]);
  const [orderAsk, setOrderAsk] = useState<OrderAsk | null>(null);
  const submittedAt = useRef<number | null>(null);
  const unanswered = useRef<VideoGenerateRequest | null>(null);
  const [genProgress] = useState(() => createRunProgress<VideoGenerateProgress>());
  const setGenStep = genProgress.set;
  const genPollTimer = useRef<ReturnType<typeof setInterval> | null>(null);
  const [queuedVideo, setQueuedVideo] = useState<QueuedVideo | null>(null);
  const queuePollTimer = useRef<ReturnType<typeof setInterval> | null>(null);
  const queuedIdRef = useRef<string | null>(null);
  const genVideoId = useRef<string | null>(null);
  const admitting = useRef(false);
  const cancelOnAdmit = useRef(false);
  const genVisibilityListener = useRef<(() => void) | null>(null);
  const [status, setStatus] = useState<VideoStatus | null>(null);
  const { showPrecisionOf, precisionFor, residentPrecision, reseedPrecision, restoredModel } = useRestoredPrecision(
    { transformerQuant, textEncoderQuant },
    (choice) => {
      setTransformerQuant(choice.transformerQuant);
      setTextEncoderQuant(choice.textEncoderQuant);
    },
    status,
    ggufQuantLabel,
  );
  const { familyOverride, setFamilyOverride, familySelect, opaqueKind, selectorModelId } = useFamilyOverride(status, status?.supported_families);
  const [selectorOpen, setSelectorOpen] = useState(false);
  const videoCatalog = useVideoCatalog();
  const mediaCards = useMediaLoadCards("video", {
    open: active && selectorOpen,
    catalog: videoCatalog,
    gpu: selectedGpu,
    transformerQuant,
    textEncoderQuant,
    speedMode,
  });
  const mediaCard = cardForRow(mediaCards.answer);
  const hostClass = useHostClass(mediaCard);
  const videoModels = useVideoModels(useMediaHost(mediaCard, selectorOpen));
  const offersOf = useDownloadOffers("video", mediaCard);
  const [pageMode, setPageMode] = useState<"create" | "restyle" | "train">("create");
  const recipeOpen = useCreateView((s) => s.recipeOpen);
  useEffect(() => {
    if (active && recipeOpen) setPageMode("create");
  }, [active, recipeOpen]);
  const [trainMounted, setTrainMounted] = useState(false);
  if (pageMode === "train" && !trainMounted) setTrainMounted(true);
  // Restyle stays mounted: its poll saves finished restyles to the gallery.
  const [restyleMounted, setRestyleMounted] = useState(false);
  if (pageMode === "restyle" && !restyleMounted) setRestyleMounted(true);
  const [restyleRecipe, setRestyleRecipe] = useState<RestyleRecipe | null>(null);
  const [trainFamilies, setTrainFamilies] = useState<TrainFamilyOption[]>([]);
  const [trainFamilyName, setTrainFamilyName] = useState(FIRST_FAMILY.video);
  const [trainModelPicked, setTrainModelPicked] = useState(false);
  const [trainBaseChoice, setTrainBaseChoice] = useState("");
  const navigateToImages = useNavigate();
  const canTrain = !nativeOnly && localRefusal === null;
  const trainBlocked = useVideoTrainBlocked(localRefusal);
  const trainNeedsPyTorch = useTrainNeedsPyTorch("video");
  const trainUnchecked = useTrainUnchecked("video");
  const tourSteps = useMemo(
    () => buildVideoTourSteps({ pageMode: pageMode === "train" ? "train" : "create", canTrain }),
    [pageMode, canTrain],
  );
  const [pendingH3Load, setPendingH3Load] = useState<PendingH3Load | null>(null);
  const tour = useGuidedTourController({
    id: "video",
    steps: tourSteps,
    enabled: active,
  });
  const [savedSeed, setSavedSeed] = useState<number | null>(null);
  const setViewing = useCreateView((s) => s.setViewing);
  const fullWidth = useCreateView((s) => s.fullWidth);
  const railPane = useToolRailPane(fullWidth);
  const { rootStyle: railRootStyle } = useMediaRailWidth("video");
  const isMounted = useRef(true);
  const pollTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [closedLoad, setClosedLoad] = useState<VideoLoadProgress | null>(null);
  // What the load POST unloaded to make room, shown on the "Model loaded" toast it ends with.
  const pendingEvicted = useRef<EvictedSlot[]>([]);
  const lastLoadSig = useRef<string | null>(null);
  const quantRevert = useRef<PickRevert | null>(null);
  // Staging sets no `busy`, so a second pick can overwrite quantRevert mid-plan.
  const stagedQuantRevert = useRef<PickRevert | null>(null);
  const pickSeq = useRef(0);
  const oversizedLoadOnce = useRef(false);
  const lastLoadAttempt = useRef<{ overrideSent: boolean; retry: () => void } | null>(null);
  const retryLoadRef = useRef<((repoId: string, opts: VideoLoadOptions, pinned?: VideoLoadAdvanced) => Promise<boolean>) | null>(null);
  const { offer: offerLoadAnyway, dismiss: dismissLoadAnyway, dialog: loadAnywayDialog } = useLoadAnywayPrompt();
  const [pickGuard] = useState(createPickGuard);

  const [loadToast] = useState(() =>
    createMediaLoadToast<VideoLoadProgress>({
      toastOptions: loadToastArgs,
      onClosedChange: setClosedLoad,
    }),
  );
  const dismissLoadToast = loadToast.dismiss;
  const pickToast = useDiffusionPickToast();
  const { requestConsent, consentDialog } = useImageDownloadConsent();
  // The files of an offer taken in that window: its own load does not ask again.
  const agreedOffer = useRef<string | null>(null);
  const takeOfferRef = useRef<(offer: DownloadOffer) => void>(() => {});
  const pendingConsent = useRef<AbortController | null>(null);
  useEffect(() => {
    if (!active) pendingConsent.current?.abort();
  }, [active]);

  const cancelSeq = useRef(0);
  // Compensating unload has no identity: never fire it once a newer load owns the page.
  const loadSeq = useRef(0);
  // begin_load refuses a second live load, so a new pick must await this.
  const pendingStart = useRef<Promise<unknown> | null>(null);
  const pendingUnload = useRef<Promise<boolean> | null>(null);

  const loadTrackingRestored = useRef(false);

  const dropResidentState = useCallback(() => {
    // Cancel, not release, or a resolving pick reloads what was just ejected.
    pickGuard.cancel();
    pickToast.dismissAll();
    setPendingLoad(null);
    cancelSeq.current += 1;
    if (pollTimer.current) clearTimeout(pollTimer.current);
    pollTimer.current = null;
    dismissLoadToast();
    lastLoadSig.current = null;
    if (quantRevert.current) {
      revertPick(quantRevert.current);
      quantRevert.current = null;
    }
  }, [dismissLoadToast, pickGuard, pickToast, revertPick]);

  useEffect(() => {
    galleryCache.quant = quant;
  }, [quant]);

  const lastSeed = sessionSeed ?? savedSeed;
  const resolutionPresets = useMemo<Array<[number, number]>>(() => {
    const presets = status?.defaults?.resolution_presets;
    if (presets && presets.length > 0) {
      return presets.map((p) => [p[0], p[1]] as [number, number]);
    }
    return FALLBACK_RESOLUTION_PRESETS;
  }, [status?.defaults?.resolution_presets]);
  const sizeLimits = useMemo(
    () => videoSizeLimits(status?.defaults, resolutionPresets),
    [status?.defaults, resolutionPresets],
  );
  const videoSize = useMemo(
    () => heldVideoSize(resolutionIntent[0], resolutionIntent[1], sizeLimits),
    [resolutionIntent, sizeLimits],
  );

  const frameStep = status?.defaults?.frame_step ?? FALLBACK_FRAME_STEP;
  const frameOffset = status?.defaults?.frame_offset ?? FALLBACK_FRAME_OFFSET;
  const fpsOptions = useMemo(() => videoFpsOptions(status?.defaults), [status?.defaults]);
  const loadedFamily = status?.loaded ? status.family : null;
  // Family-scoped in render: a reset effect would land after the next family's defaults seed.
  const fps = resolveVideoFps(status?.defaults, pickedFpsFor(fpsPick, loadedFamily));
  const setPickedFps = useCallback(
    (picked: number) => {
      setPendingPresetFps(null);
      setFpsPick({ family: loadedFamily, fps: picked });
    },
    [loadedFamily],
  );
  const durationTargets =
    status?.defaults?.duration_presets ?? FALLBACK_DURATION_TARGETS;
  const minFrames = status?.defaults?.min_num_frames;
  const maxFrames = status?.defaults?.max_num_frames;

  const durationOptions = useMemo<Array<{ frames: number; seconds: number }>>(
    () =>
      videoDurationOptions(durationTargets, fps, frameStep, frameOffset, minFrames, maxFrames),
    [frameStep, frameOffset, fps, durationTargets, minFrames, maxFrames],
  );

  const { first: supportsFirstFrame, last: supportsLastFrame } = hosted
    ? { first: hosted.supports_first_frame, last: hosted.supports_last_frame }
    : keyframeSupport(status);
  const modelKnown = hosted !== null || status?.loaded === true;
  const supportsKeyframes = supportsFirstFrame || supportsLastFrame;
  const canvasKeyframe = firstFrame ?? lastFrame;

  const supportsReferences = !hosted && status?.supports_references === true;
  const hasReferenceRoom = hasReferenceCapacity(
    referenceImages.length,
    referenceVideos.length,
    referenceAudios.length,
  );
  const canPickReferenceSize = supportsReferences && status?.engine !== "sd_cpp";

  const supportsContinuation = !hosted && supportsVideoContinuation(status);
  const supportsNegative = hosted ? hosted.supports_negative_prompt : status?.supports_cfg !== false;
  const refusesReferences = status?.loaded === true && !supportsReferences;
  const liveInputs = useRef({ firstFrame, lastFrame, continuationClip, refusesReferences });
  liveInputs.current = { firstFrame, lastFrame, continuationClip, refusesReferences };
  const dropContinuationClip = useCallback((why: string) => {
    if (!liveInputs.current.continuationClip) return;
    setContinuationClip(null);
    toast.info(`Removed the clip to continue: ${why}`);
  }, []);
  useEffect(() => {
    if (!canPickReferenceSize) setReferenceImageSize("match");
  }, [canPickReferenceSize]);

  const [heldStart, setHeldStart] = useState<VideoStart | null>(null);
  const continued = useRef<VideoStart | null>(null);
  const offeredStart = useVideoStartHandoffStore((s) => s.pending);
  const [startFrom, setStartFrom] = useState<"animate" | "continue">("animate");
  const [picking, setPicking] = useState<"animate" | "continue" | null>(null);
  const holdStart = useCallback((start: VideoStart, from: "animate" | "continue" = "animate") => {
    setPageMode("create");
    showComposer();
    setStartFrom(from);
    dropArriving("start");
    setHeldStart(start);
    // In the same drawing: a clip removed after it would count as a removed input and forget the press.
    if (supportsFirstFrame) dropContinuationClip("a start frame replaces it");
    if (start.prompt) setPrompt((current) => (current.trim() ? current : (start.prompt ?? "")));
  }, [dropArriving, dropContinuationClip, supportsFirstFrame]);
  useEffect(() => {
    if (!active || !offeredStart) return;
    const start = useVideoStartHandoffStore.getState().take();
    if (start) holdStart(start);
  }, [active, holdStart, offeredStart]);
  useEffect(() => {
    if (!heldStart || !supportsFirstFrame) return;
    setFirstFrame(heldStart.dataUrl);
    continued.current = heldStart;
    dropContinuationClip("a start frame replaces it");
    setRestoreGeneration((n) => n + 1);
    setHeldStart(null);
  }, [dropContinuationClip, heldStart, setFirstFrame, supportsFirstFrame]);
  useEffect(() => {
    if (!modelKnown || supportsFirstFrame || !firstFrame) return;
    setHeldStart((held) => held ?? { dataUrl: firstFrame });
    setFirstFrame(null);
  }, [firstFrame, modelKnown, setFirstFrame, supportsFirstFrame]);
  const forgetEndFrame = useSetAside({
    usable: modelKnown ? supportsLastFrame : null,
    value: lastFrame,
    free: !continuationClip,
    put: setLastFrame,
    what: "the end frame",
  });
  const forgetClip = useSetAside({
    usable: status?.loaded ? supportsContinuation : null,
    value: continuationClip,
    free: !(firstFrame || lastFrame || heldStart),
    put: setContinuationClip,
    what: "the clip to continue",
  });
  const references = useMemo(
    () =>
      referenceImages.length + referenceVideos.length + referenceAudios.length > 0
        ? { images: referenceImages, videos: referenceVideos, audios: referenceAudios }
        : null,
    [referenceImages, referenceVideos, referenceAudios],
  );
  const forgetReferences = useSetAside({
    usable: supportsReferences ? true : refusesReferences ? false : null,
    value: references,
    free: true,
    put: (next) => {
      setReferenceImages(next?.images ?? []);
      setReferenceVideos(next?.videos ?? []);
      setReferenceAudios(next?.audios ?? []);
      setCropPictureIndex(null);
    },
    what: "your references",
  });
  const forgetAside = useCallback(() => {
    forgetEndFrame();
    forgetClip();
    forgetReferences();
  }, [forgetEndFrame, forgetClip, forgetReferences]);
  const chosen = useRef({ heldStart, firstFrame, lastFrame, continuationClip });
  chosen.current = { heldStart, firstFrame, lastFrame, continuationClip };
  const openCreate = useCallback(() => {
    const before = chosen.current;
    const start = continued.current?.dataUrl === before.firstFrame ? continued.current : null;
    setPicking(null);
    forgetAside();
    setHeldStart(null);
    setFirstFrame(null);
    setLastFrame(null);
    setContinuationClip(null);
    if (!Object.values(before).some(Boolean)) return null;
    return () => {
      if (Object.values(chosen.current).some(Boolean)) return;
      setHeldStart(before.heldStart ?? start ?? (before.firstFrame ? { dataUrl: before.firstFrame } : null));
      setLastFrame(before.lastFrame);
      setContinuationClip(before.continuationClip);
    };
  }, [forgetAside, setFirstFrame, setLastFrame]);
  const canvasClip = canvasKeyframe ? null : supportsContinuation ? (continuationClip?.dataUrl ?? null) : null;
  const canvasSource = canvasKeyframe ?? canvasClip;
  useEffect(() => {
    if (!canvasSource) {
      setKeyframeAspect(null);
      setMeasuredSource(null);
      return;
    }
    let cancelled = false;
    const done = (size: [number, number] | null) => {
      if (cancelled) return;
      setKeyframeAspect(size && size[0] > 0 && size[1] > 0 ? size : null);
      setMeasuredSource(canvasSource);
    };
    if (canvasKeyframe) {
      const img = new Image();
      img.onload = () => done([img.naturalWidth, img.naturalHeight]);
      img.onerror = () => done(null);
      img.src = canvasKeyframe;
    } else {
      const media = document.createElement("video");
      media.preload = "metadata";
      media.onloadedmetadata = () => done([media.videoWidth, media.videoHeight]);
      media.onerror = () => done(null);
      media.src = canvasSource;
    }
    return () => {
      cancelled = true;
    };
  }, [canvasSource, canvasKeyframe]);

  const matchedResolution = useMemo(
    () =>
      keyframeAspect
        ? matchedCanvasAtSize(keyframeAspect[0], keyframeAspect[1], status?.defaults, videoSize)
        : null,
    [keyframeAspect, status?.defaults, videoSize],
  );

  const shapeRefused = !hosted && pictureShapeRefused(keyframeAspect, status?.defaults);
  // A refused shape stays on Match: no size goes out, and the server says why instead of cropping it to another shape.
  const sourceSized = matchSource && canvasSource != null && (matchedResolution != null || shapeRefused);
  const keepsCanvas = status?.defaults?.keyframe_keeps_canvas === true;
  const shownSize = (sourceSized && matchedResolution) || videoSize;

  const familyNegative = status?.defaults?.negative_prompt ?? "";
  const modelNegative = !hosted && usesNegativePrompt(guidance) ? familyNegative : "";
  const videoPresetParams = useMemo<VideoGenerationPresetParams>(() => {
    const { negativePrompt, negativeCleared } = storedNegative(negativeChoice);
    // The picture's size goes with the picture: the next clip or visit starts from the form's own.
    return {
      negativePrompt,
      width: videoSize[0],
      height: videoSize[1],
      durationSeconds: durationIntentSeconds,
      steps,
      guidance,
      flowShift,
      audioFlowShift,
      fps: pendingPresetFps ? pendingPresetFps.fps : status?.defaults != null && fpsOptions ? fps : null,
      negativeCleared,
    };
  }, [audioFlowShift, durationIntentSeconds, flowShift, fps, fpsOptions, guidance, pendingPresetFps, status?.defaults, negativeChoice, videoSize, steps]);
  const defaultSteps = status?.defaults?.steps;
  const defaultGuidance = status?.defaults?.guidance;
  const fixedNote = fixedRecipeNote(status?.defaults, steps, guidance);
  const distilledNote = fixedNote ?? guidanceNote(defaultGuidance, guidance);
  const familyDefaultFrames = status?.defaults?.num_frames;
  const defaultFlowShift = status?.defaults?.flow_shift ?? null;
  const defaultAudioFlowShift = status?.defaults?.audio_flow_shift ?? null;
  const familyFps = status?.defaults?.fps ?? FALLBACK_FPS;
  const statusKnown = presetFamilyKnown(status?.defaults, busy === "loading" || !loadProbed);
  const presetFps = useCallback(
    (stored: number | null | undefined) =>
      !statusKnown
        ? (stored ?? null)
        : fpsOptions
          ? (presetVideoFps(fpsOptions, stored) ?? familyFps)
          : null,
    [familyFps, fpsOptions, statusKnown],
  );
  useEffect(() => {
    if (!statusKnown || pendingPresetFps == null) return;
    const rate = resolvePresetFps(fpsOptions, pendingPresetFps.fps, familyFps);
    setPendingPresetFps(null);
    if (rate != null) setPickedFps(rate);
  }, [familyFps, fpsOptions, pendingPresetFps, setPickedFps, statusKnown]);
  const presetDurationOptions = useCallback(
    (rate: number | null) =>
      rate == null || rate === fps
        ? durationOptions
        : videoDurationOptions(durationTargets, rate, frameStep, frameOffset, minFrames, maxFrames),
    [durationOptions, durationTargets, fps, frameOffset, frameStep, maxFrames, minFrames],
  );
  const reportedSettings =
    defaultSteps != null && defaultGuidance != null
      ? { steps: defaultSteps, guidance: defaultGuidance, fromLora: status?.defaults?.from_lora }
      : null;
  const residentModel = loadedModelRef(
    status,
    explicitFamily(resolvedFamilyOverrideSelection(status?.resolved?.family_override)),
  );
  const {
    steps: residentSteps,
    guidance: residentGuidance,
    width: residentWidth,
    height: residentHeight,
  } = (residentModel ? modelSettings("video", residentModel, reportedSettings).start : {}) as Partial<Recipe>;
  const shownModel = pendingModelDefaults?.model ?? residentModel;
  const shownSettings = useModelSettings("video", shownModel, pendingModelDefaults ?? reportedSettings);
  const { steps: startSteps, guidance: startGuidance, width: startWidth, height: startHeight } =
    shownSettings?.start ?? (VIDEO_DEFAULT_GEN as Partial<Recipe> & typeof VIDEO_DEFAULT_GEN);
  const videoDefaultRecipe = useMemo<VideoGenerationPresetParams>(() => {
    const resolution =
      startWidth && startHeight
        ? [startWidth, startHeight]
        : (defaultVideoResolution(status?.defaults, resolutionPresets) ?? [768, 512]);
    const defaultOptions = presetDurationOptions(fpsOptions ? familyFps : null);
    const defaultDuration = familyDefaultFrames
      ? defaultOptions[
          closestDurationIndex(defaultOptions, familyDefaultFrames / (fpsOptions ? familyFps : fps))
        ]?.seconds
      : status?.loaded
        ? durationOptions[2]?.seconds ?? durationOptions[0]?.seconds ?? 3
        : durationOptions[0]?.seconds ?? 1;
    return {
      negativePrompt: "",
      width: resolution[0],
      height: resolution[1],
      durationSeconds: defaultDuration,
      steps: startSteps,
      guidance: startGuidance,
      flowShift: defaultFlowShift,
      audioFlowShift: defaultAudioFlowShift,
      fps: presetFps(null),
      negativeCleared: null,
    };
  }, [presetFps, presetDurationOptions, familyFps, fpsOptions, defaultAudioFlowShift, defaultFlowShift, durationOptions, familyDefaultFrames, fps, resolutionPresets, startGuidance, startHeight, startSteps, startWidth, status?.defaults, status?.loaded]);
  const applyVideoPresetParams = useCallback(
    (params: VideoGenerationPresetParams, named?: boolean) => {
      restoredClip.current = null;
      restoredSizeRef.current = false;
      const size = heldVideoSize(params.width, params.height, sizeLimits);
      const rate = presetFps(params.fps);
      const options = presetDurationOptions(rate);
      const durationIndex = closestDurationIndex(options, params.durationSeconds);
      const durationFrames = options[durationIndex]?.frames ?? options[0]?.frames ?? numFrames;
      if (!statusKnown) setPendingPresetFps({ fps: rate });
      else if (rate != null) setPickedFps(rate);
      setResolutionIntent(size);
      resolutionChosen.current = named ?? handSize.current === `${params.width}x${params.height}`;
      sizeOfClip.current = null;
      handSize.current = null;
      const matched = videoSizeAspect(size[0], size[1], sizeLimits, ASPECT_RATIOS);
      setAspect(matched.key);
      setPortrait(matched.portrait);
      setMatchSource((on) => on && keepsCanvas);
      // The stored length is rounded differently while no model is loaded.
      const sameLength = handLength.current && Math.abs(Number(handLength.current) - params.durationSeconds) < 0.25;
      if (params === videoDefaultRecipe) durationChosen.current = false;
      else if (named || sameLength) durationChosen.current = true;
      handLength.current = null;
      if (!durationChosen.current) storeHandLength("");
      else if (named) storeHandLength(String(params.durationSeconds));
      setDurationIntentSeconds(params.durationSeconds);
      setNegativeChoice(negativeFromStored(params));
      if (params.negativePrompt) setNegativeOpen(true);
      setNumFrames(durationFrames);
      setSteps(params.steps);
      setGuidance(params.guidance);
      setFlowShift(params.flowShift);
      setAudioFlowShift(params.audioFlowShift);
      return { ...params, fps: rate };
    },
    [keepsCanvas, numFrames, presetDurationOptions, presetFps, setPickedFps, sizeLimits, statusKnown, storeHandLength, videoDefaultRecipe],
  );
  const normalizeVideoPresetParams = useCallback(
    (params: VideoGenerationPresetParams) => {
      const resolution = heldVideoSize(params.width, params.height, sizeLimits);
      const rate = presetFps(params.fps);
      const options = presetDurationOptions(rate);
      const duration =
        options[closestDurationIndex(options, params.durationSeconds)]?.seconds ?? params.durationSeconds;
      return {
        ...params,
        width: resolution[0],
        height: resolution[1],
        durationSeconds: duration,
        fps: rate,
        // Without a text of the model's own, a cleared field is an untouched one.
        negativeCleared: (familyNegative && params.negativeCleared) || null,
      };
    },
    [familyNegative, presetDurationOptions, presetFps, sizeLimits],
  );
  // Until the load starts, the form's recipe is only on trial: a closed page comes back with the one before it.
  const deferRecipeSave = useCallback(
    () => pickOnTrial && busy !== "loading" && !pickRecipeSuperseded.current?.(),
    [busy, pickOnTrial],
  );
  const videoPresets = useMediaGenerationPresets({
    deferRecipeSave,
    kind: "video",
    defaultParams: videoDefaultRecipe,
    currentParams: videoPresetParams,
    applyParams: applyVideoPresetParams,
    normalizeParams: normalizeVideoPresetParams,
    untouchedIsFresh: true,
  });
  useEffect(() => {
    if (videoPresets.hydrated) storeHandSize(resolutionChosen.current ? `${videoSize[0]}x${videoSize[1]}` : "");
  }, [sizePicked, storeHandSize, videoPresets.activePreset, videoPresets.hydrated, videoSize]);
  const claimVideoRecipe = videoPresets.claimRecipe;
  const videoFormClaimId = videoPresets.formClaimId;
  const formSettings = useRef<{ steps: number; guidance: number }>(VIDEO_DEFAULT_GEN);
  useLayoutEffect(() => {
    formSettings.current = { steps, guidance };
  }, [steps, guidance]);
  const showResolution = useCallback(
    (size: [number, number]) => {
      setResolutionIntent(size);
      const matched = videoSizeAspect(size[0], size[1], sizeLimits, ASPECT_RATIOS);
      setAspect(matched.key);
      setPortrait(matched.portrait);
    },
    [sizeLimits],
  );
  const applyVideoModelDefaults = useCallback(
    (repoId: string, effectiveFamilyOverride = familyOverride, loadId?: string) => {
      const revert = quantRevert.current;
      const repick = revert?.releaseRecipeClaim !== undefined;
      if (revert && !revert.releaseRecipeClaim) {
        const claim = claimVideoRecipe();
        revert.commitRecipeClaim = claim.commit;
        revert.releaseRecipeClaim = claim.release;
      }
      const claimedAt = videoFormClaimId();
      pickRecipeSuperseded.current = () => videoFormClaimId() !== claimedAt;
      const forcedFamily = explicitFamily(effectiveFamilyOverride);
      const saved = savedSettingsFor("video", repoId);
      const builtIn = videoDefaultsFor(videoDefaultsKeyFor(repoId, effectiveFamilyOverride), forcedFamily);
      const recommended = saved ?? (forcedFamily ? null : recommendedSettingsFor(repoId, "video")) ?? builtIn;
      const model = { repoId, family: effectiveFamilyOverride };
      setPendingModelDefaults({ ...builtIn, model });
      if (revert) {
        setPickOnTrial(true);
        revert.modelSeeded ??= modelSeeded.current;
        revert.familySeeded ??= familySeeded.current;
      }
      // revertPick restores both markers so a saved recipe can still outrank discovered residents.
      modelSeeded.current = true;
      familySeeded.current = true;
      if (pickKeepsRestored(restoredClip.current, repick, repoId, null, loadId)) {
        pickRecipeSuperseded.current = () => true;
        return;
      }
      setSteps(recommended.steps);
      setGuidance(recommended.guidance);
      const savedSize: [number, number] | null =
        saved?.width && saved.height ? [saved.width, saved.height] : null;
      const chosen = resolutionChosen.current;
      if (savedSize) {
        if (revert) {
          const former = revert.size?.former ?? resolutionIntentRef.current;
          const formerChosen = revert.size?.chosen ?? chosen;
          const showFormer = () => {
            resolutionChosen.current = formerChosen;
            showResolution(former);
          };
          revert.size = { former, chosen: formerChosen, applied: savedSize, showFormer };
        }
        // The next model does not inherit this model's size.
        resolutionChosen.current = false;
        showResolution(savedSize);
      }
      if (revert) {
        revert.appliedSteps = recommended.steps;
        revert.appliedGuidance = recommended.guidance;
      }
      const [width, height] = resolutionIntentRef.current;
      const before = { ...formSettings.current, ...(savedSize && { width, height }) };
      const after = {
        steps: recommended.steps,
        guidance: recommended.guidance,
        ...(savedSize && { width: savedSize[0], height: savedSize[1] }),
      };
      const untouched =
        sameSettings(formSettings.current, VIDEO_DEFAULT_GEN) && !(savedSize && chosen);
      if (sameSettings(before, after) || untouched) return;
      announceModelSettings("video", model, after, () => {
        claimVideoRecipe().commit();
        setSteps(before.steps);
        setGuidance(before.guidance);
        if (savedSize) {
          resolutionChosen.current = chosen;
          showResolution([width, height]);
        }
      });
    },
    [claimVideoRecipe, familyOverride, showResolution, videoFormClaimId],
  );

  const autoMatchSource = keyframeSelectsMatchSource(status?.defaults);
  const startStretch =
    !hosted && keepsCanvas && firstFrame && keyframeAspect && !sourceSized ? stretchFactor(keyframeAspect, videoSize) : 1;
  // Memoised so handleGenerate never sends a stale matchedResolution.
  const generateCanvas = useMemo(
    () => requestCanvas(sourceSized, matchedResolution, videoSize, keepsCanvas),
    [keepsCanvas, matchedResolution, sourceSized, videoSize],
  );
  const hadKeyframeRef = useRef(false);
  useEffect(() => {
    const has = canvasSource != null;
    if (has === hadKeyframeRef.current) return;
    if (has && !matchedResolution && !shapeRefused) return;
    hadKeyframeRef.current = has;
    // A restored clip's own size stays when its picture is added again, where this model can draw it.
    const drawable = videoSize[0] === resolutionIntent[0] && videoSize[1] === resolutionIntent[1];
    const matches = matchedResolution?.[0] === videoSize[0] && matchedResolution[1] === videoSize[1];
    const keepsRestored = restoredSizeRef.current && (keepsCanvas || (drawable && !matches));
    setMatchSource(has && autoMatchSource && !keepsRestored);
    if (has) restoredSizeRef.current = false;
  }, [autoMatchSource, canvasSource, keepsCanvas, matchedResolution, resolutionIntent, shapeRefused, videoSize]);

  const restoredClipLanded = useCallback(
    (loaded: VideoStatus | null) =>
      restoredClip.current !== null && restoredModelLanded(restoredClip.current, loaded, ggufQuantLabel),
    [],
  );
  const prevFamilyRef = useRef<string | null>(null);
  const sizedModel = useRef("");
  const prevFpsRef = useRef(fps);
  useEffect(() => {
    const familyChanged = loadedFamily !== prevFamilyRef.current;
    prevFamilyRef.current = loadedFamily;
    const fpsChanged = fps !== prevFpsRef.current;
    prevFpsRef.current = fps;
    const applyFamilyDefault = shouldApplyModelDefaults(
      familySeeded.current,
      videoPresets.storedRecipe,
      pickRecipeSuperseded.current?.() ?? false,
    ) && !restoredClipLanded(status);
    // Reapply and another precision load the same model again: its size stays as it is.
    const model = loadedCheckpointKey(status);
    const newModel = model !== "" && model !== sizedModel.current;
    if (newModel) sizedModel.current = model;
    const clip = newModel && !restoredClipLanded(status) ? sizeOfClip.current : null;
    const held = heldVideoSize(...resolutionIntentRef.current, sizeLimits);
    const undrawable = clip !== null && held.some((side, i) => side !== resolutionIntentRef.current[i]);
    if (undrawable || (clip && /minimax[-_]?h3/i.test(clip.model ?? "") && otherH3Mode(clip, status?.h3_task))) {
      sizeOfClip.current = null;
      resolutionChosen.current = false;
    }
    if (newModel && applyFamilyDefault && !resolutionChosen.current) {
      const firstSize: [number, number] | null | undefined =
        residentWidth && residentHeight
          ? [residentWidth, residentHeight]
          : familyFirstRenderResolution(status?.defaults, resolutionPresets, resolutionIntentRef.current);
      if (firstSize) showResolution(firstSize);
      if (firstSize && undrawable)
        toast.info(`Video size set to ${firstSize[0]}x${firstSize[1]}`, {
          description: "This model cannot draw the size of the restored clip.",
        });
    }
    if (familyChanged && loadedFamily) familySeeded.current = true;
    if (familyChanged && loadedFamily && familyDefaultFrames && applyFamilyDefault && !durationChosen.current) {
      const option =
        durationOptions[
          closestDurationIndex(durationOptions, familyDefaultFrames / fps)
        ];
      if (option) {
        setDurationIntentSeconds(option.seconds);
        setNumFrames(option.frames);
        return;
      }
    }
    setNumFrames((cur) =>
      keptNumFrames(durationOptions, cur, durationIntentSeconds, familyChanged || fpsChanged),
    );
  }, [
    durationIntentSeconds,
    durationOptions,
    familyDefaultFrames,
    fps,
    loadedFamily,
    residentHeight,
    residentWidth,
    resolutionPresets,
    restoredClipLanded,
    showResolution,
    sizeLimits,
    status,
    videoPresets.storedRecipe,
  ]);

  const loadedModelId = loadedCheckpointKey(status);
  // A pick ends when its load lands; only another loadedModelId resets edited settings.
  const loadedModelKey = status?.loaded
    ? `${loadedModelId}|${status.resident_load_id ?? status.gguf_filename ?? ""}|${defaultSteps ?? ""}|${defaultGuidance ?? ""}|${defaultFlowShift ?? ""}|${defaultAudioFlowShift ?? ""}`
    : null;
  const prevLoadedModelRef = useRef<string | null>(null);
  const formerDefaults = useRef<{
    model: string;
    steps: number;
    guidance: number;
    flowShift: number | null;
    audioFlowShift: number | null;
  } | null>(null);
  useEffect(() => {
    const modelChanged = loadedModelKey !== prevLoadedModelRef.current;
    prevLoadedModelRef.current = loadedModelKey;
    if (modelChanged && loadedModelKey && defaultSteps != null && defaultGuidance != null) {
      setPendingModelDefaults(null);
      const landed = restoredClipLanded(status);
      const applyDefaults = shouldApplyModelDefaults(
        modelSeeded.current,
        videoPresets.storedRecipe,
        pickRecipeSuperseded.current?.() ?? false,
      ) && !landed;
      const former = formerDefaults.current;
      const sameModel = former?.model === loadedModelId;
      const startsAt = { steps: residentSteps ?? defaultSteps, guidance: residentGuidance ?? defaultGuidance };
      formerDefaults.current = {
        model: loadedModelId,
        ...startsAt,
        flowShift: defaultFlowShift,
        audioFlowShift: defaultAudioFlowShift,
      };
      // Must run after the family effect on the same status.
      pickRecipeSuperseded.current = null;
      modelSeeded.current = true;
      const restored = restoredClip.current;
      if (restored && landed) {
        restoredClip.current = null;
        const { fps: clipFps } = restored.recipe;
        if (clipFps && fpsOptions?.includes(clipFps)) setPickedFps(clipFps);
        if (restored.recipe.flow_shift == null) setFlowShift(defaultFlowShift);
        if (restored.recipe.audio_flow_shift == null) setAudioFlowShift(defaultAudioFlowShift);
      } else if (restored?.step === "passed") restoredClip.current = null;
      if (!applyDefaults) return;
      const gaveUpOtherMode = restored?.step === "passed" && otherH3Mode(restored.recipe, status?.h3_task);
      if (sameModel && former && !gaveUpOtherMode) {
        setSteps((cur) => reloadedValue(cur, former.steps, startsAt.steps));
        setGuidance((cur) => reloadedValue(cur, former.guidance, startsAt.guidance));
        setFlowShift((cur) => reloadedValue(cur, former.flowShift, defaultFlowShift));
        setAudioFlowShift((cur) => reloadedValue(cur, former.audioFlowShift, defaultAudioFlowShift));
        return;
      }
      setSteps(startsAt.steps);
      setGuidance(startsAt.guidance);
      setFlowShift(defaultFlowShift);
      setAudioFlowShift(defaultAudioFlowShift);
    }
  }, [
    defaultAudioFlowShift,
    defaultFlowShift,
    defaultGuidance,
    defaultSteps,
    fpsOptions,
    residentGuidance,
    residentSteps,
    loadedModelId,
    loadedModelKey,
    restoredClipLanded,
    setPickedFps,
    status,
    videoPresets.storedRecipe,
  ]);

  const canPickAudioFlowShift = status?.defaults?.supports_audio_flow_shift === true;

  // Keyed on load-time settings only: generation rewrites transformer_cache.
  const resolvedKey = status?.loaded ? resolvedSeedKey(status.resolved) : null;
  // A failed load leaves the resident record unchanged, so this reseeds selects.
  const [failedLoadReseed, setFailedLoadReseed] = useState(0);
  const handledFailedLoadReseed = useRef(0);
  const [plannedPrecisionOptions, setPlannedPrecisionOptions] = useState<PlannedPrecision>(null);
  const residentPrecisionKey = precisionResidentKey(status);
  useEffect(() => {
    setPlannedPrecisionOptions(null);
  }, [residentPrecisionKey]);
  useEffect(() => {
    if (failedLoadReseed > 0) setPlannedPrecisionOptions(null);
  }, [failedLoadReseed]);
  const precisionDenials = activePrecisionDenials(
    status,
    plannedPrecisionOptions,
    selectedGpu !== "auto" && gpuChoices.some((d) => String(d.index) === selectedGpu) ? selectedGpu : "auto",
    restoredModel,
  );
  useOfferedPrecision("Precision", "Auto", transformerQuant, setTransformerQuant, precisionDenials);
  const unusedSettings = restoredModel === null ? status?.native_unused_settings : null;
  const encoderDenials = unusedSettings?.text_encoder_quant ?? activeEncoderDenials(
    status,
    plannedPrecisionOptions,
    selectedGpu !== "auto" && gpuChoices.some((d) => String(d.index) === selectedGpu) ? selectedGpu : "auto",
    restoredModel,
  );
  useOfferedPrecision("Text encoder precision", "Default", textEncoderQuant, setTextEncoderQuant, encoderDenials);
  useOfferedPrecision("Speed", "Auto", speedMode, setSpeedMode, unusedSettings?.speed_mode);
  useOfferedPrecision("Attention", "Auto", attentionBackend, setAttentionBackend, unusedSettings?.attention_backend);
  useOfferedPrecision(INT8_ATTENTION_LABEL, "Auto", int8Attention, setInt8Attention, unusedSettings?.int8_attention);
  useOfferedPrecision("Step cache", "Auto", transformerCache, setTransformerCache, unusedSettings?.transformer_cache);
  useEffect(() => {
    const record = status?.loaded ? status.resolved : null;
    const afterFailedLoad = failedLoadReseed !== handledFailedLoadReseed.current;
    handledFailedLoadReseed.current = failedLoadReseed;
    const action = reseedAction(status, record != null, afterFailedLoad);
    if (action === "auto") {
      reseedPrecision({ transformerQuant: "auto", textEncoderQuant: "auto" }, afterFailedLoad);
      setMemoryMode("auto");
      setAttentionBackend("auto");
      setInt8Attention("auto");
      return;
    }
    if (action !== "record" || !record) return;
    const family = resolvedFamilyOverrideSelection(record.family_override);
    if (family) setFamilyOverride(family);
    const quant = resolvedSelectValue(record.transformer_quant, (v) =>
      (["auto", "none", "int8", "fp8", "nvfp4", "mxfp8"] as const).find(
        (o) => o === v || (o === "none" && v === "off"),
      ) ?? null,
    );
    const encoder = resolvedSelectValue(record.text_encoder_quant, (v) =>
      // "off" maps to Dense, not Default, or a pinned Dense takes the family scheme.
      (["auto", "none", "fp8", "fp8_dynamic", "int8", "nvfp4"] as const).find(
        (o) => o === v || (o === "none" && v === "off"),
      ) ?? null,
    );
    reseedPrecision({ transformerQuant: quant, textEncoderQuant: encoder }, afterFailedLoad);
    const memory = resolvedSelectValue(record.memory_mode, (v) =>
      (["auto", "fast", "balanced", "low_vram"] as const).find((o) => o === v) ?? null,
    );
    if (memory) setMemoryMode(memory);
    const attention = resolvedRequestSelectValue(record.attention_backend, (v) =>
      (["auto", "native", "cudnn", "flash3", "sage"] as const).find(
        (o) => o === v || `_native_${o}` === v,
      ) ?? null,
    );
    if (attention) setAttentionBackend(attention);
    const int8 = int8AttentionSelection(record.int8_attention);
    if (int8) setInt8Attention(int8);
    const { speedMode: speed, transformerCache: cache } = loadedSpeedControls(record);
    if (speed) setSpeedMode(speed);
    if (cache) setTransformerCache(cache);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- resolvedKey stands for the record
  }, [resolvedKey, failedLoadReseed]);

  const loadSavedSeed = useCallback(async () => {
    try {
      const { videos } = await getVideoGallery(0, 20);
      const newest = videos.reduce<GalleryVideo | null>((a, b) => (a && a.created_at >= b.created_at ? a : b), null);
      setSavedSeed(typeof newest?.seed === "number" ? newest.seed : null);
    } catch {
    }
  }, []);
  useEffect(() => subscribeGalleryChanged("videos", () => void loadSavedSeed()), [loadSavedSeed]);

  const saveAs = async (video: GalleryVideo, format: VideoExportFormat) => {
    const toastId = format === "mp4" ? null : toast.loading(`Converting to ${format.toUpperCase()}…`);
    try {
      await downloadVideo(await fetchGalleryVideoSignedUrl(video.id), video, format);
    } catch (err) {
      if (isDownloadCancelled(err)) return;
      toast.error("Could not save video", { description: err instanceof Error ? err.message : undefined });
    } finally {
      if (toastId !== null) toast.dismiss(toastId);
    }
  };

  const restoreStatusRef = useRef(status);
  useEffect(() => {
    restoreStatusRef.current = status;
  }, [status]);
  const restoreSettings = useCallback(
    (video: VideoFileSettings & Pick<Partial<GalleryVideo>, "generator">) => {
      dropArriving();
      if (video.conditioning === "restyle") {
        setRestyleRecipe({ prompt: video.prompt ?? "", seed: String(video.seed ?? "") });
        setPageMode("restyle");
        toast.success("Settings restored. Add the source clip again to reproduce this clip.");
        return;
      }
      showComposer();
      forgetAside();
      // A loading pick must not apply defaults or rollback over this restore.
      restoredClip.current = null;
      lastRestored.current = video;
      if (pickRecipeSuperseded.current) pickRecipeSuperseded.current = () => true;
      if (video.prompt) setPrompt(video.prompt);
      const restoredNegative = negativeFromRecord(video.negative_prompt, usesNegativePrompt(video.guidance ?? 0));
      setNegativeChoice(restoredNegative);
      if (restoredNegative) setNegativeOpen(true);
      if (video.seed != null) setSeed(String(video.seed));
      const connection = connectedVideoForRestore(connectedModels, video, generator);
      if (video.generator || video.connection_options) {
        if (connection) chooseRunOn(connectedVideoId(connection));
        setConnectedSettings({
          duration: video.duration_s != null ? Math.round(video.duration_s) : null,
          ratio: video.aspect_ratio ?? null,
          choices: video.connection_options ?? {},
        });
        setHeldStart(null);
        setFirstFrame(null);
        setLastFrame(null);
        const inputs = CONDITIONING_INPUTS[video.conditioning ?? ""];
        toast.success(
          inputs ? `Settings restored. Add ${inputs} again to make this clip again.` : "Settings restored to inputs",
          { description: connectedRestoreNote(video.model, connection, generator, connectedModels) },
        );
        return;
      }
      if (localRefusal === null) chooseRunOn("");
      if (video.steps != null) setSteps(video.steps);
      if (video.guidance != null) setGuidance(video.guidance);
      if (video.flow_shift != null) setFlowShift(video.flow_shift);
      if (video.audio_flow_shift != null) setAudioFlowShift(video.audio_flow_shift);
      showPrecisionOf(video, {
        transformerQuant: clipPrecisionSelection(video.transformer_quant, video.model_kind),
        textEncoderQuant: clipTextEncoderPrecisionSelection(video.text_encoder_quant, video.model_kind),
      });
      if (video.width && video.height) {
        const size = fitVideoSize(video.width, video.height, sizeLimits);
        resolutionChosen.current = true;
        sizeOfClip.current = video;
        setResolutionIntent([video.width, video.height]);
        const matched = videoSizeAspect(size[0], size[1], sizeLimits, ASPECT_RATIOS);
        setAspect(matched.key);
        setPortrait(matched.portrait);
        setMatchSource(false);
      }
      const clipFps = video.fps;
      const clipFrames = video.num_frames;
      if (clipFps && clipFrames) {
        // The clip's own length, like its steps, does not follow to another model.
        durationChosen.current = false;
        storeHandLength("");
        setDurationIntentSeconds(clipFrames / clipFps);
        if (!statusKnown) {
          setPendingPresetFps({ fps: clipFps });
          setNumFrames(clipFrames);
        } else if (fpsOptions?.includes(clipFps)) {
          const option = restoredClipDuration(
            videoDurationOptions(durationTargets, clipFps, frameStep, frameOffset, minFrames, maxFrames),
            clipFrames,
            clipFps,
          );
          setPickedFps(clipFps);
          if (option) setNumFrames(option.frames);
        } else if (durationOptions.some((o) => o.frames === clipFrames)) {
          setNumFrames(clipFrames);
        }
      }

      setHeldStart(null);
      setFirstFrame(null);
      setLastFrame(null);
      setContinuationClip(null);
      setContinuationKeep("last");
      setReferenceImages([]);
      setReferenceVideos([]);
      setReferenceAudios([]);
      setReferenceImageSize("match");
      setCropPictureIndex(null);
      setRestoreGeneration((n) => n + 1);
      const conditioned = CONDITIONING_INPUTS[video.conditioning ?? ""];
      restoredSizeRef.current = Boolean(conditioned && video.width && video.height);
      toast.success(
        conditioned
          ? `Settings restored. Add ${conditioned} again to reproduce this clip.`
          : "Settings restored to inputs",
      );
      const missingLoras = clipLorasNotLoaded(video.baked_loras, restoreStatusRef.current);
      if (missingLoras.length > 0) {
        toast.info(`This clip was made with ${missingLoras.length === 1 ? "a LoRA" : "LoRAs"}`, {
          description: `Load ${missingLoras.join(", ")} with the model to reproduce this clip. A clip does not record the strength.`,
        });
      }
      const reloadModel = recipeModelToReload(video, restoreStatusRef.current, ggufQuantLabel);
      if (reloadModel) {
        restoredClip.current = { recipe: video, step: "waiting" };
        toast.info(`This clip was made with ${reloadModel}`, {
          description: recipeModelReloadNote(video, "clip", isH3PipelinePick(reloadModel, video.model_kind)),
        });
      }
    },
    [sizeLimits, durationOptions, fpsOptions, durationTargets, frameStep, frameOffset, minFrames, maxFrames, setPickedFps, statusKnown, connectedModels, generator, localRefusal, showPrecisionOf, storeHandLength, dropArriving, forgetAside, chooseRunOn],
  );

  const importFileRef = useRef<HTMLInputElement>(null);
  const importSettings = useCallback(
    async (file: File) => {
      try {
        const { settings, notes = [] } = await readVideoSettings(file);
        if (!settings) {
          toast.error("No settings found in this video", {
            description: "Clips made in Unsloth or ComfyUI keep theirs, unless another app has saved them again.",
          });
          return;
        }
        restoreSettings(settings);
        if (notes.length > 0) {
          toast.warning("Some settings in this clip were not applied", { description: `Not applied: ${notes.join(", ")}.` });
        }
      } catch (error) {
        toast.error("Could not read the video", {
          description: error instanceof Error ? error.message : undefined,
        });
      }
    },
    [restoreSettings],
  );
  const takePicture = useRef<(file: File) => void>(() => {});
  // Desktop: Tauri delivers OS drops as paths and suppresses the DOM drop event.
  const importNativePath = useCallback(
    async (path: string | undefined) => {
      if (!path) return;
      const name = path.split(/[\\/]/).pop() ?? "clip.mp4";
      const picture = PICTURE_NAME.exec(name)?.[1].toLowerCase();
      if (!picture && !IMPORT_VIDEO_NAME.test(name)) {
        toast.error(IMPORT_VIDEO_REFUSAL);
        return;
      }
      try {
        const intent = await registerNativeAttachmentPath(path);
        const file = await readNativeAttachmentFile(intent.path.token);
        const bytes = Uint8Array.from(atob(file.base64), (c) => c.charCodeAt(0));
        if (picture) takePicture.current(new File([bytes], name, { type: `image/${picture === "jpg" ? "jpeg" : picture}` }));
        else await importSettings(new File([bytes], name));
      } catch (error) {
        toast.error("Could not read the video", {
          description: error instanceof Error ? error.message : String(error),
        });
      }
    },
    [importSettings],
  );
  const nativeDropRef = useNativeDropTarget({ onDrop: (paths) => void importNativePath(paths[0]) });
  const onImportDragOver = useCallback((event: DragEvent<HTMLDivElement>) => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  }, []);
  const onImportDrop = useCallback(
    (event: DragEvent<HTMLDivElement>) => {
      if (!event.dataTransfer.types.includes("Files")) return;
      // Claimed even for a file this cannot read, or the browser navigates away to it.
      event.preventDefault();
      const files = Array.from(event.dataTransfer.files);
      const file = files.find((f) => IMPORT_VIDEO_NAME.test(f.name));
      const picture = files.find((f) => f.type.startsWith("image/"));
      if (file) void importSettings(file);
      else if (picture) takePicture.current(picture);
      else toast.error(IMPORT_VIDEO_REFUSAL);
    },
    [importSettings],
  );

  const pageActive = useRef(active);
  pageActive.current = active;
  const statusTicket = useRef(0);
  const setStatusIfNewest = useCallback(
    (ticket: number, next: VideoStatus) => {
      if (ticket === statusTicket.current) setStatus(next);
    },
    [],
  );

  // null when the read failed or was superseded.
  const refreshStatus = useCallback(async function read(): Promise<VideoStatus | null> {
    // A teardown-time read can still see the resident and supersede the unload response.
    if (pendingUnload.current) await pendingUnload.current;
    const ticket = ++statusTicket.current;
    try {
      const next = await getVideoStatus();
      setStatusIfNewest(ticket, next);
      return ticket === statusTicket.current ? next : null;
    } catch {
      // Asked again until answered: Studio may be restarting, and then no model is loaded.
      setTimeout(() => {
        if (isMounted.current && pageActive.current && ticket === statusTicket.current) void read();
      }, STATUS_RETRY_MS);
      return null;
    }
  }, [setStatusIfNewest]);

  // Idle auto-unload frees the runtime silently; without re-reading, every retry 409s.
  const resyncAfterGenerateRefusal = useCallback(async () => {
    // /video/status reports committed state, so it says not loaded for a just-started load;
    // loadSeq fences that.
    const startLoad = loadSeq.current;
    const next = await refreshStatus();
    if (!isMounted.current || next === null || next.loaded) return;
    if (startLoad !== loadSeq.current) return;
    dropResidentState();
    setQuant(null);
  }, [refreshStatus, dropResidentState]);

  useOnReturn(active && pageMode === "create" && busy === null, refreshStatus);

  // Status only: dropResidentState would cancel a running load's poll.
  const leftCreate = useRef(false);
  useEffect(() => {
    if (pageMode !== "create") {
      leftCreate.current = true;
      return;
    }
    if (!active || !leftCreate.current) return;
    leftCreate.current = false;
    void refreshStatus();
  }, [active, pageMode, refreshStatus]);

  // Track mount so a long generate stops issuing GPU work when the page is truly unmounted.
  useEffect(() => {
    isMounted.current = true;
    return () => {
      isMounted.current = false;
    };
  }, []);

  useEffect(() => {
    if (!active) return;
    if (initialReadySent.current) {
      void refreshStatus();
      return;
    }
    let cancelled = false;
    void (async () => {
      await Promise.all([refreshStatus(), loadSavedSeed()]);
      if (cancelled || initialReadySent.current) return;
      initialReadySent.current = true;
      onInitialReady?.();
    })();
    return () => {
      cancelled = true;
    };
  }, [active, loadSavedSeed, onInitialReady, refreshStatus]);

  useEffect(
    () =>
      subscribeModelEjected("video", () => {
        dropResidentState();
        // Eject cancelled a load; clear "loading" once its start settles, or the page locks.
        const pending = pendingStart.current;
        if (pending) {
          setBusy((prev) => (prev === "loading" ? "unloading" : prev));
          void pending
            .catch(() => {})
            .finally(() => setBusy((prev) => (prev === "unloading" ? null : prev)));
        } else {
          setBusy((prev) => (prev === "loading" ? null : prev));
        }
        setQuant(null);
        void refreshStatus();
      }),
    [refreshStatus, dropResidentState],
  );

  useEffect(() => {
    if (active) return;
    setSelectorOpen(false);
  }, [active]);

  const offerLoadAnywayFor = useCallback(
    (failure: unknown, code?: string | null): boolean => {
      const attempt = lastLoadAttempt.current;
      if (!attempt || !shouldOfferLoadAnyway({ code, failure, overrideSent: attempt.overrideSent })) return false;
      offerLoadAnyway(failureMessage(failure) || "Failed to load model", attempt.retry);
      return true;
    },
    [offerLoadAnyway],
  );

  const pollLoadProgress = useCallback(async () => {
    // Clearing pollTimer won't stop the awaits below; cancelSeq fences them.
    const seq = cancelSeq.current;
    try {
      const p = await getVideoLoadProgress();
      if (seq !== cancelSeq.current) return;
      if (p.phase === "ready") {
        dismissLoadToast();
        const ticket = ++statusTicket.current;
        const loaded = await getVideoStatus();
        if (seq !== cancelSeq.current) {
          return;
        }
        setStatusIfNewest(ticket, loaded);
        const evicted = pendingEvicted.current;
        pendingEvicted.current = [];
        dismissLoadFailureToasts();
        toast.success("Model loaded", evictedToastOptions(evicted));
        if (loaded.load_notice) {
          toast.warning("Damaged model file", {
            description: loaded.load_notice,
            duration: 15000,
          });
        }
        showSlowerNotice("Videos take longer on this computer", loaded);
        if (loaded.weights_notice) {
          toast.warning("The model's own files are used", {
            description: loaded.weights_notice,
            duration: 15000,
          });
        }
        if (loaded.processor_notice) {
          toast.warning("Graphics card not used", {
            description: loaded.processor_notice,
            duration: 15000,
          });
        }
        setBusy(null);
        quantRevert.current?.commitRecipeClaim?.();
        quantRevert.current = null;
        setPickOnTrial(false);
        return;
      }
      if (p.phase === "error") {
        pendingEvicted.current = [];
        dismissLoadToast();
        if (!offerLoadAnywayFor(p.error, p.error_code)) reportLoadFailure(p.error, "Failed to load model");
        setBusy(null);
        if (quantRevert.current) {
          revertPick(quantRevert.current);
          quantRevert.current = null;
        }
        void refreshStatus().finally(() => setFailedLoadReseed((n) => n + 1));
        return;
      }
      if (p.phase === null) {
        pendingEvicted.current = [];
        // Load cancelled or evicted: terminal, else this loop spins forever.
        dismissLoadToast();
        setBusy(null);
        if (quantRevert.current) {
          revertPick(quantRevert.current);
          quantRevert.current = null;
        }
        void refreshStatus();
        return;
      }
      const sig = `${p.phase}:${p.waiting_for_hub ?? false}:${p.downloaded_bytes}:${p.expected_bytes ?? 0}`;
      if (sig !== lastLoadSig.current) {
        lastLoadSig.current = sig;
        loadToast.update(p);
      }
    } catch {
      // Transient poll failure: keep trying.
    }
    if (seq !== cancelSeq.current) return;
    pollTimer.current = setTimeout(() => void pollLoadProgress(), 1000);
  }, [dismissLoadToast, refreshStatus, loadToast, offerLoadAnywayFor]);

  const restoreLoadTracking = useCallback(() => {
    loadTrackingRestored.current = true;
    setBusy("loading");
    lastLoadSig.current = null;
    loadToast.open(IDLE_PROGRESS);
    void pollLoadProgress();
  }, [pollLoadProgress, loadToast]);

  const videoJobKey = `unsloth_video_page_job:${getAuthSessionMark() ?? ""}`;
  const storeVideoJob = useCallback((id: string | null, onlyIf?: string) => {
    try {
      if (onlyIf && sessionStorage.getItem(videoJobKey) !== onlyIf) return;
      if (id) sessionStorage.setItem(videoJobKey, id);
      else sessionStorage.removeItem(videoJobKey);
    } catch {
      // Session storage can be disabled.
    }
  }, [videoJobKey]);

  const stopGenPoll = useCallback(() => {
    if (genPollTimer.current) clearInterval(genPollTimer.current);
    genPollTimer.current = null;
    if (genVisibilityListener.current) {
      document.removeEventListener("visibilitychange", genVisibilityListener.current);
      genVisibilityListener.current = null;
    }
  }, []);

  // After a pause of the tab the clips report in any order.
  const sessionSeedOf = useRef({ at: "", place: -1 });
  const orderedClips = useRef<string[]>([]);
  const showNewClip = useCallback((clip: GalleryVideo) => {
    const last = sessionSeedOf.current;
    // Clips rendered as one batch share `created_at`.
    const place = orderedClips.current.indexOf(clip.id);
    if (typeof clip.seed === "number" && (clip.created_at === last.at ? place >= last.place : clip.created_at > last.at)) {
      sessionSeedOf.current = { at: clip.created_at, place };
      setSessionSeed(clip.seed);
    }
    notifyGalleryChanged("videos");
  }, []);
  const { clips: moreClips, add: addMoreClip, keepLate: keepLateClip, takeNext: takeNextClip, cancel: cancelMoreClip, cancelAll: cancelAllMoreClips, tryAgain: tryClipAgain } = useMoreClips({
    onCompleted: showNewClip,
    onFailed: showVideoFailureToast,
    onLate: tellLateClips,
  });
  const anyToFollow = moreClips.some((clip) => !clip.late);
  const startQueuePollRef = useRef<(job: QueuedVideo) => void>(() => undefined);
  const endFollowed = useCallback(() => {
    setGenStep(null);
    const next = takeNextClip();
    if (!next) {
      setFollowed(null);
      return;
    }
    setFollowed({ provider: next.provider });
    setStopping(next.stopping === true);
    storeVideoJob(next.videoId);
    startQueuePollRef.current({
      videoId: next.videoId,
      position: next.position,
      etaSeconds: next.etaSeconds,
      provider: next.provider ?? undefined,
    });
  }, [setGenStep, storeVideoJob, takeNextClip]);

  const startGenPoll = useCallback((videoId: string | null = null, provider: string | null = null) => {
    stopGenPoll();
    genVideoId.current = videoId;
    const lost = watchForLoss();
    let pollInFlight = false;
    const pollGenerateOnce = async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        // By id: the queue may start the next clip before we read our outcome.
        const p = await getVideoGenerateProgress(videoId ?? undefined);
        if (genPollTimer.current !== timer) return;
        if (videoId && lost(clipUnknown(p, videoId))) {
          // Asked once more: between leaving the queue and its first progress a clip is in neither.
          const waits = (await getVideoQueue()).some((job) => job.video_id === videoId);
          const known = waits || !clipUnknown(await getVideoGenerateProgress(videoId), videoId);
          const saved = known ? undefined : (await getVideoGallery()).videos.find((clip) => clip.id === videoId);
          if (genPollTimer.current !== timer) return;
          if (known) {
            lost(false);
            if (waits) {
              stopGenPoll();
              startQueuePollRef.current({ videoId, position: null, etaSeconds: null, ...(provider && { provider }) });
            }
            return;
          }
          stopGenPoll();
          storeVideoJob(null, videoId);
          if (!isMounted.current) return;
          endFollowed();
          if (saved) showNewClip(saved);
          else toast.info(CLIP_LOST, { id: "video-clip-lost" });
          void resyncAfterGenerateRefusal();
          return;
        }
        // The prior job's record can linger until ours takes the engine.
        if (!progressIsForVideo(p, videoId)) return;
        if (p.active && p.stopped_late && videoId) {
          stopGenPoll();
          storeVideoJob(null, videoId);
          if (!isMounted.current) return;
          void keepLateClip(videoId, p.provider ?? null);
          endFollowed();
          return;
        }
        if (p.phase === "completed" || p.phase === "failed") {
          stopGenPoll();
          if (videoId) storeVideoJob(null, videoId);
          if (!isMounted.current) return;
          endFollowed();
          if (p.phase === "completed" && p.video) {
            showNewClip(p.video);
          } else if (p.phase === "failed") {
            showVideoFailureToast(p.error, tryClipAgain(p), p.video_id);
          }
          return;
        }
        setGenStep((prev) => {
          if (!p.active) return null;
          if (prev && sameGenerateProgress(prev, p)) return prev;
          return p;
        });
        if (p.active) {
          const maker = p.provider ?? null;
          setFollowed((prev) => (prev && prev.provider !== maker ? { provider: maker } : prev));
        }
      } catch {
        // transient; keep polling
      } finally {
        pollInFlight = false;
      }
    };
    genVisibilityListener.current = () => {
      if (document.visibilityState === "visible") void pollGenerateOnce();
    };
    document.addEventListener("visibilitychange", genVisibilityListener.current);
    const timer = setInterval(() => void pollGenerateOnce(), provider === null ? 300 : 1500);
    genPollTimer.current = timer;
    if (provider !== null) void pollGenerateOnce();
  }, [setGenStep, endFollowed, keepLateClip, resyncAfterGenerateRefusal, showNewClip, stopGenPoll, storeVideoJob, tryClipAgain]);

  const stopQueuePoll = useCallback(() => {
    if (queuePollTimer.current) clearInterval(queuePollTimer.current);
    queuePollTimer.current = null;
    queuedIdRef.current = null;
  }, []);

  const startQueuePoll = useCallback(
    (job: QueuedVideo) => {
      stopQueuePoll();
      queuedIdRef.current = job.videoId;
      setQueuedVideo(job);
      let pollInFlight = false;
      const poll = async () => {
        if (pollInFlight) return;
        pollInFlight = true;
        try {
          const next = queuedVideoNext(await getVideoQueue(), job.videoId);
          if (queuePollTimer.current !== timer || !isMounted.current) return;
          if (next.kind === "queued") {
            setQueuedVideo((prev) =>
              prev &&
              prev.position === next.job.position &&
              prev.etaSeconds === next.job.etaSeconds
                ? prev
                : next.job,
            );
            return;
          }
          stopQueuePoll();
          setQueuedVideo(null);
          setGenStep(null);
          if (next.kind === "started") {
            startGenPoll(job.videoId, job.provider ?? null);
            return;
          }
          storeVideoJob(null, job.videoId);
          endFollowed();
          if (next.kind === "failed") showVideoFailureToast(next.error);
        } catch {
          // transient; keep polling
        } finally {
          pollInFlight = false;
        }
      };
      const timer = setInterval(() => void poll(), VIDEO_QUEUE_POLL_MS);
      queuePollTimer.current = timer;
      void poll();
    },
    [setGenStep, endFollowed, startGenPoll, stopQueuePoll, storeVideoJob],
  );
  useEffect(() => {
    startQueuePollRef.current = startQueuePoll;
  }, [startQueuePoll]);
  useEffect(() => {
    if (generating || recoveringVideo || !anyToFollow) return;
    endFollowed();
  }, [anyToFollow, endFollowed, generating, recoveringVideo]);

  useEffect(() => {
    if (generating) return;
    stopQueuePoll();
    setQueuedVideo(null);
  }, [generating, stopQueuePoll]);

  useEffect(() => {
    const recoveryController = new AbortController();
    const { signal } = recoveryController;
    let timeout: ReturnType<typeof setTimeout> | undefined;
    let disposed = false;
    setRecoveringVideo(true);
    void (async () => {
      await refreshStatus();
      if (signal.aborted) return;
      try {
        const p = await readAfterUnload(pendingUnload, () => getVideoLoadProgress(signal));
        if (signal.aborted) return;
        if (p.phase === "downloading" || p.phase === "finalizing" || p.phase === WAITING_FOR_PREVIOUS_LOAD) {
          setBusy("loading");
          dismissLoadToast();
          lastLoadSig.current = null;
          loadToast.open(p);
          void pollLoadProgress();
        }
      } catch {
        // Best-effort resume: a failed probe leaves the idle view.
      }
      if (signal.aborted) return;
      setLoadProbed(true);
      timeout = setTimeout(() => recoveryController.abort(), 5_000);
      const getProgress = (id?: string) => getVideoGenerateProgress(id, signal);
      const getQueue = () => getVideoQueue(signal);
      let savedJob: string | null = null;
      try {
        savedJob = sessionStorage.getItem(videoJobKey);
      } catch {
        // No tab-local handle.
      }
      const findMoreClips = async () => {
        if (signal.aborted) return;
        try {
          const onStage = queuedIdRef.current ?? genVideoId.current;
          const { jobs, running, failedUnseen } = await getVideoQueueState(signal);
          for (const job of jobs) {
            const waits = job.status === "queued" || job.status === "starting";
            if (signal.aborted) return;
            if (waits && job.source === "page" && job.video_id !== onStage) {
              addMoreClip(job.video_id, job.prompt, { position: job.queue_position, provider: job.provider ?? null });
            }
          }
          for (const clip of [...running, ...failedUnseen]) {
            if (clip.video_id !== onStage) {
              const late = clip.stopped_late === true;
              addMoreClip(clip.video_id, clip.prompt, { status: "rendering", provider: clip.provider, late });
            }
          }
          const local = await getProgress();
          if (local.active && local.video_id && local.video_id !== onStage) {
            addMoreClip(local.video_id, null, { status: "rendering", provider: local.provider ?? null });
          }
        } catch {
          // Older backends have no queue route.
        }
      };
      let resumedRender = false;
      try {
        const recovery = savedJob
          ? await readAfterUnload(pendingUnload, () =>
              recoverVideoJob(savedJob, getProgress, getQueue),
            )
          : {
              kind: "progress" as const,
              progress: await readAfterUnload(pendingUnload, getProgress),
            };
        if (signal.aborted) return;
        if (recovery.kind !== "progress") {
          if (recovery.kind === "queued") {
            setFollowed({ provider: recovery.job.provider ?? null });
            startQueuePoll(recovery.job);
          } else {
            if (savedJob) storeVideoJob(null, savedJob);
            if (recovery.kind === "failed") showVideoFailureToast(recovery.error);
          }
          await findMoreClips();
          return;
        }
        const g = recovery.progress;
        if (g.active && g.stopped_late) {
          if (savedJob) storeVideoJob(null, savedJob);
        } else if (g.active) {
          resumedRender = true;
          setFollowed({ provider: g.provider ?? null });
          setGenStep(g.phase === "queued" ? null : g);
          startGenPoll(g.video_id ?? g.video?.id ?? null, g.provider ?? null);
        } else if (g.phase === "completed" && g.video) {
          if (savedJob) storeVideoJob(null, savedJob);
          notifyGalleryChanged("videos");
        } else if (g.phase === "failed") {
          if (savedJob) storeVideoJob(null, savedJob);
          const tryAgain = tryClipAgain(g);
          // The notice with "Try again" is the only way to fetch that clip, so it stays.
          if (tryAgain || !failureTold(g.video_id)) showVideoFailureToast(g.error, tryAgain, g.video_id);
        }
      } catch {
        // Best-effort resume: a failed probe leaves the idle view.
      }
      if (!signal.aborted && !savedJob && !resumedRender) {
        try {
          const queued = oldestQueuedVideo(await getQueue());
          if (queued && !signal.aborted) {
            setFollowed({ provider: queued.provider ?? null });
            setGenStep(null);
            startQueuePoll(queued);
          }
        } catch {
          // Older backends have no queue route.
        }
      }
      await findMoreClips();
    })().finally(() => {
      clearTimeout(timeout);
      if (!disposed) setRecoveringVideo(false);
    });
    return () => {
      disposed = true;
      clearTimeout(timeout);
      recoveryController.abort();
      if (pollTimer.current) clearTimeout(pollTimer.current);
      stopGenPoll();
      stopQueuePoll();
      dismissLoadToast();
    };
  }, [setGenStep, refreshStatus, dismissLoadToast, pollLoadProgress, startGenPoll, stopGenPoll, startQueuePoll, stopQueuePoll, loadToast, storeVideoJob, videoJobKey, addMoreClip, tryClipAgain]);

  const loadControlsRef = useRef({
    memoryMode,
    speedMode,
    attentionBackend,
    int8Attention,
    transformerCache,
    familyOverride,
    selectedGpu,
    gpuChoices,
  });
  loadControlsRef.current = {
    memoryMode,
    speedMode,
    attentionBackend,
    int8Attention,
    transformerCache,
    familyOverride,
    selectedGpu,
    gpuChoices,
  };
  const currentLoadAdvanced = useCallback(
    (repoId: string, opts: VideoLoadOptions, familyOverrideRequired = true): VideoLoadAdvanced => {
      const controls = loadControlsRef.current;
      const { transformerQuant, textEncoderQuant } = precisionFor(repoId, opts.filename, opts.displayRepoId, opts.h3Task);
      return {
        memory_mode: controls.memoryMode === "auto" ? undefined : controls.memoryMode,
        speed_mode: controls.speedMode === "auto" ? undefined : controls.speedMode,
        attention_backend:
          controls.attentionBackend === "auto" ? undefined : controls.attentionBackend,
        // Always sent: the backend reads "auto" as no per-load override.
        int8_attention: controls.int8Attention,
        transformer_cache:
          controls.transformerCache === "auto" ? undefined : controls.transformerCache,
        transformer_quant:
          opts.kind === "pipeline" && transformerQuant !== "auto" ? transformerQuant : undefined,
        text_encoder_quant: textEncoderQuant === "auto" ? undefined : textEncoderQuant,
        family_override: familyOverrideRequired ? explicitFamily(controls.familyOverride) : undefined,
        // Drop a vanished card so a stale pick loads automatically, not 400ing.
        gpu_ids:
          controls.selectedGpu !== "auto" &&
          controls.gpuChoices.some((d) => String(d.index) === controls.selectedGpu)
            ? [Number(controls.selectedGpu)]
            : undefined,
        // Set only for a confirmed Load anyway retry's one loadOrStage call.
        allow_oversized_load: oversizedLoadOnce.current ? true : undefined,
      };
    },
    [precisionFor],
  );
  const resolveDownloadFootprint = useCallback(
    async (repoId: string, meta: ModelSelectorChangeMeta) => {
      const opts = listedLoadOptions(repoId, meta, currentMediaCatalog().video);
      if (!opts) return null;
      const advanced = currentLoadAdvanced(repoId, opts, false);
      const plan = await keptMediaDownloadPlan(
        "video",
        {
          model_path: repoId,
          gguf_filename: opts.filename,
          model_kind: opts.kind,
          hf_token: hfApiToken(getHfToken()),
          speed_mode: advanced.speed_mode,
          transformer_quant: advanced.transformer_quant,
          text_encoder_quant: advanced.text_encoder_quant,
          memory_mode: advanced.memory_mode,
          family_override: advanced.family_override,
          gpu_ids: advanced.gpu_ids,
        },
        getInventoryVersion(),
      );
      const requiredBytes = plan.required_bytes ?? 0;
      if (requiredBytes <= 0 || plan.plan_failed) return null;
      return {
        requiredBytes,
        downloadBytes: plan.total_bytes,
        checkpointBytes: plan.checkpoint_bytes ?? meta.expectedBytes ?? 0,
      };
    },
    [currentLoadAdvanced],
  );

  const handleLoad = useCallback(
    // True if the background load STARTED; on false callers may revert optimistic state.
    async (
      repoId: string,
      opts: VideoLoadOptions,
      pinned?: VideoLoadAdvanced,
      pickToastId?: string,
    ): Promise<boolean> => {
      if (pollTimer.current) clearTimeout(pollTimer.current);
      // Read before the request: a Cancel can reach the backend first and stop nothing.
      const startSeq = cancelSeq.current;
      const startLoad = ++loadSeq.current;
      dismissLoadAnyway();
      // Set before the request so cancel waits for the whole load path.
      let settleLoad: () => void = () => {};
      const inFlight = new Promise<void>((resolve) => {
        settleLoad = resolve;
      });
      pendingStart.current = inFlight;
      const settle = (started: boolean): boolean => {
        settleLoad();
        if (pendingStart.current === inFlight) pendingStart.current = null;
        return started;
      };
      setBusy("loading");
      cloudBeforePick.current = "";
      dismissLoadToast();
      lastLoadSig.current = null;
      loadToast.open(IDLE_PROGRESS, pickToast.take(pickToastId));
      const advanced = pinned ?? currentLoadAdvanced(repoId, opts);
      const overrideSent = advanced.allow_oversized_load === true || readAllowOversizedLoad();
      const retryPick = pickSeq.current;
      const retryOversized = retryWhileCurrent(
        () => retryPick === pickSeq.current && startLoad === loadSeq.current,
        () => void retryLoadRef.current?.(repoId, opts, { ...advanced, allow_oversized_load: true }),
      );
      lastLoadAttempt.current = { overrideSent, retry: retryOversized };
      const savePoll = watchSavingPhase(getVideoLoadProgress, () => {
        if (startSeq === cancelSeq.current && startLoad === loadSeq.current) {
          loadToast.update(SAVING_PROGRESS);
        }
      });
      try {
        const startRequest = loadVideoModel({
          model_path: repoId,
          display_repo_id: opts.displayRepoId,
          model_kind: opts.kind,
          gguf_filename: opts.filename,
          base_repo: opts.baseRepo,
          hf_token: hfApiToken(getHfToken()),
          memory_mode: advanced.memory_mode,
          speed_mode: advanced.speed_mode,
          attention_backend: advanced.attention_backend,
          int8_attention: advanced.int8_attention,
          transformer_cache: advanced.transformer_cache,
          transformer_quant: advanced.transformer_quant,
          text_encoder_quant: advanced.text_encoder_quant,
          family_override: advanced.family_override,
          h3_task: opts.h3Task,
          ...(videoLoraKind(opts.kind) && videoLoraSpecs(opts.loras, true) ? { loras: videoLoraSpecs(opts.loras, true) } : {}),
          gpu_ids: advanced.gpu_ids,
          allow_oversized_load: advanced.allow_oversized_load,
          local_files_only: advanced.local_files_only,
          download_dir: advanced.download_dir,
          same_folder: advanced.download_dir === undefined || undefined,
        });
        const answer = await startRequest;
        pendingEvicted.current = evictedSlotsFrom(answer);
        resyncEvicted(pendingEvicted.current, "video");
      } catch (err) {
        pendingEvicted.current = [];
        dismissLoadToast();
        const cancelledHere = startSeq !== cancelSeq.current && isLoadCancelled(err);
        if (!cancelledHere && !offerLoadAnywayFor(err)) reportLoadFailure(err, "Failed to start load");
        setBusy(null);
        void refreshStatus().finally(() => setFailedLoadReseed((n) => n + 1));
        return settle(false);
      } finally {
        savePoll.stop();
      }
      if (startSeq !== cancelSeq.current) {
        pendingEvicted.current = [];
        // A cancel's unload may precede registration: unload again unless a newer load started.
        if (startLoad === loadSeq.current) {
          try {
            await unloadVideoModel();
          } catch {
            restoreLoadTracking();
            return settle(false);
          }
        }
        void refreshStatus();
        return settle(false);
      }
      void pollLoadProgress();
      return settle(true);
    },
    [
      pollLoadProgress,
      refreshStatus,
      dismissLoadToast,
      loadToast,
      currentLoadAdvanced,
      pickToast,
      offerLoadAnywayFor,
      dismissLoadAnyway,
    ],
  );

  const pendingStagedLoad = useRef<{
    repoId: string;
    opts: VideoLoadOptions;
    advanced: VideoLoadAdvanced;
    token: number;
    toastId?: string;
    hold: LoadHold;
  } | null>(null);
  const handleLoadRef = useRef(handleLoad);
  useEffect(() => {
    retryLoadRef.current = handleLoad;
  }, [handleLoad]);
  handleLoadRef.current = handleLoad;
  // A download ending while hidden must not evict the visible page's model.
  const stagedLoadDeferred = useRef(false);
  const runStagedLoad = useCallback(
    (pending: NonNullable<typeof pendingStagedLoad.current>) => {
      if (pendingStagedLoad.current === pending) pendingStagedLoad.current = null;
      // From here `busy` holds Generate, or a newer pick has replaced this one.
      releaseLoad(pending.hold);
      if (!pickGuard.isLatest(pending.token)) {
        pickToast.dismiss(pending.toastId);
        return;
      }
      const owned = stagedQuantRevert.current;
      void handleLoadRef.current(pending.repoId, pending.opts, pending.advanced, pending.toastId).then((started) => {
        if (started) return;
        if (quantRevert.current && quantRevert.current === owned) {
          revertPick(quantRevert.current);
          quantRevert.current = null;
        }
        if (stagedQuantRevert.current === owned) stagedQuantRevert.current = null;
      });
    },
    [pickGuard, releaseLoad, revertPick, pickToast],
  );
  const { stage } = useStagedDownload({
    scopeId: "diffusion",
    onReady: () => {
      if (!active) {
        stagedLoadDeferred.current = true;
        pickToast.setPhase(pendingStagedLoad.current?.toastId, "ready");
        return;
      }
      const pending = pendingStagedLoad.current;
      if (pending) runStagedLoad(pending);
    },
    onCancelled: () => {
      pickToast.dismiss(pendingStagedLoad.current?.toastId);
      releaseLoad(pendingStagedLoad.current?.hold);
      pendingStagedLoad.current = null;
      stagedLoadDeferred.current = false;
      setPlannedPrecisionOptions(null);
      if (quantRevert.current && quantRevert.current === stagedQuantRevert.current) {
        revertPick(quantRevert.current);
        quantRevert.current = null;
      }
      stagedQuantRevert.current = null;
    },
    // Signing in again in another tab forgets the downloads.
    onReset: () => {
      const staged = pendingStagedLoad.current;
      if (!staged || !pickGuard.isLatest(staged.token)) return;
      beginPick();
      abandonPick();
      setPlannedPrecisionOptions(null);
    },
  });

  useEffect(() => {
    if (!active || !stagedLoadDeferred.current) return;
    stagedLoadDeferred.current = false;
    const pending = pendingStagedLoad.current;
    if (pending) runStagedLoad(pending);
  }, [active, runStagedLoad]);

  const planLoad = useCallback(
    async (
      hold: LoadHold,
      repoId: string,
      opts: VideoLoadOptions,
      source: ModelSelectorChangeMeta["source"],
      token: number,
      familyOverrideRequired: boolean,
    ): Promise<boolean> => {
      // Bumped before the non-hub return so a local pick invalidates one in flight.
      const pick = ++pickSeq.current;
      dismissLoadAnyway();
      // Clear the old job, else a pick staging nothing keeps it and its onReady loads the abandoned model.
      pendingStagedLoad.current = null;
      stagedLoadDeferred.current = false;
      stagedQuantRevert.current = null;
      pickToast.dismissAll();
      pendingConsent.current?.abort();
      const owns = () => pickGuard.holds(token);
      if (!owns()) return false;
      let advanced = currentLoadAdvanced(repoId, opts, familyOverrideRequired);
      if (source !== "hub" && (source !== "local" || opts.kind === "pipeline")) {
        return handleLoadRef.current(repoId, opts, advanced);
      }
      const showPickToast = () => pickToast.show(downloadRepoIdFor(askedModelName(repoId, opts, source), currentMediaCatalog().video));
      let pickToastId = showPickToast();
      // Read before the await: a newer pick replaces quantRevert.
      const ownRevert = quantRevert.current;
      const revertIfPageLeft = () => {
        if (pick !== pickSeq.current || !pickReleasedWhileNewest(pickGuard, token)) return;
        if (ownRevert && quantRevert.current === ownRevert) {
          revertPick(ownRevert);
          quantRevert.current = null;
        }
      };
      let incompatible: string | null = null;
      let incompatibleCode: string | null = null;
      try {
        const planFor = (id: string, opts: VideoLoadOptions, advanced: VideoLoadAdvanced) => getVideoDownloadPlan({
          model_path: id,
          pinned_path: pinnedPipelinePath(repoId, opts),
          gguf_filename: opts.filename,
          base_repo: opts.baseRepo,
          model_kind: opts.kind,
          // Without a token, gated base lookup fails, dropping the companion entry.
          hf_token: hfApiToken(getHfToken()),
          speed_mode: advanced.speed_mode,
          transformer_quant: advanced.transformer_quant,
          text_encoder_quant: advanced.text_encoder_quant,
          memory_mode: advanced.memory_mode,
          family_override: advanced.family_override,
          h3_task: opts.h3Task,
          gpu_ids: advanced.gpu_ids,
          // Load anyway retries need it on the plan too, or the plan refuses again.
          allow_oversized_load: advanced.allow_oversized_load,
          // A LoRA bakes into the dense denoiser: the plan must not stage a hosted quantized one.
          ...(videoLoraKind(opts.kind) && videoLoraSpecs(opts.loras, true) ? { loras: videoLoraSpecs(opts.loras, true) } : {}),
        });
        const h3Task = opts.h3Task ?? h3TaskOfFile(opts.filename);
        const buildsOf = () =>
          offersOf(
            { repoId, kind: opts.kind, filename: opts.filename, precision: advanced.transformer_quant },
            async (offer) => {
              const target = { kind: offer.loadKind, filename: offer.filename, h3Task };
              const { precision } = offer;
              const found = await planFor(offer.repoId, target, {
                ...currentLoadAdvanced(offer.repoId, target, familyOverrideRequired),
                ...(offer.kind !== "gguf" && { transformer_quant: precision, text_encoder_quant: precision }),
              });
              return { plan: found, entries: diffusionStagingEntries(found.entries, offer.repoId, target) };
            },
            h3Task,
          );
        const take = (choice: OfferPlan & { offer: DownloadOffer }) => {
          agreedOffer.current = JSON.stringify(choice.entries);
          takeOfferRef.current(choice.offer);
          // Still ours: the offer was refused, as while a clip runs.
          return !owns();
        };
        const listed = !opts.displayRepoId && !opts.baseRepo && source === "hub";
        let thrown: unknown;
        const plan = await planFor(opts.displayRepoId ?? repoId, opts, advanced).catch((error: unknown) => {
          const refusal = refusalOf(error);
          if (!refusal) throw error;
          thrown = error;
          return refusal.plan;
        });
        // Report started so this superseded pick's `.then` spares the newer label.
        if (pick !== pickSeq.current || !owns()) {
          pickToast.dismiss(pickToastId);
          revertIfPageLeft();
          return true;
        }
        // A reload keeps the message: it is about the setting that was changed, not about the build.
        if (plan.incompatible_reason && listed && !opts.loras?.length && hold.notice === SWITCHING_MODELS) {
          const consent = new AbortController();
          pendingConsent.current = consent;
          const instead = await offersInstead({ plan, entries: diffusionStagingEntries(plan.entries, repoId, opts) }, await buildsOf());
          const gone = () => consent.signal.aborted || pick !== pickSeq.current || !owns();
          if (instead && !gone()) {
            pickToast.dismiss(pickToastId);
            const choice = await requestConsent({
              model: askedModelName(repoId, opts, source),
              plan: instead.known.plan,
              entries: instead.known.entries,
              offers: instead.offers,
              noun: "videos",
              signal: consent.signal,
            });
            if (!gone()) return choice?.offer ? take({ ...choice, offer: choice.offer }) : false;
          }
          if (gone()) {
            pickToast.dismiss(pickToastId);
            revertIfPageLeft();
            return true;
          }
        }
        if (thrown) throw thrown;
        if (plan.h3_task_open && !plan.incompatible_reason) {
          pickToast.dismiss(pickToastId);
          setPendingH3Load({
            repoId,
            opts,
            source,
            token,
            familyOverrideRequired,
            allowOversized: advanced.allow_oversized_load,
          });
          return true;
        }
        setPlannedPrecisionOptions({
          gpu: gpuSelectionKey(advanced.gpu_ids),
          options: plan.precision_options ?? null,
          encoderOptions: plan.text_encoder_options ?? null,
          repos: [repoId, opts.displayRepoId],
        });
        incompatible = plan.incompatible_reason ?? null;
        incompatibleCode = plan.incompatible_code ?? null;
        if (plan.memory_notice) {
          toast.warning("This model will be slow on this computer", {
            id: "video-memory-notice",
            description: plan.memory_notice,
            duration: 20_000,
          });
        }
        advanced = { ...advanced, download_dir: plan.download_dir ?? "" };
        if (plan.plan_failed) advanced = { ...advanced, local_files_only: true };
        if (!incompatible && plan.entries.length > 0) {
          const entries = diffusionStagingEntries(plan.entries, repoId, opts);
          if (entries.length === 0) return handleLoadRef.current(repoId, opts, advanced);
          pickToast.dismiss(pickToastId);
          const consent = new AbortController();
          pendingConsent.current = consent;
          const agreed = agreedOffer.current;
          agreedOffer.current = null;
          const companionsOnly = needsOnlyAssets(plan.entries) && !entries.some((e) => e.hostedDenoiser);
          const offers = listed && !companionsOnly ? await buildsOf() : null;
          const choice = agreed === JSON.stringify(entries) ? { plan, entries, upgrade: false } : await requestConsent({
            model: askedModelName(repoId, opts, source),
            plan,
            entries,
            offers,
            noun: "videos",
            signal: consent.signal,
          });
          if (consent.signal.aborted || pick !== pickSeq.current || !owns()) {
            revertIfPageLeft();
            return true;
          }
          if (!choice) {
            setPlannedPrecisionOptions(null);
            return false;
          }
          if ("offer" in choice && choice.offer && offers && choice.offer.kind !== offers.picked)
            return take({ ...choice, offer: choice.offer });
          pickToastId = showPickToast();
          pendingStagedLoad.current = {
            repoId,
            opts,
            advanced,
            token,
            toastId: pickToastId,
            hold,
          };
          stagedQuantRevert.current = ownRevert;
          stage(entries);
          pickToast.setPhase(
            pickToastId,
            "downloading",
            stagedDownloadRepoId(entries, opts.displayRepoId ?? repoId),
          );
          return true;
        }
      } catch (error) {
        incompatible = videoLoraRefusal(error, opts.loras);
        if (!incompatible) advanced = { ...advanced, local_files_only: true };
      }
      if (pick !== pickSeq.current || !owns()) {
        pickToast.dismiss(pickToastId);
        revertIfPageLeft();
        return true;
      }
      if (incompatible) {
        pickToast.dismiss(pickToastId);
        const overrideSent = advanced.allow_oversized_load === true || readAllowOversizedLoad();
        if (shouldOfferLoadAnyway({ code: incompatibleCode, overrideSent })) {
          offerLoadAnyway(incompatible, retryWhileCurrent(() => pick === pickSeq.current, () => {
            oversizedLoadOnce.current = true;
            try {
              void loadOrStageRef.current(repoId, opts, source, undefined, familyOverrideRequired, hold.notice);
            } finally {
              oversizedLoadOnce.current = false;
            }
          }));
        } else {
          toast.error(incompatible);
        }
        return false;
      }
      return handleLoadRef.current(repoId, opts, advanced, pickToastId);
    },
    [stage, pickGuard, currentLoadAdvanced, pickToast, offerLoadAnyway, dismissLoadAnyway, requestConsent, revertPick, offersOf],
  );
  const loadOrStage = useCallback(
    async (
      repoId: string,
      opts: VideoLoadOptions,
      source: ModelSelectorChangeMeta["source"] = "hub",
      // Reapply and Load anyway bring none: they claim the page too, so an eject or a newer pick ends them.
      token = pickGuard.claim(),
      familyOverrideRequired = false,
      notice = SWITCHING_MODELS,
    ): Promise<boolean> => {
      const hold = holdForLoad(notice);
      try {
        return await planLoad(hold, repoId, opts, source, token, familyOverrideRequired);
      } finally {
        // A staged download keeps the hold until its load starts or it is cancelled.
        if (pendingStagedLoad.current?.hold !== hold) releaseLoad(hold);
      }
    },
    [holdForLoad, pickGuard, planLoad, releaseLoad],
  );
  const loadOrStageRef = useRef(loadOrStage);
  useEffect(() => {
    loadOrStageRef.current = loadOrStage;
  }, [loadOrStage]);

  // A GGUF pick can arrive with only a repo id. The backend rejects a gguf load with no filename
  // and a pipeline load of a GGUF repo, so name the file from the listing first.
  const loadGgufRepoPick = useCallback(
    async (
      repoId: string,
      quantHint: string | null,
      source: ModelSelectorChangeMeta["source"] = "hub",
      localPath?: string | null,
      effectiveFamilyOverride = familyOverride,
    ): Promise<boolean> => {
      const token = pickGuard.claim();
      const hold = holdForLoad(SWITCHING_MODELS);
      const isCurrent = () => isMounted.current && pickGuard.holds(token);
      const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
      const giveBack = () => {
        if (quantRevert.current === revert) {
          revertPick(revert);
          quantRevert.current = null;
        } else if (quantRevert.current === null) returnToCloud();
      };
      const started = await runGgufRepoPick({
        isCurrent,
        resolve: () =>
          resolveDiffusionGgufFilename(repoId, {
            quant: quantHint,
            localPath,
            hfToken: hfApiToken(getHfToken()),
          }),
        onAmbiguous: () =>
          toast.error("Pick a quantization for this model to load it"),
        onResolved: (filename) => {
          quantRevert.current = revert;
          setQuant(quantHint ?? filename);
          // The LTX variant is in the checkpoint name, not the repo id.
          applyVideoModelDefaults(`${repoId}/${filename}`, effectiveFamilyOverride);
        },
        onNotStarted: giveBack,
        load: (filename) =>
          loadOrStage(repoId, { kind: "gguf", filename }, source, token),
      }).finally(() => releaseLoad(hold));
      // Leaving the page ends isCurrent, not the pick: an unstarted one still has to be taken back.
      if (!started && pickGuard.isLatest(token)) giveBack();
      return started;
    },
    [applyVideoModelDefaults, guidance, holdForLoad, loadOrStage, pickGuard, quant, releaseLoad, returnToCloud, revertPick, steps],
  );

  const abandonPick = useCallback(() => {
    setPendingLoad(null);
    if (quantRevert.current) {
      revertPick(quantRevert.current);
      quantRevert.current = null;
    }
  }, [revertPick]);

  const releaseHiddenPick = useCallback(() => {
    pickGuard.release();
    // A download not replaced since goes on without the page; a lookup or a plan cannot.
    const staged = pendingStagedLoad.current;
    if (staged && pickGuard.isLatest(staged.token)) return;
    pickToast.dismissAll();
    // pendingStart: a load that began since the last render. It keeps what its failure restores.
    if (busy !== null || pendingStart.current !== null) setPendingLoad(null);
    else abandonPick();
  }, [abandonPick, busy, pickGuard, pickToast]);

  // A hidden page owns nothing: both stay mounted, so a resolution started here must not load after the user switched.
  useEffect(() => {
    if (!active) {
      releaseHiddenPick();
      setPendingH3Load((pending) => {
        if (pending) abandonPick();
        return null;
      });
    }
  }, [abandonPick, active, releaseHiddenPick]);

  const clipHere =
    (followed !== null && followed.provider === null) || moreClips.some((clip) => clip.provider === null);
  // A diffusion model picked from the chat picker arrives as ?model= on this route. This route's
  // own match, never `strict: false`: that resolves to the ROOT match, whose search is
  // whatever route is live, and /hub names its selection with the same param.
  const routeSearch = useSearch({ from: "/video", shouldThrow: false });
  const navigateSelf = useNavigate();
  const handledRouteModel = useRef<string | null>(null);
  useEffect(() => {
    if (!active) return;
    if (!videoPresets.hydrated || recoveringVideo) return;
    const wanted = routeSearch?.model;
    // Reset once query is gone, else re-picking that model does nothing.
    if (!wanted) {
      handledRouteModel.current = null;
      return;
    }
    const routed = { quant: routeSearch?.quant, ggufQuant: routeSearch?.ggufQuant };
    const routedFilename = routedGgufFilename(routed);
    const routedLabel = routedGgufLabel(routed);
    const key = `${wanted}|${routeSearch?.quant ?? ""}|${routeSearch?.ggufQuant ?? ""}`;
    if (handledRouteModel.current === key) return;
    handledRouteModel.current = key;
    if (modelLinkedFromOutside(wanted)) {
      const linked = { model: wanted, quant: routeSearch?.quant, ggufQuant: routeSearch?.ggufQuant };
      void navigateSelf({ to: "/video", search: {}, replace: true });
      confirmLinkedModel(wanted, () => void navigateSelf({ to: "/video", search: linked, replace: true }));
      return;
    }
    if (busy !== null || clipHere) {
      void navigateSelf({ to: "/video", search: {}, replace: true });
      if (clipHere) tellClipHere();
      else toast.info("Video is busy", { description: "Wait until it is done, then choose Run again." });
      return;
    }
    setFamilyOverride("auto");
    leaveCloud();
    // Claim the page so an earlier staged download cannot land on top.
    const token = pickGuard.claim();
    void navigateSelf({ to: "/video", search: {}, replace: true });
    // A label means a GGUF repo, not a loadable filename.
    if (routedLabel) {
      void Promise.resolve().then(() =>
        loadGgufRepoPick(wanted, routedLabel, "hub", null, "auto"),
      );
      return;
    }
    // Chat picker forwards only GGUF filenames; curated single files need the catalog.
    const pick = diffusionRoutePick(
      wanted,
      routedFilename ?? undefined,
      loadSpecFor(wanted, currentMediaCatalog().video),
    );
    if (pick.opts.kind === "gguf" && !pick.opts.filename) {
      void Promise.resolve().then(() => loadGgufRepoPick(pick.repoId, null, "hub", null, "auto"));
      return;
    }
    const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
    quantRevert.current = revert;
    setQuant(pick.opts.kind === "pipeline" ? null : (pick.opts.filename ?? null));
    applyVideoModelDefaults(
      pick.opts.filename ? `${pick.repoId}/${pick.opts.filename}` : pick.repoId,
      "auto",
    );
    if (isH3PipelinePick(pick.repoId, pick.opts.kind)) {
      setPendingH3Load({
        repoId: pick.repoId,
        opts: pick.opts,
        source: "hub",
        token,
        familyOverrideRequired: false,
      });
      return;
    }
    void loadOrStage(pick.repoId, pick.opts, "hub", token).then((started) => {
      if (!started && pickGuard.isLatest(token) && quantRevert.current === revert) {
        revertPick(revert);
        quantRevert.current = null;
      }
    });
  }, [
    active,
    applyVideoModelDefaults,
    busy,
    clipHere,
    leaveCloud,
    recoveringVideo,
    routeSearch?.model,
    routeSearch?.quant,
    routeSearch?.ggufQuant,
    loadOrStage,
    loadGgufRepoPick,
    navigateSelf,
    pickGuard,
    quant,
    revertPick,
    videoPresets.hydrated,
  ]);

  // A counter retires ?item= lookups: clearing the query must not cancel one.
  const routedItem = active ? routeSearch?.item : undefined;
  useEffect(() => {
    if (!routedItem) return;
    void navigateSelf({ to: "/video", search: {}, replace: true });
    setPageMode("create");
    setViewing(`video:${routedItem}`);
  }, [routedItem, navigateSelf, setViewing]);

  // The task dialog defers the load out of the branch that snapshotted the rollback, so the two
  // ways out carry that branch's two endings: choosing runs the load and reverts if it never
  // starts, cancelling abandons the pick.
  const chooseH3Task = useCallback(
    (task: H3Task) => {
      const pending = pendingH3Load;
      setPendingH3Load(null);
      if (!pending || !pickGuard.holds(pending.token)) return;
      const revert = quantRevert.current;
      const restored = restoredClip.current;
      if (restored?.step === "loading" && otherH3Mode(restored.recipe, task)) {
        restored.step = "passed";
        applyVideoModelDefaults(pending.opts.displayRepoId ?? pending.repoId, undefined, pending.repoId);
      }
      oversizedLoadOnce.current = pending.allowOversized === true;
      try {
        void loadOrStage(
          pending.repoId,
          { ...pending.opts, h3Task: task },
          pending.source,
          pending.token,
          pending.familyOverrideRequired,
        ).then((started) => {
          if (!started && revert && quantRevert.current === revert && pickGuard.isLatest(pending.token)) {
            revertPick(revert);
            quantRevert.current = null;
          }
        });
      } finally {
        oversizedLoadOnce.current = false;
      }
    },
    [applyVideoModelDefaults, loadOrStage, pendingH3Load, pickGuard, revertPick],
  );

  const cancelH3TaskChoice = useCallback(() => {
    setPendingH3Load(null);
    abandonPick();
    pickGuard.cancel();
    pickToast.dismissAll();
  }, [abandonPick, pickGuard, pickToast]);

  const canReapply = videoReapplyTarget(status) !== null;
  const handleReapply = useCallback(() => {
    const l = videoReapplyTarget(status);
    if (l) {
      // The reload replaces a pick still being looked up or downloaded.
      abandonPick();
      pickRecipeSuperseded.current = null;
      void loadOrStage(l.repoId, {
        kind: l.kind,
        filename: l.filename,
        h3Task: l.h3Task,
        displayRepoId: l.displayRepoId,
        baseRepo: l.baseRepo,
        // A LoRA at strength 0 is named only to a model that holds it.
        loras:
          videoLoraKind(l.kind)
            ? videoLoraSpecs(loraSelection, videoLoraStrengthOnly(loraSelection, status))
            : undefined,
      }, looksLikeLocalPath(l.repoId) ? "local" : "hub", undefined, true, "Reloading the model");
    }
  }, [abandonPick, loadOrStage, loraSelection, status]);

  // Another model's restored precision is not a pending change.
  const reloadPending = usePendingReload({
    loaded: status?.loaded === true,
    loading: busy === "loading",
    build: `${status?.resident_load_id ?? ""}|${status?.repo_id}|${status?.gguf_variant ?? ""}|${resolvedKey}`,
    settings: {
      memoryMode,
      speedMode,
      attentionBackend,
      int8Attention,
      transformerCache,
      transformerQuant: status?.model_kind === "pipeline" ? residentPrecision.transformerQuant : "",
      textEncoderQuant: residentPrecision.textEncoderQuant,
      familyOverride,
      selectedGpu,
    },
    engaged: {
      transformerQuant: clipPrecisionSelection(status?.transformer_quant, status?.model_kind),
      textEncoderQuant: clipTextEncoderPrecisionSelection(status?.text_encoder_quant, status?.model_kind),
    },
  });

  const beginPick = useCallback(() => {
    pickSeq.current += 1;
    setPendingLoad(null);
    pendingStagedLoad.current = null;
    stagedLoadDeferred.current = false;
    stagedQuantRevert.current = null;
    pickToast.dismissAll();
    dismissLoadAnyway();
  }, [pickToast, dismissLoadAnyway]);

  const handleModelSelect = useCallback(
    (id: string, meta: ModelSelectorChangeMeta) => {
      if (meta.source === "external") {
        chooseRunOn(id);
        return;
      }
      if (busy !== null) return;
      if (clipHere) return tellClipHere();
      leaveCloud();
      beginPick();
      // Before any branch, since staging never sets `busy`.
      const token = pickGuard.claim();
      const pipelineTarget = diffusionPipelineLoadTarget(id, meta);
      const { displayRepoId } = pipelineTarget;
      const familyOverrideRequired = meta.familyOverrideRequired === true;
      const nextFamilyOverride = familyOverrideRequired ? familyOverride : "auto";
      if (!familyOverrideRequired) setFamilyOverride("auto");
      const spec = loadSpecFor(id, currentMediaCatalog().video);
      if (spec && spec.kind !== "gguf") {
      // Reuse a pending revert: a stale staged pick left its optimistic state.
        const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
        quantRevert.current = revert;
        setQuant(null);
        // The filename marks distilled variants; without it, defaults fall to LTX 40-step/CFG-4.
        applyVideoModelDefaults(
          spec.filename ? `${id}/${spec.filename}` : id,
          nextFamilyOverride,
          pipelineTarget.repoId,
        );
        if (isH3PipelinePick(id, spec.kind, nextFamilyOverride)) {
          setPendingH3Load({
            repoId: pipelineTarget.repoId,
            opts: { kind: spec.kind, filename: spec.filename, displayRepoId },
            source: pipelineTarget.source,
            token,
            familyOverrideRequired,
          });
          return;
        }
        void loadOrStage(
          pipelineTarget.repoId,
          { kind: spec.kind, filename: spec.filename, displayRepoId },
          pipelineTarget.source,
          token,
        ).then((started) => {
            if (!started && pickGuard.isLatest(token)) {
              revertPick(revert);
              quantRevert.current = null;
            }
          });
        return;
      }
      if (meta.ggufVariant && meta.ggufFilename) {
        const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
        quantRevert.current = revert;
        setQuant(meta.ggufVariant);
        applyVideoModelDefaults(`${id}/${meta.ggufFilename}`, nextFamilyOverride);
        void loadOrStage(
          id,
          { kind: "gguf", filename: meta.ggufFilename },
          meta.source,
          token,
        ).then((started) => {
          if (!started && pickGuard.isLatest(token)) {
            revertPick(revert);
            quantRevert.current = null;
          }
        });
        return;
      }
      if (meta.isGguf) {
        const norm = id.replace(/\\/g, "/");
        const slash = norm.lastIndexOf("/");
        const filename = slash >= 0 ? norm.slice(slash + 1) : norm;
        const dir = slash >= 0 ? norm.slice(0, slash) : ".";
        if (!filename.toLowerCase().endsWith(".gguf")) {
          void loadGgufRepoPick(
            id,
            meta.ggufVariant ?? null,
            meta.source,
            meta.source === "local" ? id : null,
            nextFamilyOverride,
          );
          return;
        }
        const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
        quantRevert.current = revert;
        setQuant(filename);
        applyVideoModelDefaults(id, nextFamilyOverride);
        const opts = { kind: "gguf", filename } as const;
        void loadOrStage(dir, opts, meta.source, token).then((started) => {
          if (!started && pickGuard.isLatest(token)) {
            revertPick(revert);
            quantRevert.current = null;
          }
        });
        return;
      }
      // The pipeline route rejects a bare file only after evicting the resident model.
      if (meta.source === "local" && id.toLowerCase().endsWith(".safetensors")) {
        const norm = id.replace(/\\/g, "/");
        const slash = norm.lastIndexOf("/");
        const filename = slash >= 0 ? norm.slice(slash + 1) : norm;
        const dir = slash >= 0 ? norm.slice(0, slash) : ".";
        const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
        quantRevert.current = revert;
        setQuant(filename);
        applyVideoModelDefaults(id, nextFamilyOverride);
        const opts = { kind: "single_file", filename } as const;
        void loadOrStage(dir, opts, meta.source, token).then((started) => {
          if (!started && pickGuard.isLatest(token)) {
            revertPick(revert);
            quantRevert.current = null;
          }
        });
        return;
      }
      if (spec?.kind === "gguf" || meta.ggufVariant) {
        void loadGgufRepoPick(
          id,
          spec?.filename ?? meta.ggufVariant ?? null,
          meta.source,
          meta.source === "local" ? id : null,
          nextFamilyOverride,
        );
        return;
      }
      if (!pipelineTarget.onDevice && !id.toLowerCase().startsWith("unsloth/")) {
        toast.error("Only unsloth or on-device video models can be loaded here");
        abandonPick();
        return;
      }
      const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
      quantRevert.current = revert;
      setQuant(null);
      applyVideoModelDefaults(id, nextFamilyOverride, pipelineTarget.repoId);
      if (isH3PipelinePick(id, "pipeline", nextFamilyOverride)) {
        setPendingH3Load({
          repoId: pipelineTarget.repoId,
          opts: { kind: "pipeline", displayRepoId },
          source: pipelineTarget.source,
          token,
          familyOverrideRequired,
        });
        return;
      }
      void loadOrStage(pipelineTarget.repoId, { kind: "pipeline", displayRepoId }, pipelineTarget.source, token, familyOverrideRequired).then((started) => {
        if (!started && pickGuard.isLatest(token)) {
          revertPick(revert);
          quantRevert.current = null;
        }
      });
    },
    [
      abandonPick,
      applyVideoModelDefaults,
      beginPick,
      busy,
      chooseRunOn,
      clipHere,
      leaveCloud,
      guidance,
      familyOverride,
      loadGgufRepoPick,
      loadOrStage,
      pickGuard,
      quant,
      revertPick,
      steps,
    ],
  );

  useEffect(() => {
    takeOfferRef.current = (offer) => {
      if (offer.kind !== "gguf") {
        const precision = offer.precision ?? "auto";
        const set = precisionFor(offer.repoId);
        if (set.transformerQuant !== precision || set.textEncoderQuant !== precision) {
          showPrecisionOf(
            { model: offer.repoId, model_kind: offer.loadKind },
            { transformerQuant: precision, textEncoderQuant: precision },
          );
        }
      }
      handleModelSelect(offer.repoId, offerPickMeta(offer));
    };
  }, [handleModelSelect, precisionFor, showPrecisionOf]);

  const handedPick = useHandedMediaPick("video");
  useEffect(() => {
    if (!(active && videoPresets.hydrated && handedPick)) return;
    if (!takeMediaPick(handedPick)) return;
    if (busy !== null) {
      toast.info("Video is busy", { description: "Wait until it is done, then choose Run again." });
      return;
    }
    handleModelSelect(handedPick.id, handedPick.meta);
  }, [active, busy, handedPick, handleModelSelect, videoPresets.hydrated]);

  const loraCapable = videoLoraCapable(status);
  const loraFamily = loraCapable ? (status?.family ?? null) : null;
  const loraTask = loraCapable ? (status?.h3_task ?? null) : null;
  const bakedLoraSpecs = useMemo(() => heldVideoLoraSpecs(status), [status]);
  const bakedLoraKey = `${loadedModelId}|${JSON.stringify(bakedLoraSpecs)}`;
  const [seededLoraKey, setSeededLoraKey] = useState(bakedLoraKey);
  if (seededLoraKey !== bakedLoraKey) {
    setSeededLoraKey(bakedLoraKey);
    setLoraSelection(bakedLoraSpecs);
  }
  const trainingCompletions = useImageWorkflowStore((s) => s.trainingCompletions);
  useEffect(() => {
    if (!loraCapable) return;
    let cancelled = false;
    listDiffusionLoras(loraFamily ?? undefined, loraTask)
      .then((list) => {
        if (!cancelled) setLoraCatalog(list);
      })
      .catch(() => {
        if (!cancelled) setLoraCatalog([]);
      });
    return () => {
      cancelled = true;
    };
  }, [loraCapable, loraFamily, loraTask, trainingCompletions]);
  const loraReloadNeeded = loraCapable && videoLoraReloadNeeded(loraSelection, status);

  const handleDeployVideoAdapter = useCallback(
    (args: AdapterDeployRequest) => {
      if (busy !== null || clipHere) {
        toast.error(`Finish the current ${clipHere ? "clip" : "model load"} before deploying the adapter.`);
        return;
      }
      const loraId = trainedLoraId(args.catalogPath);
      if (!loraId || !args.baseRepo) {
        toast.error("Could not resolve the trained adapter or its base model.");
        return;
      }
      setPageMode("create");
      const trigger = args.trigger.trim();
      const textReplaced = Boolean(trigger && prompt.trim() && prompt !== trigger);
      if (trigger) setPrompt(trigger);
      const bringBack = openCreate();
      if (textReplaced || bringBack)
        toast(bringBack ? "Create opened without your picture or clip" : "Your text was replaced", {
          action: {
            label: "Undo",
            onClick: () => {
              if (textReplaced) setPrompt((now) => (now === trigger ? prompt : now));
              bringBack?.();
            },
          },
        });
      beginPick();
      const token = pickGuard.claim();
      setFamilyOverride("auto");
      leaveCloud();
      const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
      quantRevert.current = revert;
      setQuant(null);
      restoredClip.current = null;
      applyVideoModelDefaults(args.baseRepo, "auto");
      const deployLoras: LoraSpecInput[] = [{ id: loraId, weight: 1 }];
      setLoraSelection(deployLoras);
      const opts: VideoLoadOptions = { kind: "pipeline", loras: deployLoras };
      if (isH3PipelinePick(args.baseRepo, "pipeline")) {
        setPendingH3Load({ repoId: args.baseRepo, opts, source: "hub", token, familyOverrideRequired: false });
        return;
      }
      void loadOrStage(args.baseRepo, opts, "hub", token).then((started) => {
        if (!started && pickGuard.isLatest(token)) {
          setLoraSelection(bakedLoraSpecs);
          revertPick(revert);
          quantRevert.current = null;
        }
      });
    },
    [
      applyVideoModelDefaults,
      bakedLoraSpecs,
      beginPick,
      busy,
      clipHere,
      guidance,
      leaveCloud,
      loadOrStage,
      openCreate,
      pickGuard,
      prompt,
      quant,
      revertPick,
      setFamilyOverride,
      steps,
    ],
  );
  const deployRequest = useVideoDeployStore((s) => s.pendingDeploy);
  useEffect(() => {
    if (!active || !deployRequest) return;
    const request = useVideoDeployStore.getState().takeDeploy();
    if (request) handleDeployVideoAdapter(request);
  }, [active, deployRequest, handleDeployVideoAdapter]);

  const [stoppingLoad, setStoppingLoad] = useState(false);
  const handleUnload = useCallback((expectedLoadId?: string | null): Promise<boolean> => {
    if (pendingUnload.current) return pendingUnload.current;
    dropResidentState();
    loadTrackingRestored.current = false;
    setBusy("unloading");
    const unload = async (): Promise<boolean> => {
      try {
        setStatusIfNewest(++statusTicket.current, await unloadVideoModel(expectedLoadId));
        setQuant(null);
        // Wait for an in-flight load start, or the older handler skips its compensating unload and
        // leaves a large load running with no cancel.
        const pending = pendingStart.current;
        if (pending) {
          try {
            await pending;
          } catch {
            // Its own handler reports the failure.
          }
        }
        // Restored tracking means the compensating unload failed and the load still runs.
        return !loadTrackingRestored.current;
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Failed to unload model");
        void refreshStatus();
        return false;
      }
    };
    pendingUnload.current = unload().finally(() => {
      pendingUnload.current = null;
      setStoppingLoad(false);
      // Keep "loading" set deliberately by a restore during the wait.
      setBusy((prev) => (prev === "unloading" ? null : prev));
    });
    return pendingUnload.current;
  }, [refreshStatus, dropResidentState, setStatusIfNewest]);

  const ejecting = useRef(false);
  // Another device may have loaded another model since. While this page loads one, eject stops that load too.
  const shownLoadId = busy === "loading" ? null : status?.resident_load_id;
  const handleEject = useCallback(
    () => ejectWithToast(ejecting, () => handleUnload(shownLoadId)),
    [handleUnload, shownLoadId],
  );

  const handleCancelLoad = useCallback(async () => {
    const wasLoading = busy === "loading";
    setStoppingLoad(true);
    if (await handleUnload()) {
      toast.info("Stopped loading the model", {
        description: "Anything already downloaded stays cached, so loading it again resumes.",
      });
      return;
    }
    // handleUnload restored already; again would duplicate toast and poll.
    if (!wasLoading || loadTrackingRestored.current) return;
    restoreLoadTracking();
  }, [busy, handleUnload, restoreLoadTracking]);

  useEffect(() => {
    loadToast.setCancel(() => void handleCancelLoad());
  }, [loadToast, handleCancelLoad]);

  const queuedVideoId = queuedVideo?.videoId ?? null;
  const stopFollowed = useCallback(async (videoId: string | undefined) => {
    setStopping(true);
    runsStopped.current = true;
    if (admitting.current) {
      // The new clip has no id yet; the submit cancels it by id once the POST answers.
      cancelOnAdmit.current = true;
      return;
    }
    try {
      // By id: the queue may already have started a successor of this account, and a bare cancel would stop that one.
      const { cancelled } = await cancelVideoGeneration(videoId);
      if (!cancelled) setStopping(false);
    } catch {
      setStopping(false);
    }
  }, []);
  const handleCancelGenerate = () => {
    if (!followed || isSecondClick(submittedAt.current, performance.now())) return;
    void stopFollowed(queuedVideoId ?? genVideoId.current ?? undefined);
  };
  const handleCancelMore = (clips: MoreClip[], all = false) => {
    if (all) {
      allStopped.current += 1;
      // One that arrives after a place was freed would start there, and be charged.
      void runsQueued.current.then(cancelAllMoreClips);
      return;
    }
    for (const clip of clips) void cancelMoreClip(clip.videoId);
  };

  const dimOptions = useMemo(() => videoDimOptions(sizeLimits), [sizeLimits]);
  const applySize = (width: number, height: number, keepAspect = false) => {
    const size = fitVideoSize(width, height, sizeLimits);
    if (quantRevert.current) quantRevert.current.size = undefined;
    resolutionChosen.current = true;
    sizeOfClip.current = null;
    restoredSizeRef.current = false;
    setSizePicked(true);
    setResolutionIntent(size);
    setMatchSource(false);
    if (keepAspect) return;
    const matched = videoSizeAspect(size[0], size[1], sizeLimits, ASPECT_RATIOS);
    setAspect(matched.key);
    setPortrait(matched.portrait);
  };
  const settingsChanged =
    shownSettings !== null &&
    (steps !== shownSettings.start.steps ||
      guidance !== shownSettings.start.guidance ||
      (shownSettings.start.source === "saved" &&
        startWidth !== undefined &&
        startHeight !== undefined &&
        (videoSize[0] !== startWidth || videoSize[1] !== startHeight)));
  const ratioHW = (key: string, isPortrait: boolean) => {
    const [a, b] = ASPECT_RATIOS[key] ?? [1, 1];
    return isPortrait ? a / b : b / a;
  };
  const changeAspect = (key: string) => {
    if (key === MATCH_SOURCE) {
      setMatchSource(true);
      return;
    }
    setAspect(key);
    const [w, h] = shownSize;
    const isPortrait = sourceSized ? h > w : portrait;
    setPortrait(isPortrait);
    if (key === "custom") {
      applySize(w, h, true);
      return;
    }
    applySize(w, snapVideoDim(w * ratioHW(key, isPortrait), sizeLimits), true);
  };
  const flipDimensions = () => {
    if (sourceSized) {
      applySize(shownSize[1], shownSize[0]);
      return;
    }
    applySize(shownSize[1], shownSize[0], true);
    setPortrait((p) => !p);
  };

  const clipForm = useMemo(
    () => ({
      prompt, negativeChoice, seed, runs, steps, guidance, numFrames, fps, flowShift, audioFlowShift,
      referenceImageSize, continuationKeep, connectedSettings, livePreview,
    }),
    [
      prompt, negativeChoice, seed, runs, steps, guidance, numFrames, fps, flowShift, audioFlowShift,
      referenceImageSize, continuationKeep, connectedSettings, livePreview,
    ],
  );
  const handleGenerate = useCallback(async (confirmed = false, submitted?: ClipForm) => {
    const {
      prompt, negativeChoice, seed, runs, steps, guidance, numFrames, fps, flowShift, audioFlowShift,
      referenceImageSize, continuationKeep, connectedSettings, livePreview,
    } = submitted ?? clipForm;
    if (admitting.current || isSecondClick(submittedAt.current, performance.now())) return;
    if (!prompt.trim()) {
      toast.error("Prompt is empty");
      return;
    }
    if (heldStart && modelKnown && !supportsFirstFrame) {
      toast.error("This model cannot start from a picture", {
        description: "Remove the picture to make a clip from text, or pick another model.",
      });
      return;
    }
    if (hosted && lastFrame && !firstFrame) {
      toast.error("Add a start frame too: this model only uses an end frame together with one");
      return;
    }
    if (supportsReferences && referenceImages.length === 0 && referenceVideos.length === 0) {
      toast.error("Add a reference picture or video for this checkpoint");
      return;
    }
    for (const [index, entry] of referenceVideos.entries()) {
      const start = entry.trimStartSeconds;
      const end = entry.trimEndSeconds;
      const trimError = referenceVideoTrimError(
        `Video ${index + 1}`,
        start,
        end,
        entry.video.durationSeconds,
      );
      if (trimError) {
        toast.error(trimError);
        return;
      }
    }
    const stagedClip = supportsContinuation ? continuationClip : null;
    const lengthError = stagedClip ? continuationLengthError(numFrames) : null;
    if (lengthError) {
      toast.error(lengthError);
      return;
    }
    const summary = hosted && !confirmed ? orderSummary(hosted, connectedSettings, runs) : null;
    if (hosted && summary?.asksFirst) {
      const order = () => void handleGenerateRef.current(true, submitted);
      setOrderAsk({ provider: hosted.provider_name, clips: runs, order, ...summary });
      return;
    }
    const adding = generating;
    // Pinned now, even if random, so the recipe records it.
    let resolvedSeed: number;
    if (seed.trim()) {
      const n = Number(seed);
      if (!Number.isInteger(n) || n < 0 || n > Number.MAX_SAFE_INTEGER) {
        toast.error("Seed must be a non-negative integer");
        return;
      }
      resolvedSeed = n;
    } else {
      resolvedSeed = Math.floor(Math.random() * (hosted ? 2 ** 31 - RUNS_MAX : 2 ** 32));
    }

    // Omitting both dimensions delegates "match source" to the backend.
    const request: VideoGenerateRequest = hosted
      ? connectedVideoRequest(hosted, connectedSettings, { prompt: prompt.trim(), negativePrompt: negativeChoice ?? "", firstFrame, lastFrame })
      : {
          prompt: prompt.trim(),
          negative_prompt:
            status?.supports_cfg !== false && usesNegativePrompt(guidance)
              ? requestedNegative(negativeChoice)
              : undefined,
          ...generateCanvas,
          num_frames: numFrames,
          fps,
          steps,
          guidance: status?.supports_cfg !== false ? guidance : undefined,
          first_frame: supportsFirstFrame ? firstFrame ?? undefined : undefined,
          last_frame: supportsLastFrame ? lastFrame ?? undefined : undefined,
          reference_images:
            supportsReferences && referenceImages.length > 0
              ? referenceImageDataUrls(referenceImages)
              : undefined,
          reference_videos:
            supportsReferences && referenceVideos.length > 0
              ? referenceVideos.map(
                  (entry): VideoReferenceVideo => ({
                    video: entry.video.dataUrl,
                    audio: entry.audio?.dataUrl,
                    trim_start_seconds: entry.trimStartSeconds ?? undefined,
                    trim_end_seconds: entry.trimEndSeconds ?? undefined,
                  }),
                )
              : undefined,
          reference_audios:
            supportsReferences && referenceAudios.length > 0
              ? referenceAudios.map((entry) => entry.dataUrl)
              : undefined,
          reference_image_size: canPickReferenceSize ? referenceImageSize : undefined,
          flow_shift:
            defaultFlowShift != null && flowShift != null && flowShift !== defaultFlowShift
              ? flowShift
              : undefined,
          audio_flow_shift:
            canPickAudioFlowShift && audioFlowShift != null && audioFlowShift !== defaultAudioFlowShift
              ? audioFlowShift
              : undefined,
          ...continuationRequest(supportsContinuation, stagedClip?.dataUrl, continuationKeep),
          live_preview: livePreview,
        };
    // Read once: a clip picked while the first run uploads belongs to the next request.
    const continuedFrom =
      request.first_frame && continued.current?.dataUrl === request.first_frame ? continued.current.clipId : undefined;
    const seeds = runSeeds(resolvedSeed, runs);
    const send = async (runSeed: number) => {
      const named = {
        ...request,
        continued_from: continuedFrom,
        seed: hosted && !hosted.supports_seed ? undefined : runSeed,
        request_id: newRequestId(),
      };
      const restored = lastRestored.current;
      if (!hosted && restored && !recipeModelToReload(restored, restoreStatusRef.current, ggufQuantLabel)) {
        named.sampler = samplerToSend(restored, named, defaultFlowShift);
      }
      const sent = requestToSend(named, unanswered.current);
      unanswered.current = null;
      try {
        const answer = await sendClip(sent, (clip) => generateVideo(clip, hosted ? null : status?.model_ref));
        if (answer.video_id) orderedClips.current.push(answer.video_id);
        return answer;
      } catch (err) {
        if (isUnanswered(err)) unanswered.current = sent;
        throw err;
      }
    };
    submittedAt.current = performance.now();
    if (!hosted && fixedNote && defaultSteps != null && defaultGuidance != null) {
      setSteps(defaultSteps);
      setGuidance(defaultGuidance);
      toast.info(fixedNote, { id: "video-fixed-recipe" });
    }
    if (!adding) runsStopped.current = false;
    const showRefusal = (err: unknown, taken = 0) => {
      const rest = partlyTaken(runs, taken);
      if (rest) {
        setRuns(runs - taken);
        if (!hosted || hosted.supports_seed) setSeed((now) => remainingSeed(now, seed, seeds[taken]));
      }
      if (isUnanswered(err)) {
        toast.error("Studio did not answer, so this clip may or may not have started", {
          description: [
            rest,
            "Check your connection, then press Generate again: a clip it already took is not made twice.",
          ]
            .filter(Boolean)
            .join(" "),
        });
        return;
      }
      if (rest) toast.info(rest);
      const refusal = err instanceof Error ? err.message : null;
      if (!showVideoFailureToast(refusal) && refusal) toast.error(refusal);
      void resyncAfterGenerateRefusal();
    };
    const queueRuns = async (rest: number[]) => {
      const stops = allStopped.current;
      let taken = runs - rest.length;
      setAddingRuns(true);
      try {
        for (const runSeed of rest) {
          if ((runsStopped.current && !adding) || allStopped.current !== stops) return;
          const queued = await send(runSeed);
          taken += 1;
          if (allStopped.current !== stops && queued.video_id) {
            await cancelVideoGeneration(queued.video_id).catch(() => undefined);
          }
          if (!isMounted.current) return;
          if (queued.video_id) {
            addMoreClip(queued.video_id, request.prompt, {
              status: queued.status === "started" ? "rendering" : "waiting",
              position: queued.queue_position ?? null,
              provider: hosted?.provider_name ?? null,
            });
          }
        }
      } catch (err) {
        if (isMounted.current) showRefusal(err, taken);
      } finally {
        if (isMounted.current) setAddingRuns(false);
      }
    };
    if (adding) {
      await (runsQueued.current = queueRuns(seeds));
      return;
    }
    const provider = hosted?.provider_name ?? null;
    setFollowed({ provider });
    useCreateView.getState().startRun("video");
    setGenStep(null);
    genVideoId.current = null;
    admitting.current = true;
    cancelOnAdmit.current = false;
    let accepted: VideoGenerateResponse;
    try {
      accepted = await send(resolvedSeed);
    } catch (err) {
      admitting.current = false;
      cancelOnAdmit.current = false;
      if (!isMounted.current) return;
      setFollowed(null);
      setGenStep(null);
      showRefusal(err);
      return;
    }
    admitting.current = false;
    if (cancelOnAdmit.current) {
      cancelOnAdmit.current = false;
      // Cancel was pressed while the POST was in flight: stop exactly the clip it created.
      if (accepted.video_id) {
        try {
          await cancelVideoGeneration(accepted.video_id);
        } catch {
          // 409: already ended; its outcome still arrives below.
        }
      }
    }
    if (accepted.video_id) storeVideoJob(accepted.video_id);
    if (accepted.status === "queued" && accepted.video_id) {
      startQueuePoll({
        videoId: accepted.video_id,
        position: accepted.queue_position ?? null,
        etaSeconds: accepted.eta_seconds ?? null,
        provider: provider ?? undefined,
      });
    } else {
      startGenPoll(accepted.video_id ?? null, provider);
    }
    if (seeds.length > 1) await (runsQueued.current = queueRuns(seeds.slice(1)));
  }, [
    addMoreClip,
    clipForm,
    defaultGuidance,
    defaultSteps,
    fixedNote,
    generating,
    heldStart,
    hosted,
    modelKnown,
    setGenStep,
    generateCanvas,
    status?.supports_cfg,
    status?.model_ref,
    supportsFirstFrame,
    supportsLastFrame,
    firstFrame,
    lastFrame,
    supportsReferences,
    referenceImages,
    referenceVideos,
    referenceAudios,
    canPickReferenceSize,
    defaultFlowShift,
    defaultAudioFlowShift,
    canPickAudioFlowShift,
    supportsContinuation,
    continuationClip,
    startGenPoll,
    startQueuePoll,
    storeVideoJob,
    resyncAfterGenerateRefusal,
  ]);
  const handleGenerateRef = useRef(handleGenerate);
  useEffect(() => {
    handleGenerateRef.current = handleGenerate;
  }, [handleGenerate]);

  const handleStarter = (entry: StarterEntry, option: StarterOption) => {
    if (busy !== null || generating) return;
    handleModelSelect(option.id, option.meta);
    setPrompt((current) => promptAfterStarter(current, entry, currentMediaCatalog().starters));
    if (entry.width && entry.height) {
      showResolution([entry.width, entry.height]);
      resolutionChosen.current = true;
    }
  };
  const emptyNote = (
    <div className="flex flex-col items-center gap-3 text-muted-foreground">
      <HugeiconsIcon icon={FlimSlateIcon} className="size-12" strokeWidth={1.5} />
      <p className="text-sm">
        {modelKnown
          ? "Enter a prompt and hit Generate."
          : localRefusal !== null
            ? connectedModels.length > 0
              ? "Select a cloud model to start"
              : "Add a cloud provider, such as Google Gemini or OpenRouter, to make videos."
            : "Select a video model to load"}
      </p>
    </div>
  );
  const emptyStage =
    status !== null && !status.loaded && !hosted && localRefusal === null && busy === null && !generating ? (
      <StarterGallery scope="video" host={hostClass} onStart={handleStarter} fallback={emptyNote} />
    ) : (
      emptyNote
    );
  const readyToGenerate =
    hosted !== null || (status?.loaded === true && statusKnown && pendingPresetFps == null);
  // A pick changes steps and guidance before its load, and any load would stop a clip of the old model.
  const switchingModel = !hosted && (pickOnTrial || pendingLoad !== null);
  const runHeld =
    recoveringVideo || addingRuns || switchingModel || (!hosted && busy !== null) || !readyToGenerate;
  const canRun = !runHeld && pressed === null && Boolean(prompt.trim());
  const pressModel = hosted ? generator : `${status?.model_ref}|${status?.h3_task}`;
  const runOrRemember = () => {
    if (!arriving.busy) return void handleGenerate();
    if (admitting.current || isSecondClick(submittedAt.current, performance.now())) return;
    press({ form: clipForm, model: pressModel, drawn: false });
  };
  // A held start becomes the first frame in the next drawing, and is measured after that.
  const measuringPicture =
    (heldStart !== null && supportsFirstFrame) || (canvasSource !== null && measuredSource !== canvasSource);
  const inputCount =
    [firstFrame ?? heldStart, lastFrame, continuationClip].filter(Boolean).length +
    referenceImages.length + referenceVideos.length + referenceAudios.length;
  const inputsBefore = useRef(0);
  useEffect(() => {
    const removed = inputCount < inputsBefore.current;
    inputsBefore.current = inputCount;
    if (pressed && (removed || pageMode !== "create")) return dropPress();
    if (!pressed || arriving.busy) return;
    if (pressed.model !== pressModel) return dropPress();
    if (runHeld || measuringPicture) return;
    // The size that follows the picture is set in this drawing and read in the next one.
    if (!pressed.drawn) return press({ ...pressed, drawn: true });
    dropPress();
    void handleGenerate(false, pressed.form);
  });

  const loadControls = (
    <>
      {!nativeOnly && (
      <>
      <PanelSelect
        label="Speed"
        hint="Auto compiles every model at load: a clip takes minutes to denoise, so the one-time compile always pays for itself within a single run. eager = fused kernels, no compile. max adds TF32 + fused QKV, plus the step cache on 20+ step models."
        badge={<ResolvedBadge status={status} controlKey="speed_mode" />}
        value={speedMode}
        onChange={(v) => setSpeedMode(v as typeof speedMode)}
        options={withPrecisionDenials(
          [
            ["auto", "Auto"],
            ["off", "Off (bit-exact)"],
            ["eager", "Eager"],
            ["default", "Default (compile)"],
            ["max", "Max"],
          ],
          unusedSettings?.speed_mode,
        )}
      />
      {!status?.loaded || status.model_kind === "pipeline" ? (
        <PanelSelect
          label="Precision"
          hint="How the model computes. Auto picks per model and GPU: usually Fast FP8 (INT8, or FP8 where the card has it), quantising the transformer onto low-precision tensor cores, but it keeps plain bf16 for models where quantising was measured as no faster or visibly different, and when the device or memory plan can't take it, so Auto is not always the fastest choice. The header reports what Auto picked. Off always runs bf16."
          badge={<ResolvedBadge status={status} controlKey="transformer_quant" />}
          value={transformerQuant}
          onChange={(v) => setTransformerQuant(v as typeof transformerQuant)}
          options={[
            ["auto", "Auto (per model and GPU)"],
            ["none", "Off (bf16)"],
            ...(hostOffersDensePrecision(hostClass)
              ? withPrecisionDenials(
                  withNvfp4Option(
                    [
                      ["fp8", "FP8"],
                      ["int8", INT8_OPTION],
                      ["nvfp4", "NVFP4 (Blackwell)"],
                      ["mxfp8", "MXFP8 (Blackwell)"],
                    ] as SelectOption[],
                    nvfp4Diffusion,
                  ),
                  precisionDenials,
                )
              : []),
          ]}
        />
      ) : (
        <PanelRow label="Precision">
          <span className="text-right text-ui-12 text-muted-foreground">Full pipelines only</span>
        </PanelRow>
      )}
      </>
      )}
      <PanelSelect
        label="Memory"
        hint="auto measures free VRAM. fast keeps everything resident. balanced streams the transformer. low_vram also streams the text encoders and tiles the VAE decode (lowest VRAM, slowest)."
        badge={<ResolvedBadge status={status} controlKey="memory_mode" />}
        value={memoryMode}
        onChange={(v) => setMemoryMode(v as typeof memoryMode)}
        options={[
          ["auto", "Auto"],
          ["fast", "Fast (resident)"],
          ["balanced", "Balanced"],
          ["low_vram", "Low VRAM"],
        ]}
      />
      {!nativeOnly && (
      <>
      <PanelSelect
        label="Text encoder precision"
        hint={`Shrinks the text encoder to save memory, at some cost to quality. Default lets the model choose, which can be its hosted quantized encoder; pick Dense (bf16) to pin the released encoder.${encoderChoiceHints(encoderDenials, nvfp4Diffusion)} Restoring a clip's settings restores the precision it ran with. The loaded build below reports what was applied.`}
        badge={<ResolvedBadge status={status} controlKey="text_encoder_quant" />}
        value={textEncoderQuant}
        onChange={(v) => setTextEncoderQuant(v as typeof textEncoderQuant)}
        options={withPrecisionDenials(
          withNvfp4Option(
            [
              ["auto", "Default"],
              ["none", "Dense (bf16)"],
              ["fp8", "FP8 (storage)"],
              ["fp8_dynamic", "FP8 (compute)"],
              ["int8", "INT8"],
              ["nvfp4", "NVFP4"],
            ] as SelectOption[],
            nvfp4Diffusion,
          ),
          encoderDenials,
        )}
      />
      <PanelSelect
        label="Attention"
        hint={ATTENTION_SELECT_HINT}
        badge={<ResolvedBadge status={status} controlKey="attention_backend" />}
        value={attentionBackend}
        onChange={(v) => setAttentionBackend(v as typeof attentionBackend)}
        options={withPrecisionDenials(
          [
            ["auto", "Auto"],
            ["native", "Native SDPA"],
            ["cudnn", "cuDNN"],
            ["flash3", "FlashAttention 3"],
            ["sage", "SageAttention (INT8)"],
          ],
          unusedSettings?.attention_backend,
        )}
      />
      <PanelSelect
        label={INT8_ATTENTION_LABEL}
        hint={INT8_ATTENTION_HINT}
        badge={<ResolvedBadge status={status} controlKey="int8_attention" />}
        value={int8Attention}
        onChange={(v) => setInt8Attention(v as Int8AttentionChoice)}
        options={withPrecisionDenials(INT8_ATTENTION_OPTIONS, unusedSettings?.int8_attention)}
      />
      <PanelSelect
        label="Step cache"
        hint="Static skip extrapolates middle steps on a fixed schedule (12+ steps) and keeps the compile and CUDA graph; Wan2.2 A14B and LTX-2 run uncached. Auto uses it for text-to-video (no keyframes or references), at or above the step count it was measured at, on Wan2.2 TI2V 5B on every speed tier but Off/Eager, and on HunyuanVideo 1.5 and MiniMax-H3 on Max only. First-Block-Cache reuses the transformer tail across steps (larger quality cost); Auto turns it on for other many-step models on Max only. UNSLOTH_DIFFUSION_AUTO_STEP_SKIP=0 stops Auto from picking Static skip."
        badge={<ResolvedBadge status={status} controlKey="transformer_cache" />}
        value={transformerCache}
        onChange={(v) => setTransformerCache(v as typeof transformerCache)}
        options={withPrecisionDenials(
          [
            ["auto", "Auto"],
            ["off", "Off"],
            ["fbcache", "First-Block-Cache"],
            ["static", "Static skip"],
          ],
          unusedSettings?.transformer_cache,
        )}
      />
      </>
      )}
      {gpuChoices.length > 0 && (
        <PanelSelect
          label="GPU"
          hint={gpuChoices.some((d) => d.nativeOnly) ? NATIVE_GPU_HINT : `Which card this model loads on. Auto takes the card with the most free memory, or a clearly faster one that holds the model, and on a computer with several GPUs may put the text encoder, or a copy of the model for the guidance pass, on a second card. Picking a card keeps the whole model on that card. Multi-GPU means the cards inside this one computer: using two machines (for example two DGX Sparks) for one clip is not part of this release. ${MULTI_GPU_BATCH_NOTE}`}
          value={selectedGpu}
          onChange={setSelectedGpu}
          options={[
            ["auto", "Auto"],
            ...gpuChoices.map(
              (d) =>
                [
                  String(d.index),
                  `GPU ${d.index}${d.memoryTotalGb ? ` · ${Math.round(d.memoryTotalGb)} GiB` : ""}`,
                ] as [string, string],
            ),
          ]}
        />
      )}
    </>
  );
  const modelControls = (
    <PanelSelect
      {...familySelect}
      onChange={familySelect.onValueChange}
      badge={<ResolvedBadge status={status} controlKey="family_override" />}
    />
  );
  const runControls = (
      <PanelSwitch
        label="Live preview"
        hint="Show a rough preview of the first frame while the clip denoises. Costs no measurable speed and never changes the final video."
        checked={livePreview}
        onChange={(on) => setLivePreviewOff(!on)}
      />
  );

  const needsModel =
    !hosted &&
    (localRefusal !== null ||
      (busy === null &&
        status !== null &&
        (!status.loaded || (Boolean(heldStart) && !supportsFirstFrame && modelKnown))));
  const opening = busy === "loading" && !hosted && !generating;
  const loadedName = useMemo(() => loadedMediaName(status), [status]);
  const loadedVariant = loadedMediaVariant(status);
  const modelPicker = (
    <ComposerModel
      choosing={needsModel}
      loading={opening}
      className={generating ? NARROW_HIDDEN : undefined}
    >
      {busy === "loading" && closedLoad && (
        <LoadInlineStatus p={closedLoad} />
      )}
      {localRefusal !== null ? (
        <CloudVideoPicker models={connectedModels} hosted={hosted} onPick={chooseRunOn} />
      ) : (
        <ModelSelector
          triggerDataTour="video-model"
          models={videoModels}
          externalModels={externalModels}
          value={hosted ? generator : selectorModelId}
          loadedModelIdOverride={selectorModelId}
          loadedName={!hosted && busy !== "unloading" ? loadedName : null}
          loadedGgufVariantOverride={loadedVariant}
          activeGgufVariant={quant}
          onValueChange={handleModelSelect}
          resolveDownloadFootprint={resolveDownloadFootprint}
          loaded={busy === "unloading" ? false : undefined}
          onEject={status?.loaded && busy !== "unloading" ? handleEject : undefined}
          variant="ghost"
          className={cn(needsModel ? COMPOSER_MODEL_CHOOSE : COMPOSER_MODEL, busy === "loading" && NARROW_HIDDEN)}
          triggerLabel={needsModel ? "Select model" : undefined}
          align="end"
          task={VIDEO_GEN_TASKS}
          catalog={videoCatalog}
          mediaCards={mediaCards}
          opaqueKind={opaqueKind}
          hubCapability="video-gen"
          placeholder="Select model"
          open={active && selectorOpen}
          onOpenChange={(o) => setSelectorOpen(active && o)}
        />
      )}
      {/* Outside the selector: its eject is hidden during a first load. Say "load", never "download": that Cancel stops another job. */}
      {stoppingLoad && busy === "unloading" && (
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={true}
          className={COMPOSER_STOP}
        >
          Stopping load…
        </Button>
      )}
      {busy === "loading" && (
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <Button
              type="button"
              variant="outline"
              size="sm"
              aria-label="Cancel load"
              className={COMPOSER_STOP}
              onClick={() => void handleCancelLoad()}
            >
              <span>Cancel<span className={PHONE_HIDDEN}> load</span></span>
            </Button>
          </TooltipTrigger>
          <TooltipContent>Stop loading this model</TooltipContent>
        </Tooltip>
      )}
    </ComposerModel>
  );
  const hasStart = Boolean(heldStart || (supportsFirstFrame && firstFrame) || (supportsLastFrame && lastFrame));
  const tools = {
    label: "Tools",
    page: "/video" as const,
    apart: {
      ...TRAIN_TOOL,
      blocked: canTrain ? undefined : trainBlocked,
      needsPyTorch: trainNeedsPyTorch,
      unchecked: !canTrain && trainUnchecked,
      onOpen: () => setPageMode("train"),
    },
    value: picking ?? (continuationClip ? "continue" : hasStart ? startFrom : "create"),
    making: generating,
    onPick: (id: string) => {
      if (id === "restyle") setPageMode(id);
      else if (id === "animate" || id === "continue") setPicking(id);
      else openCreate();
    },
    tools: [
      { id: "create", label: "Create", icon: FlimSlateIcon, hint: "Generate videos from prompts" },
      { id: "animate", label: "Animate", icon: ImageIcon, hint: "Turn a picture into a video" },
      { id: "continue", label: "Continue", icon: ArrowRight02Icon, hint: "Make the next part of a clip" },
      {
        id: "restyle",
        label: "Restyle",
        icon: MagicWand01Icon,
        hint: "Redraw a clip in another style",
        needsPyTorch: restyleNeedsPyTorch,
        unchecked: restyleNeedsPyTorch && trainUnchecked,
        blocked: restyleNeedsPyTorch
          ? "Restyling a video needs PyTorch."
          : (restyleRefusal ?? (localRefusal === null ? undefined : "Restyling a video is not available here.")),
      },
    ],
  };
  const [adding, setAdding] = useState<string | null>(null);
  const withVideo = (item: LibraryItem, use: (video: GalleryVideo) => unknown) =>
    void videoRecord(item.id.slice("video:".length))
      .then(use)
      .catch((error) =>
        toast.error("Could not open the video", { description: error instanceof Error ? error.message : undefined }),
      );
  const continueClip = (item: LibraryItem) => {
    let clip: Omit<VideoStart, "dataUrl"> = {};
    // The start slot is claimed at the click: a picture chosen later replaces this one, and Generate waits for it.
    void arriving.pick(
      "start",
      async () => {
        const video = await videoRecord(item.id.slice("video:".length));
        clip = { prompt: video.joined_from ? undefined : video.prompt, clipId: video.id };
        return galleryVideoFrame(video.id, "last");
      },
      (dataUrl) => {
        holdStart({ ...clip, dataUrl }, "continue");
        toast.success("The clip's last frame is the start of the next one", {
          description: "Describe what happens next, then generate.",
        });
      },
    );
  };
  const startOn = (source: PictureSource | (() => Promise<string>)) =>
    void arriving.pick("start", source, (dataUrl) => {
      if (!supportsFirstFrame) return holdStart({ dataUrl });
      setStartFrom("animate");
      setFirstFrame(dataUrl);
      dropContinuationClip("a start frame replaces it");
    });
  const endOn = (source: PictureSource | (() => Promise<string>)) =>
    void arriving.pick("end", source, (dataUrl) => {
      setLastFrame(dataUrl);
      dropContinuationClip("an end frame replaces it");
    });
  const addReference = (source: PictureSource | (() => Promise<string>)) => {
    // Read side by side, numbered in the order picked.
    const before = referenceLanding.current;
    const landed = arriving.pick(
      null,
      source,
      (dataUrl) => {
        if (liveInputs.current.refusesReferences) return;
        setReferenceImages((prev) =>
          prev.length < 9 && hasReferenceRoom ? [...prev, stageReferenceImage(dataUrl)] : prev,
        );
      },
      () => before,
    );
    referenceLanding.current = before.then(() => landed);
  };
  const hasOrAwaits = (slot: "start" | "end", frame: string | null) => frame !== null || arriving.slots.includes(slot);
  const addStart = supportsReferences
    ? addReference
    : supportsLastFrame && hasOrAwaits("start", firstFrame) && !hasOrAwaits("end", lastFrame)
      ? endOn
      : startOn;
  const addSound = async (picked: File) => {
    const file = await classifiedAttachmentFile(picked);
    readReferenceFile("audio", file, {
      onLoaded: (dataUrl) =>
        dataUrl && setReferenceAudios((prev) => (prev.length < 3 ? [...prev, { name: file.name, dataUrl }] : prev)),
      onError: (message) => toast.error(message),
    });
  };
  const pictureChoice = (id: string, label: string, icon: IconSvgElement, title: string, use: (source: PictureSource) => void) => ({
    id,
    label,
    icon,
    grid: {
      title,
      onFile: use,
      onItem: use,
    },
  });
  const missingReference = supportsReferences && referenceImages.length + referenceVideos.length === 0;
  const otherModel = modelKnown ? "Not with this model" : "Needs a model";
  const addChoices: AddChoice[] = [
    ...(supportsReferences
      ? [
          {
            ...pictureChoice("picture", "Picture", ImageAdd01Icon, "Add a picture", addReference),
            blocked: hasReferenceRoom && referenceImages.length < 9 ? undefined : "No room left",
          },
        ]
      : [
          {
            ...pictureChoice("start", "Start picture", ImageIcon, "Pick a picture to start from", startOn),
            blocked: modelKnown && !supportsFirstFrame ? otherModel : undefined,
          },
          {
            ...pictureChoice("end", "End picture", ArrowRight02Icon, "Pick a picture to end on", endOn),
            blocked: supportsLastFrame ? undefined : otherModel,
          },
        ]),
    {
      id: "clip",
      label: "Clip to continue",
      icon: FlimSlateIcon,
      grid: { title: "Pick a clip to continue", kind: "video", onItem: continueClip },
    },
    {
      id: "sound",
      label: "Sound",
      icon: MusicThreeIcon,
      apart: true,
      blocked: !supportsReferences
        ? otherModel
        : missingReference
          ? "Add a picture or video first"
          : referenceAudios.length < 3 && hasReferenceRoom
            ? undefined
            : "No room left",
      file: { accept: REFERENCE_PICKER_ACCEPT.audio, onFile: (file) => void addSound(file) },
    },
  ];
  const frames = [
    {
      src: supportsFirstFrame ? firstFrame : (heldStart?.dataUrl ?? null),
      label: "Start frame",
      badge: "Start",
      clear: () => {
        setHeldStart(null);
        setFirstFrame(null);
      },
    },
    { src: supportsLastFrame ? lastFrame : null, label: "End frame", badge: "End", clear: () => setLastFrame(null) },
    ...(supportsReferences
      ? [
          ...referenceImages.map((picture, index) => ({
            src: picture.dataUrl as string | null,
            label: `Picture ${index + 1}`,
            badge: String(index + 1),
            clear: () => setReferenceImages((prev) => prev.filter((_, i) => i !== index)),
          })),
          ...referenceAudios.map(({ name }, index) => ({
            src: null,
            icon: MusicThreeIcon,
            label: `Sound ${index + 1}: ${name}`,
            badge: "Sound",
            clear: () => setReferenceAudios((prev) => prev.filter((_, i) => i !== index)),
          })),
        ]
      : []),
  ].filter((frame) => frame.src || "icon" in frame);
  const recallPrompt = usePromptHistory("video", setPrompt);
  useOverPictures(active);
  const favoritesOpen = useCreateView((s) => s.favorites);
  const takeExample = useExampleElsewhere();
  const ideas = usePromptIdeas({
    kind: "video",
    active,
    generating,
    subject: frames.length === 0 && !continuationClip,
    prompt,
    setPrompt,
  });
  useKeptPrompts("", useMemo(() => ({ video: prompt }), [prompt]), ideas.writing);
  const describe = (picture: string) => void ideas.write({ picture });
  const describeTarget: DropTarget = { id: "describe", label: "Write its prompt", icon: ScanImageIcon };
  const dropTargets: DropTarget[] = supportsReferences
    ? [{ id: "add", label: "Add this picture", icon: ImageAdd01Icon }, describeTarget]
    : [
        { id: "start", label: "Start from it", icon: ImageIcon },
        ...(supportsLastFrame ? [{ id: "end", label: "End on it", icon: ArrowRight02Icon }] : []),
        describeTarget,
      ];
  const dropPicture = (target: string, { galleryId, file }: DroppedPicture) => {
    showComposer();
    const item = galleryId && useLibraryStore.getState().items.find(({ id }) => id === `image:${galleryId}`);
    const source = item || file;
    if (!source) return;
    if (target === "describe") void openPicture(source, (dataUrl) => void ideas.offer(dataUrl));
    else if (target === "add") addStart(source);
    else if (target === "end") endOn(source);
    else startOn(source);
  };
  useEffect(() => {
    takePicture.current = (file) => dropPicture(supportsReferences ? "add" : "start", { file });
  });
  const generateNow = () => {
    if (ideas.writing) return;
    if (needsModel && prompt.trim()) {
      if (localRefusal !== null) askForCloudVideo(connectedModels);
      else setSelectorOpen(true);
      return;
    }
    if (!canRun) return;
    if (useCreateView.getState().dictating) return;
    runOrRemember();
  };
  // Enter flushes the typed prompt first; the run starts from the render that has it.
  const [submitAsk, setSubmitAsk] = useState(0);
  const submitDone = useRef(0);
  useEffect(() => {
    if (submitAsk === submitDone.current) return;
    submitDone.current = submitAsk;
    generateNow();
  });
  const durationField = (
    <PanelSelect
      label="Duration"
      hint="Clip length at the current frame rate. The model sets which lengths are possible."
      value={String(numFrames)}
      onChange={(v) => {
        const frames = Number(v);
        durationChosen.current = true;
        setDurationIntentSeconds(frames / fps);
        storeHandLength(String(frames / fps));
        setNumFrames(frames);
      }}
      options={durationOptions.map((o) => [String(o.frames), `${o.seconds.toFixed(1)} s · ${o.frames} frames`])}
    />
  );
  const clipCount = (
    <PanelCount
      label="Clips"
      hint="Made one after another. Each uses the next seed, so they differ and can be made again."
      value={runs}
      max={RUNS_MAX}
      onChange={setRuns}
    />
  );
  const ratioTiles = (
    <RatioTiles
      value={sourceSized ? MATCH_SOURCE : aspect}
      portrait={portrait}
      onPick={(key, turned) => {
        setAspect(key);
        setPortrait(turned);
        const area = Math.sqrt(shownSize[0] * shownSize[1]);
        const ratio = Math.sqrt(ratioHW(key, turned));
        applySize(
          snapVideoDim(area / ratio, sizeLimits),
          snapVideoDim(area * ratio, sizeLimits),
          true,
        );
      }}
    />
  );
  const runOnFirst = hosted !== null || connectedModels.length > 0 || localRefusal !== null;
  const runOnRow = (
    <VideoRunOn
      models={connectedModels}
      hosted={hosted}
      localReason={
        localRefusal && (
          <p className="text-ui-12 leading-snug text-muted-foreground">
            {localRefusal}
          </p>
        )
      }
      onPick={chooseRunOn}
      onLocal={() => chooseRunOn("")}
    />
  );
  const sizeHint = `Sizes go in steps of ${sizeLimits.multiple} pixels. The model was trained at ${resolutionPresets.map(([w, h]) => `${w} × ${h}`).join(", ")}; other sizes may lower quality.`;
  const sizeControls = (
    <>
      {ratioTiles}
      {startStretch > 1.1 && (
        <p className="text-ui-12 leading-snug text-muted-foreground" data-testid="video-start-stretch">
          The start frame will be stretched {startStretch.toFixed(1)}x to fill {videoSize[0]} × {videoSize[1]}.
        </p>
      )}
      {canvasSource && matchedResolution && !sourceSized && (
        <Button type="button" size="sm" variant="secondary" onClick={() => changeAspect(MATCH_SOURCE)}>
          Match the {startFrom === "continue" ? "clip" : "picture"}
        </Button>
      )}
      <SizeBoxes
        width={
          <DimensionSelect
            label="Width"
            value={shownSize[0]}
            active={active}
            onChange={(v) => applySize(v, shownSize[1])}
            options={dimOptions}
            snap={(n) => snapVideoDim(n, sizeLimits)}
          />
        }
        height={
          <DimensionSelect
            label="Height"
            value={shownSize[1]}
            active={active}
            onChange={(v) => applySize(shownSize[0], v)}
            options={dimOptions}
            snap={(n) => snapVideoDim(n, sizeLimits)}
          />
        }
        onFlip={flipDimensions}
      />
      {status?.defaults && !sourceSized && !isPresetSize(videoSize[0], videoSize[1], sizeLimits) && (
        <p className="text-ui-12 leading-snug text-muted-foreground">
          Not one of the model&apos;s trained sizes, so quality may be lower.
        </p>
      )}
      <PanelSelect
        label="Trained sizes"
        hint="The sizes the loaded model was trained at, which give the best quality. Portrait sizes are marked."
        value={trainedSizeValue(videoSize, sizeLimits, sourceSized)}
        placeholder="Choose"
        onChange={(v) => {
          const preset = resolutionPresets.find(([w, h]) => `${w}x${h}` === v);
          if (preset) applySize(preset[0], preset[1]);
        }}
        options={resolutionPresets.map(([w, h]) => [`${w}x${h}`, `${w} × ${h}${h > w ? " (portrait)" : ""}`])}
      />
    </>
  );

  return (
    <div
      {...{ [MEDIA_RAIL_ROOT_ATTR]: "" }}
      style={railRootStyle}
      className="diffusion-surface media-header-layout @container/page relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden pt-[var(--studio-content-top-inset,0px)]"
    >
      {active && <GuidedTour {...tour.tourProps} />}
      <CreateNews kind="video" active={active} />
      <OrderClipsDialog ask={active ? orderAsk : null} onClose={() => setOrderAsk(null)} />
      <Dialog
        open={pendingH3Load !== null}
        onOpenChange={(open) => {
          if (!open) cancelH3TaskChoice();
        }}
      >
        <DialogContent className="max-w-lg rounded-3xl">
          <DialogHeader>
            <DialogTitle>MiniMax H3 mode</DialogTitle>
            <DialogDescription>Each mode loads its own model.</DialogDescription>
          </DialogHeader>
          <div className="grid gap-3 sm:grid-cols-2">
            <Button
              type="button"
              variant="outline"
              className="h-auto items-start justify-start whitespace-normal rounded-xl p-4 text-left"
              onClick={() => chooseH3Task("fl2va")}
            >
              <span className="grid gap-1">
                <span className="font-medium">Text / frames to video</span>
                <span className="text-ui-11 font-normal leading-snug text-muted-foreground">
                  A prompt, plus optional first and last frames.
                </span>
              </span>
            </Button>
            <Button
              type="button"
              variant="outline"
              className="h-auto items-start justify-start whitespace-normal rounded-xl p-4 text-left"
              onClick={() => chooseH3Task("ref2va")}
            >
              <span className="grid gap-1">
                <span className="font-medium">Reference to video</span>
                <span className="text-ui-11 font-normal leading-snug text-muted-foreground">
                  Add a reference picture or video. Sound is optional.
                </span>
              </span>
            </Button>
          </div>
        </DialogContent>
      </Dialog>
      {cpuExperimental ? <VideoCpuExperimentalBanner /> : null}
      {pageMode !== "create" && (
        <MediaRailResizeHandle kind="video" placement="page" className="hidden @[50rem]:block" />
      )}
      <CreateHeader
        kind="video"
        tools={pageMode === "create" ? tools : { ...tools, value: pageMode }}
        subject={
          pageMode === "train" ? (
            <TrainBaseSelector
              families={trainFamilies}
              familyName={trainFamilyName}
              base={trainBaseChoice}
              onSelect={(family, repo) => {
                setTrainFamilyName(family);
                setTrainModelPicked(true);
                setTrainBaseChoice(repo);
              }}
            />
          ) : pageMode === "restyle" ? (
            <span className="flex h-[calc(34px*var(--ui-space-scale,1))] items-center truncate px-2.5 text-ui-13 font-medium">
              Cosmos3-Nano-Sim-Transfer
            </span>
          ) : undefined
        }
        onHome={pageMode === "create" ? undefined : () => setPageMode("create")}
        back={pageMode !== "create"}
      >
        {pageMode === "create" && status?.loaded && !hosted && <LoadedModelDetails status={status} />}
        {pageMode === "create" && <WallControls kind="video" />}
      </CreateHeader>
      {trainMounted && (
        <div className={pageMode === "train" ? "contents" : "hidden"} inert={pageMode !== "train" || undefined}>
          <DiffusionTrainPanel
            active={active && pageMode === "train"}
            page="video"
            loadedFamily={null}
            loadedBaseRepo={null}
            onTrainingComplete={() => useImageWorkflowStore.getState().noteTrainingComplete()}
            onDeploy={(args) => {
              useImageWorkflowStore.getState().requestDeploy(args);
              void navigateToImages({ to: "/images" });
            }}
            onDeployVideo={handleDeployVideoAdapter}
            familyName={trainFamilyName}
            onFamilyNameChange={setTrainFamilyName}
            baseChoice={trainBaseChoice}
            onBaseChoiceChange={setTrainBaseChoice}
            onFamiliesChange={setTrainFamilies}
            modelPicked={trainModelPicked}
          />
        </div>
      )}
      {restyleMounted && (
        <div className={pageMode === "restyle" ? "contents" : "hidden"} inert={pageMode !== "restyle" || undefined}>
          <VideoRestylePanel active={active} restore={restyleRecipe} />
        </div>
      )}
      {pageMode === "create" && (
        <div className="relative flex min-h-0 w-full min-w-0 flex-1">
          <div
            ref={nativeDropRef}
            onDragOver={onImportDragOver}
            onDrop={onImportDrop}
            data-tour="video-preview"
            className={cn("relative flex min-w-0 flex-1 flex-col overflow-hidden", railPane)}
          >
            <ToolRail {...tools} floating={fullWidth} dataTour="video-tools" />
            <input
              ref={importFileRef}
              type="file"
              accept="video/mp4,video/webm,video/quicktime,.m4v"
              className="hidden"
              data-testid="video-import-settings-input"
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.target.value = "";
                if (file) void importSettings(file);
              }}
            />
            <WallViewer
              active={active && pageMode === "create"}
              kind="video"
              extra={(item) => (
                <ViewerRecipe
                  id={item.id.slice("video:".length)}
                  onRestore={(video) => {
                    setViewing(null);
                    restoreSettings(video);
                  }}
                />
              )}
              tools={(item) => (
                <>
                  <DropdownMenuItem
                    onClick={() => {
                      setViewing(null);
                      continueClip(item);
                    }}
                  >
                    <HugeiconsIcon icon={ArrowRight02Icon} strokeWidth={1.75} className="size-icon" />
                    Continue this clip
                  </DropdownMenuItem>
                  <JoinBeforeMenuItem item={item} label="Join with the clip before it" />
                </>
              )}
              more={(item) => (
                <>
                  <DropdownMenuItem onClick={() => withVideo(item, (video) => saveAs(video, "webm"))}>
                    Save as WebM (web embeds)
                  </DropdownMenuItem>
                  <DropdownMenuItem onClick={() => withVideo(item, (video) => saveAs(video, "gif"))}>
                    Save as GIF (no audio)
                  </DropdownMenuItem>
                </>
              )}
            />
            <RunWall
              active={active && pageMode === "create"}
              kind="video"
              progress={genProgress}
              running={generating}
              queued={queuedVideo}
              ratio={shownSize ? shownSize[0] / shownSize[1] : 16 / 9}
              hasAudio={Boolean(status?.has_audio)}
              preview={livePreview}
              examples={favoritesOpen ? IMAGE_EXAMPLES : undefined}
              onExample={takeExample}
              action={(item) =>
                wallMedia(item.id) === "video"
                  ? { label: "Continue", icon: ArrowRight02Icon, run: () => continueClip(item) }
                  : null
              }
              menuItems={(item) =>
                wallMedia(item.id) === "video" ? (
                  <>
                    <DropdownMenuItem onClick={() => continueClip(item)}>
                      <HugeiconsIcon icon={ArrowRight02Icon} strokeWidth={1.75} className="size-icon" />
                      Continue this clip
                    </DropdownMenuItem>
                    <JoinBeforeMenuItem item={item} label="Join with the clip before it" />
                  </>
                ) : null
              }
              empty={
                <div className="flex flex-col items-center gap-8 pt-[max(2rem,10vh)] text-center">
                  <h1 className="text-balance font-heading text-3xl font-medium">What do you want to make?</h1>
                  {generating ? null : emptyStage}
                </div>
              }
            />
            <CreateDock>
              {!hosted && notice}
              <VideoQueuePanel
                clips={moreClips}
                onCancel={(clip) => handleCancelMore([clip])}
                onCancelAll={() => handleCancelMore(moreClips, true)}
              />
              <ToolBar {...tools} dataTour="video-tools" />
              <form
                data-tour="video-settings"
                data-testid="video-composer"
                className={cn(COMPOSER_CARD, "relative")}
                onSubmit={(event) => {
                  event.preventDefault();
                  generateNow();
                }}
              >
                <ComposerDrop active={active} targets={dropTargets} onDrop={dropPicture} />
                <ComposerPrompt
                  hint={(hosted ? null : status)?.prompt_hint || undefined}
                  text={prompt}
                  pictures={
                    <>
                      <IdeasLine ideas={ideas} />
                      <ComposerPictures
                        pictures={frames}
                        onRemove={(index) => frames[index]?.clear()}
                      />
                    </>
                  }
                >
                  <DeferredTextarea
                    data-type-to-activate="prompt"
                    dir="auto"
                    rows={1}
                    aria-label="Prompt"
                    className={COMPOSER_INPUT}
                    placeholder={
                      missingReference
                        ? " "
                        : !hasStart
                        ? "Describe your video"
                        : startFrom === "continue"
                          ? "Describe what happens next"
                          : "Describe how the picture should move"
                    }
                    readOnly={ideas.writing}
                    value={prompt}
                    onValueChange={setPrompt}
                    onKeyDown={(e) => {
                      if (recallPrompt(e)) return;
                      if (!submitsOnEnter(e)) return;
                      const typed = e.currentTarget.value;
                      flushSync(() => setPrompt(typed));
                      setSubmitAsk((n) => n + 1);
                    }}
                    onPaste={(e) => {
                      const picture = e.clipboardData.files[0];
                      if (!picture?.type.startsWith("image/")) return;
                      e.preventDefault();
                      addStart(picture);
                    }}
                  />
                  {missingReference && (
                    <ComposerSlot before="Make a video from" onClick={() => setAdding("picture")} />
                  )}
                </ComposerPrompt>
                <div className={COMPOSER_ROW}>
                  <div className={COMPOSER_CHIPS}>
                    <AddMenu
                      active={active}
                      choices={addChoices}
                      picking={picking === "animate" ? (supportsReferences ? "picture" : "start") : picking === "continue" ? "clip" : adding}
                      onPicking={(id) => {
                        setAdding(id);
                        setPicking(null);
                      }}
                      needs={missingReference && prompt.trim() ? { id: "picture", label: "Add picture" } : undefined}
                    />
                    {hosted ? (
                      <ConnectedVideoChips
                        model={hosted}
                        kept={connectedSettings}
                        onChange={setConnectedSettings}
                        runs={runs}
                        clipCount={clipCount}
                      />
                    ) : (
                      <>
                        <ComposerChip icon={<RatioGlyph ratio={shownSize[0] / shownSize[1]} />} label="Size" short="icon" popover={sizeControls}>
                          {shownSize[0]} × {shownSize[1]}
                        </ComposerChip>
                        <ComposerChip
                          icon={<HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-4" />}
                          label="Length"
                          short="text-narrow"
                          popover={
                            <>
                              {durationField}
                              {clipCount}
                            </>
                          }
                        >
                          {(numFrames / fps).toFixed(1)} s{runs > 1 ? ` × ${runs}` : ""}
                        </ComposerChip>
                      </>
                    )}
                    <IdeasButton
                      ideas={ideas}
                      onFile={(file) => void openPicture(file, describe)}
                      onItem={(item) => void openPicture(item, describe)}
                    />
                  </div>
                  <ArrivingNote note={arriving.note} onCancel={() => arriving.drop()} />
                  {heldStart && !supportsFirstFrame && modelKnown && (
                    <p className={COMPOSER_NOTE}>This model cannot start from a picture.</p>
                  )}
                  {switchingModel && busy === null && !needsModel && (
                    <p role="status" data-testid="video-generate-notice" className={COMPOSER_NOTE}>{pendingLoad?.notice ?? SWITCHING_MODELS}</p>
                  )}
                  {modelPicker}
                  <div className={cn(COMPOSER_RUN, opening ? NARROW_HIDDEN : needsModel && !generating && RUN_AWAY)}>
                    <DictateButton active={active && pageMode === "create"} className={PHONE_HIDDEN} />
                    {generating ? (
                      <>
                        <Button
                          type="button"
                          className={COMPOSER_STOP}
                          variant="outline"
                          onClick={(event) => {
                            keepPlace(event);
                            handleCancelGenerate();
                          }}
                        >
                          <RunStopRing progress={genProgress} queued={queuedVideo !== null} />
                          {stopButtonLabel({ stopping, done: null, count: 1, idle: "Cancel" })}
                        </Button>
                        <RunArrow
                          label={runs > 1 ? `Queue ${runs} more` : "Queue"}
                          disabled={!canRun || ideas.writing}
                          onClick={runOrRemember}
                        />
                      </>
                    ) : needsModel ? null : (
                      <>
                        {!hosted && reloadPending && canReapply && (
                          <Tooltip>
                            <TooltipTrigger asChild={true}>
                              <Button
                                type="button"
                                aria-label="Reapply"
                                className={COMPOSER_STOP}
                                variant="secondary"
                                disabled={busy !== null || clipHere}
                                onClick={handleReapply}
                              >
                                <HugeiconsIcon icon={Refresh01Icon} className="size-4" />
                                <span className={PHONE_HIDDEN}>Reapply</span>
                                {reloadPending && <span aria-hidden={true} className="size-1.5 rounded-full bg-control-accent" />}
                              </Button>
                            </TooltipTrigger>
                            <TooltipContent>Reload the current model with the advanced options</TooltipContent>
                          </Tooltip>
                        )}
                        <RunArrow
                          type="submit"
                          label="Generate"
                          disabled={!canRun || ideas.writing}
                        />
                      </>
                    )}
                  </div>
                </div>
                <div className="flex flex-col gap-1 empty:hidden [&>*]:pt-2">
                  {!hosted && reloadPending && canReapply && busy === null && !generating && <ReloadPendingNote />}
                  {hosted && (
                    <p
                      data-testid="video-order-notice"
                      className="w-full text-center text-ui-11 leading-snug tabular-nums text-muted-foreground"
                    >
                      {orderNotice(hosted, connectedSettings, runs)}
                    </p>
                  )}
                </div>
              </form>
            </CreateDock>
          </div>
          <CreatePanel
            kind="video"
            title="Video settings"
            onApi={
              hosted
                ? undefined
                : () =>
                    useSettingsDialogStore.getState().openMediaApi({
                      kind: "video",
                      model: status?.loaded && status.repo_id ? publicModelId(status.repo_id) : null,
                    })
            }
          >
            <div className={CREATE_PANEL_BODY}>
              <PanelGroup title="Preset">
                <MediaGenerationPresetControl
                  wide={true}
                  kind="video"
                  presets={videoPresets.presets}
                  activePreset={videoPresets.activePreset}
                  ready={videoPresets.presetsReady}
                  hasUnsavedChanges={videoPresets.hasUnsavedChanges}
                  onSelect={videoPresets.selectPreset}
                  onSave={videoPresets.savePreset}
                  onDelete={videoPresets.deletePreset}
                  onImportFromFile={() => importFileRef.current?.click()}
                  importLabel="Load settings from a video"
                />
              </PanelGroup>
              {runOnFirst && <PanelGroup>{runOnRow}</PanelGroup>}
              {supportsKeyframes && (
                <PanelGroup
                  title={supportsLastFrame ? "Start and end frame" : "Start frame"}
                  hint={
                    <>
                      {supportsLastFrame
                        ? "Optional. A start frame animates that picture; an end frame makes the clip land on one; both make it travel between them. Text-to-video is what you get with neither. A picture sets the shape: the clip takes it at about the pixel count of the chosen size. On another size the start frame is stretched and the end frame is centre-cropped."
                        : "Optional. The clip starts on this picture and animates it (image-to-video); without one it is text-to-video. Match source picks the resolution preset closest to the picture's shape, and the picture is centre-cropped onto it."}
                    </>
                  }
                >
                <div className="grid gap-2" data-testid="video-keyframes">
                  <div className={supportsLastFrame ? "grid grid-cols-2 gap-2" : "grid gap-2"}>
                    {supportsFirstFrame && (
                      <div className="grid gap-1.5">
                        <span className={cn("text-ui-11 text-muted-foreground/70", !supportsLastFrame && "hidden")}>Start frame</span>
                        <ImageDropzone
                          key={restoreGeneration}
                          value={firstFrame}
                          onChange={setFirstFrame}
                          onRead={startOn}
                          label="Click or drop"
                          removeLabel="Remove start frame"
                        />
                      </div>
                    )}
                    {supportsLastFrame && (
                      <div className="grid gap-1.5">
                        <span className="text-ui-11 text-muted-foreground/70">End frame</span>
                        <ImageDropzone
                          key={restoreGeneration}
                          value={lastFrame}
                          onChange={setLastFrame}
                          onRead={endOn}
                          label="Click or drop"
                          removeLabel="Remove end frame"
                        />
                      </div>
                    )}
                  </div>
                  {canvasKeyframe && shapeRefused && sourceSized && (
                    <p className="text-ui-11 leading-snug text-destructive">
                      This picture is too tall or too wide for this model, which takes shapes between
                      1:4 and 4:1. Crop it, or pick a size: the clip then shows the middle of the picture.
                    </p>
                  )}
                </div>
                </PanelGroup>
              )}

              {supportsReferences && (
                <PanelGroup
                  title="References"
                  hint={
                    <>
                      Lock the clip to a character, style, motion, camera move or voice. Name them in
                      the prompt by the tags below -- "use the cat from &lt;Picture 1&gt;, match the
                      shot rhythm of &lt;Video 1&gt;" -- since order is what the model reads them by.
                      At most 9 pictures, 3 videos and 3 audio clips, 12 in all. Audio needs a picture
                      or a video to go with it.
                    </>
                  }
                >

                  <div className="grid grid-cols-3 gap-2">
                    {referenceImages.map((image, index) => (
                      // biome-ignore lint/suspicious/noArrayIndexKey: position is the reference's name
                      <div key={`picture-${index}`} className="grid gap-1">
                        <span className="text-ui-11 text-muted-foreground/70">
                          Picture {index + 1}
                        </span>
                        <div className="relative h-24 overflow-hidden rounded-lg border border-border bg-muted/30">
                          <button
                            type="button"
                            aria-label={`Edit crop for picture ${index + 1}`}
                            className="group h-full w-full overflow-hidden outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-primary"
                            onClick={() => setCropPictureIndex(index)}
                          >
                            <img
                              src={image.dataUrl}
                              alt=""
                              className="h-full w-full object-cover transition-transform group-hover:scale-[1.02]"
                            />
                            <span className="absolute inset-x-0 bottom-0 flex items-center justify-center gap-1 bg-gradient-to-t from-black/80 to-transparent px-2 pb-1.5 pt-6 text-ui-11 font-medium text-white">
                              <HugeiconsIcon icon={ImageCropIcon} className="size-3.5" />
                              Edit crop
                            </span>
                          </button>
                          <Tooltip>
                            <TooltipTrigger asChild={true}>
                              <Button
                                type="button"
                                variant="secondary"
                                size="icon"
                                aria-label={`Remove picture ${index + 1}`}
                                className="absolute right-1.5 top-1.5 size-7 bg-background/85 shadow-sm backdrop-blur-sm"
                                onClick={() =>
                                  setReferenceImages((prev) =>
                                    prev.filter((_, current) => current !== index),
                                  )
                                }
                              >
                                <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
                              </Button>
                            </TooltipTrigger>
                            <TooltipContent>Remove picture {index + 1}</TooltipContent>
                          </Tooltip>
                        </div>
                      </div>
                    ))}
                    {referenceImages.length < 9 && hasReferenceRoom && (
                      <div className="grid gap-1">
                        <span className="text-ui-11 text-muted-foreground/70">
                          Picture {referenceImages.length + 1}
                        </span>
                        <ImageDropzone
                          key={restoreGeneration}
                          value={null}
                          onChange={() => {}}
                          onRead={addReference}
                          label="Add"
                          className="h-24"
                          maxSide={referenceUploadSide}
                        />
                      </div>
                    )}
                  </div>

                  <div className="grid gap-1.5">
                    {referenceVideos.map((entry, index) => (
                      // biome-ignore lint/suspicious/noArrayIndexKey: position is the reference's name
                      <div key={`video-${index}`} className="grid gap-1">
                        <span className="text-ui-11 text-muted-foreground/70">Video {index + 1}</span>
                        <ReferenceMediaPicker
                          kind="video"
                          value={entry.video}
                          label={`Video ${index + 1}`}
                          onChange={(next) => {
                            const trim = defaultReferenceVideoTrim(next?.durationSeconds);
                            setReferenceVideos((prev) =>
                              next
                                ? prev.map((item, i) =>
                                    i === index
                                      ? {
                                          ...item,
                                          video: next,
                                          trimStartSeconds: trim.start,
                                          trimEndSeconds: trim.end,
                                        }
                                      : item,
                                  )
                                : prev.filter((_, i) => i !== index),
                            );
                          }}
                        />
                        <video
                          controls={true}
                          muted={true}
                          preload="metadata"
                          src={entry.video.dataUrl}
                          className="max-h-36 w-full bg-black object-contain"
                        />
                        <div className="grid grid-cols-2 gap-2">
                          <div className="grid gap-1 text-ui-11 text-muted-foreground">
                            Trim start (seconds)
                            <Input
                              aria-label={`Video ${index + 1} trim start in seconds`}
                              type="number"
                              min={0}
                              max={entry.video.durationSeconds}
                              step={0.1}
                              value={entry.trimStartSeconds ?? ""}
                              placeholder="0"
                              onChange={(event) =>
                                setReferenceVideos((prev) =>
                                  prev.map((item, i) =>
                                    i === index
                                      ? {
                                          ...item,
                                          trimStartSeconds:
                                            event.target.value === ""
                                              ? null
                                              : Number(event.target.value),
                                        }
                                      : item,
                                  ),
                                )
                              }
                            />
                          </div>
                          <div className="grid gap-1 text-ui-11 text-muted-foreground">
                            Trim end (seconds)
                            <Input
                              aria-label={`Video ${index + 1} trim end in seconds`}
                              type="number"
                              min={0}
                              max={entry.video.durationSeconds}
                              step={0.1}
                              value={entry.trimEndSeconds ?? ""}
                              placeholder={
                                entry.video.durationSeconds !== undefined
                                  ? Math.min(
                                      entry.video.durationSeconds,
                                      H3_REFERENCE_MAX_SECONDS,
                                    ).toFixed(1)
                                  : "15"
                              }
                              onChange={(event) =>
                                setReferenceVideos((prev) =>
                                  prev.map((item, i) =>
                                    i === index
                                      ? {
                                          ...item,
                                          trimEndSeconds:
                                            event.target.value === ""
                                              ? null
                                              : Number(event.target.value),
                                        }
                                      : item,
                                  ),
                                )
                              }
                            />
                          </div>
                        </div>
                        <ReferenceVideoTrimStatus
                          label={`Video ${index + 1}`}
                          start={entry.trimStartSeconds}
                          end={entry.trimEndSeconds}
                          sourceDuration={entry.video.durationSeconds}
                        />
                        <ReferenceMediaPicker
                          kind="audio"
                          compact={true}
                          value={entry.audio}
                          label="Replace its soundtrack (optional)"
                          onChange={(next) =>
                            setReferenceVideos((prev) =>
                              prev.map((item, i) => (i === index ? { ...item, audio: next } : item)),
                            )
                          }
                        />
                      </div>
                    ))}
                    {referenceVideos.length < 3 && hasReferenceRoom && (
                      <ReferenceMediaPicker
                        key={restoreGeneration}
                        kind="video"
                        value={null}
                        label={`Add video ${referenceVideos.length + 1}`}
                        onChange={(next) => {
                          if (!next) return;
                          const trim = defaultReferenceVideoTrim(next.durationSeconds);
                          setReferenceVideos((prev) => [
                            ...prev,
                            {
                              video: next,
                              audio: null,
                              trimStartSeconds: trim.start,
                              trimEndSeconds: trim.end,
                            },
                          ]);
                        }}
                      />
                    )}
                  </div>

                  <div className="grid gap-1.5">
                    {referenceAudios.map((audio, index) => (
                      // biome-ignore lint/suspicious/noArrayIndexKey: position is the reference's name
                      <div key={`audio-${index}`} className="grid gap-1">
                        <span className="text-ui-11 text-muted-foreground/70">Audio {index + 1}</span>
                        <ReferenceMediaPicker
                          kind="audio"
                          value={audio}
                          label={`Audio ${index + 1}`}
                          onChange={(next) =>
                            setReferenceAudios((prev) =>
                              next
                                ? prev.map((item, i) => (i === index ? next : item))
                                : prev.filter((_, i) => i !== index),
                            )
                          }
                        />
                      </div>
                    ))}
                    {referenceAudios.length < 3 &&
                      hasReferenceRoom &&
                      (referenceImages.length > 0 || referenceVideos.length > 0) && (
                        <ReferenceMediaPicker
                          key={restoreGeneration}
                          kind="audio"
                          value={null}
                          label={`Add audio ${referenceAudios.length + 1}`}
                          onChange={(next) => next && setReferenceAudios((prev) => [...prev, next])}
                        />
                      )}
                  </div>

                  {referenceImages.length === 0 && referenceVideos.length === 0 && (
                    <p className="text-ui-11 leading-snug text-muted-foreground/70">
                      This checkpoint generates from references. Add a picture or a video, or load a
                      first/last-frame checkpoint for plain text-to-video.
                    </p>
                  )}

                  {canPickReferenceSize && (
                    <PanelField
                      label="Reference detail"
                      hint="How reference pictures are sized. Match keeps them at the clip's own pixel area. Max encodes them at 2048px for stronger identity fidelity, and rides every sampling step, so it can be several times slower."
                    >
                      <Select
                        value={referenceImageSize}
                        onValueChange={(v) => setReferenceImageSize(v as "match" | "max")}
                      >
                        <SelectTrigger>
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent className="create-menu">
                          <SelectItem value="match">Match the clip</SelectItem>
                          <SelectItem value="max">Max (2048px, slower)</SelectItem>
                        </SelectContent>
                      </Select>
                    </PanelField>
                  )}
                </PanelGroup>
              )}

              {supportsContinuation && (
                <PanelGroup
                  title="Continue a clip"
                  hint={
                    <>
                      Optional, and instead of a start frame. The new clip starts on 5 frames of this
                      one and generates what happens next; describe that in the prompt. Up to 15
                      seconds. Its frames are matched to the frame rate; Match source sizes the video to
                      the clip's shape, and any other resolution centre-crops it.
                    </>
                  }
                >
                <div className="grid gap-2" data-testid="video-continuation">
                  <ReferenceMediaPicker
                    key={restoreGeneration}
                    kind="video"
                    value={continuationClip}
                    label="Clip to continue"
                    onChange={(next) => {
                      setContinuationClip(next);
                      // Live values, not the closure: an upload that finishes late holds stale ones.
                      if (next && (liveInputs.current.firstFrame || liveInputs.current.lastFrame)) {
                        setFirstFrame(null);
                        setLastFrame(null);
                        toast.info("Removed the start frame: the clip to continue replaces it");
                      }
                    }}
                  />
                  {continuationClip && (
                    <>
                      <video
                        controls={true}
                        muted={true}
                        preload="metadata"
                        src={continuationClip.dataUrl}
                        className="max-h-36 w-full bg-black object-contain"
                      />
                      {continuationDurationWarning(continuationClip.durationSeconds) && (
                        <p className="text-ui-11 leading-snug text-destructive">
                          {continuationDurationWarning(continuationClip.durationSeconds)}
                        </p>
                      )}
                      <PanelField
                        label="Continue"
                        hint="From its last frames picks up where the clip ends. From its first frames keeps its opening 5 frames and generates a new version of what follows."
                      >
                        <Select
                          value={continuationKeep}
                          onValueChange={(v) => setContinuationKeep(v as VideoContinuationKeep)}
                        >
                          <SelectTrigger aria-label="Which end of the clip to continue from">
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent className="create-menu">
                            {CONTINUATION_KEEP_OPTIONS.map((option) => (
                              <SelectItem key={option.value} value={option.value}>
                                {option.label}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      </PanelField>
                    </>
                  )}
                </div>
                </PanelGroup>
              )}

              {cropPictureIndex !== null && referenceImages[cropPictureIndex] && (
                <ReferenceImageEditor
                  key={cropPictureIndex}
                  open={true}
                  picture={referenceImages[cropPictureIndex]}
                  pictureNumber={cropPictureIndex + 1}
                  onOpenChange={(open) => {
                    if (!open) setCropPictureIndex(null);
                  }}
                  onApply={(dataUrl, crop) =>
                    setReferenceImages((prev) =>
                      applyReferenceImageCrop(prev, cropPictureIndex, dataUrl, crop),
                    )
                  }
                />
              )}

              {hosted ? (
                <PanelGroup title="Clip">
                  <ConnectedVideoFields model={hosted} kept={connectedSettings} onChange={setConnectedSettings} />
                </PanelGroup>
              ) : (
                <>
                  <PanelGroup title="Size" hint={sizeHint}>
                    {sizeControls}
                  </PanelGroup>
                  <PanelGroup title="Length">
                    {durationField}
                    {fpsOptions == null ? (
                      <PanelRow label="Frame rate" hint="Playback frame rate, fixed per model.">
                        <span className="text-ui-13 tabular-nums text-muted-foreground">{fps} fps</span>
                      </PanelRow>
                    ) : status?.defaults?.fps_choices?.length ? (
                      <PanelSelect
                        label="Frame rate"
                        hint="Frames per second the model generates and the clip plays at. The durations above follow it."
                        value={String(fps)}
                        onChange={(v) => setPickedFps(Number(v))}
                        options={fpsOptions.map((f) => [String(f), `${f} fps`])}
                      />
                    ) : (
                      <PanelSlider
                        label="Frame rate"
                        hint={`Frames per second the model generates and the clip plays at (${fpsOptions[0]} to ${fpsOptions[fpsOptions.length - 1]}). Durations above follow it.`}
                        value={fps}
                        min={fpsOptions[0]}
                        max={fpsOptions[fpsOptions.length - 1]}
                        step={1}
                        onChange={(v) => setPickedFps(Math.round(v))}
                      />
                    )}
                  </PanelGroup>
                  <PanelGroup title="Quality" action={!hosted && shownModel && shownSettings && (
                <ModelSettingsBar
                  kind="video"
                  model={shownModel}
                  settings={shownSettings}
                  current={{
                    steps,
                    guidance,
                    ...(sourceSized ? {} : { width: videoSize[0], height: videoSize[1] }),
                  }}
                  changed={settingsChanged}
                  newSize={sizePicked && !sourceSized}
                  onApply={(recipe) => {
                    setSteps(recipe.steps);
                    setGuidance(recipe.guidance);
                    if (recipe.source === "saved" && recipe.width && recipe.height) {
                      applySize(recipe.width, recipe.height);
                      resolutionChosen.current = false;
                    }
                  }}
                />
              )}>
                    <PanelSlider
                      label="Steps"
                      hint="Denoising steps. Distilled models want very few (8); the full base model wants more (30 to 40)."
                      value={steps}
                      min={1}
                      max={100}
                      step={1}
                      onChange={setSteps}
                      initial={shownSettings?.start.steps}
                    />
                    {status?.supports_cfg !== false && (
                      <PanelSlider
                        label="Guidance"
                        hint="Classifier-free guidance scale. Keep low (1) for the distilled model; the full model uses real guidance (3 to 4)."
                        value={guidance}
                        min={0}
                        max={20}
                        step={0.5}
                        onChange={setGuidance}
                        initial={shownSettings?.start.guidance}
                      />
                    )}
                    {status?.supports_cfg !== false && distilledNote && (
                      <p className="text-xs text-muted-foreground" data-testid="video-guidance-note">
                        {distilledNote}
                      </p>
                    )}
                  </PanelGroup>
                </>
              )}
              <PanelGroup title="Output">
                {clipCount}
                {(!hosted || hosted.supports_seed) && <PanelSeed value={seed} last={lastSeed} onChange={setSeed} />}
              </PanelGroup>
              <PanelGroup title="Prompt">
                {supportsNegative && (
                  <NegativePromptField
                    value={shownNegative(negativeChoice, modelNegative)}
                    onChange={(value) => setNegativeChoice(editedNegative(value, modelNegative, familyNegative))}
                    open={negativeOpen}
                    onOpenChange={setNegativeOpen}
                    hint={
                      hosted
                        ? "What to steer the video away from."
                        : negativePromptHint(defaultGuidance)
                    }
                  />
                )}
              </PanelGroup>
                {!hosted && loraCapable && (
                  <VideoLoraField
                    catalog={loraCapable ? loraCatalog : EMPTY_LORA_CATALOG}
                    selection={loraSelection}
                    onSelectionChange={setLoraSelection}
                    baked={bakedVideoLoraLabels(status)}
                    mayStay={videoLoraMayStay(loraSelection, status)}
                    reloadNeeded={loraReloadNeeded}
                    strengthOnly={videoLoraStrengthOnly(loraSelection, status)}
                    suggested={status?.suggested_lora}
                    reloadDisabled={busy !== null || clipHere || !canReapply}
                    onReload={handleReapply}
                  />
                )}
              {!hosted && (
                <AdvancedSettings
                  changed={flowShift !== null || audioFlowShift !== null}
                >
                  <PanelGroup title="Sampling">
                    {defaultFlowShift != null && (
                      <PanelSlider
                        label="Motion shift"
                        hint="Sigma shift of the video schedule. Higher spends more of the schedule at high noise, which reads as more motion and less fine detail. MiniMax-H3 ships 12."
                        value={flowShift ?? defaultFlowShift}
                        min={1}
                        max={30}
                        step={0.5}
                        onChange={setFlowShift}
                      />
                    )}
                    {canPickAudioFlowShift && defaultAudioFlowShift != null && (
                      <PanelSlider
                        label="Audio shift"
                        hint="Sigma shift of the audio schedule, which MiniMax-H3 runs alongside the video one. Ships at 3."
                        value={audioFlowShift ?? defaultAudioFlowShift}
                        min={1}
                        max={30}
                        step={0.5}
                        onChange={setAudioFlowShift}
                      />
                    )}
                  </PanelGroup>
                  {localRefusal === null && (
                    <>
                      <PanelGroup title="Speed and memory" hint="Used while the model loads. Reapply reloads it with what you changed.">
                        {loadControls}
                      </PanelGroup>
                      <PanelGroup title="Model">
                        {!runOnFirst && runOnRow}
                        {modelControls}
                      </PanelGroup>
                      <PanelGroup title="While making videos">{runControls}</PanelGroup>
                      <LoadedBuildSummary status={status} />
                      {canReapply && (
                      <Button type="button" variant="secondary" size="sm" className="w-full" disabled={busy !== null || clipHere} onClick={handleReapply}>
                        <HugeiconsIcon icon={Refresh01Icon} className="size-4" />
                        Reapply
                      </Button>
                    )}
                    </>
                  )}
                </AdvancedSettings>
              )}
            </div>
          </CreatePanel>
        </div>
      )}
      {loadAnywayDialog}
      {consentDialog}
    </div>
  );
}
