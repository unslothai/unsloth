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
  type KeyboardEvent as ReactKeyboardEvent,
  memo,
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
  ArrowLeftRightIcon,
  ArrowUpDownIcon,
  Cancel01Icon,
  Download01Icon,
  FlimSlateIcon,
  ImageCropIcon,
  InformationCircleIcon,
  PaintBrush02Icon,
  Refresh01Icon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";
import { Volume02Icon } from "@/lib/volume-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { AdvancedDisclosure } from "@/components/advanced-disclosure";
import { guidanceNote, negativePromptHint, usesNegativePrompt } from "./guidance-notes";
import { GalleryItemMenu, GalleryPinBadge } from "@/components/gallery-item-menu";
import { MediaRailResizeHandle } from "@/components/media-rail-resize-handle";
import { MediaViewer } from "@/components/media-viewer";
import { MessageCircleIcon, TestTubeOutlineIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { MEDIA_RAIL_ROOT_ATTR, useMediaRailWidth } from "@/hooks/use-media-rail-width";
import { StripDropLine } from "@/components/gallery-strip-reorder";
import { type StripDropCue, useStripReorder } from "@/hooks/use-strip-reorder";
import { ImageDropzone } from "@/components/image-dropzone";
import { MediaApiButton } from "@/components/media-api-button";
import { LibraryPageLink, SiblingMediaPageLink } from "@/components/media-page-link";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import {
  type AdapterDeployRequest,
  useImageWorkflowStore,
} from "@/features/images/stores/image-workflow-store";
import { type DiffusionLoraInfo, type LoraSpecInput, listDiffusionLoras } from "@/features/images/api";
import { DiffusionTrainPanel } from "@/features/images/train/diffusion-train-panel";
import {
  TrainBaseSelector,
  type TrainFamilyOption,
} from "@/features/images/train/train-base-selector";
import { translate, useT } from "@/i18n";
import {
  chatAboutMedia,
  revealInFolder,
  useLibraryFavorites,
  useRevealLabel,
} from "@/features/library";
import { GuidedTour, useGuidedTourController } from "@/features/tour";
import { buildVideoTourSteps } from "./tour";
import { type RestyleRecipe, VideoRestylePanel } from "./restyle-panel";
import { checkMediaCodecsOnce, desktopMissingMediaCodecPackages } from "./media-codec-notice";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { FullInstallDialog } from "@/features/settings/components/full-install-dialog";
import { useFullInstallBringsVideo } from "@/hooks/use-full-install-upgrade";
import {
  applyPin,
  fetchNextPage,
  fetchWhileStable,
  moveGalleryItem,
  nextSelectedId,
  pinnedOrder,
  removeGalleryItem,
  restorePinOrder,
  serializeById,
  sortGalleryItems,
  subscribeGalleryChanged,
} from "@/lib/gallery-flags";
import {
  dismissExample,
  isExampleDismissed,
  readLastPrompt,
  saveLastPrompt,
} from "@/lib/last-prompt";

import { useDiffusionGpuChoices } from "@/hooks/use-gpu-info";
import { useHardwareInfo } from "@/hooks/use-hardware-info";
import { usePersistedToggle } from "@/hooks/use-persisted-toggle";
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
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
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
import { SpinnerInView } from "@/components/ui/spinner-in-view";
import { readAfterUnload } from "@/lib/read-after-unload";
import { DeferredTextarea } from "@/components/deferred-textarea";
import { Textarea } from "@/components/ui/textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { InfoHint } from "@/components/ui/info-hint";
import { Switch } from "@/components/ui/switch";
import { useSidebar } from "@/components/ui/sidebar";
import { NegativePromptField, PROMPT_BOX_CLASS } from "@/components/negative-prompt-field";
import {
  ASPECT_RATIOS,
  AspectRatioSelect,
  DimensionSelect,
  matchAspect,
} from "@/components/media-size-controls";
import {
  fitVideoSize,
  isPresetSize,
  lockedVideoSize,
  snapVideoDim,
  trainedSizeValue,
  videoDimOptions,
  videoSizeAspect,
  videoSizeLimits,
} from "./video-size";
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
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { ModelSelector } from "@/features/model-picker/components/model-selector";
import {
  explicitFamily,
  resolvedFamilyOverrideSelection,
  useFamilyOverride,
} from "@/features/model-picker/components/model-selector/family-override";
import { VIDEO_GEN_TASKS } from "@/features/model-picker/components/model-selector/pickers";
import {
  type HostClass,
  hostOffersDensePrecision,
} from "@/features/model-picker/components/model-selector/host-artifact-policy";
import {
  VIDEO_CATALOG,
  catalogToModelOptions,
  downloadRepoIdFor,
  loadSpecFor,
} from "@/features/model-picker/components/model-selector/model-catalog";
import {
  useDenseQuantSchemes,
  useHostClass,
  useNvfp4Diffusion,
  useNvfp4DiffusionKnown,
  useSlowMediaRows,
} from "@/hooks/use-host-class";
import type { SlowMediaRows } from "@/lib/slow-media-rows";
import { clipPrecisionSelection, clipTextEncoderPrecisionSelection } from "@/lib/clip-precision";
import {
  type RestoredRecipe,
  pickKeepsRestored,
  recipeModelReloadNote,
  recipeModelToReload,
  restoredModelLanded,
} from "@/lib/recipe-precision";
import { ggufQuantLabel } from "@/features/model-picker";
import { MULTI_GPU_BATCH_NOTE, multiGpuPlacementRow } from "@/lib/multi-gpu-placement";
import { loraFuseLabel } from "@/features/images/lib/lora-fuse";
import { reseedAction } from "@/lib/failed-load-reseed";
import {
  activePrecisionDenials,
  deniedSelectionFallback,
  gpuSelectionKey,
  type PlannedPrecision,
  precisionResidentKey,
  withPrecisionDenials,
} from "@/lib/precision-denials";
import { nvfp4SelectionFallback, type SelectOption, withNvfp4Option } from "@/lib/nvfp4-options";
import type {
  ModelOption,
  ModelSelectorChangeMeta,
} from "@/features/model-picker/components/model-selector/types";
import { ParamSlider } from "@/features/chat";
import { ModelLoadCompactStatus, ModelLoadDescription } from "@/features/chat/components/model-load-status";
import {
  MediaGenerationPresetControl,
  type VideoGenerationPresetParams,
  closestDurationIndex,
  reloadedValue,
  shouldApplyModelDefaults,
  useMediaGenerationPresets,
} from "@/features/generation-presets";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { formatBytes, formatEta } from "@/features/hub/lib/format";
import { generatePhaseLabel, sameGenerateProgress } from "@/lib/media-generate-phase";
import { useNavigate, useSearch } from "@tanstack/react-router";
import { confirmLinkedModel, modelLinkedFromOutside } from "@/lib/linked-model-arrival";
import { useStagedDownload } from "@/features/hub/download-manager";
import { MediaHeaderActions } from "@/components/media-header-actions";
import { isTauri } from "@/lib/api-base";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { cn } from "@/lib/utils";
import { useIsMobileShell } from "@/hooks/use-mobile";
import { resolveDiffusionGgufFilename } from "@/lib/diffusion-gguf-filename";
import { modelPathIdentity } from "@/lib/model-path-identity";
import { createPickGuard, runGgufRepoPick } from "@/lib/diffusion-gguf-pick";
import { diffusionRoutePick } from "@/lib/diffusion-route-pick";
import { useDiffusionPickToast, usePickToastProgress } from "@/lib/use-diffusion-pick-toast";
import {
  PRECISION_REFUSAL_TITLE,
  denseTextEncoderBuildLabel,
  denseTransformerBuildLabel,
  engagedAttentionBackend,
  formatResolvedValue,
  isPrecisionRefusal,
  loadedTransformerPrecisionLabel,
  resolvedBadge,
  resolvedRequestSelectValue,
  resolvedSeedKey,
  resolvedSelectValue,
} from "@/lib/resolved-precision";
import {
  ATTENTION_SELECT_HINT,
  INT8_ATTENTION_HINT,
  INT8_ATTENTION_LABEL,
  INT8_ATTENTION_OPTIONS,
  int8AttentionSelection,
  type Int8AttentionChoice,
} from "@/lib/int8-attention";
import {
  diffusionPipelineLoadTarget,
  diffusionStagingEntries,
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
import { toast } from "@/lib/toast";
import { ejectWithToast } from "@/lib/media-eject";
import { useLoadAnywayPrompt } from "@/components/load-anyway-dialog";
import { readAllowOversizedLoad, retryWhileCurrent, shouldOfferLoadAnyway } from "@/lib/unified-memory-load-refusal";
import { evictedSlotsFrom, evictedToastOptions, resyncEvicted, type EvictedSlot } from "@/lib/evicted-toast";
import { failureMessage, isMultiModelRefusal, MULTI_MODEL_REFUSAL_TITLE, refusalHeadersOf } from "@/lib/multi-model-refusal";
import { WAITING_FOR_PREVIOUS_LOAD, watchSavingPhase } from "@/lib/swap-save-phase";
import { modelMemorySettingsAction } from "@/features/settings/lib/model-memory-action";
import { loadGalleryUntil } from "@/lib/gallery-deep-link";
import { subscribeModelEjected } from "@/lib/model-lifecycle-events";
import { BlobUrlCache } from "@/lib/blob-url-cache";

import { videoFailureToast } from "./generation-failure";
import {
  defaultVideoResolution,
  familyFirstRenderResolution,
  keyframeSelectsMatchSource,
  keyframeSupport,
  matchedCanvasAtSize,
  requestCanvas,
  stretchFactor,
} from "./keyframe-canvas";
import { hasReferenceCapacity } from "./reference-budget";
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
  heldVideoLoraSpecs,
  trainedLoraId,
  videoLoraCapable,
  videoLoraKind,
  videoLoraReloadNeeded,
  videoLoraMayStay,
  videoLoraStrengthOnly,
  videoLoraSpecs,
} from "./video-lora";
import { VideoLoraField } from "./video-lora-field";
import {
  type GalleryVideo,
  type VideoGenerateProgress,
  type VideoGenerateResponse,
  type VideoContinuationKeep,
  type VideoReferenceVideo,
  type VideoLoadProgress,
  type VideoLoadRequest,
  type VideoStatus,
  cancelVideoGeneration,
  clearVideoGallery,
  deleteGalleryVideo,
  addGalleryVideoToProject,
  moveGalleryVideo,
  setGalleryVideoFlags,
  fetchGalleryVideoExport,
  fetchGalleryVideoSignedUrl,
  fetchGalleryVideoThumbnail,
  generateVideo,
  getVideoGallery,
  getVideoGenerateProgress,
  getVideoLoadProgress,
  getVideoQueue,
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
import { type Playback, fetchWithFreshLink, playWithMutedFallback, readPlayback } from "./viewer";
import { videoThumbnailQueue, withThumbnailRetries } from "./thumbnail-request-queue";
import {
  type QueuedVideo,
  VIDEO_QUEUE_POLL_MS,
  oldestQueuedVideo,
  recoverVideoJob,
  progressIsForVideo,
  queuedVideoLabel,
  queuedVideoNext,
} from "./video-queue";
import { ExpandArrowsIcon } from "@/lib/expand-icons";

const VIDEO_EXAMPLE_PROMPT =
  "A slow cinematic shot down a quiet Kyoto street at sunrise, cherry blossom petals drifting in the air, a shopkeeper opening a wooden storefront, warm natural light.";

function useVideoModels(
  host: HostClass,
  denseQuantSchemes: readonly string[],
  slowRows: SlowMediaRows,
): ModelOption[] {
  return useMemo(
    () => catalogToModelOptions(VIDEO_CATALOG, host, denseQuantSchemes, slowRows),
    [host, denseQuantSchemes, slowRows],
  );
}

const FAILURE_WITH_REASON_TOAST_MS = 10_000;

function showVideoFailureToast(error: string | null | undefined): boolean {
  const failure = videoFailureToast(error);
  if (!failure) return false;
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
      duration: hasReason ? FAILURE_WITH_REASON_TOAST_MS : undefined,
      action: generationFailureLogsAction(title),
    },
    longReason ? reason : undefined,
  );
  return true;
}

// Per-model generation defaults (steps + guidance), matched by repo-id substring, most specific first. The id is
// normalized like the backend's family matcher (separator runs become "-", plus a trailing "-"), so "Wan2_1-T2V-14B"
// and "wan2.1_t2v_14b" hit the same row.
const DEFAULT_GEN = { steps: 8, guidance: 1 };

const MODEL_DEFAULTS: Array<{ match: string; steps: number; guidance: number }> = [
  { match: "minimax-h3", steps: 20, guidance: 1 },
  { match: "cosmos3-nano", steps: 35, guidance: 6 },
  { match: "cosmos3-edge", steps: 20, guidance: 6 },
  // "distilled" must precede the generic "ltx" row.
  { match: "distilled", steps: 8, guidance: 1 },
  { match: "fusionx", steps: 8, guidance: 1 },
  { match: "ltx", steps: 40, guidance: 4 },
  { match: "a14b", steps: 20, guidance: 3.5 },
  { match: "wan2-2-14b", steps: 20, guidance: 3.5 },
  // 14B rows must precede generic Wan keys.
  { match: "wan2-1-t2v-14b-", steps: 20, guidance: 6 },
  { match: "wan2-1-14b-", steps: 20, guidance: 6 },
  { match: "wan21-t2v-14b-", steps: 20, guidance: 6 },
  { match: "wan21-14b-", steps: 20, guidance: 6 },
  { match: "wan2-1-", steps: 30, guidance: 6 },
  { match: "wan21-", steps: 30, guidance: 6 },
  { match: "wan", steps: 20, guidance: 5 },
  { match: "hunyuanvideo", steps: 20, guidance: 6 },
];

function defaultsFor(repoId: string, family?: string): { steps: number; guidance: number } {
  const fold = (text: string) => `${text.toLowerCase().replace(/[-_.\s]+/g, "-")}-`;
  const id = fold(modelPathIdentity(repoId));
  // Wan and FusionX rows match only model or file name, as on the backend.
  const name = fold(repoId.replace(/[\\/]+$/, "").split(/[\\/]/).pop() ?? "");
  // Mirrors backend LTX-2.5/2.4 naming: first name with a variant wins, distill before dev/full/sft.
  const segments = repoId.replace(/[\\/]+$/, "").split(/[\\/]/);
  const local = /^([\\/~.]|[a-z]:)/i.test(repoId);
  const fileLeaf = segments[segments.length - 1] ?? "";
  const repoLeaf = local ? segments[segments.length - 2] : segments.length >= 3 ? segments[1] : undefined;
  const names = [fileLeaf, ...(repoLeaf ? [repoLeaf] : [])].map((n) => n.toLowerCase());
  const ltxMinor = (text: string) => {
    for (const found of text.matchAll(
      /(?<![a-z0-9])ltx(?:v|[-_ ]?video)?[-_ ]?2(?:[._]([0-9]+)(?![0-9])|([0-9])(?![0-9a-z])|(?![0-9a-z]|[._][0-9]))/g,
    )) {
      if (found[2] === undefined || Number(found[2]) >= 4) return Number(found[1] ?? found[2] ?? 0);
    }
    return undefined;
  };
  const minor = [...names, ...segments.slice(0, -1).reverse().map((n) => n.toLowerCase())]
    .map(ltxMinor)
    .find((m) => m !== undefined);
  if (family?.toLowerCase() === "ltx-2.5" || minor === 4 || minor === 5) {
    for (const n of names) {
      if (/(?<![a-z0-9])distill/.test(n)) break;
      if (/(?<![a-z0-9])(?:dev|full|sft)(?![a-z0-9])|transformer_full/.test(n)) return { steps: 30, guidance: 3 };
    }
    return { steps: 8, guidance: 1 };
  }
  // HF snapshot paths end in a commit hash: use models-- folder name.
  const snapshot = repoId.replace(/\\/g, "/").match(/models--[^/]+?--([^/]+)\/snapshots\/[^/]+\/?$/);
  const modelName = snapshot ? fold(snapshot[1]) : name;
  const row = MODEL_DEFAULTS.find((d) =>
    (d.match.startsWith("wan") || d.match === "fusionx"
      ? name
      : d.match.startsWith("cosmos3")
        ? modelName
        : id
    ).includes(d.match),
  );
  // Lightricks' 30 steps for the full LTX-2.3 model; LTX-2.0 keeps the "ltx" row.
  if (row?.match === "ltx" && minor === 3) return { steps: 30, guidance: 4 };
  return row ?? DEFAULT_GEN;
}

function defaultsKeyFor(repoId: string, familyOverride: string): string {
  // Explicit LTX-2.5 family keeps the id: its names still pick dev or distilled.
  if (explicitFamily(familyOverride)?.toLowerCase() === "ltx-2.5") return repoId;
  return defaultsFor(repoId) !== DEFAULT_GEN ? repoId : (explicitFamily(familyOverride) ?? repoId);
}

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

const galleryCache: {
  videos: GalleryVideo[];
  hasMore: boolean;
  selectedId: string | null;
  quant: string | null;
  // Cache outlives signed links, which expire with a per-process secret: re-mint.
  srcById: Map<string, { url: string; mintedAt: number }>;
  thumbnailById: BlobUrlCache;
  thumbnailInflight: Map<string, Promise<boolean>>;
  thumbnailFailed: Set<string>;
  // Re-minted once on media error, so broken clips cannot loop.
  refreshed: Set<string>;
  inflight: Set<string>;
  deleted: Set<string>;
  /** Pre-archive terminal progress snapshots must not revive the clip. */
  archived: Set<string>;
  epoch: number;
} = {
  videos: [],
  hasMore: false,
  selectedId: null,
  quant: null,
  srcById: new Map(),
  thumbnailById: new BlobUrlCache(32 * 1024 * 1024),
  thumbnailInflight: new Map(),
  thumbnailFailed: new Set(),
  refreshed: new Set(),
  inflight: new Set(),
  deleted: new Set(),
  archived: new Set(),
  epoch: 0,
};

const VIDEO_LINK_REFRESH_MS = 6 * 60 * 60 * 1000;

const PAGE_SIZE = 50;

const INLINE_PLAYBACK: Playback = { time: 0, playing: false, muted: true, volume: 1 };

const RESYNC_MAX_ATTEMPTS = 3;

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

function clipMeta(video: GalleryVideo): string {
  const secs = video.duration_s > 0 ? `${video.duration_s.toFixed(1)}s` : `${video.num_frames}f`;
  return `${secs} · ${video.width}×${video.height}`;
}

function genStepLabel(p: VideoGenerateProgress, hasAudio: boolean): string {
  return generatePhaseLabel(p, { hasAudio, formatEta });
}

const wholeStep = (p: VideoGenerateProgress | null) => p;
const stepPreview = (p: VideoGenerateProgress | null) => p?.preview ?? null;
const hasStepPreview = (p: VideoGenerateProgress | null) => Boolean(p?.preview);

function LivePreviewImage({
  progress,
  ...props
}: { progress: RunProgress<VideoGenerateProgress> } & Omit<ComponentProps<"img">, "src">) {
  return <img src={useRunProgress(progress, stepPreview) ?? undefined} {...props} />;
}

function GenerateProgressStatus({
  progress,
  queued,
  hasAudio,
}: { progress: RunProgress<VideoGenerateProgress>; queued: QueuedVideo | null; hasAudio: boolean }) {
  const latest = useRunProgress(progress, wholeStep);
  const step = queued ? null : latest;
  return (
    <ModelLoadDescription
      className="min-h-0"
      title={null}
      message={queued ? queuedVideoLabel(queued.position, queued.etaSeconds) : "Starting…"}
      progressPercent={
        step?.phase === "denoise" && step.total > 0 ? (step.step / step.total) * 100 : null
      }
      progressLabel={step ? genStepLabel(step, hasAudio) : null}
    />
  );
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

const LOAD_BUTTON_CLASS = "!h-[var(--studio-chat-control-height,34px)] rounded-full text-xs";

function loadStatus(p: VideoLoadProgress) {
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

function SliderField({
  label,
  hint,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  hint?: ReactNode;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <ParamSlider
      inline={true}
      label={label}
      info={hint}
      value={value}
      min={min}
      max={max}
      step={step}
      onChange={onChange}
    />
  );
}

function Field({
  label,
  hint,
  className,
  children,
}: {
  label: string;
  hint?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={cn("flex flex-col gap-1.5", className)}>
      <div className="flex items-center gap-1">
        <label className="text-xs font-medium text-muted-foreground">{label}</label>
        {hint && <InfoHint>{hint}</InfoHint>}
      </div>
      {children}
    </div>
  );
}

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
        "shrink-0 rounded-full px-1 py-px text-ui-9 font-medium uppercase tracking-wider",
        info.tone === "warn"
          ? "bg-destructive/15 text-destructive"
          : "bg-muted text-muted-foreground",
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
    <div className="flex items-center justify-between gap-2">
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
    <div className="flex flex-col gap-1 rounded-lg border border-border/60 px-2.5 py-2 text-ui-11">
      <div className="flex items-center gap-1 pb-0.5 text-xs font-medium text-muted-foreground">
        Loaded build
        <InfoHint>
          What the loaded model is actually running, reported by the backend. A control whose
          requested value could not be used shows it next to that control, with the reason.
        </InfoHint>
      </div>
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
    </div>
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

function AdvancedSelect({
  label,
  hint,
  badge,
  value,
  onValueChange,
  options,
}: {
  label: string;
  hint?: ReactNode;
  badge?: ReactNode;
  value: string;
  onValueChange: (v: string) => void;
  options: ReadonlyArray<SelectOption>;
}) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between gap-2">
        <span className="flex shrink-0 items-center gap-1 whitespace-nowrap text-xs font-medium text-muted-foreground">
          {label}
          {hint && <InfoHint>{hint}</InfoHint>}
          {badge}
        </span>
        <Select value={value} onValueChange={onValueChange}>
          <SelectTrigger className="h-8 w-[calc(160px*var(--ui-space-scale,1))] max-sm:w-[min(calc(160px*var(--ui-space-scale,1)),50vw)] text-xs">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {options.map(([v, l, disabledReason]) => (
              <SelectItem key={v} value={v} className="text-xs" disabled={!!disabledReason}>
                {disabledReason ? (
                  <span className="flex flex-col items-start gap-0.5">
                    <span>{l}</span>
                    <span className="max-w-[calc(16rem*var(--ui-space-scale,1))] whitespace-normal text-ui-10 leading-snug text-muted-foreground">
                      {disabledReason}
                    </span>
                  </span>
                ) : (
                  l
                )}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
    </div>
  );
}

function StatusChip({ label, value }: { label: string; value: string }) {
  return (
    <span className="inline-flex items-center gap-1">
      <span className="text-muted-foreground/70">{label}</span>
      <span className="font-medium text-foreground">{value}</span>
    </span>
  );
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

interface VideoStripTileActions {
  tileProps: ReturnType<typeof useStripReorder>["tileProps"];
  select: (id: string) => void;
  posterError: (id: string) => void;
  togglePin: (id: string, pinned: boolean) => void;
  archive: (id: string) => void;
  remove: (id: string) => void;
  download: (video: GalleryVideo) => void;
  addToProject: (id: string, projectId: string) => Promise<{ already: boolean }>;
  toggleFavorite: (key: string) => void;
}

class VideoStripTileActionsBox {
  private actions: VideoStripTileActions | null = null;
  set(actions: VideoStripTileActions) {
    this.actions = actions;
  }
  get(): VideoStripTileActions {
    return this.actions as VideoStripTileActions;
  }
}

const VideoStripTile = memo(function VideoStripTile({
  video,
  thumbnail,
  thumbnailFailed,
  selected,
  active,
  favorite,
  dragging,
  cueEdge,
  actions,
}: {
  video: GalleryVideo;
  thumbnail: string | undefined;
  thumbnailFailed: boolean;
  selected: boolean;
  active: boolean;
  favorite: boolean;
  dragging: boolean;
  cueEdge: StripDropCue["edge"] | null;
  actions: VideoStripTileActionsBox;
}) {
  const id = video.id;
  return (
    <div
      data-clip-id={id}
      data-reorder-id={id}
      draggable={true}
      onDragStart={(event: DragEvent<HTMLElement>) => actions.get().tileProps(id).onDragStart(event)}
      onDragEnd={() => actions.get().tileProps(id).onDragEnd()}
      onKeyDown={(event: ReactKeyboardEvent<HTMLElement>) => actions.get().tileProps(id).onKeyDown(event)}
      className={cn("group relative h-16 w-24 shrink-0", dragging && "opacity-40")}
    >
      {cueEdge && <StripDropLine edge={cueEdge} />}
      <Tooltip>
      <TooltipTrigger asChild={true}>
      <button
        type="button"
        onClick={() => actions.get().select(id)}
        className="relative flex size-full flex-col justify-end overflow-hidden rounded-lg bg-muted/40 outline-none ring-1 ring-transparent transition-shadow hover:ring-border focus-visible:ring-2 focus-visible:ring-ring"
      >
        {thumbnail ? (
          <img
            src={thumbnail}
            alt=""
            draggable={false}
            onError={() => actions.get().posterError(id)}
            className="absolute inset-0 size-full object-cover"
          />
        ) : thumbnailFailed ? (
          <span className="absolute inset-0 flex items-center justify-center">
            <HugeiconsIcon
              icon={FlimSlateIcon}
              className="size-4 text-muted-foreground"
            />
          </span>
        ) : (
          <SpinnerInView className="absolute inset-0" />
        )}
        <span className="relative z-10 truncate bg-gradient-to-t from-black/70 to-transparent px-2 pb-1 pt-2 text-left text-ui-9 font-medium leading-none text-white">
          {clipMeta(video)}
        </span>
        {selected && (
          <span className="pointer-events-none absolute inset-0 z-20 rounded-lg border border-border bg-white/35 dark:border-[rgb(255_255_255_/_calc(0.25*var(--contrast-edge-gain,1)))] dark:bg-white/20" />
        )}
      </button>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs">
        {video.prompt}
        <span className="mt-0.5 block opacity-70">
          seed {video.seed} - {clipMeta(video)}
          {CONDITIONING_LABELS[video.conditioning ?? ""]
            ? ` - ${CONDITIONING_LABELS[video.conditioning ?? ""]}`
            : ""}
        </span>
      </TooltipContent>
      </Tooltip>
      {video.pinned && (
        <GalleryPinBadge
          noun="video"
          className="left-0.5 top-0.5 z-30"
          onUnpin={() => actions.get().togglePin(id, false)}
        />
      )}
      <div className="absolute right-0.5 top-0.5 z-30">
        <GalleryItemMenu
          variant="overlay"
          noun="video"
          active={active}
          pinned={Boolean(video.pinned)}
          archived={Boolean(video.archived)}
          favorite={favorite}
          onToggleFavorite={() => actions.get().toggleFavorite(`video:${id}`)}
          onTogglePin={() => actions.get().togglePin(id, !video.pinned)}
          onToggleArchive={() => actions.get().archive(id)}
          onDelete={() => actions.get().remove(id)}
          onDownload={() => actions.get().download(video)}
          onAddToProject={(projectId) => actions.get().addToProject(id, projectId)}
        />
      </div>
    </div>
  );
});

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
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!active) setOpen(false);
  }, [active]);
  return (
    <Popover open={active && open} onOpenChange={(o) => setOpen(active && o)}>
      <PopoverTrigger asChild>
        <Button size="sm" variant="ghost" className="gap-1.5">
          <HugeiconsIcon icon={InformationCircleIcon} className="size-4" />
          Recipe
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="end"
        side="top"
        collisionPadding={12}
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
          <RecipeRow label="Steps" value={String(video.steps)} />
          <RecipeRow label="Guidance" value={String(video.guidance)} />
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
          <RecipeRow label="Seed" value={String(video.seed)} mono />
        </div>
        <div className="shrink-0 border-t border-border/60 px-3 py-2.5">
          <Button size="sm" className="w-full gap-1.5" onClick={() => onRestore(video)}>
            Restore these settings
          </Button>
        </div>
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

type Busy = "loading" | "unloading" | "generating" | null;
const EMPTY_LORA_CATALOG: DiffusionLoraInfo[] = [];
type H3Task = NonNullable<VideoLoadRequest["h3_task"]>;
type VideoLoadOptions = {
  kind: "gguf" | "single_file" | "pipeline";
  filename?: string;
  h3Task?: H3Task;
  displayRepoId?: string;
  // Baked into the denoiser at load; only a pipeline load sends them.
  loras?: LoraSpecInput[];
};
type PendingH3Load = {
  repoId: string;
  opts: VideoLoadOptions;
  source: ModelSelectorChangeMeta["source"];
  token: number;
  familyOverrideRequired: boolean;
};

const H3_BF16_REPO = "MiniMaxAI/MiniMax-H3";

function isH3PipelinePick(repoId: string, kind: VideoLoadOptions["kind"], familyOverride?: string): boolean {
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
};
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
>;

function VideoGate({ children }: { children: ReactNode }) {
  return (
    <div className="diffusion-surface flex h-full min-h-0 min-w-0 flex-1 flex-col items-center justify-center gap-3 pt-[var(--studio-content-top-inset,0px)] text-center text-sm text-muted-foreground">
      {children}
    </div>
  );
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

  useEffect(() => {
    if (active && hardware.loaded && hardware.videoSupported === false) {
      onInitialReady?.();
    }
  }, [active, hardware.loaded, hardware.videoSupported, onInitialReady]);

  if (!hardware.loaded) {
    return (
      <VideoGate>
        <Spinner className="size-5" />
        <span>Checking this machine for video support...</span>
      </VideoGate>
    );
  }

  // Only explicit false hides the generator; older backends send null.
  if (hardware.videoSupported === false) {
    return (
      <VideoGate>
        <HugeiconsIcon
          icon={FlimSlateIcon}
          className="size-7 shrink-0 text-muted-foreground/70"
        />
        <p className="max-w-sm text-balance">
          {offerFullInstall
            ? "Video generation was left out of this install (Chat only). Upgrade to the full install to add it."
            : (hardware.videoUnsupportedMessage ??
              "Video generation is not supported on this machine.")}
        </p>
        {offerFullInstall && fullInstall && (
          <>
            <Button size="sm" onClick={() => setFullInstallOpen(true)}>
              Upgrade to full install
            </Button>
            <FullInstallDialog
              open={fullInstallOpen}
              onOpenChange={setFullInstallOpen}
              onConfirm={() => void fullInstall.repairInstall()}
            />
          </>
        )}
      </VideoGate>
    );
  }

  return (
    <VideoGenerator
      active={active}
      onInitialReady={onInitialReady}
      cpuExperimental={hardware.videoCpuExperimental}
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
  onInitialReady,
  cpuExperimental = false,
}: {
  active?: boolean;
  onInitialReady?: () => void;
  cpuExperimental?: boolean;
}) {
  const t = useT();
  const initialReadySent = useRef(false);
  const isMobileShell = useIsMobileShell();
  const { pinned } = useSidebar();
  const nvfp4Diffusion = useNvfp4Diffusion();
  const nvfp4DiffusionKnown = useNvfp4DiffusionKnown();
  const [quant, setQuant] = useState<string | null>(galleryCache.quant);
  const [prompt, setPrompt] = useState(() => readLastPrompt("video"));
  const [exampleDismissed, setExampleDismissed] = useState(() => isExampleDismissed("video"));
  const [negativePrompt, setNegativePrompt] = useState("");
  const [negativeOpen, setNegativeOpen] = useState(false);
  const [steps, setSteps] = useState(DEFAULT_GEN.steps);
  const [guidance, setGuidance] = useState(DEFAULT_GEN.guidance);
  const modelSeeded = useRef(false);
  const familySeeded = useRef(false);
  // A preset chosen mid-download outlives the pick's defaults and rollback.
  const pickRecipeSuperseded = useRef<(() => boolean) | null>(null);
  const restoredClip = useRef<RestoredRecipe<GalleryVideo> | null>(null);
  const revertPick = useCallback((r: PickRevert) => {
    setQuant(r.prev);
    if (restoredClip.current) restoredClip.current.step = "waiting";
    setPendingModelDefaults(null);
    // Equality cannot tell untouched from the same number chosen again.
    if (!pickRecipeSuperseded.current?.()) {
      setSteps((cur) => (cur === r.appliedSteps ? r.steps : cur));
      setGuidance((cur) => (cur === r.appliedGuidance ? r.guidance : cur));
    }
    if (r.modelSeeded != null) modelSeeded.current = r.modelSeeded;
    if (r.familySeeded != null) familySeeded.current = r.familySeeded;
    pickRecipeSuperseded.current = null;
    r.releaseRecipeClaim?.();
    r.releaseRecipeClaim = undefined;
  }, []);
  const [pendingModelDefaults, setPendingModelDefaults] = useState<{
    steps: number;
    guidance: number;
  } | null>(null);
  const [seed, setSeed] = useState("");
  const [matchSource, setMatchSource] = useState(false);
  const restoredSizeRef = useRef(false);
  const [resolutionIntent, setResolutionIntent] = useState<[number, number]>(
    FALLBACK_RESOLUTION_PRESETS[0]!,
  );
  const [aspect, setAspect] = useState(() => matchAspect(...FALLBACK_RESOLUTION_PRESETS[0]!).key);
  // A family's first-render size must not replace a chosen/restored one.
  const resolutionChosen = useRef(false);
  const resolutionIntentRef = useRef(resolutionIntent);
  useEffect(() => {
    resolutionIntentRef.current = resolutionIntent;
  }, [resolutionIntent]);
  const [portrait, setPortrait] = useState(false);
  const [firstFrame, setFirstFrame] = useState<string | null>(null);
  const [lastFrame, setLastFrame] = useState<string | null>(null);
  const [continuationClip, setContinuationClip] = useState<ReferenceMedia | null>(null);
  const [continuationKeep, setContinuationKeep] = useState<VideoContinuationKeep>("last");
  const [keyframeAspect, setKeyframeAspect] = useState<[number, number] | null>(null);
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
  const [advancedOpen, setAdvancedOpen] = usePersistedToggle(
    "unsloth_video_advanced_open",
  );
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
  const lastLoad = useRef<({ repoId: string } & VideoLoadOptions) | null>(null);
  const [canReapply, setCanReapply] = useState(false);
  const [loraSelection, setLoraSelection] = useState<LoraSpecInput[]>([]);
  const [loraCatalog, setLoraCatalog] = useState<DiffusionLoraInfo[]>([]);

  const [busy, setBusy] = useState<Busy>(null);
  const [stopping, setStopping] = useState(false);
  useEffect(() => {
    if (busy !== "generating") setStopping(false);
  }, [busy]);
  const [genProgress] = useState(() => createRunProgress<VideoGenerateProgress>());
  const setGenStep = genProgress.set;
  const hasPreview = useRunProgress(genProgress, hasStepPreview);
  const genPollTimer = useRef<ReturnType<typeof setInterval> | null>(null);
  const [queuedVideo, setQueuedVideo] = useState<QueuedVideo | null>(null);
  const queuePollTimer = useRef<ReturnType<typeof setInterval> | null>(null);
  const genVideoId = useRef<string | null>(null);
  const admitting = useRef(false);
  const cancelOnAdmit = useRef(false);
  const genVisibilityListener = useRef<(() => void) | null>(null);
  const [status, setStatus] = useState<VideoStatus | null>(null);
  const { familyOverride, setFamilyOverride, familySelect, opaqueKind, selectorModelId } = useFamilyOverride(status, status?.supported_families);
  const [selectorOpen, setSelectorOpen] = useState(false);
  const mediaCards = useMediaLoadCards("video", {
    open: active && selectorOpen,
    catalog: VIDEO_CATALOG,
    gpu: selectedGpu,
    transformerQuant,
    textEncoderQuant,
    speedMode,
  });
  const mediaCard = cardForRow(mediaCards.answer);
  const hostClass = useHostClass(mediaCard);
  const videoModels = useVideoModels(hostClass, useDenseQuantSchemes(mediaCard), useSlowMediaRows(mediaCard));
  const [pageMode, setPageMode] = useState<"create" | "restyle" | "train">("create");
  const [trainMounted, setTrainMounted] = useState(false);
  if (pageMode === "train" && !trainMounted) setTrainMounted(true);
  // Restyle stays mounted: its poll saves finished restyles to the gallery.
  const [restyleMounted, setRestyleMounted] = useState(false);
  if (pageMode === "restyle" && !restyleMounted) setRestyleMounted(true);
  const [restyleRecipe, setRestyleRecipe] = useState<RestyleRecipe | null>(null);
  const [trainFamilies, setTrainFamilies] = useState<TrainFamilyOption[]>([]);
  const [trainFamilyName, setTrainFamilyName] = useState("flux.1");
  const [trainBaseChoice, setTrainBaseChoice] = useState("");
  const navigateToImages = useNavigate();
  const tourSteps = useMemo(() => buildVideoTourSteps({ pageMode: pageMode === "train" ? "train" : "create" }), [pageMode]);
  const [pendingH3Load, setPendingH3Load] = useState<PendingH3Load | null>(null);
  const tour = useGuidedTourController({
    id: "video",
    steps: tourSteps,
    enabled: active,
  });
  const {
    attach: attachSettingsScroll,
    onScroll: onSettingsScroll,
    className: settingsFadeClass,
  } = useScrollFades();
  const [videos, setVideos] = useState<GalleryVideo[]>(() => galleryCache.videos);
  const { rootStyle: railRootStyle } = useMediaRailWidth("video");
  const [hasMore, setHasMore] = useState(() => galleryCache.hasMore);
  const [selectedId, setSelectedId] = useState<string | null>(() => galleryCache.selectedId);
  const [clearConfirmOpen, setClearConfirmOpen] = useState(false);
  const [clearingGallery, setClearingGallery] = useState(false);
  // Radix skips onOpenChange on parent-forced close, so reset in render.
  if (!active && clearConfirmOpen) setClearConfirmOpen(false);
  const playCountRef = useRef(0);
  useEffect(() => {
    playCountRef.current = 0;
  }, [selectedId]);
  // The keep-alive layout's display:none does not pause media.
  const previewRef = useRef<HTMLVideoElement | null>(null);
  const activeRef = useRef(active);
  useEffect(() => {
    activeRef.current = active;
    if (!active) previewRef.current?.pause();
  }, [active]);
  const [srcById, setSrcById] = useState<Record<string, string>>(() =>
    Object.fromEntries([...galleryCache.srcById].map(([id, e]) => [id, e.url])),
  );
  const [thumbnailById, setThumbnailById] = useState<Record<string, string>>(() =>
    galleryCache.thumbnailById.toRecord(),
  );
  const [thumbnailFailedIds, setThumbnailFailedIds] = useState<ReadonlySet<string>>(
    () => new Set(galleryCache.thumbnailFailed),
  );
  const visibleThumbnailIds = useRef(new Set<string>());
  const loadingMore = useRef(false);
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
  const lastLoadRevert = useRef<{ prev: typeof lastLoad.current; canReapply: boolean } | null>(null);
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
    cancelSeq.current += 1;
    if (pollTimer.current) clearTimeout(pollTimer.current);
    pollTimer.current = null;
    dismissLoadToast();
    lastLoadSig.current = null;
    // Keeping this would let Reapply reload the freed model.
    lastLoad.current = null;
    setCanReapply(false);
    if (quantRevert.current) {
      revertPick(quantRevert.current);
      quantRevert.current = null;
    }
  }, [dismissLoadToast, pickGuard, pickToast, revertPick]);

  useEffect(() => {
    galleryCache.videos = videos;
    galleryCache.hasMore = hasMore;
    galleryCache.selectedId = selectedId;
    galleryCache.quant = quant;
  }, [videos, hasMore, selectedId, quant]);

  const selected = useMemo(
    () => videos.find((v) => v.id === selectedId) ?? videos[0] ?? null,
    [videos, selectedId],
  );
  const selectedSrc = selected ? srcById[selected.id] : undefined;
  const livePreviewShown = busy === "generating" && livePreview && hasPreview;
  const [viewer, setViewer] = useState<{ id: string; from: Playback } | null>(null);
  const viewerVideoRef = useRef<HTMLVideoElement | null>(null);
  const viewerPositioned = useRef(false);
  const handback = useRef<{ id: string; playback: Playback } | null>(null);
  const navigateToChat = useNavigate();
  const revealLabel = useRevealLabel();
  const viewerVideo = viewer ? (videos.find((video) => video.id === viewer.id) ?? null) : null;
  const viewerSrc = viewerVideo ? srcById[viewerVideo.id] : undefined;
  if (viewer && (!active || !viewerVideo)) setViewer(null);
  const openViewer = () => {
    if (!selected || !selectedSrc) return;
    const inline = previewRef.current;
    viewerPositioned.current = false;
    handback.current = null;
    setViewer({ id: selected.id, from: readPlayback(inline, INLINE_PLAYBACK) });
    inline?.pause();
  };
  const recordViewer = (video: HTMLVideoElement) => {
    if (!viewer || video !== viewerVideoRef.current) return;
    handback.current = {
      id: viewer.id,
      playback: readPlayback(video, viewer.from, viewerPositioned.current),
    };
  };
  const closeViewer = () => {
    if (viewerVideoRef.current) recordViewer(viewerVideoRef.current);
    setViewer(null);
  };
  const shownId = selected?.id;
  useEffect(() => {
    const last = handback.current;
    if (viewer || !last || last.id !== shownId) return;
    const inline = previewRef.current;
    if (!selectedSrc || !inline) return;
    handback.current = null;
    const { playback } = last;
    inline.currentTime = playback.time;
    inline.muted = playback.muted;
    inline.volume = playback.volume;
    if (playback.playing && activeRef.current) void playWithMutedFallback(inline);
    else inline.pause();
  }, [viewer, shownId, selectedSrc]);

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
    () => fitVideoSize(resolutionIntent[0], resolutionIntent[1], sizeLimits),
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

  const { first: supportsFirstFrame, last: supportsLastFrame } = keyframeSupport(status);
  const supportsKeyframes = supportsFirstFrame || supportsLastFrame;
  const canvasKeyframe = firstFrame ?? lastFrame;
  // Only MiniMax-H3 derives canvas from aspect and refuses ratios past 1:4 / 4:1.
  const canvasRefusesAspect = !status?.defaults?.canvas_from_presets;

  const supportsReferences = status?.supports_references === true;
  const hasReferenceRoom = hasReferenceCapacity(
    referenceImages.length,
    referenceVideos.length,
    referenceAudios.length,
  );
  const canPickReferenceSize = supportsReferences && status?.engine !== "sd_cpp";

  useEffect(() => {
    if (status?.loaded && !supportsFirstFrame) setFirstFrame(null);
    if (status?.loaded && !supportsLastFrame) setLastFrame(null);
  }, [status?.loaded, supportsFirstFrame, supportsLastFrame]);
  const supportsContinuation = supportsVideoContinuation(status);
  const liveInputs = useRef({ firstFrame, lastFrame, continuationClip });
  liveInputs.current = { firstFrame, lastFrame, continuationClip };
  const dropContinuationClip = useCallback((why: string) => {
    if (!liveInputs.current.continuationClip) return;
    setContinuationClip(null);
    toast.info(`Removed the clip to continue: ${why}`);
  }, []);
  useEffect(() => {
    if (status?.loaded && !supportsContinuation) setContinuationClip(null);
  }, [status?.loaded, supportsContinuation]);
  useEffect(() => {
    if (status?.loaded && !supportsReferences) {
      setReferenceImages([]);
      setReferenceVideos([]);
      setReferenceAudios([]);
      setCropPictureIndex(null);
    }
  }, [status?.loaded, supportsReferences]);
  useEffect(() => {
    if (!canPickReferenceSize) setReferenceImageSize("match");
  }, [canPickReferenceSize]);

  const canvasClip = canvasKeyframe ? null : supportsContinuation ? (continuationClip?.dataUrl ?? null) : null;
  const canvasSource = canvasKeyframe ?? canvasClip;
  useEffect(() => {
    if (!canvasSource) {
      setKeyframeAspect(null);
      return;
    }
    let cancelled = false;
    const done = (size: [number, number] | null) => {
      if (!cancelled) setKeyframeAspect(size && size[0] > 0 && size[1] > 0 ? size : null);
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

  const sourceSized = matchSource && canvasSource != null && matchedResolution != null;
  const keepsCanvas = status?.defaults?.keyframe_keeps_canvas === true;
  const shownSize = sourceSized ? matchedResolution : videoSize;
  const livePreviewBox = { maxWidth: shownSize[0], maxHeight: shownSize[1] };

  const videoPresetParams = useMemo<VideoGenerationPresetParams>(() => {
    // MiniMax-H3: the picture's shape goes with the picture, the chosen size stays for the next clip.
    const resolution = sourceSized && !keepsCanvas ? matchedResolution : videoSize;
    return {
      negativePrompt,
      width: resolution[0],
      height: resolution[1],
      durationSeconds: durationIntentSeconds,
      steps,
      guidance,
      flowShift,
      audioFlowShift,
      fps: pendingPresetFps ? pendingPresetFps.fps : status?.defaults != null && fpsOptions ? fps : null,
    };
  }, [audioFlowShift, durationIntentSeconds, flowShift, fps, fpsOptions, guidance, pendingPresetFps, status?.defaults, keepsCanvas, matchedResolution, negativePrompt, sourceSized, videoSize, steps]);
  const defaultSteps = status?.defaults?.steps;
  const defaultGuidance = status?.defaults?.guidance;
  const distilledNote = guidanceNote(defaultGuidance, guidance);
  const familyDefaultFrames = status?.defaults?.num_frames;
  const defaultFlowShift = status?.defaults?.flow_shift ?? null;
  const defaultAudioFlowShift = status?.defaults?.audio_flow_shift ?? null;
  const presetRepoId = status?.repo_id ?? "";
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
  const videoDefaultRecipe = useMemo<VideoGenerationPresetParams>(() => {
    const resolution = defaultVideoResolution(status?.defaults, resolutionPresets) ?? [768, 512];
    const recommended =
      pendingModelDefaults ??
      (defaultSteps != null && defaultGuidance != null
        ? { steps: defaultSteps, guidance: defaultGuidance }
        : defaultsFor(presetRepoId));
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
      steps: recommended.steps,
      guidance: recommended.guidance,
      flowShift: defaultFlowShift,
      audioFlowShift: defaultAudioFlowShift,
      fps: presetFps(null),
    };
  }, [presetFps, presetDurationOptions, familyFps, fpsOptions, defaultAudioFlowShift, defaultFlowShift, defaultGuidance, defaultSteps, durationOptions, familyDefaultFrames, fps, pendingModelDefaults, presetRepoId, resolutionPresets, status?.defaults, status?.loaded]);
  const applyVideoPresetParams = useCallback(
    (params: VideoGenerationPresetParams) => {
      restoredClip.current = null;
      restoredSizeRef.current = false;
      const size = fitVideoSize(params.width, params.height, sizeLimits);
      const rate = presetFps(params.fps);
      const options = presetDurationOptions(rate);
      const durationIndex = closestDurationIndex(options, params.durationSeconds);
      const durationFrames = options[durationIndex]?.frames ?? options[0]?.frames ?? numFrames;
      if (!statusKnown) setPendingPresetFps({ fps: rate });
      else if (rate != null) setPickedFps(rate);
      setResolutionIntent(size);
      const matched = videoSizeAspect(size[0], size[1], sizeLimits, ASPECT_RATIOS);
      setAspect(matched.key);
      setPortrait(matched.portrait);
      setMatchSource((on) => on && keepsCanvas);
      setDurationIntentSeconds(params.durationSeconds);
      setNegativePrompt(params.negativePrompt);
      if (params.negativePrompt) setNegativeOpen(true);
      setNumFrames(durationFrames);
      setSteps(params.steps);
      setGuidance(params.guidance);
      setFlowShift(params.flowShift);
      setAudioFlowShift(params.audioFlowShift);
      return { ...params, fps: rate };
    },
    [keepsCanvas, numFrames, presetDurationOptions, presetFps, setPickedFps, sizeLimits, statusKnown],
  );
  const normalizeVideoPresetParams = useCallback(
    (params: VideoGenerationPresetParams) => {
      const resolution = fitVideoSize(params.width, params.height, sizeLimits);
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
      };
    },
    [presetDurationOptions, presetFps, sizeLimits],
  );
  const videoPresets = useMediaGenerationPresets({
    kind: "video",
    defaultParams: videoDefaultRecipe,
    currentParams: videoPresetParams,
    applyParams: applyVideoPresetParams,
    normalizeParams: normalizeVideoPresetParams,
  });
  const claimVideoRecipe = videoPresets.claimRecipe;
  const videoFormClaimId = videoPresets.formClaimId;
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
      const recommended = defaultsFor(
        defaultsKeyFor(repoId, effectiveFamilyOverride),
        explicitFamily(effectiveFamilyOverride),
      );
      setPendingModelDefaults(recommended);
      if (revert) {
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
      if (revert) {
        revert.appliedSteps = recommended.steps;
        revert.appliedGuidance = recommended.guidance;
      }
    },
    [claimVideoRecipe, familyOverride, videoFormClaimId],
  );

  const autoMatchSource = keyframeSelectsMatchSource(status?.defaults);
  const startStretch =
    keepsCanvas && firstFrame && keyframeAspect && !sourceSized ? stretchFactor(keyframeAspect, videoSize) : 1;
  // Memoised so handleGenerate never sends a stale matchedResolution.
  const generateCanvas = useMemo(
    () => requestCanvas(sourceSized, matchedResolution, videoSize, keepsCanvas),
    [keepsCanvas, matchedResolution, sourceSized, videoSize],
  );
  const hadKeyframeRef = useRef(false);
  useEffect(() => {
    const has = canvasSource != null;
    if (has === hadKeyframeRef.current) return;
    if (has && !matchedResolution) return;
    hadKeyframeRef.current = has;
    // A restored MiniMax-H3 clip's own size stays when its picture is added again.
    setMatchSource(has && autoMatchSource && !(keepsCanvas && restoredSizeRef.current));
    if (has) restoredSizeRef.current = false;
  }, [autoMatchSource, canvasSource, keepsCanvas, matchedResolution]);

  const prevFamilyRef = useRef<string | null>(null);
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
    );
    if (familyChanged && loadedFamily && applyFamilyDefault && !resolutionChosen.current) {
      const firstSize = familyFirstRenderResolution(
        status?.defaults,
        resolutionPresets,
        resolutionIntentRef.current,
      );
      if (firstSize) {
        setResolutionIntent(firstSize);
        const matched = videoSizeAspect(firstSize[0], firstSize[1], sizeLimits, ASPECT_RATIOS);
        setAspect(matched.key);
        setPortrait(matched.portrait);
      }
    }
    if (familyChanged && loadedFamily) familySeeded.current = true;
    if (familyChanged && loadedFamily && familyDefaultFrames && applyFamilyDefault) {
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
    resolutionPresets,
    sizeLimits,
    status?.defaults,
    videoPresets.storedRecipe,
  ]);

  // Keyed on the schedule too: a GGUF repo holds several variants.
  const loadedModelKey = status?.loaded
    ? `${status.repo_id ?? ""}|${defaultSteps ?? ""}|${defaultGuidance ?? ""}|${defaultFlowShift ?? ""}|${defaultAudioFlowShift ?? ""}`
    : null;
  const prevLoadedModelRef = useRef<string | null>(null);
  const formerDefaults = useRef<{
    model: string;
    steps: number;
    guidance: number;
    flowShift: number | null;
    audioFlowShift: number | null;
  } | null>(null);
  const loadedModelId = [status?.repo_id, status?.gguf_variant, status?.h3_task].join("|");
  useEffect(() => {
    const modelChanged = loadedModelKey !== prevLoadedModelRef.current;
    prevLoadedModelRef.current = loadedModelKey;
    if (!modelChanged && loadedModelKey && formerDefaults.current) formerDefaults.current.model = loadedModelId;
    if (modelChanged && loadedModelKey && defaultSteps != null && defaultGuidance != null) {
      setPendingModelDefaults(null);
      const applyDefaults = shouldApplyModelDefaults(
        modelSeeded.current,
        videoPresets.storedRecipe,
        pickRecipeSuperseded.current?.() ?? false,
      );
      const former = formerDefaults.current;
      const reloaded = pickRecipeSuperseded.current == null && former?.model === loadedModelId;
      formerDefaults.current = {
        model: loadedModelId,
        steps: defaultSteps,
        guidance: defaultGuidance,
        flowShift: defaultFlowShift,
        audioFlowShift: defaultAudioFlowShift,
      };
      // Must run after the family effect on the same status.
      pickRecipeSuperseded.current = null;
      modelSeeded.current = true;
      const restored = restoredClip.current;
      if (restored && !applyDefaults && restoredModelLanded(restored, status, ggufQuantLabel)) {
        restoredClip.current = null;
        if (fpsOptions?.includes(restored.recipe.fps)) setPickedFps(restored.recipe.fps);
        if (restored.recipe.flow_shift == null) setFlowShift(defaultFlowShift);
        if (restored.recipe.audio_flow_shift == null) setAudioFlowShift(defaultAudioFlowShift);
      } else if (restored?.step === "passed") restoredClip.current = null;
      if (!applyDefaults) return;
      if (reloaded && former) {
        setSteps((cur) => reloadedValue(cur, former.steps, defaultSteps));
        setGuidance((cur) => reloadedValue(cur, former.guidance, defaultGuidance));
        setFlowShift((cur) => reloadedValue(cur, former.flowShift, defaultFlowShift));
        setAudioFlowShift((cur) => reloadedValue(cur, former.audioFlowShift, defaultAudioFlowShift));
        return;
      }
      setSteps(defaultSteps);
      setGuidance(defaultGuidance);
      setFlowShift(defaultFlowShift);
      setAudioFlowShift(defaultAudioFlowShift);
    }
  }, [
    defaultAudioFlowShift,
    defaultFlowShift,
    defaultGuidance,
    defaultSteps,
    fpsOptions,
    loadedModelId,
    loadedModelKey,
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
  );
  useEffect(() => {
    setTransformerQuant((v) => deniedSelectionFallback(v, precisionDenials));
  }, [precisionDenials, transformerQuant]);
  useEffect(() => {
    const record = status?.loaded ? status.resolved : null;
    const afterFailedLoad = failedLoadReseed !== handledFailedLoadReseed.current;
    handledFailedLoadReseed.current = failedLoadReseed;
    const action = reseedAction(status, record != null, afterFailedLoad);
    if (action === "auto") {
      setTransformerQuant("auto");
      setTextEncoderQuant("auto");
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
    if (quant) setTransformerQuant(quant);
    const encoder = resolvedSelectValue(record.text_encoder_quant, (v) =>
      // "off" maps to Dense, not Default, or a pinned Dense takes the family scheme.
      (["auto", "none", "fp8", "fp8_dynamic", "int8", "nvfp4"] as const).find(
        (o) => o === v || (o === "none" && v === "off"),
      ) ?? null,
    );
    if (encoder) setTextEncoderQuant(encoder);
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
    // eslint-disable-next-line react-hooks/exhaustive-deps -- resolvedKey stands for the record
  }, [resolvedKey, failedLoadReseed]);

  const ensureSrc = useCallback(async (video: GalleryVideo) => {
    const cached = galleryCache.srcById.get(video.id);
    if (cached && Date.now() - cached.mintedAt < VIDEO_LINK_REFRESH_MS) return;
    if (galleryCache.inflight.has(video.id)) return;
    galleryCache.inflight.add(video.id);
    const epochAtStart = galleryCache.epoch;
    try {
      const url = await fetchGalleryVideoSignedUrl(video.id);
      if (galleryCache.deleted.has(video.id) || galleryCache.epoch !== epochAtStart) return;
      galleryCache.srcById.set(video.id, { url, mintedAt: Date.now() });
      if (isMounted.current) setSrcById((prev) => ({ ...prev, [video.id]: url }));
    } catch {
      // Leave it without src; the card shows a placeholder.
    } finally {
      galleryCache.inflight.delete(video.id);
    }
  }, []);

  const protectedThumbnailIds = useCallback((extra?: string) => {
    const keep = new Set(visibleThumbnailIds.current);
    if (galleryCache.selectedId) keep.add(galleryCache.selectedId);
    if (extra) keep.add(extra);
    return keep;
  }, []);

  const pruneThumbnails = useCallback(() => {
    const evicted = galleryCache.thumbnailById.prune(protectedThumbnailIds());
    if (evicted.length === 0 || !isMounted.current) return;
    setThumbnailById((prev) => {
      const next = { ...prev };
      for (const id of evicted) delete next[id];
      return next;
    });
  }, [protectedThumbnailIds]);

  const ensureThumbnail = useCallback((video: GalleryVideo): Promise<boolean> => {
    const cached = galleryCache.thumbnailById.get(video.id);
    if (cached) {
      galleryCache.thumbnailById.touch(video.id);
      return Promise.resolve(true);
    }
    if (galleryCache.thumbnailFailed.has(video.id)) return Promise.resolve(false);
    const existing = galleryCache.thumbnailInflight.get(video.id);
    if (existing) return existing;
    const epochAtStart = galleryCache.epoch;
    const stale = () => galleryCache.deleted.has(video.id) || galleryCache.epoch !== epochAtStart;
    const request = (async () => {
      try {
        // Retried: the undecodable marker is permanent for the session.
        const fetched = await withThumbnailRetries(() =>
          videoThumbnailQueue.run(() =>
            stale() ? Promise.resolve(null) : fetchGalleryVideoThumbnail(video.id),
          ),
        );
        if (!fetched) return false;
        if (stale()) {
          URL.revokeObjectURL(fetched.url);
          return false;
        }
        galleryCache.thumbnailById.set(video.id, fetched.url, fetched.bytes);
        // Unprotected, an oversized poster evicts every neighbour, then itself.
        const evicted = galleryCache.thumbnailById.prune(protectedThumbnailIds(video.id));
        if (isMounted.current) {
          setThumbnailById((prev) => {
            const next = { ...prev, [video.id]: fetched.url };
            for (const id of evicted) delete next[id];
            return next;
          });
        }
        return true;
      } catch {
        galleryCache.thumbnailFailed.add(video.id);
        if (isMounted.current) {
          setThumbnailFailedIds(new Set(galleryCache.thumbnailFailed));
        }
        return false;
      } finally {
        galleryCache.thumbnailInflight.delete(video.id);
      }
    })();
    galleryCache.thumbnailInflight.set(video.id, request);
    return request;
  }, [protectedThumbnailIds]);

  // Terminal: cache hits end retries, and refetching rejected bytes spins.
  const handlePosterError = useCallback((id: string) => {
    galleryCache.thumbnailById.delete(id);
    galleryCache.thumbnailFailed.add(id);
    if (!isMounted.current) return;
    setThumbnailById((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
    setThumbnailFailedIds(new Set(galleryCache.thumbnailFailed));
  }, []);

  // A media error on a playing clip means its link died early (the server restarted, changing
  // its signing secret). Re-mint once per clip per session.
  const remintSrc = useCallback(
    (video: GalleryVideo) => {
      if (galleryCache.refreshed.has(video.id)) return;
      galleryCache.refreshed.add(video.id);
      galleryCache.srcById.delete(video.id);
      void ensureSrc(video);
    },
    [ensureSrc],
  );

  // WebKit makes a decoder per video element even with preload="metadata"; use posters.
  const stripRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const root = stripRef.current;
    if (!root || typeof IntersectionObserver === "undefined") return;
    // disconnect() sends no final entry, so a resynced-away id would protect its blob forever.
    const listed = new Set(videos.map((v) => v.id));
    let stranded = false;
    for (const id of visibleThumbnailIds.current) {
      if (listed.has(id)) continue;
      visibleThumbnailIds.current.delete(id);
      stranded = true;
    }
    if (stranded) pruneThumbnails();
    const io = new IntersectionObserver(
      (entries) => {
        let left = false;
        for (const entry of entries) {
          const id = (entry.target as HTMLElement).dataset.clipId;
          if (!id) continue;
          if (!entry.isIntersecting) {
            if (visibleThumbnailIds.current.delete(id)) left = true;
            continue;
          }
          visibleThumbnailIds.current.add(id);
          galleryCache.thumbnailById.touch(id);
          const clip = videos.find((v) => v.id === id);
          if (clip) void ensureThumbnail(clip);
        }
        if (left) pruneThumbnails();
      },
      // rootMargin applies to the root box, so root must be the scrolling strip.
      { root, rootMargin: "0px 600px" },
    );
    for (const card of root.querySelectorAll("[data-clip-id]")) io.observe(card);
    return () => io.disconnect();
  }, [videos, ensureThumbnail, pruneThumbnails]);

  // The preview player is what the user watches, so the selected clip is fetched whether or not its card is on screen.
  useEffect(() => {
    if (!selected) return;
    void ensureThumbnail(selected);
    void ensureSrc(selected);
  }, [selected, ensureSrc, ensureThumbnail]);

  // Bumped by every LOCAL change to the strip. A resync started before one holds a snapshot the
  // server listing cannot reconcile with what the user just did, so it drops it.
  const stripEpoch = useRef(0);
  const pageEpoch = useRef(0);
  const resyncSeq = useRef(0);
  // Pages apply only while no shelf mutation is in flight.
  const pendingShelfMutations = useRef(0);

  const loadGallery = useCallback(async () => {
    try {
      // Fenced: a pre-pin snapshot would undo tile actions during load.
      const page = await fetchWhileStable(
        () => stripEpoch.current,
        () => getVideoGallery(0, PAGE_SIZE),
      );
      if (!page) return;
      pageEpoch.current += 1;
      if (galleryCache.thumbnailFailed.size > 0) {
        galleryCache.thumbnailFailed.clear();
        setThumbnailFailedIds(new Set());
      }
      galleryCache.videos = page.videos;
      galleryCache.hasMore = page.has_more;
      setVideos(page.videos);
      setHasMore(page.has_more);
      if (typeof IntersectionObserver === "undefined") {
        page.videos.forEach((video) => void ensureThumbnail(video));
      }
    } catch {
      // Best-effort: failed gallery loads shouldn't block the page.
    }
  }, [ensureThumbnail]);

  const loadMore = useCallback(async () => {
    if (loadingMore.current || !galleryCache.hasMore) return;
    loadingMore.current = true;
    try {
      const result = await fetchNextPage(
        () => galleryCache.videos.length,
        () => stripEpoch.current,
        () => pendingShelfMutations.current,
        (offset) => getVideoGallery(offset, PAGE_SIZE),
      );
      if (!result) return;
      const page = result.page;
      pageEpoch.current += 1;
      setVideos((prev) => {
        const seen = new Set(prev.map((v) => v.id));
        const next = [...prev, ...page.videos.filter((v) => !seen.has(v.id))];
        galleryCache.videos = next;
        return next;
      });
      galleryCache.hasMore = page.has_more;
      setHasMore(page.has_more);
      if (typeof IntersectionObserver === "undefined") {
        page.videos.forEach((video) => void ensureThumbnail(video));
      }
    } catch {
      // transient; the user can scroll to retry
    } finally {
      loadingMore.current = false;
    }
  }, [ensureThumbnail]);

  const handleDownload = useCallback(
    async (src: string, video: GalleryVideo, format: "mp4" | "webm" | "gif") => {
      const toastId =
        format === "mp4" ? null : toast.loading(`Converting to ${format.toUpperCase()}…`);
      try {
        const savedFileName = await downloadVideo(src, video, format);
        if (toastId !== null) toast.dismiss(toastId);
        if (savedFileName !== undefined) {
          toast.success("Video saved", { description: savedFileName });
        }
      } catch (err) {
        if (toastId !== null) toast.dismiss(toastId);
        if (isDownloadCancelled(err)) return;
        toast.error("Could not save video", {
          description: err instanceof Error ? err.message : undefined,
        });
      }
    },
    [],
  );

  const handleQuickDownload = useCallback(
    async (video: GalleryVideo) => {
      const cached = galleryCache.srcById.get(video.id);
      let url =
        cached && Date.now() - cached.mintedAt < VIDEO_LINK_REFRESH_MS ? cached.url : null;
      if (!url) {
        try {
          url = await fetchGalleryVideoSignedUrl(video.id);
        } catch (err) {
          toast.error("Could not save video", {
            description: err instanceof Error ? err.message : undefined,
          });
          return;
        }
      }
      await handleDownload(url, video, "mp4");
    },
    [handleDownload],
  );

  const dropFromStrip = useCallback((id: string, discardLink: boolean) => {
    visibleThumbnailIds.current.delete(id);
    if (discardLink) {
      galleryCache.srcById.delete(id);
      galleryCache.thumbnailById.delete(id);
      galleryCache.thumbnailFailed.delete(id);
      galleryCache.refreshed.delete(id);
      galleryCache.deleted.add(id);
      setSrcById((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      setThumbnailById((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      setThumbnailFailedIds(new Set(galleryCache.thumbnailFailed));
    }
    stripEpoch.current += 1;
    const at = galleryCache.videos.findIndex((v) => v.id === id);
    const next = removeGalleryItem(galleryCache.videos, id);
    galleryCache.videos = next;
    setVideos(next);
    setSelectedId((cur) => nextSelectedId(next, id, cur, at));
  }, []);

  const handleDelete = useCallback(
    async (id: string) => {
      // Held for the round trip: the server shortens the shelf meanwhile.
      stripEpoch.current += 1;
      pendingShelfMutations.current += 1;
      try {
        await deleteGalleryVideo(id);
      } catch (err) {
        pendingShelfMutations.current -= 1;
        toast.error(err instanceof Error ? err.message : "Failed to delete video");
        return;
      }
      dropFromStrip(id, true);
      pendingShelfMutations.current -= 1;
    },
    [dropFromStrip],
  );

  const resyncWindow = useCallback(
    async (count: number, stillFresh?: () => boolean) => {
      const ticket = (resyncSeq.current += 1);
      for (let attempt = 0; attempt < RESYNC_MAX_ATTEMPTS; attempt += 1) {
        const paged = pageEpoch.current;
        const wanted = Math.max(count, galleryCache.videos.length, PAGE_SIZE);
        const collected: GalleryVideo[] = [];
        let more = false;
        while (collected.length < wanted) {
          const page = await getVideoGallery(
            collected.length,
            Math.min(PAGE_SIZE, wanted - collected.length),
          );
          collected.push(...page.videos);
          more = page.has_more;
          if (!page.has_more || page.videos.length === 0) break;
        }
        if (stillFresh && !stillFresh()) return;
        if (resyncSeq.current !== ticket) return;
        if (pageEpoch.current !== paged) continue;
        galleryCache.videos = collected;
        galleryCache.hasMore = more;
        setVideos(collected);
        setHasMore(more);
        if (typeof IntersectionObserver === "undefined") {
          collected.forEach((video) => void ensureThumbnail(video));
        }
        return;
      }
    },
    [ensureThumbnail],
  );

  // On archive restore, loadGallery would cut the mounted strip to page one.
  useEffect(
    () =>
      subscribeGalleryChanged("videos", () => {
        stripEpoch.current += 1;
        const epoch = stripEpoch.current;
        void resyncWindow(
          galleryCache.videos.length,
          () => stripEpoch.current === epoch,
        ).catch(() => void loadGallery());
      }),
    [loadGallery, resyncWindow],
  );

  const { isFavorite, toggleFavorite } = useLibraryFavorites();
  const pinAttempt = useRef(new Map<string, number>());
  const pinSeq = useRef(0);

  const handleTogglePin = useCallback(
    async (id: string, pinned: boolean) => {
      const loadedCount = galleryCache.videos.length;
      const orderBefore = pinnedOrder(galleryCache.videos);
      // Per-attempt token: pin, unpin, pin stores true twice.
      const attempt = (pinSeq.current += 1);
      pinAttempt.current.set(id, attempt);
      stripEpoch.current += 1;
      const epoch = stripEpoch.current;
      setVideos((prev) => {
        const next = applyPin(prev, id, pinned);
        galleryCache.videos = next;
        return next;
      });
      try {
        // One queue: the server stamps pinned_at on run, so concurrent pins could reorder.
        await serializeById("video-pin", () => setGalleryVideoFlags(id, { pinned }));
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Failed to pin video");
        if (pinAttempt.current.get(id) === attempt) {
          pinAttempt.current.delete(id);
          stripEpoch.current += 1;
          setVideos((prev) => {
            const next = pinned
              ? applyPin(prev, id, false)
              : restorePinOrder(prev, id, orderBefore);
            galleryCache.videos = next;
            return next;
          });
        }
        return;
      }
      if (pinAttempt.current.get(id) !== attempt) return;
      pinAttempt.current.delete(id);
      if (!pinned && loadedCount > 0) {
        try {
          await resyncWindow(loadedCount, () => stripEpoch.current === epoch);
        } catch {
          // Best-effort: the strip may lack one clip until reload.
        }
      }
    },
    [resyncWindow],
  );

  const handleMove = useCallback(
    async (id: string, afterId: string | null) => {
      const next = moveGalleryItem(galleryCache.videos, id, afterId);
      if (next === galleryCache.videos) return;
      const guessedPinned = Boolean(next.find((i) => i.id === id)?.pinned);
      // Takes a pin token too, so a later pin is not undone by this response.
      const attempt = (pinSeq.current += 1);
      pinAttempt.current.set(id, attempt);
      stripEpoch.current += 1;
      galleryCache.videos = next;
      setVideos(next);
      try {
        // Shares the pin queue: both rewrite the order.
        const record = await serializeById("video-pin", () => moveGalleryVideo(id, afterId));
        if (pinAttempt.current.get(id) !== attempt) return;
        pinAttempt.current.delete(id);
        setVideos((prev) => {
          const patched = prev.map((i) =>
            i.id === id ? { ...i, pinned: record.pinned, order_at: record.order_at } : i,
          );
          const out =
            Boolean(record.pinned) === guessedPinned ? patched : sortGalleryItems(patched);
          galleryCache.videos = out;
          return out;
        });
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Failed to move video");
        stripEpoch.current += 1;
        const epoch = stripEpoch.current;
        try {
          await resyncWindow(galleryCache.videos.length, () => stripEpoch.current === epoch);
        } catch {
          void loadGallery();
        }
      }
    },
    [resyncWindow, loadGallery],
  );
  const stripReorder = useStripReorder((id, afterId) => void handleMove(id, afterId));

  const handleArchive = useCallback(
    async (id: string) => {
      stripEpoch.current += 1;
      pendingShelfMutations.current += 1;
      try {
        await setGalleryVideoFlags(id, { archived: true });
      } catch (err) {
        pendingShelfMutations.current -= 1;
        toast.error(err instanceof Error ? err.message : "Failed to archive video");
        return;
      }
      galleryCache.archived.add(id);
      dropFromStrip(id, false);
      pendingShelfMutations.current -= 1;
      const toastId = toast(
        <button
          type="button"
          onClick={() => {
            toast.dismiss(toastId);
            useSettingsDialogStore.getState().openArchivedMedia("videos");
          }}
          className="w-full cursor-pointer text-left"
        >
          You can view archived videos in Settings
        </button>,
        { closeButton: true },
      );
    },
    [dropFromStrip],
  );

  // Read only by card event handlers, so new page closures never re-render cards.
  const [stripTileActions] = useState(() => new VideoStripTileActionsBox());
  useLayoutEffect(() => {
    stripTileActions.set({
      tileProps: stripReorder.tileProps,
      select: setSelectedId,
      posterError: handlePosterError,
      togglePin: (id, pinned) => void handleTogglePin(id, pinned),
      archive: (id) => void handleArchive(id),
      remove: (id) => void handleDelete(id),
      download: (video) => void handleQuickDownload(video),
      addToProject: addGalleryVideoToProject,
      toggleFavorite,
    });
  });

  const handleClearAll = useCallback(async () => {
    setClearingGallery(true);
    try {
      await clearVideoGallery();
      galleryCache.srcById.clear();
      galleryCache.thumbnailById.clear();
      galleryCache.thumbnailFailed.clear();
      // Else a regenerated id joins a fenced promise and spins forever.
      galleryCache.thumbnailInflight.clear();
      visibleThumbnailIds.current.clear();
      galleryCache.refreshed.clear();
      galleryCache.epoch += 1;
      stripEpoch.current += 1;
      galleryCache.videos = [];
      galleryCache.hasMore = false;
      galleryCache.selectedId = null;
      setSrcById({});
      setThumbnailById({});
      setThumbnailFailedIds(new Set());
      setVideos([]);
      setHasMore(false);
      setSelectedId(null);
      setClearConfirmOpen(false);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to clear gallery");
    } finally {
      setClearingGallery(false);
    }
  }, []);

  const restoreStatusRef = useRef(status);
  useEffect(() => {
    restoreStatusRef.current = status;
  }, [status]);
  // Load a clip's recipe back into the form inputs.
  const restoreSettings = useCallback(
    (video: GalleryVideo) => {
      if (video.conditioning === "restyle") {
        setRestyleRecipe({ prompt: video.prompt, seed: String(video.seed) });
        setPageMode("restyle");
        toast.success("Settings restored. Add the source clip again to reproduce this clip.");
        return;
      }
      // A loading pick must not apply defaults or rollback over this restore.
      if (pickRecipeSuperseded.current) pickRecipeSuperseded.current = () => true;
      setPrompt(video.prompt);
      const restoredNegative = video.negative_prompt ?? "";
      setNegativePrompt(restoredNegative);
      if (restoredNegative) setNegativeOpen(true);
      setSteps(video.steps);
      setGuidance(video.guidance);
      if (video.flow_shift != null) setFlowShift(video.flow_shift);
      if (video.audio_flow_shift != null) setAudioFlowShift(video.audio_flow_shift);
      setSeed(String(video.seed));
      const precision = clipPrecisionSelection(video.transformer_quant, video.model_kind);
      if (precision) setTransformerQuant(precision);
      const encoderPrecision = clipTextEncoderPrecisionSelection(video.text_encoder_quant, video.model_kind);
      if (encoderPrecision) setTextEncoderQuant(encoderPrecision);
      const size = fitVideoSize(video.width, video.height, sizeLimits);
      resolutionChosen.current = true;
      // Unfitted size: the clip's own model takes it as is.
      setResolutionIntent([video.width, video.height]);
      setDurationIntentSeconds(video.num_frames / video.fps);
      const matched = videoSizeAspect(size[0], size[1], sizeLimits, ASPECT_RATIOS);
      setAspect(matched.key);
      setPortrait(matched.portrait);
      setMatchSource(false);
      if (!statusKnown) {
        setPendingPresetFps({ fps: video.fps });
        setNumFrames(video.num_frames);
      } else if (fpsOptions?.includes(video.fps)) {
        const option = restoredClipDuration(
          videoDurationOptions(durationTargets, video.fps, frameStep, frameOffset, minFrames, maxFrames),
          video.num_frames,
          video.fps,
        );
        setPickedFps(video.fps);
        if (option) setNumFrames(option.frames);
      } else if (durationOptions.some((o) => o.frames === video.num_frames)) {
        setNumFrames(video.num_frames);
      }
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
      restoredSizeRef.current = Boolean(conditioned);
      toast.success(
        conditioned
          ? `Settings restored. Add ${conditioned} again to reproduce this clip.`
          : "Settings restored to inputs",
      );
      const reloadModel = recipeModelToReload(video, restoreStatusRef.current, ggufQuantLabel);
      restoredClip.current = reloadModel ? { recipe: video, step: "waiting" } : null;
      if (reloadModel) {
        toast.info(`This clip was made with ${reloadModel}`, { description: recipeModelReloadNote(video, "clip") });
      }
    },
    [sizeLimits, durationOptions, fpsOptions, durationTargets, frameStep, frameOffset, minFrames, maxFrames, setPickedFps, statusKnown],
  );

  const statusTicket = useRef(0);
  const setStatusIfNewest = useCallback(
    (ticket: number, next: VideoStatus) => {
      if (ticket === statusTicket.current) setStatus(next);
    },
    [],
  );

  // null when the read failed or was superseded.
  const refreshStatus = useCallback(async (): Promise<VideoStatus | null> => {
    // A teardown-time read can still see the resident and supersede the unload response.
    if (pendingUnload.current) await pendingUnload.current;
    const ticket = ++statusTicket.current;
    try {
      const next = await getVideoStatus();
      setStatusIfNewest(ticket, next);
      return ticket === statusTicket.current ? next : null;
    } catch {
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
      await Promise.all([
        refreshStatus(),
        (async () => {
          await loadGallery();
          const initialSelection =
            galleryCache.videos.find(
              (video) => video.id === galleryCache.selectedId,
            ) ?? galleryCache.videos[0];
          if (initialSelection) {
            void ensureThumbnail(initialSelection);
            await ensureSrc(initialSelection);
          }
        })(),
      ]);
      if (cancelled || initialReadySent.current) return;
      initialReadySent.current = true;
      onInitialReady?.();
    })();
    return () => {
      cancelled = true;
    };
  }, [active, ensureSrc, ensureThumbnail, loadGallery, onInitialReady, refreshStatus]);

  useEffect(() => {
    const repoId = status?.loaded ? status.repo_id : null;
    if (!repoId || lastLoad.current || status?.model_kind !== "pipeline") return;
    const h3Task = status.h3_task === "fl2va" || status.h3_task === "ref2va" ? status.h3_task : undefined;
    lastLoad.current = { repoId, kind: "pipeline", displayRepoId: status.display_repo_id ?? undefined, h3Task };
    setCanReapply(true);
  }, [status?.display_repo_id, status?.h3_task, status?.loaded, status?.model_kind, status?.repo_id]);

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
        setBusy(null);
        quantRevert.current?.commitRecipeClaim?.();
        quantRevert.current = null;
        lastLoadRevert.current = null;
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
        if (lastLoadRevert.current) {
          lastLoad.current = lastLoadRevert.current.prev;
          setCanReapply(lastLoadRevert.current.canReapply);
          lastLoadRevert.current = null;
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
        if (lastLoadRevert.current) {
          lastLoad.current = lastLoadRevert.current.prev;
          setCanReapply(lastLoadRevert.current.canReapply);
          lastLoadRevert.current = null;
        }
        void refreshStatus();
        return;
      }
      const sig = `${p.phase}:${p.downloaded_bytes}:${p.expected_bytes ?? 0}`;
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

  const startGenPoll = useCallback((videoId: string | null = null) => {
    stopGenPoll();
    genVideoId.current = videoId;
    let pollInFlight = false;
    const pollGenerateOnce = async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        // By id: the queue may start the next clip before we read our outcome.
        const p = await getVideoGenerateProgress(videoId ?? undefined);
        if (genPollTimer.current !== timer) return;
        // The prior job's record can linger until ours takes the engine.
        if (!progressIsForVideo(p, videoId)) return;
        if (p.phase === "completed" || p.phase === "failed") {
          stopGenPoll();
          if (videoId) storeVideoJob(null, videoId);
          if (!isMounted.current) return;
          setBusy((prev) => (prev === "generating" ? null : prev));
          setGenStep(null);
          if (p.phase === "completed" && p.video) {
            const clip = p.video;
            // Archiving cannot revoke a response already on the wire.
            if (!galleryCache.archived.has(clip.id) && !galleryCache.deleted.has(clip.id)) {
              stripEpoch.current += 1;
              setVideos((prev) =>
                sortGalleryItems([clip, ...prev.filter((v) => v.id !== clip.id)]),
              );
              setSelectedId(clip.id);
              void ensureThumbnail(clip);
              void ensureSrc(clip);
            }
          } else if (p.phase === "failed") {
            showVideoFailureToast(p.error);
          }
          return;
        }
        setGenStep((prev) => {
          if (!p.active) return null;
          if (prev && sameGenerateProgress(prev, p)) return prev;
          return p;
        });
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
    const timer = setInterval(() => void pollGenerateOnce(), 300);
    genPollTimer.current = timer;
  }, [setGenStep, ensureSrc, ensureThumbnail, stopGenPoll, storeVideoJob]);

  const stopQueuePoll = useCallback(() => {
    if (queuePollTimer.current) clearInterval(queuePollTimer.current);
    queuePollTimer.current = null;
  }, []);

  const startQueuePoll = useCallback(
    (job: QueuedVideo) => {
      stopQueuePoll();
      setQueuedVideo(job);
      let pollInFlight = false;
      const timer = setInterval(async () => {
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
            startGenPoll(job.videoId);
            return;
          }
          storeVideoJob(null, job.videoId);
          setBusy((prev) => (prev === "generating" ? null : prev));
          if (next.kind === "failed") showVideoFailureToast(next.error);
        } catch {
          // transient; keep polling
        } finally {
          pollInFlight = false;
        }
      }, VIDEO_QUEUE_POLL_MS);
      queuePollTimer.current = timer;
    },
    [setGenStep, startGenPoll, stopQueuePoll, storeVideoJob],
  );

  useEffect(() => {
    if (busy === "generating") return;
    stopQueuePoll();
    setQueuedVideo(null);
  }, [busy, stopQueuePoll]);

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
            setBusy("generating");
            startQueuePoll(recovery.job);
          } else {
            if (savedJob) storeVideoJob(null, savedJob);
            if (recovery.kind === "failed") showVideoFailureToast(recovery.error);
          }
          return;
        }
        const g = recovery.progress;
        if (g.active) {
          resumedRender = true;
          setBusy("generating");
          setGenStep(g.phase === "queued" ? null : g);
          startGenPoll(g.video_id ?? g.video?.id ?? null);
        } else if (g.phase === "completed" && g.video) {
          if (savedJob) storeVideoJob(null, savedJob);
          const clip = g.video;
          if (!galleryCache.deleted.has(clip.id) && !galleryCache.archived.has(clip.id)) {
            stripEpoch.current += 1;
            setVideos((prev) =>
              prev.some((v) => v.id === clip.id) ? prev : sortGalleryItems([clip, ...prev]),
            );
            void ensureThumbnail(clip);
            void ensureSrc(clip);
          }
        } else if (g.phase === "failed") {
          if (savedJob) storeVideoJob(null, savedJob);
          showVideoFailureToast(g.error);
        }
      } catch {
        // Best-effort resume: a failed probe leaves the idle view.
      }
      if (!signal.aborted && !savedJob && !resumedRender) {
        try {
          const queued = oldestQueuedVideo(await getQueue());
          if (queued && !signal.aborted) {
            setBusy("generating");
            setGenStep(null);
            startQueuePoll(queued);
          }
        } catch {
          // Older backends have no queue route.
        }
      }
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
  }, [setGenStep, refreshStatus, dismissLoadToast, pollLoadProgress, startGenPoll, stopGenPoll, startQueuePoll, stopQueuePoll, ensureSrc, ensureThumbnail, loadToast, storeVideoJob, videoJobKey]);

  const loadControlsRef = useRef({
    memoryMode,
    speedMode,
    attentionBackend,
    int8Attention,
    transformerCache,
    transformerQuant,
    textEncoderQuant,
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
    transformerQuant,
    textEncoderQuant,
    familyOverride,
    selectedGpu,
    gpuChoices,
  };
  const currentLoadAdvanced = useCallback(
    (kind: "gguf" | "single_file" | "pipeline", familyOverrideRequired = true): VideoLoadAdvanced => {
      const controls = loadControlsRef.current;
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
          kind === "pipeline" && controls.transformerQuant !== "auto"
            ? controls.transformerQuant
            : undefined,
        text_encoder_quant: controls.textEncoderQuant === "auto" ? undefined : controls.textEncoderQuant,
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
    [],
  );
  const resolveDownloadFootprint = useCallback(
    async (repoId: string, meta: ModelSelectorChangeMeta) => {
      if (!meta.ggufFilename) return null;
      const advanced = currentLoadAdvanced("gguf", false);
      const plan = await getVideoDownloadPlan({
        model_path: repoId,
        gguf_filename: meta.ggufFilename,
        model_kind: "gguf",
        hf_token: hfApiToken(getHfToken()),
        transformer_quant: advanced.transformer_quant,
        text_encoder_quant: advanced.text_encoder_quant,
        memory_mode: advanced.memory_mode,
        family_override: advanced.family_override,
        gpu_ids: advanced.gpu_ids,
      });
      const requiredBytes = plan.required_bytes ?? 0;
      if (requiredBytes <= 0) return null;
      return {
        requiredBytes,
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
      dismissLoadToast();
      lastLoadSig.current = null;
      loadToast.open(IDLE_PROGRESS, pickToast.take(pickToastId));
      const prevLastLoad = lastLoad.current;
      const prevCanReapply = canReapply;
      const advanced = pinned ?? currentLoadAdvanced(opts.kind);
      lastLoad.current = { repoId, ...opts };
      setCanReapply(true);
      lastLoadRevert.current = { prev: prevLastLoad, canReapply: prevCanReapply };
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
        });
        const answer = await startRequest;
        pendingEvicted.current = evictedSlotsFrom(answer);
        resyncEvicted(pendingEvicted.current, "video");
      } catch (err) {
        pendingEvicted.current = [];
        lastLoad.current = prevLastLoad;
        setCanReapply(prevCanReapply);
        lastLoadRevert.current = null;
        dismissLoadToast();
        if (!offerLoadAnywayFor(err)) reportLoadFailure(err, "Failed to start load");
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
      canReapply,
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
    [pickGuard, revertPick, pickToast],
  );
  const { stage, progress: stagedProgress } = useStagedDownload({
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
      pendingStagedLoad.current = null;
      stagedLoadDeferred.current = false;
      setPlannedPrecisionOptions(null);
      if (quantRevert.current && quantRevert.current === stagedQuantRevert.current) {
        revertPick(quantRevert.current);
        quantRevert.current = null;
      }
      stagedQuantRevert.current = null;
    },
  });
  usePickToastProgress(pickToast, stagedProgress);

  useEffect(() => {
    if (!active || !stagedLoadDeferred.current) return;
    stagedLoadDeferred.current = false;
    const pending = pendingStagedLoad.current;
    if (pending) runStagedLoad(pending);
  }, [active, runStagedLoad]);

  const loadOrStage = useCallback(
    async (
      repoId: string,
      opts: VideoLoadOptions,
      source: ModelSelectorChangeMeta["source"] = "hub",
      token?: number,
      familyOverrideRequired = false,
    ): Promise<boolean> => {
      // Bumped before the non-hub return so a local pick invalidates one in flight.
      const pick = ++pickSeq.current;
      dismissLoadAnyway();
      // Clear the old job, else a pick staging nothing keeps it and its onReady loads the abandoned model.
      pendingStagedLoad.current = null;
      stagedLoadDeferred.current = false;
      stagedQuantRevert.current = null;
      pickToast.dismissAll();
      const owns = () => token === undefined || pickGuard.holds(token);
      if (!owns()) return true;
      const advanced = currentLoadAdvanced(opts.kind, familyOverrideRequired);
      if (source !== "hub") return handleLoadRef.current(repoId, opts, advanced);
      const pickToastId = pickToast.show(downloadRepoIdFor(opts.displayRepoId ?? repoId, VIDEO_CATALOG));
      // Read before the await: a newer pick replaces quantRevert.
      const ownRevert = quantRevert.current;
      let incompatible: string | null = null;
      let incompatibleCode: string | null = null;
      try {
        const plan = await getVideoDownloadPlan({
          model_path: opts.displayRepoId ?? repoId,
          gguf_filename: opts.filename,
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
        // Report started so this superseded pick's `.then` spares the newer label.
        if (pick !== pickSeq.current || !owns()) {
          pickToast.dismiss(pickToastId);
          return true;
        }
        setPlannedPrecisionOptions({
          gpu: gpuSelectionKey(advanced.gpu_ids),
          options: plan.precision_options ?? null,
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
        if (!incompatible && plan.entries.length > 0) {
          const entries = diffusionStagingEntries(plan.entries, repoId, opts);
          if (entries.length === 0) return handleLoadRef.current(repoId, opts, advanced);
          pendingStagedLoad.current = {
            repoId,
            opts,
            advanced,
            token: token ?? pickGuard.claim(),
            toastId: pickToastId,
          };
          stagedQuantRevert.current = ownRevert;
          const staged = stage(entries);
          pickToast.setPhase(
            pickToastId,
            "downloading",
            staged,
            stagedDownloadRepoId(entries, opts.displayRepoId ?? repoId),
          );
          return true;
        }
      } catch {
        // No plan (older backend, metadata hiccup): use the load's own download.
      }
      if (pick !== pickSeq.current || !owns()) {
        pickToast.dismiss(pickToastId);
        return true;
      }
      if (incompatible) {
        pickToast.dismiss(pickToastId);
        const overrideSent = advanced.allow_oversized_load === true || readAllowOversizedLoad();
        if (shouldOfferLoadAnyway({ code: incompatibleCode, overrideSent })) {
          offerLoadAnyway(incompatible, retryWhileCurrent(() => pick === pickSeq.current, () => {
            oversizedLoadOnce.current = true;
            try {
              void loadOrStageRef.current(repoId, opts, source, undefined, familyOverrideRequired);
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
    [stage, pickGuard, currentLoadAdvanced, pickToast, offerLoadAnyway, dismissLoadAnyway],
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
      const isCurrent = () => isMounted.current && pickGuard.holds(token);
      const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
      return runGgufRepoPick({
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
        onNotStarted: () => {
          if (quantRevert.current === revert) {
            revertPick(revert);
            quantRevert.current = null;
          }
        },
        load: (filename) =>
          loadOrStage(repoId, { kind: "gguf", filename }, source, token),
      });
    },
    [applyVideoModelDefaults, loadOrStage, pickGuard, quant, revertPick],
  );

  const abandonPick = useCallback(() => {
    if (quantRevert.current) {
      revertPick(quantRevert.current);
      quantRevert.current = null;
    }
  }, [revertPick]);

  // A hidden page owns nothing: both stay mounted, so a resolution started here must not load after the user switched.
  useEffect(() => {
    if (!active) {
      pickGuard.release();
      setPendingH3Load((pending) => {
        if (pending) abandonPick();
        return null;
      });
    }
  }, [abandonPick, active, pickGuard]);

  // A diffusion model picked from the chat picker arrives as ?model= on this route. This route's
  // own match, never `strict: false`: that resolves to the ROOT match, whose search is
  // whatever route is live, and /hub names its selection with the same param.
  const routeSearch = useSearch({ from: "/video", shouldThrow: false });
  const navigateSelf = useNavigate();
  const handledRouteModel = useRef<string | null>(null);
  useEffect(() => {
    if (!active) return;
    if (!videoPresets.hydrated) return;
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
    setFamilyOverride("auto");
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
      loadSpecFor(wanted, VIDEO_CATALOG),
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
      if (!started && pickGuard.holds(token) && quantRevert.current === revert) {
        revertPick(revert);
        quantRevert.current = null;
      }
    });
  }, [
    active,
    applyVideoModelDefaults,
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
  const routedLookup = useRef(0);
  useEffect(() => {
    if (!active) routedLookup.current += 1;
  }, [active]);
  useEffect(() => {
    if (!routedItem) return;
    const lookup = ++routedLookup.current;
    void navigateSelf({ to: "/video", search: {}, replace: true });
    void loadGalleryUntil({
      has: () => galleryCache.videos.some((entry) => entry.id === routedItem),
      count: () => galleryCache.videos.length,
      hasMore: () => galleryCache.hasMore,
      refresh: loadGallery,
      loadMore,
      busy: () => loadingMore.current,
      cancelled: () => lookup !== routedLookup.current,
    }).then((found) => {
      if (lookup !== routedLookup.current) return;
      if (found) {
        setSelectedId(routedItem);
      } else {
        toast(translate("library.toast.clipNotFound"), {
          description: translate("library.toast.notFoundDescription"),
        });
      }
    });
  }, [routedItem, navigateSelf, loadGallery, loadMore]);


  // The task dialog defers the load out of the branch that snapshotted the rollback, so the two
  // ways out carry that branch's two endings: choosing runs the load and reverts if it never
  // starts, cancelling abandons the pick.
  const chooseH3Task = useCallback(
    (task: H3Task) => {
      const pending = pendingH3Load;
      setPendingH3Load(null);
      if (!pending || !pickGuard.holds(pending.token)) return;
      const revert = quantRevert.current;
      void loadOrStage(
        pending.repoId,
        { ...pending.opts, h3Task: task },
        pending.source,
        pending.token,
        pending.familyOverrideRequired,
      ).then((started) => {
        if (!started && revert && quantRevert.current === revert && pickGuard.holds(pending.token)) {
          revertPick(revert);
          quantRevert.current = null;
        }
      });
    },
    [loadOrStage, pendingH3Load, pickGuard, revertPick],
  );

  const cancelH3TaskChoice = useCallback(() => {
    setPendingH3Load(null);
    abandonPick();
    pickGuard.cancel();
    pickToast.dismissAll();
  }, [abandonPick, pickGuard, pickToast]);

  const handleReapply = useCallback(() => {
    const l = lastLoad.current;
    if (l) {
      if (!quantRevert.current) pickRecipeSuperseded.current = null;
      void handleLoad(l.repoId, {
        kind: l.kind,
        filename: l.filename,
        h3Task: l.h3Task,
        displayRepoId: l.displayRepoId,
        // A LoRA at strength 0 is named only to a model that holds it.
        loras:
          videoLoraKind(l.kind)
            ? videoLoraSpecs(loraSelection, videoLoraStrengthOnly(loraSelection, status))
            : undefined,
      });
    }
  }, [handleLoad, loraSelection, status]);

  const beginPick = useCallback(() => {
    pickSeq.current += 1;
    pendingStagedLoad.current = null;
    stagedLoadDeferred.current = false;
    stagedQuantRevert.current = null;
    pickToast.dismissAll();
    dismissLoadAnyway();
  }, [pickToast, dismissLoadAnyway]);

  const handleModelSelect = useCallback(
    (id: string, meta: ModelSelectorChangeMeta) => {
      if (busy !== null) return;
      beginPick();
      // Before any branch, since staging never sets `busy`.
      const token = pickGuard.claim();
      const pipelineTarget = diffusionPipelineLoadTarget(id, meta);
      const { displayRepoId } = pipelineTarget;
      const familyOverrideRequired = meta.familyOverrideRequired === true;
      const nextFamilyOverride = familyOverrideRequired ? familyOverride : "auto";
      if (!familyOverrideRequired) setFamilyOverride("auto");
      const spec = loadSpecFor(id, VIDEO_CATALOG);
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
            if (!started && pickGuard.holds(token)) {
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
          if (!started && pickGuard.holds(token)) {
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
        void handleLoad(dir, { kind: "gguf", filename }, currentLoadAdvanced("gguf", false)).then((started) => {
          if (!started) {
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
        void handleLoad(dir, { kind: "single_file", filename }, currentLoadAdvanced("single_file", false)).then((started) => {
          if (!started) {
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
        if (!started && pickGuard.holds(token)) {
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
      currentLoadAdvanced,
      handleLoad,
      familyOverride,
      loadGgufRepoPick,
      loadOrStage,
      pickGuard,
      quant,
      revertPick,
    ],
  );

  const loraCapable = videoLoraCapable(status);
  const loraFamily = loraCapable ? (status?.family ?? null) : null;
  const bakedLoraSpecs = useMemo(() => heldVideoLoraSpecs(status), [status]);
  const bakedLoraKey = `${status?.loaded ? (status.repo_id ?? "") : ""}|${JSON.stringify(bakedLoraSpecs)}`;
  const [seededLoraKey, setSeededLoraKey] = useState(bakedLoraKey);
  if (seededLoraKey !== bakedLoraKey) {
    setSeededLoraKey(bakedLoraKey);
    setLoraSelection(bakedLoraSpecs);
  }
  const trainingCompletions = useImageWorkflowStore((s) => s.trainingCompletions);
  useEffect(() => {
    if (!loraCapable) return;
    let cancelled = false;
    listDiffusionLoras(loraFamily ?? undefined)
      .then((list) => {
        if (!cancelled) setLoraCatalog(list);
      })
      .catch(() => {
        if (!cancelled) setLoraCatalog([]);
      });
    return () => {
      cancelled = true;
    };
  }, [loraCapable, loraFamily, trainingCompletions]);
  const loraReloadNeeded = loraCapable && videoLoraReloadNeeded(loraSelection, status);

  const handleDeployVideoAdapter = useCallback(
    (args: AdapterDeployRequest) => {
      if (busy !== null) {
        toast.error("Finish the current model load before deploying the adapter.");
        return;
      }
      const loraId = trainedLoraId(args.catalogPath);
      if (!loraId || !args.baseRepo) {
        toast.error("Could not resolve the trained adapter or its base model.");
        return;
      }
      setPageMode("create");
      if (args.trigger.trim()) setPrompt(args.trigger.trim());
      beginPick();
      const token = pickGuard.claim();
      setFamilyOverride("auto");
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
        if (!started && pickGuard.holds(token)) {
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
      guidance,
      loadOrStage,
      pickGuard,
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
  const handleUnload = useCallback((): Promise<boolean> => {
    if (pendingUnload.current) return pendingUnload.current;
    dropResidentState();
    loadTrackingRestored.current = false;
    setBusy("unloading");
    const unload = async (): Promise<boolean> => {
      try {
        setStatusIfNewest(++statusTicket.current, await unloadVideoModel());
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
  const handleEject = useCallback(() => ejectWithToast(ejecting, handleUnload), [handleUnload]);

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
  const handleCancelGenerate = useCallback(async () => {
    setStopping(true);
    if (admitting.current) {
      // The new clip has no id yet; the submit cancels it by id once the POST answers.
      cancelOnAdmit.current = true;
      return;
    }
    try {
      // Cancel by id: a bare cancel would stop a successor the queue may have started.
      const { cancelled } = await cancelVideoGeneration(
        queuedVideoId ?? genVideoId.current ?? undefined,
      );
      if (!cancelled) {
        setStopping(false);
        return;
      }
      if (queuedVideoId && isMounted.current) {
        storeVideoJob(null, queuedVideoId);
        stopQueuePoll();
        setQueuedVideo(null);
        setGenStep(null);
        setBusy((prev) => (prev === "generating" ? null : prev));
      }
    } catch {
      setStopping(false);
    }
  }, [setGenStep, queuedVideoId, stopQueuePoll, storeVideoJob]);

  const dimOptions = useMemo(() => videoDimOptions(sizeLimits), [sizeLimits]);
  const applySize = (width: number, height: number, keepAspect = false) => {
    const size = fitVideoSize(width, height, sizeLimits);
    resolutionChosen.current = true;
    restoredSizeRef.current = false;
    setResolutionIntent(size);
    setMatchSource(false);
    if (keepAspect) return;
    const matched = videoSizeAspect(size[0], size[1], sizeLimits, ASPECT_RATIOS);
    setAspect(matched.key);
    setPortrait(matched.portrait);
  };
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
  const lockedRatio = !sourceSized && aspect !== "custom" ? ASPECT_RATIOS[aspect] : undefined;
  const changeWidth = (v: number) => {
    if (!lockedRatio) return applySize(v, shownSize[1], false);
    applySize(...lockedVideoSize("width", v, lockedRatio, portrait, sizeLimits), true);
  };
  const changeHeight = (v: number) => {
    if (!lockedRatio) return applySize(shownSize[0], v, false);
    applySize(...lockedVideoSize("height", v, lockedRatio, portrait, sizeLimits), true);
  };
  const flipDimensions = () => {
    if (sourceSized) {
      applySize(shownSize[1], shownSize[0]);
      return;
    }
    applySize(shownSize[1], shownSize[0], true);
    setPortrait((p) => !p);
  };

  const handleGenerate = useCallback(async () => {
    if (!prompt.trim()) {
      toast.error("Prompt is empty");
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
    let resolvedSeed: number | undefined;
    if (seed.trim()) {
      const n = Number(seed);
      if (!Number.isInteger(n) || n < 0 || n > Number.MAX_SAFE_INTEGER) {
        toast.error("Seed must be a non-negative integer");
        return;
      }
      resolvedSeed = n;
    } else {
      resolvedSeed = Math.floor(Math.random() * 2 ** 32);
    }

    saveLastPrompt("video", prompt);
    setBusy("generating");
    setGenStep(null);
    genVideoId.current = null;
    admitting.current = true;
    cancelOnAdmit.current = false;
    let accepted: VideoGenerateResponse;
    try {
      accepted = await generateVideo({
        prompt: prompt.trim(),
        // Sent only if guidance uses it: the recipe records no ignored prompt.
        negative_prompt:
          status?.supports_cfg !== false && usesNegativePrompt(guidance)
            ? negativePrompt.trim() || undefined
            : undefined,
        ...generateCanvas,
        num_frames: numFrames,
        fps,
        steps,
        guidance: status?.supports_cfg !== false ? guidance : undefined,
        seed: resolvedSeed,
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
      });
    } catch (err) {
      admitting.current = false;
      cancelOnAdmit.current = false;
      if (!isMounted.current) return;
      const refusal = err instanceof Error ? err.message : null;
      // A refusal is never the user's Cancel: show it even if it says "cancelled".
      if (!showVideoFailureToast(refusal) && refusal) toast.error(refusal);
      setBusy(null);
      setGenStep(null);
      void resyncAfterGenerateRefusal();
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
      });
      return;
    }
    startGenPoll(accepted.video_id ?? null);
  }, [
    setGenStep,
    livePreview,
    prompt,
    negativePrompt,
    guidance,
    seed,
    generateCanvas,
    numFrames,
    fps,
    steps,
    status?.supports_cfg,
    supportsFirstFrame,
    supportsLastFrame,
    firstFrame,
    lastFrame,
    supportsReferences,
    referenceImages,
    referenceVideos,
    referenceAudios,
    canPickReferenceSize,
    referenceImageSize,
    flowShift,
    defaultFlowShift,
    audioFlowShift,
    defaultAudioFlowShift,
    canPickAudioFlowShift,
    supportsContinuation,
    continuationClip,
    continuationKeep,
    startGenPoll,
    startQueuePoll,
    storeVideoJob,
    resyncAfterGenerateRefusal,
  ]);

  const advancedControls = (
    <>
      <AdvancedSelect {...familySelect} badge={<ResolvedBadge status={status} controlKey="family_override" />} />
      <AdvancedSelect
        label="Memory"
        hint="auto measures free VRAM. fast keeps everything resident. balanced streams the transformer. low_vram also streams the text encoders and tiles the VAE decode (lowest VRAM, slowest)."
        badge={<ResolvedBadge status={status} controlKey="memory_mode" />}
        value={memoryMode}
        onValueChange={(v) => setMemoryMode(v as typeof memoryMode)}
        options={[
          ["auto", "Auto"],
          ["fast", "Fast (resident)"],
          ["balanced", "Balanced"],
          ["low_vram", "Low VRAM"],
        ]}
      />
      <AdvancedSelect
        label="Speed"
        hint="Auto compiles every model at load: a clip takes minutes to denoise, so the one-time compile always pays for itself within a single run. eager = fused kernels, no compile. max adds TF32 + fused QKV, plus the step cache on 20+ step models."
        badge={<ResolvedBadge status={status} controlKey="speed_mode" />}
        value={speedMode}
        onValueChange={(v) => setSpeedMode(v as typeof speedMode)}
        options={[
          ["auto", "Auto"],
          ["off", "Off (bit-exact)"],
          ["eager", "Eager"],
          ["default", "Default (compile)"],
          ["max", "Max"],
        ]}
      />
      {!status?.loaded || status.model_kind === "pipeline" ? (
        <AdvancedSelect
          label="Precision"
          hint="How the model computes. Auto picks per model and GPU: usually INT8 (or FP8 where the card has it), quantising the transformer onto low-precision tensor cores, but it keeps plain bf16 for models where quantising was measured as no faster or visibly different, and when the device or memory plan can't take it, so Auto is not always the fastest choice. The header reports what Auto picked. Off always runs bf16."
          badge={<ResolvedBadge status={status} controlKey="transformer_quant" />}
          value={transformerQuant}
          onValueChange={(v) => setTransformerQuant(v as typeof transformerQuant)}
          options={[
            ["auto", "Auto (per model and GPU)"],
            ["none", "Off (bf16)"],
            ...(hostOffersDensePrecision(hostClass)
              ? withPrecisionDenials(
                  withNvfp4Option(
                    [
                      ["fp8", "FP8"],
                      ["int8", "INT8"],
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
        <div className="flex items-center justify-between gap-2">
          <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
            Precision
          </span>
          <span className="text-xs text-muted-foreground/60">Full-pipeline models only</span>
        </div>
      )}
      <AdvancedSelect
        label="Text encoder precision"
        hint={`Shrinks the text encoder to save memory, at some cost to quality. Default lets the model choose, which can be its hosted quantized encoder; pick Dense (bf16) to pin the released encoder. FP8 (storage) is the safe pick and the only one that works with CPU offload. FP8 (compute) needs an RTX 40 series or newer.${nvfp4Diffusion ? " NVFP4 is the smallest." : ""} Restoring a clip's settings restores the precision it ran with. The loaded build below reports what was applied.`}
        badge={<ResolvedBadge status={status} controlKey="text_encoder_quant" />}
        value={textEncoderQuant}
        onValueChange={(v) => setTextEncoderQuant(v as typeof textEncoderQuant)}
        options={withNvfp4Option(
          [
            ["auto", "Default"],
            ["none", "Dense (bf16)"],
            ["fp8", "FP8 (storage)"],
            ["fp8_dynamic", "FP8 (compute)"],
            ["int8", "INT8"],
            ["nvfp4", "NVFP4"],
          ] as SelectOption[],
          nvfp4Diffusion,
        )}
      />
      <AdvancedSelect
        label="Attention"
        hint={ATTENTION_SELECT_HINT}
        badge={<ResolvedBadge status={status} controlKey="attention_backend" />}
        value={attentionBackend}
        onValueChange={(v) => setAttentionBackend(v as typeof attentionBackend)}
        options={[
          ["auto", "Auto"],
          ["native", "Native SDPA"],
          ["cudnn", "cuDNN"],
          ["flash3", "FlashAttention 3"],
          ["sage", "SageAttention (INT8)"],
        ]}
      />
      <AdvancedSelect
        label={INT8_ATTENTION_LABEL}
        hint={INT8_ATTENTION_HINT}
        badge={<ResolvedBadge status={status} controlKey="int8_attention" />}
        value={int8Attention}
        onValueChange={(v) => setInt8Attention(v as Int8AttentionChoice)}
        options={INT8_ATTENTION_OPTIONS}
      />
      {gpuChoices.length > 0 && (
        <AdvancedSelect
          label="GPU"
          hint={`Which card this model loads on. Auto takes the card with the most free memory, or a clearly faster one that holds the model, and on a computer with several GPUs may put the text encoder, or a copy of the model for the guidance pass, on a second card. Picking a card keeps the whole model on that card. Multi-GPU means the cards inside this one computer: using two machines (for example two DGX Sparks) for one clip is not part of this release. ${MULTI_GPU_BATCH_NOTE}`}
          value={selectedGpu}
          onValueChange={setSelectedGpu}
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
      <AdvancedSelect
        label="Step cache"
        hint="Static skip extrapolates middle steps on a fixed schedule (12+ steps) and keeps the compile and CUDA graph; Wan2.2 A14B and LTX-2 run uncached. Auto uses it for text-to-video (no keyframes or references), at or above the step count it was measured at, on Wan2.2 TI2V 5B on every speed tier but Off/Eager, and on HunyuanVideo 1.5 and MiniMax-H3 on Max only. First-Block-Cache reuses the transformer tail across steps (larger quality cost); Auto turns it on for other many-step models on Max only. UNSLOTH_DIFFUSION_AUTO_STEP_SKIP=0 stops Auto from picking Static skip."
        badge={<ResolvedBadge status={status} controlKey="transformer_cache" />}
        value={transformerCache}
        onValueChange={(v) => setTransformerCache(v as typeof transformerCache)}
        options={[
          ["auto", "Auto"],
          ["off", "Off"],
          ["fbcache", "First-Block-Cache"],
          ["static", "Static skip"],
        ]}
      />
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
          Live preview
          <InfoHint>Show a rough preview of the first frame while the clip denoises. Costs no measurable speed and never changes the final video.</InfoHint>
        </span>
        <Switch
          checked={livePreview}
          onCheckedChange={(on) => setLivePreviewOff(!on)}
          aria-label="Live preview"
        />
      </div>
      <LoadedBuildSummary status={status} />
    </>
  );

  return (
    <div
      {...{ [MEDIA_RAIL_ROOT_ATTR]: "" }}
      style={railRootStyle}
      className="diffusion-surface media-header-layout @container relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden pt-[var(--studio-content-top-inset,0px)]"
    >
      <MediaRailResizeHandle kind="video" placement="page" className="hidden @[50rem]:block" />
      {/* GuidedTour portals to body; this page stays mounted off-route. */}
      {active && <GuidedTour {...tour.tourProps} />}
      <AlertDialog
        open={active && clearConfirmOpen}
        onOpenChange={(open) => {
          if (!clearingGallery) setClearConfirmOpen(open);
        }}
      >
        <AlertDialogContent size="sm">
          <AlertDialogHeader>
            <AlertDialogTitle>Clear all videos?</AlertDialogTitle>
            <AlertDialogDescription>
              This permanently deletes every generated video from the gallery. This action cannot
              be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={clearingGallery}>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={clearingGallery}
              onClick={(event) => {
                event.preventDefault();
                void handleClearAll();
              }}
            >
              {clearingGallery ? "Clearing…" : "Clear all"}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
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
                  Images, videos or audio as references.
                </span>
              </span>
            </Button>
          </div>
        </DialogContent>
      </Dialog>
      {cpuExperimental ? <VideoCpuExperimentalBanner /> : null}
      <div className="pointer-events-none relative z-40 grid h-[var(--studio-chat-header-height,48px)] shrink-0 grid-cols-[minmax(0,var(--media-rail-width,calc(408px*var(--ui-space-scale,1))))_minmax(var(--media-header-min-width),1fr)] @max-[30rem]:grid-cols-[minmax(0,1fr)_auto] @max-[30rem]:pr-3">
        <div
          className={cn(
            "pointer-events-none flex h-full min-w-0 items-start overflow-hidden @[50rem]:border-r @[50rem]:border-border/60",
            isMobileShell
              ? "pl-12"
              :
                !pinned && isTauri
                ? "pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]"
                : "pl-[var(--studio-media-header-left-inset,1.5rem)]",
          )}
        >
          <div className="pointer-events-auto flex min-w-0 max-w-full items-center gap-2 overflow-hidden pt-[var(--studio-chat-header-padding-top,11px)]">
            {pageMode === "train" ? (
              <TrainBaseSelector
                families={trainFamilies}
                familyName={trainFamilyName}
                base={trainBaseChoice}
                onSelect={(family, repo) => {
                  setTrainFamilyName(family);
                  setTrainBaseChoice(repo);
                }}
              />
            ) : pageMode === "restyle" ? (
              <span className="ml-1.5 flex h-[var(--studio-chat-control-height,34px)] items-center truncate px-2.5 text-sm font-medium text-foreground">
                Cosmos3-Nano-Sim-Transfer
              </span>
            ) : (
            <ModelSelector
              triggerDataTour="video-model"
              models={videoModels}
              value={selectorModelId}
              loadedModelIdOverride={selectorModelId}
              loadedPrecisionOverride={busy !== "unloading" ? loadedTransformerPrecisionLabel(status) : null}
              activeGgufVariant={quant}
              onValueChange={handleModelSelect}
              resolveDownloadFootprint={resolveDownloadFootprint}
              loaded={busy === "unloading" ? false : undefined}
              onEject={status?.loaded && busy !== "unloading" ? handleEject : undefined}
              variant="ghost"
              className="ml-1.5 max-w-full overflow-hidden !pl-2.5 !pr-1.5 !h-[var(--studio-chat-control-height,34px)]"
              task={VIDEO_GEN_TASKS}
              catalog={VIDEO_CATALOG}
              opaqueKind={opaqueKind}
              mediaCards={mediaCards}
              hubCapability="video-gen"
              placeholder="Select video model"
              open={active && selectorOpen}
              onOpenChange={(o) => setSelectorOpen(active && o)}
            />
            )}
            {pageMode !== "train" && stoppingLoad && busy === "unloading" && (
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={true}
                className={LOAD_BUTTON_CLASS}
              >
                Stopping load…
              </Button>
            )}
            {pageMode !== "train" && busy === "loading" && (
              <Tooltip>
                <TooltipTrigger asChild={true}>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    aria-label="Cancel load"
                    className={LOAD_BUTTON_CLASS}
                    onClick={() => void handleCancelLoad()}
                  >
                    Cancel load
                  </Button>
                </TooltipTrigger>
                <TooltipContent>Stop loading this model</TooltipContent>
              </Tooltip>
            )}
            {pageMode !== "train" && busy === "loading" && closedLoad && (
              <LoadInlineStatus p={closedLoad} />
            )}
          </div>
        </div>
        <div className="grid h-full min-w-0 grid-cols-[minmax(0,1fr)_auto_minmax(max-content,1fr)]">
          {pageMode !== "train" && status?.loaded && (
            <div className="pointer-events-auto col-start-1 mt-[var(--studio-chat-header-padding-top,11px)] flex h-[var(--studio-chat-control-height,34px)] min-w-0 flex-wrap content-start gap-x-3 overflow-hidden pl-4 text-ui-11 leading-[var(--studio-chat-control-height,34px)]">
              {status.family && <StatusChip label="Family" value={status.family} />}
              {status.engine && <StatusChip label="Engine" value={status.engine} />}
              {status.model_kind && <StatusChip label="Kind" value={status.model_kind} />}
              {status.offload_policy && (
                <StatusChip label="Offload" value={status.offload_policy} />
              )}
              {status.speed_mode && <StatusChip label="Speed" value={status.speed_mode} />}
            </div>
          )}
          <div data-media-header-centre className="pointer-events-auto col-start-2 row-start-1 justify-self-center pt-[calc(var(--studio-chat-header-padding-top,11px)-2px*var(--ui-space-scale,1))]">
            <PillTabs
              dataTour="video-mode"
              ariaLabel="Page mode"
              value={pageMode}
              onValueChange={(v) => setPageMode(v as "create" | "restyle" | "train")}
              fit={true}
              className="h-[calc(34px*var(--ui-space-scale,1))] [&>button]:h-[calc(34px*var(--ui-space-scale,1))] [&>button]:px-7 @[68rem]:[&>button]:px-14 [[data-media-header-tight]_&]:[&>button]:px-4 @max-[30rem]:[&>button]:px-2.5 @max-[30rem]:[&>button>[data-pill-tab-label]]:sr-only"
              tabs={[
                { value: "create", label: "Create", icon: <HugeiconsIcon icon={SparklesIcon} className="size-3.5" /> },
                { value: "restyle", label: "Restyle", icon: <HugeiconsIcon icon={PaintBrush02Icon} className="size-3.5" /> },
                { value: "train", label: "Train", icon: <HugeiconsIcon icon={TestTubeOutlineIcon} className="size-3.5" /> },
              ]}
            />
          </div>
          <MediaHeaderActions className="pr-[calc(var(--thread-scrollbar-gutter,10px)+0.5rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))]">
            <MediaApiButton
              kind="video"
              model={status?.loaded ? (status.repo_id ?? null) : null}
            />
            <LibraryPageLink tab="videos" iconOnly={true} />
            <SiblingMediaPageLink to="/images" />
          </MediaHeaderActions>
        </div>
      </div>

      {trainMounted && (
        <div className={pageMode === "train" ? "contents" : "hidden"} inert={pageMode !== "train" || undefined}>
          <DiffusionTrainPanel
            active={active && pageMode === "train"}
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
          />
        </div>
      )}
      {restyleMounted && (
        <div className={pageMode === "restyle" ? "contents" : "hidden"} inert={pageMode !== "restyle" || undefined}>
          <VideoRestylePanel active={active} restore={restyleRecipe} />
        </div>
      )}
      {pageMode === "create" && (
      /* overflow-x-hidden: an unset overflow-x becomes auto, letting phones pan sideways. */
      <div className="flex min-h-0 w-full min-w-0 flex-1 flex-col overflow-y-auto overflow-x-hidden @[50rem]:flex-row @[50rem]:overflow-hidden">
        <div
          data-tour="video-settings"
          className="flex w-full shrink-0 flex-col border-b border-border/60 @[50rem]:w-[min(var(--media-rail-width,calc(408px*var(--ui-space-scale,1))),calc(100%-var(--media-header-min-width)))] @[50rem]:overflow-hidden @[50rem]:border-r @[50rem]:border-b-0"
        >
          <div
            ref={attachSettingsScroll}
            onScroll={onSettingsScroll}
            className={cn(
              "hover-scrollbar panel-scroll-fade-action flex min-h-0 flex-1 flex-col gap-4 px-10 max-sm:px-5 pt-9 pb-6 @[50rem]:overflow-y-auto @[50rem]:[scrollbar-gutter:stable] @[50rem]:pr-[calc(var(--spacing)*10-var(--classic-scrollbar-width,0px))]",
              settingsFadeClass,
            )}
          >
          <div className="mb-2 flex items-start justify-between gap-3">
            <div className="min-w-0 grid gap-1.5">
              <h2 className="flex items-center gap-2 font-heading text-xl font-medium leading-none text-foreground">
                <HugeiconsIcon icon={FlimSlateIcon} className="size-[calc(18px*var(--ui-space-scale,1))] shrink-0" />
                Create videos
              </h2>
              <p className="text-xs leading-snug text-muted-foreground">
                {supportsReferences
                  ? "Generate a video from a prompt and reference pictures, videos or audio"
                  : supportsContinuation
                    ? "Generate a video from a prompt, animate a start frame, or continue a clip"
                  : supportsLastFrame
                    ? "Generate a video from a prompt, or from a start and end frame"
                    : supportsFirstFrame
                      ? "Generate a video from a prompt, or animate a start frame"
                      : "Generate videos from prompts"}
              </p>
            </div>

            <div className="mt-[calc((var(--text-xl)-18px*var(--ui-space-scale,1))/2+18px*var(--ui-space-scale,1)*0.052)]">
              <MediaGenerationPresetControl
                kind="video"
                presets={videoPresets.presets}
                activePreset={videoPresets.activePreset}
                ready={videoPresets.presetsReady}
                hasUnsavedChanges={videoPresets.hasUnsavedChanges}
                onSelect={videoPresets.selectPreset}
                onSave={videoPresets.savePreset}
                onDelete={videoPresets.deletePreset}
              />
            </div>
          </div>

          <Field label="Prompt" hint={status?.prompt_hint || undefined}>
            <DeferredTextarea
              data-type-to-activate="prompt"
              rows={4}
              className={cn(PROMPT_BOX_CLASS, "min-h-32")}
              placeholder={exampleDismissed ? undefined : VIDEO_EXAMPLE_PROMPT}
              value={prompt}
              onFocus={() => {
                if (exampleDismissed) return;
                dismissExample("video");
                setExampleDismissed(true);
              }}
              onValueChange={setPrompt}
            />
          </Field>
          {status?.supports_cfg !== false && (
            <NegativePromptField
              value={negativePrompt}
              onChange={setNegativePrompt}
              open={negativeOpen}
              onOpenChange={setNegativeOpen}
              hint={negativePromptHint(defaultGuidance)}
            />
          )}

          {supportsKeyframes && (
            <div className="grid gap-2" data-testid="video-keyframes">
              <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
                {supportsLastFrame ? "Start and end frame" : "Start frame"}
                <InfoHint>
                  {supportsLastFrame
                    ? "Optional. A start frame animates that picture; an end frame makes the clip land on one; both make it travel between them. Text-to-video is what you get with neither. A picture selects Match source: the clip takes its shape at about the pixel count of the chosen size. On another size the start frame is stretched and the end frame is centre-cropped."
                    : "Optional. The clip starts on this picture and animates it (image-to-video); without one it is text-to-video. Match source picks the resolution preset closest to the picture's shape, and the picture is centre-cropped onto it."}
                </InfoHint>
              </span>
              <div className={supportsLastFrame ? "grid grid-cols-2 gap-2" : "grid gap-2"}>
                {supportsFirstFrame && (
                  <div className="grid gap-1.5">
                    <span className="text-ui-11 text-muted-foreground/70">Start frame</span>
                    <ImageDropzone
                      key={restoreGeneration}
                      value={firstFrame}
                      onChange={(next) => {
                        setFirstFrame(next);
                        if (next) dropContinuationClip("a start frame replaces it");
                      }}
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
                      onChange={(next) => {
                        setLastFrame(next);
                        if (next) dropContinuationClip("an end frame replaces it");
                      }}
                      label="Click or drop"
                      removeLabel="Remove end frame"
                    />
                  </div>
                )}
              </div>
              {startStretch > 1.1 && (
                <p className="text-ui-11 leading-snug text-muted-foreground" data-testid="video-start-stretch">
                  The start frame will be stretched {startStretch.toFixed(1)}x to fill {videoSize[0]} ×{" "}
                  {videoSize[1]}.{matchedResolution ? " Pick Match source under Aspect ratio to keep its shape." : ""}
                </p>
              )}
              {canvasKeyframe && !matchedResolution && canvasRefusesAspect && !keepsCanvas && (
                <p className="text-ui-11 leading-snug text-destructive">
                  This picture is too far from square for MiniMax-H3, which was trained between
                  1:4 and 4:1. Crop it, or pick a resolution preset to stretch it onto.
                </p>
              )}
            </div>
          )}

          {supportsReferences && (
            <div className="grid gap-2">
              <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
                References
                <InfoHint>
                  Lock the clip to a character, style, motion, camera move or voice. Name them in
                  the prompt by the tags below -- "use the cat from &lt;Picture 1&gt;, match the
                  shot rhythm of &lt;Video 1&gt;" -- since order is what the model reads them by.
                  At most 9 pictures, 3 videos and 3 audio clips, 12 in all. Audio needs a picture
                  or a video to go with it.
                </InfoHint>
              </span>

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
                      onChange={(next) =>
                        next &&
                        setReferenceImages((prev) => [...prev, stageReferenceImage(next)])
                      }
                      label="Add"
                      className="h-24"
                      maxSide={null}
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
                      className="max-h-36 w-full rounded-lg bg-black object-contain"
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
                <Field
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
                    <SelectContent>
                      <SelectItem value="match">Match the clip</SelectItem>
                      <SelectItem value="max">Max (2048px, slower)</SelectItem>
                    </SelectContent>
                  </Select>
                </Field>
              )}
            </div>
          )}

          {supportsContinuation && (
            <div className="grid gap-2" data-testid="video-continuation">
              <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
                Continue a clip
                <InfoHint>
                  Optional, and instead of a start frame. The new clip starts on 5 frames of this
                  one and generates what happens next; describe that in the prompt. Up to 15
                  seconds. Its frames are matched to the frame rate; Match source sizes the video to
                  the clip's shape, and any other resolution centre-crops it.
                </InfoHint>
              </span>
              <ReferenceMediaPicker
                key={restoreGeneration}
                kind="video"
                value={continuationClip}
                label="Clip to continue"
                onChange={(next) => {
                  setContinuationClip(next);
                  // Read live values: a late-finishing upload holds a stale closure.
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
                    className="max-h-36 w-full rounded-lg bg-black object-contain"
                  />
                  {continuationDurationWarning(continuationClip.durationSeconds) && (
                    <p className="text-ui-11 leading-snug text-destructive">
                      {continuationDurationWarning(continuationClip.durationSeconds)}
                    </p>
                  )}
                  <Field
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
                      <SelectContent>
                        {CONTINUATION_KEEP_OPTIONS.map((option) => (
                          <SelectItem key={option.value} value={option.value}>
                            {option.label}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </Field>
                </>
              )}
            </div>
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

          <Field
            label="Aspect ratio"
            hint="Pick a ratio to lock the proportions, then set the size below. Flip swaps width and height. With a keyframe or a clip to continue staged, Match source keeps its own shape."
          >
            <AspectRatioSelect
              value={sourceSized ? MATCH_SOURCE : aspect}
              onValueChange={changeAspect}
              portrait={sourceSized ? shownSize[1] > shownSize[0] : portrait}
              onFlip={flipDimensions}
              extraItems={
                canvasSource && matchedResolution ? (
                  <SelectItem value={MATCH_SOURCE}>Match source</SelectItem>
                ) : null
              }
            />
          </Field>

          <Field
            label="Resolution"
            hint={`Width and height in pixels, in steps of ${sizeLimits.multiple}. The model was trained at ${resolutionPresets.map(([w, h]) => `${w} × ${h}`).join(", ")}; other sizes keep about the same pixel count and may lower quality.`}
          >
            <div className="flex items-center gap-2">
              <DimensionSelect
                icon={ArrowLeftRightIcon}
                label="Width"
                value={shownSize[0]}
                onChange={changeWidth}
                options={dimOptions}
                snap={(n) => snapVideoDim(n, sizeLimits)}
              />
              <DimensionSelect
                icon={ArrowUpDownIcon}
                label="Height"
                value={shownSize[1]}
                onChange={changeHeight}
                options={dimOptions}
                snap={(n) => snapVideoDim(n, sizeLimits)}
              />
            </div>
            {!sourceSized && !isPresetSize(videoSize[0], videoSize[1], sizeLimits) && (
              <p className="text-ui-11 leading-snug text-muted-foreground">
                Not one of the model's trained sizes, so quality may be lower.
              </p>
            )}
          </Field>

          <Field
            label="Trained sizes"
            hint="The sizes the loaded model was trained at, which give the best quality. Portrait sizes are marked."
          >
            <Select
              value={trainedSizeValue(videoSize, sizeLimits, sourceSized)}
              onValueChange={(v) => {
                const preset = resolutionPresets.find(([w, h]) => `${w}x${h}` === v);
                if (preset) applySize(preset[0], preset[1]);
              }}
            >
              <SelectTrigger aria-label="Trained sizes">
                <SelectValue placeholder="Choose a trained size" />
              </SelectTrigger>
              <SelectContent>
                {resolutionPresets.map(([w, h]) => (
                  <SelectItem key={`${w}x${h}`} value={`${w}x${h}`}>
                    {w} × {h}
                    {h > w ? " (portrait)" : ""}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>

          <Field
            label="Duration"
            hint="Clip length in seconds at the current frame rate. Valid lengths are set by the model's temporal lattice."
          >
            <Select
              value={String(numFrames)}
              onValueChange={(v) => {
                const frames = Number(v);
                setDurationIntentSeconds(frames / fps);
                setNumFrames(frames);
              }}
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {durationOptions.map((o) => (
                  <SelectItem key={o.frames} value={String(o.frames)}>
                    {o.seconds.toFixed(1)}s · {o.frames} frames
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>

          {fpsOptions == null ? (
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
                Frame rate
                <InfoHint>Playback frame rate, fixed per model.</InfoHint>
              </span>
              <span className="font-mono text-xs font-medium text-foreground">{fps} fps</span>
            </div>
          ) : status?.defaults?.fps_choices?.length ? (
            <Field
              label="Frame rate"
              hint="Frames per second the model generates and the clip plays at. Durations above follow it."
            >
              <Select value={String(fps)} onValueChange={(v) => setPickedFps(Number(v))}>
                <SelectTrigger aria-label="Frame rate">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {fpsOptions.map((f) => (
                    <SelectItem key={f} value={String(f)}>
                      {f} fps
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
          ) : (
            <SliderField
              label="Frame rate"
              hint={`Frames per second the model generates and the clip plays at (${fpsOptions[0]} to ${fpsOptions[fpsOptions.length - 1]}). Durations above follow it.`}
              value={fps}
              min={fpsOptions[0]}
              max={fpsOptions[fpsOptions.length - 1]}
              step={1}
              onChange={(v) => setPickedFps(Math.round(v))}
            />
          )}

          <SliderField
            label="Steps"
            hint="Denoising steps. Distilled models want very few (8); the full base model wants more (30 to 40)."
            value={steps}
            min={1}
            max={100}
            step={1}
            onChange={setSteps}
          />
          {status?.supports_cfg !== false && (
            <SliderField
              label="Guidance"
              hint="Classifier-free guidance scale. Keep low (1) for the distilled model; the full model uses real guidance (3 to 4)."
              value={guidance}
              min={0}
              max={20}
              step={0.5}
              onChange={setGuidance}
            />
          )}
          {status?.supports_cfg !== false && distilledNote && (
            <p className="text-xs text-muted-foreground" data-testid="video-guidance-note">
              {distilledNote}
            </p>
          )}
          {defaultFlowShift != null && (
            <SliderField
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
            <SliderField
              label="Audio shift"
              hint="Sigma shift of the audio schedule, which MiniMax-H3 runs alongside the video one. Ships at 3."
              value={audioFlowShift ?? defaultAudioFlowShift}
              min={1}
              max={30}
              step={0.5}
              onChange={setAudioFlowShift}
            />
          )}
          <Field
            label="Seed"
            hint="Leave empty for a fresh random seed each run."
            className="pt-2"
          >
            <Input
              placeholder="Random if empty"
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
            />
          </Field>

          {loraCapable && (
            <VideoLoraField
              catalog={loraCapable ? loraCatalog : EMPTY_LORA_CATALOG}
              selection={loraSelection}
              onSelectionChange={setLoraSelection}
              baked={bakedVideoLoraLabels(status)}
              reloadNeeded={loraReloadNeeded}
              strengthOnly={videoLoraStrengthOnly(loraSelection, status)}
              mayStay={videoLoraMayStay(loraSelection, status)}
              reloadDisabled={busy !== null || !canReapply}
              onReload={handleReapply}
            />
          )}

          <AdvancedDisclosure open={advancedOpen} onOpenChange={setAdvancedOpen}>
            {advancedControls}
          </AdvancedDisclosure>

          </div>
          <div className="relative z-10 flex shrink-0 flex-wrap justify-center gap-2 px-4 pt-0.5 pb-3">
            {busy === "generating" ? (
              <Button
                className="relative z-10 text-ui-13 hover:bg-muted dark:hover:bg-muted"
                variant="outline"
                onClick={handleCancelGenerate}
              >
                <Spinner className="mr-2 size-4" />
                {stopButtonLabel({ stopping, done: null, count: 1, idle: "Cancel" })}
              </Button>
            ) : (
              <>
                <Button
                  variant="primary"
                  className="relative z-10 h-11 px-8 text-ui-14 bg-control-accent text-control-accent-foreground hover:bg-control-accent/85 disabled:bg-muted disabled:text-muted-foreground disabled:opacity-100"
                  onClick={handleGenerate}
                  disabled={recoveringVideo || busy !== null || !status?.loaded || !statusKnown || pendingPresetFps != null}
                >
                  Generate
                </Button>
                {status?.loaded && canReapply && (
                  <Tooltip>
                    <TooltipTrigger asChild={true}>
                      <Button
                        className="relative z-10 text-ui-13"
                        variant="secondary"
                        disabled={busy !== null}
                        onClick={handleReapply}
                      >
                        <HugeiconsIcon icon={Refresh01Icon} className="size-4" />
                        Reapply
                      </Button>
                    </TooltipTrigger>
                    <TooltipContent>Reload the current model with the advanced options</TooltipContent>
                  </Tooltip>
                )}
              </>
            )}
          </div>
        </div>

        <div
          data-tour="video-preview"
          className="relative flex min-h-[60dvh] min-w-0 flex-1 flex-col overflow-hidden @[50rem]:min-h-0"
        >
          {viewer && viewerVideo && viewerSrc && (
            <MediaViewer
              open={true}
              onOpenChange={(open) => !open && closeViewer()}
              title={viewerVideo.prompt || t("library.viewer.untitledVideo")}
              meta={`Generated · ${viewerVideo.width} × ${viewerVideo.height} · ${Math.round(viewerVideo.duration_s)}s`}
              media={true}
              noun="video"
              actions={{
                primary: {
                  label: t("library.menu.chatAboutThis"),
                  icon: MessageCircleIcon,
                  onClick: () =>
                    void chatAboutMedia(
                      navigateToChat,
                      () => fetchWithFreshLink(viewerSrc, () => fetchGalleryVideoSignedUrl(viewerVideo.id)),
                      viewerVideo.prompt,
                      "video",
                    ),
                },
                onDownload: () => void handleQuickDownload(viewerVideo),
                reveal: revealLabel
                  ? { label: revealLabel, onClick: () => revealInFolder(`video:${viewerVideo.id}`) }
                  : undefined,
                favorite: isFavorite(`video:${viewerVideo.id}`),
                onToggleFavorite: () => toggleFavorite(`video:${viewerVideo.id}`),
                onAddToProject: (projectId) => addGalleryVideoToProject(viewerVideo.id, projectId),
                onDelete: () => {
                  viewerVideoRef.current?.pause();
                  handback.current = null;
                  setViewer(null);
                  void handleDelete(viewerVideo.id);
                },
              }}
            >
              <video
                ref={viewerVideoRef}
                src={viewerSrc}
                controls
                playsInline
                muted={viewer.from.muted}
                onLoadedMetadata={(event) => {
                  const video = event.currentTarget;
                  if (viewer.from.time) video.currentTime = viewer.from.time;
                  video.volume = viewer.from.volume;
                  viewerPositioned.current = true;
                  if (viewer.from.playing) void playWithMutedFallback(video);
                }}
                onTimeUpdate={(event) => recordViewer(event.currentTarget)}
                onVolumeChange={(event) => recordViewer(event.currentTarget)}
                onError={(event) => {
                  const from = readPlayback(event.currentTarget, viewer.from, viewerPositioned.current);
                  viewerPositioned.current = false;
                  setViewer((current) => current && { ...current, from });
                  remintSrc(viewerVideo);
                }}
                className="size-full object-contain"
              />
            </MediaViewer>
          )}
          <div className="hover-scrollbar relative flex flex-1 items-center justify-center overflow-auto p-6">
            {livePreviewShown ? (
              <LivePreviewImage
                progress={genProgress}
                alt="Live preview of the first frame being generated"
                data-testid="video-live-preview"
                style={livePreviewBox}
                className="media-stage-shadow size-full object-contain shadow-sm"
              />
            ) : selected && selectedSrc ? (
              <>
                <video
                  key={selected.id}
                  ref={previewRef}
                  src={selectedSrc}
                  controls
                  // A clip finishing behind the open viewer must not play under it.
                  autoPlay={viewer === null}
                  muted
                  playsInline
                  onPlay={() => {
                    playCountRef.current += 1;
                  }}
                  onEnded={(e) => {
                    // Not while hidden: replay would restart audio on another page.
                    if (activeRef.current && playCountRef.current < 3) {
                      e.currentTarget.currentTime = 0;
                      void e.currentTarget.play();
                    }
                  }}
                  onError={() => remintSrc(selected)}
                  className="media-stage-shadow max-h-full max-w-full object-contain shadow-sm"
                />
                {selected.has_audio && (
                  <div className="absolute left-4 top-4 flex items-center gap-1 rounded-full bg-background/80 px-2 py-1 text-ui-11 font-medium shadow-lg ring-1 ring-border backdrop-blur">
                    <HugeiconsIcon icon={Volume02Icon} className="size-3.5" />
                    Audio
                  </div>
                )}
                {/* No button borders: focus returning from menus draws one. */}
                <div className="absolute bottom-4 right-4 flex items-center gap-0.5 rounded-full bg-background/80 p-1 shadow-lg ring-1 ring-border backdrop-blur [&_[data-slot=button]]:border-0 [&_[data-slot=button]:focus-visible]:bg-muted">
                  {/* No click-to-open viewer: native controls and double-click fullscreen use clicks. */}
                  <Button
                    size="icon-sm"
                    variant="ghost"
                    aria-label={t("library.viewer.openVideo")}
                    title={t("library.viewer.openVideo")}
                    onClick={(event) => {
                      // Safari does not focus clicked buttons, and the viewer restores focus.
                      event.currentTarget.focus();
                      openViewer();
                    }}
                  >
                    <HugeiconsIcon icon={ExpandArrowsIcon} strokeWidth={1.5} className="size-4" />
                  </Button>
                  <RecipePopover video={selected} onRestore={restoreSettings} active={active} />
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild={true}>
                      <Button size="sm" variant="ghost" className="gap-1.5">
                        <HugeiconsIcon icon={Download01Icon} className="size-4" />
                        Download
                      </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end">
                      <DropdownMenuItem
                        onClick={() => void handleDownload(selectedSrc, selected, "mp4")}
                      >
                        MP4 (original{selected.has_audio ? ", keeps audio" : ""})
                      </DropdownMenuItem>
                      <DropdownMenuItem
                        onClick={() => void handleDownload(selectedSrc, selected, "webm")}
                      >
                        WebM (web embeds)
                      </DropdownMenuItem>
                      <DropdownMenuItem
                        onClick={() => void handleDownload(selectedSrc, selected, "gif")}
                      >
                        GIF (preview, no audio)
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                  <GalleryItemMenu
                    noun="video"
                    active={active}
                    pinned={Boolean(selected.pinned)}
                    archived={Boolean(selected.archived)}
                    favorite={isFavorite(`video:${selected.id}`)}
                    onToggleFavorite={() => toggleFavorite(`video:${selected.id}`)}
                    onTogglePin={() =>
                      void handleTogglePin(selected.id, !selected.pinned)
                    }
                    onToggleArchive={() => void handleArchive(selected.id)}
                    onDelete={() => void handleDelete(selected.id)}
                    onDownload={() => void handleQuickDownload(selected)}
                    onAddToProject={(projectId) => addGalleryVideoToProject(selected.id, projectId)}
                  />
                </div>
              </>
            ) : selected ? (
              <div className="flex flex-col items-center gap-3 text-muted-foreground">
                <Spinner className="size-8" />
                <p className="text-sm">Loading…</p>
              </div>
            ) : busy === "generating" ? null : (
              <div className="flex flex-col items-center gap-3 text-muted-foreground">
                <HugeiconsIcon icon={FlimSlateIcon} className="size-12" strokeWidth={1.5} />
                <p className="text-sm">
                  {status?.loaded
                    ? "Enter a prompt and hit Generate."
                    : "Select a video model to load"}
                </p>
              </div>
            )}

            {busy === "generating" && (
              <div
                className={cn(
                  "pointer-events-none absolute flex justify-center px-4",
                  livePreviewShown
                    ? "inset-x-0 bottom-4"
                    : selectedSrc
                      ? "inset-x-0 bottom-16"
                      : "inset-0 items-center",
                )}
              >
                <div className="w-72 max-w-full rounded-xl bg-background/85 p-3 shadow-lg ring-1 ring-border backdrop-blur">
                  <GenerateProgressStatus
                    progress={genProgress}
                    queued={queuedVideo}
                    hasAudio={Boolean(status?.has_audio)}
                  />
                </div>
              </div>
            )}
          </div>

          {(videos.length > 0 || busy === "generating") && (
            <div
              ref={stripRef}
              {...stripReorder.stripProps}
              className="hover-scrollbar flex shrink-0 items-stretch gap-2 overflow-x-auto border-t border-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-edge-gain,1)),transparent)] p-3"
              onScroll={(e) => {
                const el = e.currentTarget;
                if (el.scrollWidth - el.scrollLeft - el.clientWidth < 400) void loadMore();
              }}
            >
              {/* In-progress generation: a placeholder tile */}
              {busy === "generating" && (
                <div className="flex size-16 shrink-0 animate-pulse items-center justify-center overflow-hidden rounded-lg bg-muted/50 ring-2 ring-wash-30">
                  {livePreviewShown ? (
                    <LivePreviewImage progress={genProgress} alt="" className="size-full object-cover" />
                  ) : (
                    <Spinner className="size-5 text-muted-foreground" />
                  )}
                </div>
              )}
              {/* A wrapper, not a button: the actions menu cannot nest in the select button. */}
              {videos.map((video) => (
                <VideoStripTile
                  key={video.id}
                  video={video}
                  thumbnail={thumbnailById[video.id]}
                  thumbnailFailed={thumbnailFailedIds.has(video.id)}
                  selected={video.id === selected?.id}
                  active={active}
                  favorite={isFavorite(`video:${video.id}`)}
                  dragging={stripReorder.draggingId === video.id}
                  cueEdge={stripReorder.cue?.id === video.id ? stripReorder.cue.edge : null}
                  actions={stripTileActions}
                />
              ))}
              {/* Tail spinner while older pages stream in on scroll. */}
              {hasMore && (
                <SpinnerInView className="size-16 shrink-0" />
              )}
              {/* Clear-all, tucked at the end so it never sits under a hover. */}
              {videos.length > 0 && (
                <Tooltip>
                  <TooltipTrigger asChild={true}>
                    <button
                      type="button"
                      onClick={() => setClearConfirmOpen(true)}
                      className="btn-fill flex h-16 w-16 shrink-0 flex-col items-center justify-center gap-1 rounded-lg text-muted-foreground transition-colors hover:text-destructive"
                    >
                      <HugeiconsIcon icon={TrashIcon} className="size-4" />
                      <span className="text-ui-9 font-medium">Clear all</span>
                    </button>
                  </TooltipTrigger>
                  <TooltipContent>Clear all videos</TooltipContent>
                </Tooltip>
              )}
            </div>
          )}
        </div>

      </div>
      )}
      {loadAnywayDialog}
    </div>
  );
}
