// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useIsAccountOwner } from "@/features/auth";
import {
  dismissLoadFailureToasts,
  LOAD_FAILURE_TOAST_DURATION,
  trackLoadFailureToast,
} from "@/lib/load-failure-toasts";
import { modelErrorToast } from "@/lib/model-error-toast";
import { generationFailureLogsAction } from "@/features/settings/lib/view-logs-action";
import { isRetiredCopySnapshot, readImageModel, retiredSnapshotAsLoaded, rememberImageModel, matchesRememberedModel, componentFilesMatch, componentFieldsOwnerAfterLoad, componentFilesForModel, forgetStaleImageComponents, forgetStaleResidentComponents, recalledComponentFiles, reconcileRememberedComponents, rememberLoadedImageComponents, recoveredComponentFields, seedImageComponents, rememberPendingImageLoad, clearPendingImageLoad, finishedLoadTarget, type ImageComponentFiles, type ImageModelKey, type RememberedImageModel } from "./image-model-recall";
import { componentFileFields, splitComponentFileList } from "./component-files";
import { LoraAddMenu } from "./lora-add-menu";
import type { CompareContext } from "./compare/compare-axes";
import type { CompareRun } from "./compare/compare-run";
// Statically imported: this page is already its own lazy chunk, and a nested import() of the panel split modules
// the startup set shares out of their eager chunks (+3 startup chunks, measured with bundle:check).
import ComparePanel from "./compare/compare-panel";
import {
  type DragEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  memo,
  type ReactNode,
  type SetStateAction,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { flushSync } from "react-dom";
import {
  ArrowLeftRightIcon,
  ArrowUpDownIcon,
  Download01Icon,
  Edit03Icon,
  FlimSlateIcon,
  HistoryIcon,
  ImageIcon,
  ImageAdd02Icon,
  ImageCropIcon,
  InformationCircleIcon,
  Layers01Icon,
  MagicWand01Icon,
  PlusSignIcon,
  Refresh01Icon,
  SparklesIcon,
  UndoIcon,
  ViewIcon,
  ZoomInAreaIcon,
} from "@hugeicons/core-free-icons";
import { FolderAddIcon } from "@/lib/folder-icons";
import { PaintbrushIcon } from "@/lib/paintbrush-icon";
import { ReloadIcon } from "@/lib/reload-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { Shuffle } from "lucide-react";
import { MessageCircleIcon, TestTubeOutlineIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { ReloadPendingNote } from "@/components/media-generate-bar";
import { MediaViewer } from "@/components/media-viewer";
import { shortPrompt } from "@/lib/prompt-text";

import { ImageDropzone, useGalleryImageDropSource } from "@/components/image-dropzone";
import {
  readNativeAttachmentFile,
  registerNativeAttachmentPath,
  useNativeDropTarget,
} from "@/features/native-intents";
import { useImageCrop } from "@/hooks/use-image-crop";
import { usePendingReload } from "@/hooks/use-pending-reload";
import { GuidedTour, useGuidedTourController } from "@/features/tour";
import { buildImagesTourSteps } from "./tour";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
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
import { useSidebar } from "@/components/ui/sidebar";
import { Spinner } from "@/components/ui/spinner";
import { readAfterUnload } from "@/lib/read-after-unload";
import { Switch } from "@/components/ui/switch";
import { DeferredTextarea } from "@/components/deferred-textarea";
import { Textarea } from "@/components/ui/textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { InfoHint } from "@/components/ui/info-hint";
// eslint-disable-next-line no-restricted-imports -- leaf import; the UI barrels would cycle.
import { VramBudgetControl } from "@/features/settings/components/vram-budget-control";
import { useDiffusionGpuChoices, useGpuDevices } from "@/hooks/use-gpu-info";
import { usePersistedChoice } from "@/hooks/use-persisted-choice";
import { ModelSelector } from "@/features/model-picker/components/model-selector";
import {
  explicitFamily,
  resolvedFamilyOverrideSelection,
  useFamilyOverride,
} from "@/features/model-picker/components/model-selector/family-override";
import { IMAGE_GEN_TASKS } from "@/features/model-picker/components/model-selector/pickers";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import {
  type HostClass,
  hostOffersDensePrecision,
} from "@/features/model-picker/components/model-selector/host-artifact-policy";
import {
  catalogToModelOptions,
  curatedArtifactTakesDenseQuant,
  downloadRepoIdFor,
  loadSpecFor,
} from "@/features/model-picker/components/model-selector/model-catalog";
import {
  useDenseQuantSchemes,
  useHostClass,
  useNvfp4Diffusion,
  useNvfp4DiffusionKnown,
} from "@/hooks/use-host-class";
import { reseedAction } from "@/lib/failed-load-reseed";
import { clipPrecisionSelection, clipTextEncoderPrecisionSelection } from "@/lib/clip-precision";
import { recipeModelReloadNote, recipeModelToReload } from "@/lib/recipe-precision";
import { ggufQuantLabel } from "@/features/model-picker";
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
  ExternalModelOption,
  ModelOption,
  ModelSelectorChangeMeta,
} from "@/features/model-picker/components/model-selector/types";
import {
  AddPictureButton,
  AtLevel,
  COMPOSER_CARD,
  COMPOSER_CHIPS,
  COMPOSER_INPUT,
  COMPOSER_ROW,
  ComposerChip,
  CreateDock,
  CreateHeader,
  CreatePanel,
  type CreateTool,
  CreateTools,
  HeaderButton,
  MediaSwitch,
  MediaWall,
  RatioGlyph,
  RatioTiles,
  SettingsToggle,
  type WallPending,
  readPicture,
  useCreateView,
  wallMedia,
  wallPrompt,
  ModelSettingsBar,
  ResetValue,
  announceModelSettings,
  dismissModelSettings,
  loadedModelRef,
  sameSettings,
  useModelSettings,
  CREATE_PANEL_BODY,
  ComposerPrompt,
} from "@/features/create";
import type { LibraryItem } from "@/features/library";
import { GalleryItemMenu, GalleryPinBadge } from "@/components/gallery-item-menu";
import { MediaRailResizeHandle } from "@/components/media-rail-resize-handle";
import { MEDIA_RAIL_ROOT_ATTR, useMediaRailWidth } from "@/hooks/use-media-rail-width";
import { StripDropLine } from "@/components/gallery-strip-reorder";
import { type StripDropCue, useStripReorder } from "@/hooks/use-strip-reorder";
import { MediaApiButton } from "@/components/media-api-button";
import { LibraryPageLink, SiblingMediaPageLink } from "@/components/media-page-link";
import { translate, useT } from "@/i18n";
import {
  chatAboutMedia,
  revealInFolder,
  useLibraryFavorites,
  useRevealLabel,
} from "@/features/library";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import {
  type NewRecordProbeBaseline,
  PAGE_MAX_ATTEMPTS,
  applyPin,
  fetchNextPage,
  fetchWhileStable,
  hasUnknownRecord,
  mergeGenerated,
  moveGalleryItem,
  newRecordProbeBaseline,
  nextSelectedId,
  pinnedOrder,
  recoveredGalleryItems,
  removeGalleryItem,
  restorePinOrder,
  serializeById,
  sortGalleryItems,
  subscribeArchiveChanged,
  subscribeGalleryChanged,
} from "@/lib/gallery-flags";
import {
  dismissExample,
  isExampleDismissed,
  readLastPrompt,
  saveLastPrompt,
} from "@/lib/last-prompt";
import { usePersistedToggle } from "@/hooks/use-persisted-toggle";
import { useImageEditHandoffStore } from "@/stores/image-edit-handoff";
import { useVideoStartHandoffStore } from "@/stores/video-start-handoff";
import { isWorkflowEnabled, useImageWorkflowStore } from "./stores/image-workflow-store";
import { useVideoDeployStore } from "@/features/video/video-deploy-store";
import {
  offeredWorkflows,
  WORKFLOW_EXAMPLE_PROMPTS,
  WORKFLOW_TABS,
  recipeWorkflowLabel,
  recipeWorkflowTab,
  type WorkflowId,
} from "./workflows";
import {
  ParamSlider,
  buildExternalModelId,
  isDecisionConnection,
  parseExternalModelId,
  useExternalProvidersStore,
} from "@/features/chat";
import { ModelLoadCompactStatus, ModelLoadDescription } from "@/features/chat/components/model-load-status";
import { useImageConnections } from "./connected-models-api";
import { cancelConnectionImageGeneration } from "./connection-cancel";
import {
  choiceOptionLabel,
  connectedConditioning,
  connectedModelId,
  connectionForRestore,
  connectionOptionsField,
  findConnectedModel,
  lostComputer,
  pickUnconfirmed,
  replacedOnComputer,
} from "./lib/connected-models";
import { isCloudRun } from "./lib/connection-run";
import { DescribeImageButton } from "./describe-image-button";
import { EditHistory } from "./edit-history";
import { imageSourceUrl, readImageSources } from "./image-sources-api";
import { CompareSlider } from "./compare-slider";
import { ComposerSources } from "./composer-sources";
import { restorableSlots } from "./lib/edit-history";
import {
  currentMediaCatalog,
  promptAfterStarter,
  type ModelRef,
  type Recipe,
  recommendedSettingsFor,
  savedSettingsFor,
  type StarterEntry,
  type StarterOption,
  useImageCatalog,
} from "@/features/media-catalog";
import { StarterGallery } from "./starter-gallery";
import { imageModelNote } from "./lib/model-note";
import { activeTier, draftSettings, qualityTiers, sameArea, tierSettings } from "./lib/quality-tiers";
import { estimateLabel, estimateSeconds } from "./lib/time-estimate";
import { ConnectedModelSettings, RunTarget } from "./run-target";
import { SourceDropzone, type StagePicture } from "./source-dropzone";
import {
  type ImageGenerationPresetParams,
  MediaGenerationPresetControl,
  useMediaGenerationPresets,
} from "@/features/generation-presets";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { formatBytes, formatEta } from "@/features/hub/lib/format";
import { OnDeviceFoldersDialog } from "@/features/hub/catalog/on-device-folders-dialog";
import { generatePhaseLabel, sameGenerateProgress } from "@/lib/media-generate-phase";
import { NegativePromptField } from "@/components/negative-prompt-field";
import {
  ASPECT_RATIOS,
  AspectRatioSelect,
  DimensionSelect,
  matchAspect,
} from "@/components/media-size-controls";
import { cn } from "@/lib/utils";
import { MediaHeaderActions } from "@/components/media-header-actions";
import { isTauri } from "@/lib/api-base";
import { BlobUrlCache } from "@/lib/blob-url-cache";
import {
  downloadFile,
  downloadUrl,
  isDownloadCancelled,
} from "@/lib/native-files";
import { resolveDiffusionGgufFilename } from "@/lib/diffusion-gguf-filename";
import { createPickGuard, runGgufRepoPick } from "@/lib/diffusion-gguf-pick";
import { diffusionRoutePick } from "@/lib/diffusion-route-pick";
import { useDiffusionPickToast, usePickToastProgress } from "@/lib/use-diffusion-pick-toast";
import {
  PRECISION_REFUSAL_TITLE,
  denseTextEncoderBuildLabel,
  denseTransformerBuildLabel,
  engineWeightsPrompt,
  isNativeEngineStatus,
  engagedAttentionBackend,
  formatResolvedValue,
  isDenseQuantKind,
  loadedTransformerPrecisionLabel,
  isPrecisionRefusal,
  denoiserPlacement,
  memoryRecipeValue,
  resolvedBadge,
  resolvedSeedKey,
  resolvedRequestSelectValue,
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
  canChooseImageEncoder,
  diffusionStagingEntries,
  stagedDownloadLabel,
} from "@/lib/diffusion-pipeline-load-target";
import {
  routedImageFilename,
  routedGgufLabel,
} from "@/lib/diffusion-route-search";
import { createMediaLoadToast } from "@/lib/media-load-toast";
import { toast } from "@/lib/toast";
import { ejectWithToast } from "@/lib/media-eject";
import { useLoadAnywayPrompt } from "@/components/load-anyway-dialog";
import { readAllowOversizedLoad, retryWhileCurrent, shouldOfferLoadAnyway } from "@/lib/unified-memory-load-refusal";
import { evictedSlotsFrom, evictedToastOptions, resyncEvicted, type EvictedSlot } from "@/lib/evicted-toast";
import { failureMessage, isMultiModelRefusal, MULTI_MODEL_REFUSAL_TITLE, refusalHeadersOf } from "@/lib/multi-model-refusal";
import { isLoadInFlightPhase, watchSavingPhase } from "@/lib/swap-save-phase";
import { modelMemorySettingsAction } from "@/features/settings/lib/model-memory-action";
import { MAX_UPLOAD_IMAGE_SIDE, blobToDataUrl, fitImageDataUrl } from "@/lib/image-fit";
import { loadGalleryUntil } from "@/lib/gallery-deep-link";
import { subscribeModelEjected } from "@/lib/model-lifecycle-events";
import {
  DEFAULT_GEN,
  defaultSizeFor,
  DEFAULT_RESOLUTION,
  defaultsFor,
  defaultsKeyFor,
  maxStepsFor,
  loadedRecipeFor,
  residentDefaultsKey,
  residentRecipeFor,
  resolutionFor,
  STEPS_REQUEST_MAX,
  stepsSliderMax,
} from "./image-generation-defaults";
import {
  matchSourceSize,
  MIN_DIM,
  type SizeLimits,
  DEFAULT_SIZE_LIMITS,
  fitSize,
  restorableSize,
  sizeLimitsFrom,
  snapDim,
  xyGridCellSize,
} from "./image-size";
import {
  type EditSizing,
  REFERENCE_DETAIL_LABELS,
  TRANSPARENCY_CHECKER,
  additionalImageNumber,
  conditionedRequestFields,
  familyPresetsCopy,
  familyPresetsWithin,
  inputImageWord,
  matchSizeChoosable,
  matchSizeOmitted,
  maxAdditionalImages,
  raiseToEditResolution,
  type ReferenceRaise,
  resolveEditSize,
  restoreInputsNote,
  seedMatchResolution,
  seedReferenceResolution,
  sizeAfterReference,
  withLocalizedHint,
  withTransparencyPrompt,
} from "./edit-conditioning";
import type { AppliedMask } from "./lib/mask-from-text";
import { PaintStage, type PaintMemory } from "./paint-stage";
import { MaskFromTextPanel } from "./mask-from-text-panel";
import { DetailerField, useDetailerSegmenter } from "./detailer-field";
import {
  detailerAvailable,
  detailerNotApplied,
  detailerEngagesNegative,
  detailerErrors,
  detailerModelCapable,
  detailerRecordOf,
  detailerRequestField,
  detailerSummary,
  readDetailerOptions,
  restoredDetailer,
  saveDetailerOptions,
  type DetailerOptions,
} from "./lib/detailer";

import {
  type ControlNetSpecInput,
  type ChatImageSwapSetting,
  type DiffusionControlNetInfo,
  type DiffusionGenerateProgress,
  type DiffusionGenerateRequest,
  type DiffusionGenerateResponse,
  type DiffusionLoadProgress,
  type DiffusionLoadRequest,
  type DiffusionLoraInfo,
  type DiffusionSamplerOption,
  type DiffusionStatus,
  type LocalizedEditMode,
  type GalleryImage,
  type LoraSpecInput,
  GenerateResponseLostError,
  cancelDiffusionGeneration,
  cancelDiffusionQueueJob,
  chatImageSwapSetting,
  clearDiffusionQueue,
  deleteGalleryImage,
  endSequenceWithPage,
  enqueueDiffusionImage,
  fetchGalleryBlob,
  fetchGalleryResponse,
  fetchGalleryObjectUrl,
  galleryThumbnailUrl,
  generateDiffusionImage,
  getDiffusionLoadProgress,
  getDiffusionStatus,
  getGallery,
  getGenerateProgress,
  listDiffusionLoras,
  setGalleryImageFlags,
  getDiffusionDownloadPlan,
  withSettledVramBudget,
  VramBudgetSaveError,
  loadDiffusionModel,
  moveDiffusionQueueJob,
  type ImageQueueJob,
  unloadDiffusionModel,
} from "./api";
import { GenerationQueuePanel } from "./generation-queue-panel";
import { useImageDownloadConsent } from "./image-download-consent";
import { collectGalleryWindow } from "./lib/gallery-window";
import { promptBoundaryIds } from "./lib/prompt-boundaries";
import { createFinishedImageWatch, createGalleryIdleRefresh } from "./lib/gallery-idle-refresh";
import { pickReleased, queueBusy, queuedJobs, runningJob } from "./lib/generation-queue";
import { useImageQueue } from "./use-image-queue";
import {
  shouldContinueGenerating,
  shouldReportGenerateError,
  stopButtonLabel,
} from "./lib/generation-stop";
import { drawInfoStamp, infoStampText } from "./lib/info-stamp";
import { lastSeedOf, reusableSeed } from "./lib/seed-controls";
import { PasteParametersDialog } from "./paste-parameters-dialog";
import {
  INPAINT_PADDING_DEFAULT,
  INPAINT_PADDING_MAX,
  type InpaintMaskRequestFields,
  inpaintMaskRequestFields,
  MASK_BLUR_DEFAULT,
  MASK_BLUR_MAX,
  inpaintOptionsNotApplied,
  restoredInpaintMaskOptions,
} from "./lib/inpaint-options";
import {
  copyPngTextChunks,
  type ImportedRecipe,
  importedRecipe,
  importNotApplied,
  literalPromptNotApplied,
  variationApplies,
  textualInversionLabel,
  isGenerationParametersPaste,
  loraTagNames,
  matchLoraTagsForImport,
  MAX_LORAS,
  lorasOverLimit,
  newerRecipeSchema,
  pastedParameters,
  pngRecipe,
  readEmbeddedRecipe,
  recipeSettings,
  unknownRecipeKeys,
  withJpegExif,
  withWebpExif,
} from "./lib/image-metadata";
import { useLibrarySettingsStore } from "@/features/library/settings-store";
import {
  ALLOW_OVERSIZED_HINT,
  ALLOW_OVERSIZED_LABEL,
  allowOversizedField,
  GENERATE_ANYWAY_LABEL,
  MEMORY_REFUSAL_TITLE,
  shouldOfferGenerateAnyway,
  shouldRunQueuedOversizedRetry,
} from "./lib/memory-refusal";
import { LORA_RELOAD_ACTION, LORA_RELOAD_TITLE, LoraReloadRefusalError, isLoraEngineRefusal, loraReloadReason, waitingLorasNote } from "./lib/lora-reload";
import { loraPresetRecipe, pickRecipe, type StepRecipe } from "./lib/lora-preset";
import { generateGate, pickReleasedWhileNewest } from "./lib/generate-gate";
import { controlnetFitNote } from "./lib/controlnet-note";
import { HELD_BY_OTHER_ACCOUNT_NOTICE, heldByOtherAccount, ownDiffusionStatus } from "./lib/resident-owner";
import {
  JSON_CAPTION_GUIDE_URL,
  JSON_CAPTION_HINT,
  JSON_CAPTION_INVALID_HINT,
  JSON_CAPTION_UNFILLED_HINT,
  jsonCaptionNote,
  jsonCaptionTemplate,
} from "./lib/json-caption";
import {
  AUTOMATIC_SCHEDULE,
  DEFAULT_SAMPLER,
  normalizeSamplerChoice,
  readSamplerChoices,
  type SamplerChoice,
  samplerRecipeLabel,
  samplerRequestFields,
  SAMPLER_LABELS,
  SCHEDULE_LABELS,
  withSamplerChoice,
} from "./lib/sampler-choice";
import {
  EMPTY_SHIFT,
  shiftFromRecipe,
  shiftNotApplied,
  shiftRequestFields,
  splitInstalledEmbeddings,
  type ShiftValue,
  withEmbeddingTrigger,
} from "./lib/shift-choice";
import { listDiffusionEmbeddings } from "./embeddings-api";
import { addGalleryImageToProject, listDiffusionControlNets, moveGalleryImage } from "./images-page-api";
import { EmbeddingsField, FastCfgField, ShiftField } from "./shift-embeddings-controls";
import {
  FAST_CFG_STORAGE_KEY,
  fastCfgAvailable,
  fastCfgEndFromRecipe,
  fastCfgLabel,
  fastCfgNotApplied,
  fastCfgRequestFields,
} from "./lib/fast-cfg";
import { HiresControls, UpscaleModelField } from "./hires-controls";
import {
  HIRES_OFF,
  HIRES_UPSCALER_LABELS,
  hiresBaseSize,
  hiresEngagesNegative,
  hiresFromRecipe,
  hiresRecordUsedNegative,
  hiresNotApplied,
  hiresRequest,
  hiresSummary,
  hiresVisible,
  resolveRestoredHires,
  upscaleModelRequest,
  type HiresChoice,
} from "./lib/hires-choice";
import {
  enhancePromptRequestField,
  enhanceRestoreFor,
  enhancementNotice,
  hasEnhancedPrompt,
  ENHANCE_UNSUPPORTED_FAMILY,
  overrideAfterFamilyChange,
  promptUpsamplerCapability,
  readEnhanceChoices,
  resolveEnhancePrompt,
  upsamplerVariantFor,
  withEnhanceChoice,
} from "./lib/prompt-enhance";
import { EnhancedPromptRecipeRow, EnhancePromptControls } from "./prompt-enhance-panel";
import { recipeTimeLabel } from "./lib/recipe-time";
import {
  LORA_FUSE_CONTROL_HINT,
  LORA_FUSE_CONTROL_LABEL,
  LORA_FUSE_OPTIONS,
  loraFuseLabel,
  loraFuseSelection,
  type LoraFuseChoice,
} from "./lib/lora-fuse";
import { MULTI_GPU_BATCH_NOTE, multiGpuPlacementRow } from "@/lib/multi-gpu-placement";
import {
  ENGINE_HINT,
  ENGINE_HINT_CPU_ONLY,
  engineOptionsFor,
  hostEngineChoice,
  type EngineChoice,
  engineModelKey,
  engineRequestField,
  engineSelectVisible,
  loadedEngineChoice,
  loraUnavailableNote,
  nativeLoadAdvanced,
  nativeReloadTarget,
  offersCompiledLoraReload,
  offersNativeLoraReload,
  reapplyChangesEngine,
  reapplyTarget,
  readEngineChoices,
  reloadSource,
  residentReloadTarget,
  rememberLoadedEngine,
  sendsEngine,
  withEngineChoice,
} from "./lib/engine-choice";
import {
  canVaryImage,
  DEFAULT_SD_CONTROLS,
  FALLBACK_VARY_STRENGTH,
  parseVariationSeed,
  randomVariationSeed,
  sdControlsFromRecipe,
  sdControlsNotRestored,
  sdControlsRecipeRows,
  sdControlsRequestFields,
  type SdControlsChoice,
  varyBlockedReason,
} from "./lib/sd-controls";
import { useNavigate, useSearch } from "@tanstack/react-router";
import { confirmLinkedModel, modelLinkedFromOutside } from "@/lib/linked-model-arrival";
import { useStagedDownload, type StagedDownloadEntry } from "@/features/hub/download-manager";
import { DiffusionTrainPanel } from "./train/diffusion-train-panel";
import {
  TrainBaseSelector,
  type TrainFamilyOption,
} from "./train/train-base-selector";
import { ExpandArrowsIcon } from "@/lib/expand-icons";

function withEngagedFamily(
  { repoId, kind, filename, textEncoderFiles, vaeFile }: RememberedImageModel,
  status: Pick<DiffusionStatus, "resolved">,
): RememberedImageModel {
  const family = explicitFamily(resolvedFamilyOverrideSelection(status.resolved?.family_override));
  return {
    repoId,
    kind,
    ...(filename ? { filename } : {}),
    ...(family ? { familyOverride: family } : {}),
    ...(textEncoderFiles?.length ? { textEncoderFiles } : {}),
    ...(vaeFile ? { vaeFile } : {}),
  };
}

function sendsTransformerQuant(kind: string | null | undefined, repoId: string): boolean {
  return (
    isDenseQuantKind(kind) &&
    curatedArtifactTakesDenseQuant(repoId, currentMediaCatalog().image) !== false
  );
}

function useImageModels(
  host: HostClass,
  denseQuantSchemes: readonly string[],
): ModelOption[] {
  const catalog = useImageCatalog();
  return useMemo(
    () => catalogToModelOptions(catalog, host, denseQuantSchemes),
    [catalog, host, denseQuantSchemes],
  );
}

// Images each conditioned workflow consumed, for the restore toast; keys are backend workflow ids.
// workflow strings; txt2img is absent because it restores completely.
// Own keys only: an imported id like "constructor" must not read Object.prototype.
const labelOf = (labels: Record<string, string>, id: string) =>
  Object.hasOwn(labels, id) ? labels[id] : id;

// Identifies a loaded model for the once-per-model Only masked notice.
const onlyMaskedKeyOf = (s: DiffusionStatus): string => `${s.repo_id ?? ""}|${s.family ?? ""}`;
// The load an import started under: model plus the engine and build, so a reload of the same repo on
// another engine or quant counts as a change. Status carries no per-load id; an identical reload leaves
// the same LoRA catalog, so its matches stay valid.
const loadedModelKey = (s: DiffusionStatus | null): string | null =>
  s?.loaded
    ? JSON.stringify([
        s.repo_id,
        s.base_repo,
        s.family,
        s.engine,
        s.gguf_filename,
        s.dtype,
        s.transformer_quant,
        s.text_encoder_quant,
      ])
    : null;

const CONDITIONED_WORKFLOW_INPUTS: Record<string, string> = {
  img2img: "the source image",
  inpaint: "the source image and mask",
  outpaint: "the source image",
  upscale: "the source image",
  edit: "the source image",
  reference: "the source and reference images",
  controlnet: "the control image",
};

// Friendly labels for ControlNet control types; unknown types fall back to a capitalized "(map)" label.
const CONTROL_TYPE_LABELS: Record<string, string> = {
  passthrough: "Passthrough (already a map)",
  canny: "Canny (trace edges)",
  depth: "Depth (map)",
  pose: "Pose (map)",
};

// The number box accepts higher typed values on purpose.
const RUNS_SLIDER_MAX = 128;
const DIM_OPTIONS = [
  256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1152, 1280,
  1408, 1536, 1664, 1792, 1920, 2048, 2304, 2560, 2752,
];

const MAX_OUTPUT_DEFAULT = DEFAULT_SIZE_LIMITS.maxSide;

function dimOptions(limits: SizeLimits): number[] {
  return DIM_OPTIONS.filter((n) => n <= limits.maxSide && n % limits.multiple === 0);
}


// The blob budget never evicts a visible image; object URLs are revoked only on delete.
const IMAGE_BLOB_BUDGET_BYTES = 192 * 1024 * 1024;

const galleryCache: {
  images: GalleryImage[];
  hasMore: boolean;
  selectedId: string | null;
  quant: string | null;
  srcById: BlobUrlCache;
  inflight: Set<string>;
  thumbById: BlobUrlCache;
  thumbInflight: Set<string>;
  deleted: Set<string>;
} = {
  images: [],
  hasMore: false,
  selectedId: null,
  quant: null,
  srcById: new BlobUrlCache(IMAGE_BLOB_BUDGET_BYTES),
  inflight: new Set(),
  thumbById: new BlobUrlCache(32 * 1024 * 1024),
  thumbInflight: new Set(),
  deleted: new Set(),
};

const PAGE_SIZE = 50;
// More would bury the wall under one big batch.
const MAX_PENDING_TILES = 8;
// Enough to finish a draft at full size without moving what is in it.
const DRAFT_DETAIL = 0.35;

const RESYNC_MAX_ATTEMPTS = 3;

type ImageExportFormat = "png" | "jpeg" | "webp";

function exportFilename(image: GalleryImage, format: ImageExportFormat = "png"): string {
  const d = new Date(image.created_at * 1000);
  const p = (n: number) => String(n).padStart(2, "0");
  const stamp =
    `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}` +
    `-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
  const suffix = image.batch_index > 0 ? `_${image.batch_index}` : "";
  const ext = format === "jpeg" ? "jpg" : format;
  return `Unsloth_${stamp}_${image.seed}${suffix}.${ext}`;
}

// Re-encoded client-side (JPEG flattened onto white), with the info stamp when it is on. Every
// format carries the stored recipe: PNG keeps its text chunks, JPEG / WebP get it as EXIF.
async function encodeExport(
  src: string,
  original: Uint8Array,
  image: GalleryImage,
  format: ImageExportFormat,
  stamp: boolean,
): Promise<Blob> {
  const el = new Image();
  el.decoding = "async";
  el.src = src;
  await el.decode();
  const canvas = document.createElement("canvas");
  canvas.width = el.naturalWidth;
  canvas.height = el.naturalHeight;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("canvas 2d context unavailable");
  }
  if (format === "jpeg") {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  ctx.drawImage(el, 0, 0);
  if (stamp) {
    drawInfoStamp(ctx, canvas.width, canvas.height, infoStampText(image));
  }
  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob(resolve, `image/${format}`, 0.95),
  );
  if (!blob) {
    throw new Error(`could not encode ${format}`);
  }
  if (blob.type !== `image/${format}`) {
    // WebKit can silently return PNG bytes when an encoder is unavailable.
    throw new Error(`${format} encoding is unavailable`);
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const recipe = pngRecipe(original);
  const out =
    format === "png"
      ? copyPngTextChunks(original, bytes)
      : format === "jpeg"
        ? withJpegExif(bytes, recipe)
        : withWebpExif(bytes, recipe, canvas.width, canvas.height);
  return new Blob([out], { type: `image/${format}` });
}

async function downloadImage(
  image: GalleryImage,
  format: ImageExportFormat = "png",
  src?: string,
) {
  const stamp = useLibrarySettingsStore.getState().imageInfoStamp;
  let ownedUrl: string | null = null;
  try {
    let output: Blob;
    let outputFormat = format;
    if (format === "png" && !stamp) {
      // The stored bytes verbatim. WebKit can display the cached object URL but fail to fetch it
      // again, so the native save re-fetches the authenticated original.
      if (src && !isTauri) {
        const filename = exportFilename(image, "png");
        await downloadUrl(src, filename);
        return;
      }
      output = await fetchGalleryBlob(image.url);
    } else {
      const original = await fetchGalleryBlob(image.url);
      const source = src ?? (ownedUrl = URL.createObjectURL(original));
      try {
        output = await encodeExport(
          source,
          new Uint8Array(await original.arrayBuffer()),
          image,
          format,
          stamp,
        );
      } catch {
        outputFormat = "png";
        output = original;
      }
    }
    const filename = exportFilename(image, outputFormat);
    const savedFileName = await downloadFile(output, filename, output.type || "image/png");
    if (savedFileName !== undefined) {
      toast.success("Image saved", { description: savedFileName });
    }
  } catch (error) {
    if (isDownloadCancelled(error)) {
      return;
    }
    toast.error("Could not save image", {
      description: error instanceof Error ? error.message : undefined,
    });
  } finally {
    if (ownedUrl) {
      URL.revokeObjectURL(ownedUrl);
    }
  }
}

function formatTimestamp(epochSeconds: number): string {
  return new Date(epochSeconds * 1000).toLocaleString();
}

function genStepLabel(p: DiffusionGenerateProgress): string {
  if (p.phase === "waiting") return p.message ?? "Waiting…";
  return generatePhaseLabel({ ...p, total: p.total_steps }, { formatEta });
}

/** Short enough for a tile: the step and what is left, else the phase. */
function wallStepLabel(p: DiffusionGenerateProgress): string {
  if ((p.phase ?? "denoise") !== "denoise" || p.total_steps <= 0) return genStepLabel(p);
  const left = p.eta_seconds ? ` · ${formatEta(p.eta_seconds)}` : "";
  return `Step ${Math.min(p.step, p.total_steps)} of ${p.total_steps}${left}`;
}

const SETTLE_POLL_MS = 1000;
const SETTLE_MAX_MS = 6 * 60 * 60 * 1000; // a native-CPU batch can run for hours
const SETTLE_MAX_FAILS = 5;

/** Idle progress alone is ambiguous: success needs progress seen active or a new gallery record. */
async function settleLostGeneration(
  isCurrent: () => boolean,
  baseline: NewRecordProbeBaseline,
  sawActive: boolean,
): Promise<void> {
  const start = Date.now();
  let fails = 0;
  while (Date.now() - start < SETTLE_MAX_MS) {
    await new Promise((r) => setTimeout(r, SETTLE_POLL_MS));
    if (!isCurrent()) return;
    let idle = false;
    try {
      const p = await getGenerateProgress();
      fails = 0;
      if (p.active) sawActive = true;
      else idle = true;
    } catch {
      fails += 1;
      if (fails >= SETTLE_MAX_FAILS) throw new Error("Lost connection to the image server.");
    }
    if (!idle) continue;
    if (sawActive) return;
    try {
      const sawNew = await hasUnknownRecord(
        baseline,
        async (offset) => {
          const p = await getGallery(offset, PAGE_SIZE);
          return { items: p.images, hasMore: p.has_more };
        },
        PAGE_SIZE,
      );
      if (sawNew) return;
    } catch {
      fails += 1;
      if (fails >= SETTLE_MAX_FAILS) throw new Error("Lost connection to the image server.");
      continue;
    }
    throw new Error("The image generation request did not reach the server.");
  }
  throw new Error("Timed out waiting for the image generation to finish.");
}

const LOAD_TOAST_CLASSNAMES = {
  toast: "chat-model-load-toast items-center gap-2.5",
  content: "gap-0.5 flex-1 min-w-0",
  title: "leading-5",
  description: "mt-0 w-full",
} as const;

function loadStatus(p: DiffusionLoadProgress) {
  if (p.phase === "saving_chat_context") {
    return {
      title: "Saving chat context…",
      brief: "Saving chat context",
      message: "Saving the chat model's context so it can resume after this load.",
      progressPercent: null,
      progressLabel: null,
    };
  }
  // "Downloading" only when bytes actually remain: a cached model must not claim a download.
  const downloading = p.bytes_total > 0 && p.bytes_downloaded < p.bytes_total * 0.999;
  const hasTotal = p.bytes_total > 0;
  return {
    title: downloading
      ? "Downloading model requirements…"
      : p.phase === "finalizing"
        ? "Loading to GPU…"
        : "Starting model…",
    brief: downloading ? "Downloading" : p.phase === "finalizing" ? "Loading to GPU" : "Starting",
    message: downloading
      ? "Downloading the files required to load this model."
      : "Loading the model.",
    progressPercent: hasTotal ? p.fraction * 100 : null,
    progressLabel: hasTotal
      ? `${formatBytes(p.bytes_downloaded)} of ${formatBytes(p.bytes_total)}`
      : p.bytes_downloaded > 0
        ? `${formatBytes(p.bytes_downloaded)} downloaded`
        : null,
  };
}

function LoadInlineStatus({ p }: { p: DiffusionLoadProgress }) {
  const s = loadStatus(p);
  return (
    <ModelLoadCompactStatus
      label={s.brief}
      title={[s.title, s.message, s.progressLabel].filter(Boolean).join(" ")}
      progressPercent={s.progressPercent}
    />
  );
}

// `onCancel` is the only control that reaches a first load in flight.
function loadToastArgs(p: DiffusionLoadProgress, onCancel: () => void) {
  return {
    description: <ModelLoadDescription {...loadStatus(p)} />,
    duration: Infinity,
    closeButton: true,
    cancel: { label: "Cancel", onClick: onCancel },
    classNames: LOAD_TOAST_CLASSNAMES,
  };
}

const NO_SAMPLERS: DiffusionSamplerOption[] = [];
const IMAGE_CONNECTION_TYPES = new Set(["custom", "vllm", "llama_cpp", "lemonade", "ollama"]);
const BATCH_SLIDER_MAX = 32;
const DESCRIBE_IMAGE_SIDE = 1024;
// Merges LoRA adapters into its weights at load, so a selection change is always a reload.
const H3_IMAGE_FAMILY = "minimax-h3-image";

const IDLE_PROGRESS: DiffusionLoadProgress = {
  phase: null,
  bytes_downloaded: 0,
  bytes_total: 0,
  fraction: 0,
  error: null,
};

// What the load toast shows while the backend saves the chat model's context ahead of this load.
const SAVING_PROGRESS: DiffusionLoadProgress = { ...IDLE_PROGRESS, phase: "saving_chat_context" };


// The request one Generate run sends: a compare cell's own, else the form's.
function compareRequest(
  run: CompareRun | null,
  i: number,
  baseSeed: number,
  body: DiffusionGenerateRequest,
): DiffusionGenerateRequest {
  return run ? run.request(i, body, baseSeed) : body;
}

// One row: label, track, value. The Images sliders are Chat ParamSlider, so both pages share one
// control.
function SliderField({
  label,
  hint,
  value,
  min,
  max,
  step,
  onChange,
  initial,
  disabled,
}: {
  label: string;
  hint?: ReactNode;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  /** The model's own value: a reset button shows while `value` differs. */
  initial?: number;
  disabled?: boolean;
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
      labelAction={
        initial !== undefined &&
        value !== initial && <ResetValue label={label} value={initial} onReset={() => onChange(initial)} />
      }
      disabled={disabled}
    />
  );
}

// Matches the field-label style used across Unsloth.

function Field({
  label,
  hint,
  action,
  className,
  children,
}: {
  label: string;
  hint?: ReactNode;
  action?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={cn("flex flex-col gap-1.5", className)}>
      <div className="flex items-center gap-1">
        <label className="text-xs font-medium text-muted-foreground">{label}</label>
        {hint && <InfoHint>{hint}</InfoHint>}
        {action && <span className="ml-auto">{action}</span>}
      </div>
      {children}
    </div>
  );
}

function ResolvedBadge({
  status,
  controlKey,
}: {
  status: DiffusionStatus | null;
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

const COMPONENT_FILES_HINT =
  "Optional. Use separate ComfyUI text encoder / VAE .safetensors files instead of downloading the base model's. Absolute path, or relative to the model folder (e.g. ../text_encoders/clip_l.safetensors). Only for single-file or GGUF transformers.";

function AdvancedTextField({
  label,
  hint,
  placeholder,
  value,
  onValueChange,
  multiline = false,
}: {
  label: string;
  hint?: ReactNode;
  placeholder?: string;
  value: string;
  onValueChange: (v: string) => void;
  multiline?: boolean;
}) {
  return (
    <div className="flex flex-col gap-1">
      <span className="flex shrink-0 items-center gap-1 whitespace-nowrap text-xs font-medium text-muted-foreground">
        {label}
        {hint && <InfoHint>{hint}</InfoHint>}
      </span>
      {multiline ? (
        // One line at the selects' 36px that grows with each file. No resize grip or inner scrollbar: WebKit paints
        // both square over the 18px corners.
        <Textarea
          aria-label={label}
          rows={1}
          spellCheck={false}
          placeholder={placeholder}
          value={value}
          onChange={(e) => onValueChange(e.target.value)}
          className="min-h-9 overflow-hidden rounded-[18px] py-[calc((var(--spacing)*9-2px-1lh)/2)] font-mono text-xs leading-5"
        />
      ) : (
        <Input
          aria-label={label}
          spellCheck={false}
          placeholder={placeholder}
          value={value}
          onChange={(e) => onValueChange(e.target.value)}
          className="h-9 font-mono text-xs"
        />
      )}
    </div>
  );
}

function AdvancedSelect({
  label,
  hint,
  badge,
  desc,
  value,
  onValueChange,
  options,
}: {
  label: string;
  hint?: ReactNode;
  badge?: ReactNode;
  desc?: string;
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
          <SelectTrigger aria-label={label} className="h-8 w-[calc(160px*var(--ui-space-scale,1))] max-sm:w-[min(calc(160px*var(--ui-space-scale,1)),50vw)] text-xs">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {options.map(([v, l, disabledReason]) => (
              <SelectItem key={v} value={v} className="text-xs" disabled={!!disabledReason}>
                {disabledReason ? (
                  // Disabled items take no pointer events, so the reason is shown inline rather than as a tooltip.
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
      {desc && <p className="text-ui-11 leading-snug text-muted-foreground/70">{desc}</p>}
    </div>
  );
}

function useSourceCompare(id: string | null) {
  const [shown, setShown] = useState<{ id: string; url: string } | null>(null);
  const [comparing, setComparing] = useState(false);
  const wanted = useRef<string | null>(null);
  useEffect(() => {
    setComparing(false);
    return () => {
      wanted.current = null;
      setShown((prev) => {
        if (prev) URL.revokeObjectURL(prev.url);
        return null;
      });
    };
  }, [id]);
  const toggle = () => {
    if (!id) return;
    setComparing((on) => !on);
    if (wanted.current === id) return;
    wanted.current = id;
    fetchGalleryObjectUrl(imageSourceUrl(id, "init"))
      .then(({ url }) => {
        if (wanted.current === id) setShown({ id, url });
        else URL.revokeObjectURL(url);
      })
      .catch(() => {
        if (wanted.current !== id) return;
        wanted.current = null;
        setComparing(false);
        toast.info("The source image is no longer kept");
      });
  };
  return { before: shown?.id === id ? shown?.url : undefined, comparing, toggle };
}

function PaintPreview({
  image,
  layer,
  mode,
  painting,
  onOpen,
}: {
  image: string;
  layer: string | null;
  mode: LocalizedEditMode;
  painting: boolean;
  onOpen: () => void;
}) {
  const mask = layer && mode !== "annotate" ? `url("${layer}") center / 100% 100% luminance` : undefined;
  return (
    <button
      type="button"
      data-testid="images-paint-preview"
      onClick={onOpen}
      className="group flex w-full items-center gap-3 rounded-lg border border-border bg-muted/30 p-2 text-left outline-none transition-colors hover:bg-muted/60 focus-visible:ring-2 focus-visible:ring-ring"
    >
      <span className="relative block shrink-0 overflow-hidden rounded-md">
        <img src={image} alt="" className="block max-h-20 max-w-28 object-contain" draggable={false} />
        {layer && mode === "annotate" && <img src={layer} alt="" className="absolute inset-0 size-full" />}
        {mask && (
          <span
            className={cn("absolute inset-0", mode === "paint" ? "bg-white" : "bg-[rgb(244_114_114_/_0.6)]")}
            style={{ mask }}
          />
        )}
      </span>
      <span className="min-w-0 text-xs text-muted-foreground">
        {painting
          ? layer
            ? "Painting on the large image"
            : "Paint on the large image to pick the area"
          : layer
            ? "Click to change what is painted"
            : "Click to paint the area"}
      </span>
    </button>
  );
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

type ExtendSides = { left: boolean; right: boolean; top: boolean; bottom: boolean };

function scaleToCanvas(source: CanvasImageSource, w: number, h: number): HTMLCanvasElement {
  const dst = document.createElement("canvas");
  dst.width = w;
  dst.height = h;
  const dctx = dst.getContext("2d");
  if (!dctx) throw new Error("Could not scale the extended canvas");
  dctx.drawImage(source, 0, 0, w, h);
  return dst;
}

async function buildOutpaint(
  src: string,
  sides: ExtendSides,
  pct: number,
): Promise<{ image: string; mask: string }> {
  const source = await loadImage(src);
  // Scale the source first: growing all sides 100% is 9x area, and oversized canvases no-op drawImage.
  const MAX_SIDE = 4096;
  const grow = (a: boolean, b: boolean) => 1 + (a ? pct / 100 : 0) + (b ? pct / 100 : 0);
  const fit = Math.min(
    1,
    MAX_SIDE /
      Math.max(
        source.naturalWidth * grow(sides.left, sides.right),
        source.naturalHeight * grow(sides.top, sides.bottom),
      ),
  );
  const w = fit < 1 ? Math.max(1, Math.floor(source.naturalWidth * fit)) : source.naturalWidth;
  const h = fit < 1 ? Math.max(1, Math.floor(source.naturalHeight * fit)) : source.naturalHeight;
  const img: CanvasImageSource = fit < 1 ? scaleToCanvas(source, w, h) : source;
  const px = Math.round((pct / 100) * w);
  const py = Math.round((pct / 100) * h);
  const l = sides.left ? px : 0;
  const r = sides.right ? px : 0;
  const t = sides.top ? py : 0;
  const b = sides.bottom ? py : 0;
  const nw = w + l + r;
  const nh = h + t + b;

  const ic = document.createElement("canvas");
  ic.width = nw;
  ic.height = nh;
  const ictx = ic.getContext("2d");
  if (!ictx) throw new Error("Could not build the extended canvas");
  ictx.drawImage(img, l, t, w, h);
  if (l) ictx.drawImage(img, 0, 0, 1, h, 0, t, l, h);
  if (r) ictx.drawImage(img, w - 1, 0, 1, h, l + w, t, r, h);
  if (t) ictx.drawImage(img, 0, 0, w, 1, l, 0, w, t);
  if (b) ictx.drawImage(img, 0, h - 1, w, 1, l, t + h, w, b);
  if (l && t) ictx.drawImage(img, 0, 0, 1, 1, 0, 0, l, t);
  if (r && t) ictx.drawImage(img, w - 1, 0, 1, 1, l + w, 0, r, t);
  if (l && b) ictx.drawImage(img, 0, h - 1, 1, 1, 0, t + h, l, b);
  if (r && b) ictx.drawImage(img, w - 1, h - 1, 1, 1, l + w, t + h, r, b);

  const overlap = Math.round(Math.min(w, h) * 0.02);
  const ol = l ? overlap : 0;
  const or = r ? overlap : 0;
  const ot = t ? overlap : 0;
  const ob = b ? overlap : 0;
  const mc = document.createElement("canvas");
  mc.width = nw;
  mc.height = nh;
  const mctx = mc.getContext("2d");
  if (!mctx) throw new Error("Could not build the extend mask");
  mctx.fillStyle = "#ffffff";
  mctx.fillRect(0, 0, nw, nh);
  mctx.fillStyle = "#000000";
  mctx.fillRect(l + ol, t + ot, w - ol - or, h - ot - ob);

  // Per-side rounding can overshoot the backend's 4096px limit.
  const longest = Math.max(nw, nh);
  if (longest > MAX_SIDE) {
    const scale = MAX_SIDE / longest;
    const sw = Math.max(1, Math.round(nw * scale));
    const sh = Math.max(1, Math.round(nh * scale));
    return {
      image: scaleToCanvas(ic, sw, sh).toDataURL("image/png"),
      mask: scaleToCanvas(mc, sw, sh).toDataURL("image/png"),
    };
  }

  return { image: ic.toDataURL("image/png"), mask: mc.toDataURL("image/png") };
}

function RecipeRow({
  label,
  value,
  wrap,
  mono,
  title,
}: {
  label: string;
  value: string;
  wrap?: boolean;
  mono?: boolean;
  title?: string;
}) {
  return (
    <div className={cn("grid grid-cols-[72px_1fr] gap-2", wrap ? "items-start" : "items-center")}>
      <span className="text-muted-foreground">{label}</span>
      <span
        title={title}
        className={cn(
          "min-w-0 text-foreground",
          wrap ? "whitespace-pre-wrap break-words" : "truncate",
          mono && "font-mono",
        )}
      >
        {value}
      </span>
    </div>
  );
}

function RecipePopover({
  image,
  onRestore,
  active,
}: {
  image: GalleryImage;
  onRestore: (image: GalleryImage, exactCaption?: boolean) => void;
  active: boolean;
}) {
  // PopoverContent portals to body, so the inert page wrapper cannot contain it.
  const [open, setOpen] = useState(false);
  const recipePlacement =
    image.offload_policy === "group" ? denoiserPlacement(image.denoiser_offload) : null;
  useEffect(() => {
    if (!active) setOpen(false);
  }, [active]);
  const viaConnection = isCloudRun(image);
  // Restoring an edit opens the painter over the button this hangs from.
  const restore = (exactCaption?: boolean) => {
    setOpen(false);
    onRestore(image, exactCaption);
  };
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
          <p className="text-ui-11 text-muted-foreground">{formatTimestamp(image.created_at)}</p>
        </div>
        <div className="flex min-h-0 flex-col gap-2 overflow-y-auto overscroll-contain px-4 py-3 text-xs">
          <RecipeRow label="Prompt" value={image.prompt} wrap />
          {hasEnhancedPrompt(image) ? (
            <EnhancedPromptRecipeRow caption={(image.enhanced_prompt ?? "").trim()} />
          ) : null}
          {image.negative_prompt ? (
            <RecipeRow label="Negative" value={image.negative_prompt} wrap />
          ) : null}
          {image.model ? <RecipeRow label="Model" value={image.model} /> : null}
          {image.gguf_filename ? <RecipeRow label="File" value={image.gguf_filename} mono /> : null}
          {image.transformer_quant ? (
            <RecipeRow label="Transformer" value={image.transformer_quant} />
          ) : null}
          {image.text_encoder_quant ? (
            <RecipeRow label="TE quant" value={image.text_encoder_quant} />
          ) : null}
          {image.memory_mode ||
          (image.offload_policy && image.offload_policy !== "none") ? (
            <RecipeRow
              label="Memory"
              value={memoryRecipeValue(image.memory_mode, image.offload_policy)}
            />
          ) : null}
          {recipePlacement ? (
            <RecipeRow
              label="Placement"
              value={recipePlacement.label}
              title={recipePlacement.detail}
            />
          ) : null}
          {image.speed_mode ? (
            <RecipeRow
              label="Speed"
              value={formatResolvedValue("speed_mode", image.speed_mode)}
            />
          ) : null}
          {image.attention_backend ? (
            <RecipeRow
              label="Attention"
              value={formatResolvedValue("attention_backend", image.attention_backend)}
            />
          ) : null}
          {image.transformer_cache ? (
            <RecipeRow
              label="Step cache"
              value={formatResolvedValue("transformer_cache", image.transformer_cache)}
            />
          ) : null}
          {image.cpu_offload ? (
            <RecipeRow label="CPU offload" value={formatResolvedValue("cpu_offload", true)} />
          ) : null}
          {image.baked_loras?.length ? (
            <RecipeRow label="Baked" value={image.baked_loras.join(", ")} wrap />
          ) : null}
          {image.loras?.length ? (
            <RecipeRow label="LoRAs" value={image.loras.join(", ")} wrap />
          ) : null}
          {image.controlnet ? <RecipeRow label="ControlNet" value={image.controlnet} wrap /> : null}
          <RecipeRow label="Workflow" value={recipeWorkflowLabel(image.workflow)} />
          {image.strength != null &&
          (image.workflow === "img2img" ||
            image.workflow === "edit" ||
            image.workflow === "inpaint" ||
            image.workflow === "upscale") ? (
            <RecipeRow label="Strength" value={String(image.strength)} />
          ) : null}
          {image.upscale != null && image.workflow === "upscale" ? (
            <RecipeRow label="Upscale" value={`${image.upscale}×`} />
          ) : null}
          {image.upscale_model && image.workflow === "upscale" ? (
            <RecipeRow label="Upscaler" value={HIRES_UPSCALER_LABELS[image.upscale_model] ?? image.upscale_model.replace(/^local:/, "")} />
          ) : null}
          {image.hires_scale != null ? (
            <RecipeRow label="Hires fix" value={hiresSummary(hiresFromRecipe(image))} wrap />
          ) : null}
          {image.reference_image_count != null &&
          (image.workflow === "reference" || image.workflow === "edit") ? (
            <RecipeRow label="References" value={String(image.reference_image_count)} />
          ) : null}
          {typeof image.snapback === "boolean" ? (
            <RecipeRow label="Unchanged" value={image.snapback ? "Kept from the source" : "Could not be restored"} />
          ) : null}
          {Object.entries(image.connection_options ?? {}).map(([field, value]) => (
            <RecipeRow
              key={field}
              label={field.charAt(0).toUpperCase() + field.slice(1)}
              value={choiceOptionLabel(value)}
            />
          ))}
          {image.localized_edit ? (
            <RecipeRow
              label="Edit mode"
              value={image.localized_edit.charAt(0).toUpperCase() + image.localized_edit.slice(1)}
            />
          ) : null}
          {image.provider_name ? <RecipeRow label="Computer" value={image.provider_name} /> : null}
          <RecipeRow label="Size" value={`${image.width} × ${image.height}`} />
          {image.generation_seconds != null ? (
            <RecipeRow
              label="Time"
              value={recipeTimeLabel(image)}
              wrap={!!image.warmup_render}
              title={
                image.warmup_render
                  ? "First render after the model loaded: this time includes one-time warm-up (torch.compile, kernel tuning and CUDA graph capture when enabled). Later renders show the steady-state time."
                  : "Elapsed time until images are ready to save; may include waiting and processing"
              }
            />
          ) : null}
          {!viaConnection && <RecipeRow label="Steps" value={String(image.steps)} />}
          {!viaConnection && <RecipeRow label="Guidance" value={String(image.guidance)} />}
          {fastCfgLabel(image.cfg_interval_end) ? (
            <RecipeRow label="Fast CFG" value={fastCfgLabel(image.cfg_interval_end) ?? ""} />
          ) : null}
          {samplerRecipeLabel(image.sampler, image.schedule_type) ? (
            <RecipeRow
              label="Sampler"
              value={samplerRecipeLabel(image.sampler, image.schedule_type) ?? ""}
            />
          ) : null}
          {sdControlsRecipeRows(image).map(([label, value]) => (
            <RecipeRow key={label} label={label} value={value} />
          ))}
          {!viaConnection && <RecipeRow label="Seed" value={String(image.seed)} mono />}
          {detailerSummary(detailerRecordOf(image.detailer)) ? (
            <RecipeRow label="Detailer" value={detailerSummary(detailerRecordOf(image.detailer)) ?? ""} />
          ) : null}
        </div>
        <div className="shrink-0 border-t border-border/60 px-3 py-2.5">
          <Button size="sm" className="w-full gap-1.5" onClick={() => restore()}>
            <HugeiconsIcon icon={UndoIcon} className="size-4" />
            Restore these settings
          </Button>
          {/* The caption that actually ran, with Enhance prompt off, so the run reproduces without the upsampler. */}
          {image.prompt_enhancement === "applied" && hasEnhancedPrompt(image) ? (
            <Button
              size="sm"
              variant="ghost"
              className="mt-1 w-full gap-1.5"
              onClick={() => restore(true)}
            >
              Restore with the enhanced prompt
            </Button>
          ) : null}
        </div>
      </PopoverContent>
    </Popover>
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

/** What the LOADED model runs, from status; the Advanced selects show what was asked for. */
function LoadedBuildSummary({ status }: { status: DiffusionStatus | null }) {
  if (!status?.loaded) return null;
  const offload = status.offload_policy ?? "none";
  const placement = offload === "group" ? denoiserPlacement(status.denoiser_offload) : null;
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
            // No runtime TE quant engaged, which on the native engine is not the same as bf16.
            : denseTextEncoderBuildLabel(status)
        }
        badge={<ResolvedBadge status={status} controlKey="text_encoder_quant" />}
      />
      {status.component_files && Object.keys(status.component_files).length > 0 ? (
        <BuildRow
          label="Text encoder / VAE files"
          value={Object.entries(status.component_files)
            .map(([component, file]) => `${component}: ${file}`)
            .join(", ")}
        />
      ) : null}
      <BuildRow
        label="Memory"
        value={
          offload === "none"
            ? `${status.memory_mode ?? "auto"} · resident`
            : `${status.memory_mode ?? "auto"} · ${offload} offload`
        }
      />
      {placement ? (
        <BuildRow
          label="Placement"
          value={placement.label}
          badge={<InfoHint>{placement.detail}</InfoHint>}
        />
      ) : null}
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
            // sd.cpp reports no attention backend, so "Native SDPA" would be wrong there.
            :
              isNativeEngineStatus(status)
              ? "sd.cpp built-in"
              : "Native SDPA"
        }
      />
    </div>
  );
}

/** Report a failed load. A refused precision or a Model memory refusal is a long actionable
 *  sentence, so it becomes a toast description under a short title. Nothing is left half-loaded. */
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
  trackLoadFailureToast(modelErrorToast(text || fallback, { duration: LOAD_FAILURE_TOAST_DURATION }));
}

type Busy = "loading" | "unloading" | "generating" | null;
// baseRepo: only a reload of a resident model the page did not load sends one, to rebuild the same companions.
type ImageLoadOptions = { kind: "gguf" | "single_file" | "pipeline"; filename?: string; displayRepoId?: string; baseRepo?: string };
type LastLoad = { repoId: string } & ImageLoadOptions & Pick<RememberedImageModel, "textEncoderFiles" | "vaeFile"> & {
  fieldFiles?: ImageComponentFiles;
};

const UNTOUCHED_SETTINGS: { steps: number; guidance: number; width: number; height: number } = { ...DEFAULT_GEN, ...DEFAULT_RESOLUTION };

type PickRevert = {
  prev: string | null;
  steps: number;
  guidance: number;
  commitRecipeClaim?: () => void;
  releaseRecipeClaim?: () => void;
  // A field the user changed after the pick is theirs, not ours to put back.
  appliedSteps?: number;
  appliedGuidance?: number;
};

type LoadAdvanced = Pick<
  DiffusionLoadRequest,
  | "cpu_offload"
  | "speed_mode"
  | "transformer_quant"
  | "text_encoder_quant"
  | "require_cached_text_encoder"
  | "planned_te_bf16_auto"
  | "local_files_only"
  | "attention_backend"
  | "int8_attention"
  | "lora_fuse"
  | "memory_mode"
  | "transformer_cache"
  | "family_override"
  | "loras"
  | "gpu_ids"
  | "text_encoder_file"
  | "vae_file"
  | "engine"
  | "allow_oversized_load"
>;

function openImageLabel(t: ReturnType<typeof useT>, prompt: string): string {
  const text = shortPrompt(prompt);
  return text ? t("library.viewer.openImageNamed", { prompt: text }) : t("library.viewer.openImage");
}

/** Page callbacks a tile reads at event time, so new page closures never re-render it. */
interface StripTileActions {
  tileProps: ReturnType<typeof useStripReorder>["tileProps"];
  select: (id: string) => void;
  setMenuId: (id: string | null) => void;
  togglePin: (id: string, pinned: boolean) => void;
  archive: (id: string) => void;
  remove: (id: string) => void;
  download: (image: GalleryImage) => void;
  addToProject: (id: string, projectId: string) => Promise<{ already: boolean }>;
  toggleFavorite: (key: string) => void;
  editImage: (image: GalleryImage) => void;
  makeVideo: (image: GalleryImage) => void;
}

class StripTileActionsBox {
  private actions: StripTileActions | null = null;
  set(actions: StripTileActions) {
    this.actions = actions;
  }
  get(): StripTileActions {
    return this.actions as StripTileActions;
  }
}

function EditImageMenuItem({ onClick, onMakeVideo }: { onClick: () => void; onMakeVideo: () => void }) {
  return (
    <>
      <DropdownMenuItem onClick={onClick}>
        <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.75} className="size-icon" />
        Edit image
      </DropdownMenuItem>
      <DropdownMenuItem onClick={onMakeVideo}>
        <HugeiconsIcon icon={FlimSlateIcon} strokeWidth={1.75} className="size-icon" />
        Make a video
      </DropdownMenuItem>
    </>
  );
}

const GalleryStripTile = memo(function GalleryStripTile({
  image,
  src,
  selected,
  menuOpen,
  active,
  favorite,
  dragging,
  cueEdge,
  promptBoundary,
  actions,
}: {
  image: GalleryImage;
  src: string | undefined;
  selected: boolean;
  menuOpen: boolean;
  active: boolean;
  favorite: boolean;
  dragging: boolean;
  cueEdge: StripDropCue["edge"] | null;
  promptBoundary: boolean;
  actions: StripTileActionsBox;
}) {
  const id = image.id;
  return (
    <div
      data-image-id={id}
      data-reorder-id={id}
      draggable={true}
      onDragStart={(event: DragEvent<HTMLElement>) => actions.get().tileProps(id).onDragStart(event)}
      onDragEnd={() => actions.get().tileProps(id).onDragEnd()}
      onKeyDown={(event: ReactKeyboardEvent<HTMLElement>) => actions.get().tileProps(id).onKeyDown(event)}
      // Desktop only: a browser's own image menu works on these thumbnails, so keep it there.
      // Portalled children (the New project dialog) bubble here too: leave their menu alone.
      onContextMenu={(event) => {
        if (!isTauri || !event.currentTarget.contains(event.target as Node)) return;
        event.preventDefault();
        actions.get().setMenuId(id);
      }}
      className={cn("group relative size-16 shrink-0", dragging && "opacity-40")}
    >
      {promptBoundary && (
        <span data-prompt-boundary aria-hidden="true" className="pointer-events-none absolute -top-1 left-2 right-2 h-px bg-border" />
      )}
      {cueEdge && <StripDropLine edge={cueEdge} axis="y" />}
      <button
        type="button"
        onClick={() => actions.get().select(id)}
        className="relative size-full overflow-hidden rounded-lg bg-muted/40 outline-none ring-1 ring-transparent transition-shadow hover:ring-border focus-visible:ring-2 focus-visible:ring-ring"
      >
        {src ? (
          <img
            src={src}
            alt={image.prompt}
            draggable={false}
            className="size-full object-cover"
          />
        ) : (
          <span className="flex size-full items-center justify-center">
            <Spinner className="size-4 text-muted-foreground" />
          </span>
        )}
        {/* Selection marker on a non-focusable overlay, so the button's focus state cannot mask it. */}
        {selected && (
          <span className="pointer-events-none absolute inset-0 rounded-[inherit] ring-[2.5px] ring-inset ring-foreground" />
        )}
      </button>
      {image.pinned && (
        <GalleryPinBadge
          noun="image"
          className="bottom-0.5 left-0.5"
          onUnpin={() => actions.get().togglePin(id, false)}
        />
      )}
      <div className="absolute right-0.5 top-0.5">
        <GalleryItemMenu
          variant="overlay"
          noun="image"
          active={active}
          open={menuOpen}
          onOpenChange={(open) => actions.get().setMenuId(open ? id : null)}
          pinned={Boolean(image.pinned)}
          archived={Boolean(image.archived)}
          favorite={favorite}
          onToggleFavorite={() => actions.get().toggleFavorite(`image:${id}`)}
          onTogglePin={() => actions.get().togglePin(id, !image.pinned)}
          onToggleArchive={() => actions.get().archive(id)}
          onDelete={() => actions.get().remove(id)}
          onDownload={() => actions.get().download(image)}
          onAddToProject={(projectId) => actions.get().addToProject(id, projectId)}
          leadingItems={
            <EditImageMenuItem
              onClick={() => actions.get().editImage(image)}
              onMakeVideo={() => actions.get().makeVideo(image)}
            />
          }
        />
      </div>
    </div>
  );
});

export function ImagesPage({
  active = true,
  onInitialReady,
}: {
  active?: boolean;
  onInitialReady?: () => void;
}) {
  const t = useT();
  const initialReadySent = useRef(false);
  const imageInfoStamp = useLibrarySettingsStore((state) => state.imageInfoStamp);
  const [rememberedModel, setRememberedModel] = useState(readImageModel);
  // `load: "next"` waits for a staged load to start (planning / companion downloads bump no sequence) and binds to it then.
  const pendingRecalledGeneration = useRef<{ model: RememberedImageModel; load: number | "next"; workflow: WorkflowId; allowOversized?: boolean } | null>(null);
  const { isMobile, pinned } = useSidebar();
  const hostClass = useHostClass();
  const denseQuantSchemes = useDenseQuantSchemes();
  const nvfp4Diffusion = useNvfp4Diffusion();
  const nvfp4DiffusionKnown = useNvfp4DiffusionKnown();
  const imageModels = useImageModels(hostClass, denseQuantSchemes);
  const imageCatalog = useImageCatalog();
  const connections = useExternalProvidersStore((s) => s.providers);
  const connectionsEnabled = useExternalProvidersStore((s) => s.connectionsEnabled);
  const imageConnections = useImageConnections(active);
  const { models: connectedImageModels, unreachable: unreachableComputers } = imageConnections;
  const externalModels = useMemo<ExternalModelOption[]>(
    () =>
      connectionsEnabled
        ? [
            ...connectedImageModels.map((m) => ({
              id: connectedModelId(m),
              name: m.label,
              description: m.remote ? `Runs on ${m.provider_name}` : m.note,
              providerId: m.provider_id,
              providerName: m.provider_name,
              providerType: m.provider_type,
            })),
            ...connections
              .filter((c) => IMAGE_CONNECTION_TYPES.has(c.providerType) && !isDecisionConnection(c))
              .flatMap((c) =>
                c.models.map((model) => ({
                  id: buildExternalModelId(c.id, model),
                  name: model,
                  providerId: c.id,
                  providerName: c.name,
                  providerType: c.providerType,
                })),
              ),
          ]
        : [],
    [connectedImageModels, connections, connectionsEnabled],
  );
  const [runOn, setRunOn] = usePersistedChoice("unsloth_images_run_on", "");
  const externalModelId = runOn || null;
  const setExternalModelId = useCallback((id: string | null) => setRunOn(id ?? ""), [setRunOn]);
  const runTarget = useRef<"connection" | undefined>(undefined);
  const external = useMemo(
    () =>
      externalModels.some((m) => m.id === externalModelId)
        ? parseExternalModelId(externalModelId)
        : null,
    [externalModels, externalModelId],
  );
  const hosted = external ? findConnectedModel(connectedImageModels, externalModelId) : null;
  const remote = hosted?.remote ?? null;
  const cloud = external !== null && remote === null;
  const lost = external ? null : lostComputer(unreachableComputers, externalModelId);
  const checkingPick = !external && pickUnconfirmed(imageConnections, externalModelId);
  const [connectionChoices, setConnectionChoices] = useState<Record<string, string>>({});
  const [snapback, setSnapback] = usePersistedToggle("unsloth_images_snapback");
  const { rootStyle: railRootStyle } = useMediaRailWidth("images");
  const [quant, setQuant] = useState<string | null>(galleryCache.quant);
  const [prompts, setPrompts] = useState<Record<WorkflowId, string>>(() =>
    Object.fromEntries(
      WORKFLOW_TABS.map(({ id }) => [id, readLastPrompt(`images:${id}`)]),
    ) as Record<WorkflowId, string>,
  );
  const [examplesDismissed, setExamplesDismissed] = useState<Record<WorkflowId, boolean>>(() =>
    Object.fromEntries(
      WORKFLOW_TABS.map(({ id }) => [id, isExampleDismissed(`images:${id}`)]),
    ) as Record<WorkflowId, boolean>,
  );
  const setPromptFor = useCallback((id: WorkflowId, next: SetStateAction<string>) => {
    setPrompts((prev) => ({
      ...prev,
      [id]: typeof next === "function" ? next(prev[id]) : next,
    }));
  }, []);
  const setPrompt = useCallback(
    (next: SetStateAction<string>) =>
      setPromptFor(useImageWorkflowStore.getState().workflow, next),
    [setPromptFor],
  );
  const [negativePrompt, setNegativePrompt] = useState("");
  const [negativeOpen, setNegativeOpen] = useState(false);
  const [widthOpen, setWidthOpen] = useState(false);
  const [heightOpen, setHeightOpen] = useState(false);
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [aspect, setAspect] = useState("1:1");
  const [portrait, setPortrait] = useState(false);
  const [steps, setSteps] = useState(DEFAULT_GEN.steps);
  const [guidance, setGuidance] = useState(DEFAULT_GEN.guidance);
  const [samplerChoices, setSamplerChoices] = useState(readSamplerChoices);
  // Engine pick per GGUF checkpoint, recorded only by a load that landed with it.
  const [engineChoices, setEngineChoices] = useState(readEngineChoices);
  const [enhanceChoices, setEnhanceChoices] = useState(readEnhanceChoices);
  // The family it was set under ("" = before a model loaded, which applies to whichever family loads next).
  const [enhanceOverrideState, setEnhanceOverrideState] = useState<{ family: string; on: boolean } | null>(null);
  // A recipe restored while unloaded: Generate recalls the model, uses this, and stores it for that model.
  const [restoredSampler, setRestoredSampler] = useState<Partial<SamplerChoice> | null>(null);
  // Whether the user has taken the recipe since the pick still waiting for its status: a preset
  // selected while the model downloaded is newer than that pick.
  const pickRecipeSuperseded = useRef<(() => boolean) | null>(null);
  // The recipe the last pick applied, so a load that reveals the family can replace a fallback.
  const pickDefaults = useRef<{ steps: number; guidance: number } | null>(null);
  // Put back everything a pick optimistically applied. Setters are stable, so this never re-renders on its own.
  const revertPick = useCallback((r: PickRevert) => {
    setQuant(r.prev);
    setPendingModelDefaults(null);
    pickDefaults.current = null;
    // Equality alone cannot tell "nobody touched this" from "the user chose the same number": a
    // preset selected after the pick owns these fields.
    if (!pickRecipeSuperseded.current?.()) {
      setSteps((cur) => (cur === r.appliedSteps ? r.steps : cur));
      setGuidance((cur) => (cur === r.appliedGuidance ? r.guidance : cur));
    }
    pickRecipeSuperseded.current = null;
    dismissModelSettings("image");
    r.releaseRecipeClaim?.();
    r.releaseRecipeClaim = undefined;
  }, []);
  // Recipe a pick claims until status confirms it; without it Default reads as modified.
  const [pendingModelDefaults, setPendingModelDefaults] = useState<{
    steps: number;
    guidance: number;
    model: ModelRef;
  } | null>(null);
  const [seed, setSeed] = useState("");
  const [maskBlur, setMaskBlur] = useState(MASK_BLUR_DEFAULT);
  const [inpaintOnlyMasked, setInpaintOnlyMasked] = useState(false);
  const [inpaintPadding, setInpaintPadding] = useState(INPAINT_PADDING_DEFAULT);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasteText, setPasteText] = useState("");
  // Batch size = images per forward pass (VRAM-heavy); count = sequential loops.
  const [pickedBatchSize, setBatchSize] = useState(1);
  const maxBatch = hosted?.max_images ?? BATCH_SLIDER_MAX;
  const batchSize = Math.min(pickedBatchSize, maxBatch);
  const [count, setCount] = useState(1);
  const workflow = useImageWorkflowStore((s) => s.workflow);
  const prompt = prompts[workflow];
  const setWorkflow = useImageWorkflowStore((s) => s.setWorkflow);
  const supported = useImageWorkflowStore((s) => s.supported);
  const setSupported = useImageWorkflowStore((s) => s.setSupported);
  const [initImage, setInitImage] = useState<string | null>(null);
  const [strength, setStrength] = useState(0.6);
  const [maskImage, setMaskImage] = useState<string | null>(null);
  const [initSourceId, setInitSourceId] = useState<string | null>(null);
  const inpaintPaint = useRef<PaintMemory | null>(null);
  const editPaint = useRef<PaintMemory | null>(null);
  const [stageView, setStageView] = useState<"paint" | "result">("paint");
  const [pendingMask, setPendingMask] = useState<AppliedMask | null>(null);
  const onMaskApplied = useCallback(() => setPendingMask(null), []);
  const onTextMask = useCallback(
    (mask: { dataUrl: string; additive: boolean; empty?: boolean }) => {
      if (!initImage) return;
      setPendingMask({ ...mask, image: initImage });
      setStageView("paint");
    },
    [initImage],
  );
  // Extend (outpaint): how far to grow each dimension and which sides; reuses the inpaint backend at generate time.
  const [extendPct, setExtendPct] = useState(25);
  const [extendSides, setExtendSides] = useState<ExtendSides>({
    left: true,
    right: true,
    top: true,
    bottom: true,
  });
  const [upscaleFactor, setUpscaleFactor] = useState(2);
  const [upscaleStrength, setUpscaleStrength] = useState(0.35);
  const [upscaleModel, setUpscaleModel] = useState<string | null>(null);
  const [hires, setHires] = useState<HiresChoice>(HIRES_OFF);
  // Reference and Edit: the ADDITIONAL images after the source. "" holds a cleared slot so others do not renumber.
  const [referenceImages, setReferenceImages] = useState<string[]>([]);
  const [referenceResolution, setReferenceResolution] = useState<number | null>(null);
  const [editSizing, setEditSizing] = useState<EditSizing>("source");
  const [matchResolution, setMatchResolution] = useState(1024);
  const [referenceRaise, setReferenceRaise] = useState<ReferenceRaise | null>(null);
  const [pickedLocalizedMode, setLocalizedMode] = useState<LocalizedEditMode | null>(null);
  const [localizedLayer, setLocalizedLayer] = useState<string | null>(null);
  const [localizedColors, setLocalizedColors] = useState<string[]>([]);
  const [loras, setLoras] = useState<LoraSpecInput[]>([]);
  const [availableLoras, setAvailableLoras] = useState<DiffusionLoraInfo[]>([]);
  // The family availableLoras was fetched for; undefined while none is current (loading, failed, no model).
  const [loraCatalogFamily, setLoraCatalogFamily] = useState<string | null | undefined>(undefined);
  // Fine-tuned (trained in Unsloth) first, for both the row suggestions and the Add LoRA picker.
  const sortedLoras = useMemo(
    () => [...availableLoras].sort((a, b) => Number(Boolean(b.fine_tuned)) - Number(Boolean(a.fine_tuned))),
    [availableLoras],
  );
  // Trimmed like the request payload, whose duplicate-id check this mirrors.
  const takenLoraIds = useMemo(() => new Set(loras.map((l) => l.id.trim())), [loras]);
  // Read at pick time without re-creating the pick callbacks on every LoRA edit.
  const lorasRef = useRef(loras);
  const sortedLorasRef = useRef(sortedLoras);
  useEffect(() => {
    lorasRef.current = loras;
    sortedLorasRef.current = sortedLoras;
  }, [loras, sortedLoras]);
  // A pick that kept a selected distilled LoRA's recipe, with the model recipe to restore if the load drops that LoRA.
  const heldLoraRecipe = useRef<{ preset: StepRecipe; model: StepRecipe } | null>(null);
  const [focusLoraRow, setFocusLoraRow] = useState<number | null>(null);
  // Page mode: "create" is the generation workspace, "train" the LoRA training workspace.
  const pageMode = useImageWorkflowStore((s) => s.pageMode);
  // Mounted on first visit, then hidden rather than unmounted, so switching to Create keeps the training form.
  const [trainMounted, setTrainMounted] = useState(false);
  if (pageMode === "train" && !trainMounted) setTrainMounted(true);
  const setPageMode = useImageWorkflowStore((s) => s.setPageMode);
  const tourSteps = useMemo(
    () => buildImagesTourSteps({ pageMode }),
    [pageMode],
  );
  const tour = useGuidedTourController({
    id: "images",
    steps: tourSteps,
    enabled: active,
  });
  const [trainFamilies, setTrainFamilies] = useState<TrainFamilyOption[]>([]);
  const [trainFamilyName, setTrainFamilyName] = useState("flux.1");
  const [trainBaseChoice, setTrainBaseChoice] = useState("");
  const [loraRefreshKey, setLoraRefreshKey] = useState(0);
  const [loraFoldersOpen, setLoraFoldersOpen] = useState(false);
  // ControlNet for the next generation: model id, control image, how to derive the map, and the strength.
  const [controlnetId, setControlnetId] = useState<string>("");
  const [controlImage, setControlImage] = useState<string | null>(null);
  const [controlType, setControlType] = useState<string>("passthrough");
  const [controlStrength, setControlStrength] = useState(0.7);
  const [availableControlNets, setAvailableControlNets] = useState<DiffusionControlNetInfo[]>([]);
  const advancedOpen = useCreateView((s) => s.panelOpen && s.level === "all");
  // One result open over the wall. A tool other than Create always shows its picture.
  const [stageOpen, setStageOpen] = useState(false);
  const [allowOversized, setAllowOversized] = usePersistedToggle(
    "unsloth_images_allow_oversized",
  );
  const [livePreviewOff, setLivePreviewOff] = usePersistedToggle("unsloth_images_live_preview_off");
  const livePreview = !livePreviewOff;
  const [draftFirst, setDraftFirst] = usePersistedToggle("unsloth_images_draft_first");
  const [fastCfgOn, setFastCfgOn] = usePersistedToggle(FAST_CFG_STORAGE_KEY);
  // A restored recipe's own stop, sent until the switch is touched (null: the preset).
  const [fastCfgEnd, setFastCfgEnd] = useState<number | null>(null);
  const changeFastCfg = useCallback(
    (next: boolean) => {
      setFastCfgOn(next);
      setFastCfgEnd(null);
    },
    [setFastCfgOn],
  );
  const oversizedOnce = useRef(false);
  // The compare grid run handleGenerate is to send instead of the form's runs (compare/).
  const compareOnce = useRef<CompareRun | null>(null);
  // The queued job this page is following, so Stop ends that job and never the one the queue starts next.
  const followingJob = useRef<string | null>(null);
  const localRun = useRef(false);
  const queuedHere = useRef(new Set<string>());
  // Server time of the run behind sessionSeed, so a late queue poll never replaces a newer direct run's seed.
  const sessionSeedAt = useRef(0);
  const [sdChoice, setSdChoice] = useState<SdControlsChoice>(DEFAULT_SD_CONTROLS);
  // Set by Vary for the next Generate only: the seed to keep and the variation seed to slerp toward.
  const varyOnce = useRef<{ seed: number; variationSeed: number; strength: number } | null>(null);
  // Set only around a confirmed Load anyway retry.
  const oversizedLoadOnce = useRef(false);
  const lastLoadAttempt = useRef<{ overrideSent: boolean; retry: () => void } | null>(null);
  // Synced after render (handleLoadRef is written during render).
  const retryLoadRef = useRef<((repoId: string, opts: ImageLoadOptions, pinned?: LoadAdvanced) => Promise<boolean>) | null>(null);
  const replanReloadRef = useRef<((repoId: string, opts: ImageLoadOptions, snapshot: LoadAdvanced) => Promise<boolean>) | null>(null);
  const { offer: offerLoadAnyway, dismiss: dismissLoadAnyway, dialog: loadAnywayDialog } = useLoadAnywayPrompt();
  // Queued: "Generate anyway" is clickable before the refused run releases busy.
  const [oversizedRetryQueued, setOversizedRetryQueued] = useState(false);
  const [modelSelectionAction, setModelSelectionAction] = useState<"load" | "download">("load");
  const [speedMode, setSpeedMode] = useState<"auto" | "off" | "eager" | "default" | "max">("auto");
  // The Engine select edits the LOADED checkpoint's next load (Reapply); any other pick uses its stored choice.
  const [engineChoice, setEngineChoice] = useState<EngineChoice>("auto");
  // The loaded build the Engine select was last seeded from; cleared by a failed load to force a reseed.
  const [engineSeed, setEngineSeed] = useState("");
  // Bumped once a failed load's status re-read lands: the resident record did not move, so without it Precision and
  // the other Advanced selects would keep showing the refused pick while Generate runs the resident build.
  const [failedLoadReseed, setFailedLoadReseed] = useState(0);
  const handledFailedLoadReseed = useRef(0);
  // The last picked model's per-scheme refusals from its download plan, for the Precision select before it loads.
  const [plannedPrecisionOptions, setPlannedPrecisionOptions] = useState<PlannedPrecision>(null);
  const [transformerQuant, setTransformerQuant] = useState<
    "none" | "auto" | "int8" | "fp8" | "nvfp4" | "mxfp8"
  >("auto");
  const [textEncoderQuant, setTextEncoderQuant] = useState<
    "auto" | NonNullable<DiffusionLoadRequest["text_encoder_quant"]>
  >("auto");
  const [attentionBackend, setAttentionBackend] = useState<"auto" | "native" | "cudnn" | "flash3" | "sage">(
    "auto",
  );
  const [int8Attention, setInt8Attention] = useState<Int8AttentionChoice>("auto");
  const [loraFuse, setLoraFuse] = useState<LoraFuseChoice>("auto");
  useEffect(() => {
    setTransformerQuant((v) => nvfp4SelectionFallback(v, nvfp4DiffusionKnown, nvfp4Diffusion));
    setTextEncoderQuant((v) => nvfp4SelectionFallback(v, nvfp4DiffusionKnown, nvfp4Diffusion));
  }, [nvfp4Diffusion, nvfp4DiffusionKnown, transformerQuant, textEncoderQuant]);
  const [memoryMode, setMemoryMode] = useState<"auto" | "fast" | "balanced" | "low_vram">("auto");
  const [initialComponents] = useState<ImageComponentFiles>(() =>
    rememberedModel ? seedImageComponents(rememberedModel) : {},
  );
  const componentFieldsOwner = useRef(initialComponents);
  const [textEncoderFiles, setTextEncoderFiles] = useState((initialComponents.textEncoderFiles ?? []).join("\n"));
  const [vaeFile, setVaeFile] = useState(initialComponents.vaeFile ?? "");
  const componentFieldsShown = useRef(initialComponents);
  useEffect(() => {
    componentFieldsShown.current = { textEncoderFiles: splitComponentFileList(textEncoderFiles), vaeFile: vaeFile.trim() };
  }, [textEncoderFiles, vaeFile]);
  const pickComponentFiles = useCallback(
    (model: ImageModelKey): ImageComponentFiles => {
      const typed = { textEncoderFiles: splitComponentFileList(textEncoderFiles), vaeFile: vaeFile.trim() };
      const pick = componentFilesForModel(typed, componentFieldsOwner.current, model);
      componentFieldsOwner.current = pick.owner;
      if (pick.replaceEncoders) setTextEncoderFiles((pick.files.textEncoderFiles ?? []).join("\n"));
      if (pick.replaceVae) setVaeFile(pick.files.vaeFile ?? "");
      return pick.files;
    },
    [textEncoderFiles, vaeFile],
  );
  const componentsReconciled = useRef(false);
  const [initialLoadProbe, setInitialLoadProbe] = useState<"pending" | "loading" | "idle">("pending");
  const [generateProbed, setGenerateProbed] = useState(false);
  const reconcileInitialComponents = useCallback(
    (loaded: DiffusionStatus) => {
      if (componentsReconciled.current || initialLoadProbe === "pending") return;
      componentsReconciled.current = true;
      if (initialLoadProbe === "loading" || !rememberedModel) return;
      const bare = reconcileRememberedComponents(rememberedModel, loaded);
      if (!bare) return;
      setRememberedModel(bare);
      pickComponentFiles(bare);
    },
    [rememberedModel, pickComponentFiles, initialLoadProbe],
  );
  // "auto", or the physical index to pin this load to; offered only on a multi-card CUDA/ROCm
  // host. Persisted, unlike the selects around it: status carries the device a pipeline is on
  // but not which card, so a refresh would reset it to Auto. A stale id is dropped on send.
  const [selectedGpu, setSelectedGpu] = usePersistedChoice(
    "unsloth_image_gpu_choice",
    "auto",
  );
  const gpuChoices = useDiffusionGpuChoices();
  const imageGpuDevices = useGpuDevices(true);
  const [transformerCache, setTransformerCache] = useState<"auto" | "off" | "fbcache" | "static">("auto");
  const [cpuOffload, setCpuOffload] = useState(false);
  // The last load descriptor, so "Reapply" can reload the same model with new advanced options without re-picking it.
  const lastLoad = useRef<LastLoad | null>(null);
  // Render-safe mirror of whether a page-initiated load supplied a complete Reapply target.
  const [canReapply, setCanReapply] = useState(false);
  const seededResident = useRef<string | null>(null);

  const [busy, setBusy] = useState<Busy>(null);
  // Bumped when a load ends: a reload of the same repo and file (other precision, memory or LoRA settings) stops the
  // upsampler on the backend, so Enhance prompt warms it again.
  const [loadEpoch, setLoadEpoch] = useState(0);
  const wasLoading = useRef(false);
  useEffect(() => {
    if (wasLoading.current && busy !== "loading") setLoadEpoch((n) => n + 1);
    wasLoading.current = busy === "loading";
  }, [busy]);
  const [genDone, setGenDone] = useState<number | null>(null);
  const [stopping, setStopping] = useState(false);
  const [genStep, setGenStep] = useState<DiffusionGenerateProgress | null>(null);
  const genPollTimer = useRef<ReturnType<typeof setInterval> | null>(null);
  // Background tabs clamp setInterval, so returning fires one immediate poll.
  const genVisibilityListener = useRef<(() => void) | null>(null);
  const [status, setStatus] = useState<DiffusionStatus | null>(null);
  const isOwner = useIsAccountOwner();
  const [swapSetting, setSwapSetting] = useState<ChatImageSwapSetting | null>(null);
  const [savingSwap, setSavingSwap] = useState(false);
  useEffect(() => {
    if (!isOwner || !advancedOpen) return;
    const request = new AbortController();
    setSwapSetting(null);
    void chatImageSwapSetting(undefined, request.signal)
      .then((value) => {
        if (!request.signal.aborted) setSwapSetting(value);
      })
      .catch((error) => {
        if (!request.signal.aborted) {
          toast.error("Could not load chat image swapping", { description: String(error) });
        }
      });
    return () => request.abort();
  }, [advancedOpen, isOwner]);
  async function toggleChatImageSwap(on: boolean) {
    setSavingSwap(true);
    try {
      setSwapSetting(await chatImageSwapSetting(on));
    } catch (error) {
      toast.error("Could not save chat image swapping", { description: String(error) });
    } finally {
      setSavingSwap(false);
    }
  }
  const residentReconciledFor = useRef<DiffusionStatus | null>(null);
  const reconcileResidentComponents = useCallback(
    (loaded: DiffusionStatus) => {
      if (initialLoadProbe === "pending" || busy === "loading") return;
      if (residentReconciledFor.current === loaded) return;
      residentReconciledFor.current = loaded;
      const bare = forgetStaleResidentComponents(loaded);
      if (bare) setRememberedModel(bare);
    },
    [initialLoadProbe, busy],
  );
  useEffect(() => {
    if (!status?.loaded) return;
    reconcileInitialComponents(status);
    reconcileResidentComponents(status);
  }, [status, reconcileInitialComponents, reconcileResidentComponents]);
  const { familyOverride, setFamilyOverride, familySelect, opaqueKind, selectorModelId } = useFamilyOverride(status, status?.supported_families);
  // A connection is not bound by the resident model's size grid or presets.
  const loadedConditioning = status?.loaded ? (status.conditioning ?? null) : null;
  const conditioning = useMemo(
    () => (external ? connectedConditioning(hosted) : loadedConditioning),
    [external, hosted, loadedConditioning],
  );
  const sizeLimits = useMemo(() => sizeLimitsFrom(conditioning), [conditioning]);
  const unifiedEdit = Boolean(conditioning?.unified_edit);
  // Localized modes and the transparent-background prompt are Qwen-Image-2.1's; FLUX.3 shares the Edit form without them.
  const localizedEdit = Boolean(conditioning?.localized_edit_modes?.length);
  // A mode picked on a model that has it would be refused by one that does not.
  const localizedMode =
    pickedLocalizedMode && conditioning?.localized_edit_modes?.includes(pickedLocalizedMode) ? pickedLocalizedMode : null;
  // Edit-only model whose Edit takes more images after the source (Qwen-Image-Edit-Plus).
  const multiImageEdit = !unifiedEdit && Boolean(conditioning?.multi_image_edit);
  const referenceResolutions = conditioning?.reference_resolutions ?? [];
  const maxExtras = maxAdditionalImages(conditioning, workflow === "edit" && unifiedEdit ? localizedMode : null);
  const [selectorOpen, setSelectorOpen] = useState(false);
  const [aspectOpen, setAspectOpen] = useState(false);
  const [images, setImages] = useState<GalleryImage[]>(() => galleryCache.images);
  const promptBoundaries = useMemo(() => promptBoundaryIds(images), [images]);
  const [hasMore, setHasMore] = useState(() => galleryCache.hasMore);
  const [selectedId, setSelectedId] = useState<string | null>(() => galleryCache.selectedId);
  // A pick made during a run takes the stage from the live preview and is not replaced by finished runs.
  const [pickedDuringRun, setPickedDuringRun] = useState(false);
  const pickedDuringRunRef = useRef(false);
  useEffect(() => {
    pickedDuringRunRef.current = pickedDuringRun;
  }, [pickedDuringRun]);
  const pickImage = useCallback((id: string) => {
    // Set now, not after the render: an in-flight gallery refresh reads it.
    galleryCache.selectedId = id;
    setSelectedId(id);
    setPickedDuringRun(true);
    setStageView("result");
  }, []);
  // The base seed of this session's last run, for "Reuse last seed"; before one, the newest record's.
  const [sessionSeed, setSessionSeed] = useState<number | null>(null);
  // The strip lists active images only, so the gallery fallback also needs the archive to be empty: an
  // archived image may be the newest. Checked again whenever the strip changes (an archive drops a row).
  const [archivedEmpty, setArchivedEmpty] = useState<boolean | null>(null);
  // Bumped when the archive changes elsewhere (Settings restore or delete), which the strip may not show.
  const [archiveChangeKey, setArchiveChangeKey] = useState(0);
  useEffect(
    () => subscribeArchiveChanged("images", () => setArchiveChangeKey((k) => k + 1)),
    [],
  );
  useEffect(() => {
    if (sessionSeed !== null || hasMore) return;
    let cancelled = false;
    getGallery(0, 1, true)
      .then((page) => {
        if (!cancelled) setArchivedEmpty(page.images.length === 0);
      })
      .catch(() => {
        if (!cancelled) setArchivedEmpty(false);
      });
    return () => {
      cancelled = true;
    };
  }, [sessionSeed, hasMore, images.length, archiveChangeKey]);
  const lastSeed = useMemo(
    () => reusableSeed(sessionSeed, images, hasMore || archivedEmpty !== true),
    [sessionSeed, images, hasMore, archivedEmpty],
  );
  const [srcById, setSrcById] = useState<Record<string, string>>(() =>
    galleryCache.srcById.toRecord(),
  );
  const [thumbById, setThumbById] = useState<Record<string, string>>(() =>
    galleryCache.thumbById.toRecord(),
  );
  const [srcErrors, setSrcErrors] = useState<Record<string, boolean>>({});
  const loadingMore = useRef(false);
  const stripRef = useRef<HTMLDivElement | null>(null);
  const visibleIds = useRef<Set<string>>(new Set());
  // Tab switches keep this mounted, so a batch keeps generating off-tab.
  const isMounted = useRef(true);
  // The backend cancel only reaches the current denoise, so later runs must be stopped here.
  const cancelRequested = useRef(false);
  // True only once the backend answered {cancelled: true}; otherwise later errors are real failures.
  const cancelAcked = useRef(false);
  const runToken = useRef(0);
  // Without it a late duplicate Stop hits whatever runs next. A token, since the clear is async.
  const cancelInFlight = useRef<number | null>(null);
  // A pending cancel can outlive its run via 401 refresh-and-replay and hit a newer run.
  const cancelAbort = useRef<AbortController | null>(null);
  const resetStopState = useCallback(() => {
    cancelRequested.current = cancelAcked.current = false;
    cancelInFlight.current = null;
    cancelAbort.current?.abort();
    cancelAbort.current = null;
    runToken.current += 1;
    setStopping(false);
  }, []);
  const pollTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [closedLoad, setClosedLoad] = useState<DiffusionLoadProgress | null>(null);
  // What the load POST unloaded to make room, shown on the "Model loaded" toast it ends with.
  const pendingEvicted = useRef<EvictedSlot[]>([]);
  // Last load-progress signature shown, so a tick that moved nothing skips the toast.
  const lastLoadSig = useRef<string | null>(null);
  // `{ prev }` distinguishes "revert to null" from "nothing pending"; also carries the recipe.
  const quantRevert = useRef<PickRevert | null>(null);
  // Mirrors quantRevert != null (busy is not set while a pick plans or downloads); keeps Generate off.
  const [pickInFlight, setPickInFlight] = useState(false);
  // Staging does not set `busy`, so a second pick can overwrite quantRevert meanwhile.
  const stagedQuantRevert = useRef<PickRevert | null>(null);
  const pickSeq = useRef(0);
  const { requestConsent, consentDialog } = useImageDownloadConsent();
  const pendingConsent = useRef<AbortController | null>(null);
  // handleLoad overwrites lastLoad.current at load start.
  const lastLoadRevert = useRef<{ prev: typeof lastLoad.current } | null>(null);
  const pendingDeploy = useRef<{ loraId: string; family: string; families: string[] } | null>(
    null,
  );
  // Lazy state, not a ref, since a ref cannot be written during render.
  const [pickGuard] = useState(createPickGuard);

  const imagePresetParams = useMemo<ImageGenerationPresetParams>(
    () => ({
      negativePrompt,
      width,
      height,
      steps,
      guidance,
      batchSize,
      runs: count,
    }),
    [batchSize, count, guidance, height, negativePrompt, steps, width],
  );
  const residentDefaults = residentDefaultsKey(
    status?.repo_id ?? "",
    status?.base_repo,
    status?.resolved?.family_override,
    status?.gguf_filename,
  );
  const { steps: residentSteps, guidance: residentGuidance } = residentRecipeFor(
    residentDefaults,
    status?.generation_defaults,
  );
  const residentModel = loadedModelRef(
    status,
    explicitFamily(resolvedFamilyOverrideSelection(status?.resolved?.family_override)),
  );
  const shownModel = external ? null : (pendingModelDefaults?.model ?? residentModel);
  const shownSettings = useModelSettings(
    "image",
    shownModel,
    pendingModelDefaults ?? { steps: residentSteps, guidance: residentGuidance },
  );
  const { steps: startSteps, guidance: startGuidance, width: startWidth, height: startHeight } =
    shownSettings?.start ?? { steps: residentSteps, guidance: residentGuidance };
  const localDefaultRecipe = useMemo<ImageGenerationPresetParams>(() => {
    // Reset restores the resident build's canvas, the same one the seed above applied. A constant
    // here would quietly undo it and put a 24 GB card back over its budget.
    const size =
      startWidth && startHeight
        ? { width: startWidth, height: startHeight }
        : resolutionFor(status?.base_repo ?? status?.repo_id ?? "", {
            modelKind: status?.model_kind,
            transformerQuant: status?.transformer_quant,
            transformerQuantSource: status?.resolved?.transformer_quant?.source,
          });
    return {
      negativePrompt: "",
      width: size.width,
      height: size.height,
      steps: startSteps,
      guidance: startGuidance,
      batchSize: 1,
      runs: 1,
    };
  }, [
    startSteps,
    startGuidance,
    startWidth,
    startHeight,
    status?.base_repo,
    status?.repo_id,
    status?.model_kind,
    status?.transformer_quant,
    status?.resolved?.transformer_quant?.source,
  ]);
  const imageDefaultRecipe = useMemo<ImageGenerationPresetParams>(
    () => (remote ? { negativePrompt: "", ...remote.defaults, batchSize: 1, runs: 1 } : localDefaultRecipe),
    [localDefaultRecipe, remote],
  );
  const applyRecipe = useCallback((recipe: { steps: number; guidance: number; width: number; height: number }) => {
    setSteps(recipe.steps);
    setGuidance(recipe.guidance);
    setWidth(recipe.width);
    setHeight(recipe.height);
    const matched = matchAspect(recipe.width, recipe.height);
    setAspect(matched.key);
    setPortrait(matched.portrait);
  }, []);
  const localRecipe = useRef<{ steps: number; guidance: number; width: number; height: number } | null>(null);
  const pickExternal = useCallback(
    (id: string | null) => {
      const defaults = findConnectedModel(connectedImageModels, id)?.remote?.defaults;
      if (defaults) {
        localRecipe.current ??= { steps, guidance, width, height };
        applyRecipe(defaults);
      } else if (localRecipe.current) {
        applyRecipe(localRecipe.current);
        localRecipe.current = null;
      }
      setExternalModelId(id);
    },
    [applyRecipe, connectedImageModels, setExternalModelId, steps, guidance, width, height],
  );
  useEffect(() => {
    if (externalModelId === null) localRecipe.current = null;
  }, [externalModelId]);
  useEffect(() => {
    const next = busy === null ? replacedOnComputer(connectedImageModels, externalModelId) : null;
    if (!next) return;
    pickExternal(connectedModelId(next));
    toast.info(`${next.provider_name} now has ${next.label} loaded`, {
      description: "Steps, guidance and size were set to that model's defaults.",
    });
  }, [busy, connectedImageModels, externalModelId, pickExternal]);
  const pickGone =
    externalModelId !== null &&
    !external &&
    !lost &&
    !checkingPick &&
    !replacedOnComputer(connectedImageModels, externalModelId);
  useEffect(() => {
    if (!active || busy !== null || !pickGone) return;
    pickExternal(null);
    toast.info("The connected model you picked is no longer available", {
      description: "Run on is back to this computer.",
    });
  }, [active, busy, pickExternal, pickGone]);
  const applyImagePresetParams = useCallback((params: ImageGenerationPresetParams) => {
    setNegativePrompt(params.negativePrompt);
    // A negative prompt in effect must be visible.
    if (params.negativePrompt) setNegativeOpen(true);
    setWidth(params.width);
    setHeight(params.height);
    const matched = matchAspect(params.width, params.height);
    setAspect(matched.key);
    setPortrait(matched.portrait);
    setSteps(params.steps);
    setGuidance(params.guidance);
    setBatchSize(params.batchSize);
    setCount(params.runs);
    return params;
  }, []);
  const imagePresets = useMediaGenerationPresets({
    kind: "image",
    defaultParams: imageDefaultRecipe,
    currentParams: imagePresetParams,
    applyParams: applyImagePresetParams,
  });
  const claimImageRecipe = imagePresets.claimRecipe;
  const formSettings = useRef(UNTOUCHED_SETTINGS);
  useLayoutEffect(() => {
    formSettings.current = { steps, guidance, width, height };
  }, [steps, guidance, width, height]);
  const imageFormClaimId = imagePresets.formClaimId;
  const applyImageModelDefaults = useCallback(
    (
      repoId: string,
      effectiveFamilyOverride = familyOverride,
      forceLoad = false,
      ggufFilename: string | null = null,
      // The file the loaded model will report, for a pick whose recipe goes by its repo alone.
      modelFile = ggufFilename,
    ) => {
      if (modelSelectionAction === "download" && !forceLoad) return;
      const revert = quantRevert.current;
      if (revert && !revert.releaseRecipeClaim) {
        const claim = claimImageRecipe();
        revert.commitRecipeClaim = claim.commit;
        revert.releaseRecipeClaim = claim.release;
      }
      const claimedAt = imageFormClaimId();
      pickRecipeSuperseded.current = () => imageFormClaimId() !== claimedAt;
      const recipeKey = defaultsKeyFor(repoId, effectiveFamilyOverride, ggufFilename);
      const saved = savedSettingsFor("image", repoId, modelFile);
      const published =
        saved ??
        (explicitFamily(effectiveFamilyOverride)
          ? null
          : recommendedSettingsFor(repoId, "image", ggufFilename));
      const recommended = published ?? defaultsFor(recipeKey);
      const model = { repoId, filename: modelFile, family: effectiveFamilyOverride };
      pickDefaults.current = recommended;
      setPendingModelDefaults({ ...defaultsFor(recipeKey), model });
      // A still-selected step-distilled LoRA (Lightning) keeps its own steps / CFG, as the video page does.
      const preset = loraPresetRecipe(lorasRef.current, sortedLorasRef.current);
      heldLoraRecipe.current = preset ? { preset, model: recommended } : null;
      const applied = pickRecipe(recommended, lorasRef.current, sortedLorasRef.current);
      setSteps(applied.steps);
      setGuidance(applied.guidance);
      const nativeSize =
        published?.width && published.height
          ? { width: published.width, height: published.height }
          : defaultSizeFor(recipeKey);
      if (nativeSize) {
        setWidth(nativeSize.width);
        setHeight(nativeSize.height);
        const matched = matchAspect(nativeSize.width, nativeSize.height);
        setAspect(matched.key);
        setPortrait(matched.portrait);
      }
      if (revert) {
        revert.appliedSteps = applied.steps;
        revert.appliedGuidance = applied.guidance;
      }
      const before = formSettings.current;
      const after = { ...before, ...applied, ...nativeSize };
      if (sameSettings(before, after) || sameSettings(before, UNTOUCHED_SETTINGS)) return;
      announceModelSettings("image", model, after, () => {
        claimImageRecipe().commit();
        pickDefaults.current = null;
        heldLoraRecipe.current = null;
        applyRecipe(before);
      });
    },
    [applyRecipe, claimImageRecipe, familyOverride, imageFormClaimId, modelSelectionAction],
  );

  const [loadToast] = useState(() =>
    createMediaLoadToast<DiffusionLoadProgress>({
      toastOptions: loadToastArgs,
      onClosedChange: setClosedLoad,
    }),
  );
  const dismissLoadToast = loadToast.dismiss;
  const pickToast = useDiffusionPickToast();

  // In-flight requests compare against this and discard their result after a cancel.
  const cancelSeq = useRef(0);
  // The compensating unload carries no identity, so it must not fire once a newer load owns the page.
  const loadSeq = useRef(0);
  // Settles only after handleLoad finishes, since begin_load refuses a second load while one is live.
  const pendingStart = useRef<Promise<unknown> | null>(null);
  const pendingUnload = useRef<Promise<boolean> | null>(null);

  // Set when the compensating unload failed, so the cancelled load is STILL running.
  const loadTrackingRestored = useRef(false);

  const dropResidentState = useCallback(() => {
    pendingConsent.current?.abort();
    pickGuard.cancel();
    pickToast.dismissAll();
    // Clearing the timer stops the next tick, not requests already awaiting a response.
    cancelSeq.current += 1;
    // Otherwise a discarded adapter would be mixed into an unrelated model.
    pendingDeploy.current = null;
    if (pollTimer.current) clearTimeout(pollTimer.current);
    pollTimer.current = null;
    dismissLoadToast();
    lastLoadSig.current = null;
    lastLoad.current = null;
    clearPendingImageLoad();
    setCanReapply(false);
    // Stopping the poll skips its revert branch, so revert here as it would.
    if (quantRevert.current) {
      revertPick(quantRevert.current);
      quantRevert.current = null;
      setPickInFlight(quantRevert.current !== null);
    }
  }, [dismissLoadToast, pickGuard, pickToast, revertPick]);

  useEffect(() => {
    galleryCache.images = images;
    galleryCache.hasMore = hasMore;
    galleryCache.selectedId = selectedId;
    galleryCache.quant = quant;
  }, [images, hasMore, selectedId, quant]);

  // Refresh the LoRA picker when the loaded family changes, since a LoRA is family-specific.
  // Not on first load or unload (a restore can precede the load), so track it in a ref.
  const loraCapable = Boolean(!external && status?.loaded && status?.supports_lora);
  // An INT8 / FP8 build that did not bake this selection: Generate reloads with it first instead of a refused run.
  const loraReload = loraCapable ? loraReloadReason(status, loras) : null;
  const loraOffNote = external ? null : loraUnavailableNote(status);
  // The LoRA box needs a loaded model, so without one a kept selection is shown here, with a way to drop it.
  const loraWaitNote = external || !status || status.loaded ? null : waitingLorasNote(loras);
  const jsonNote = external || !status?.loaded ? null : jsonCaptionNote(status.family, prompt);
  const prevLoraFamilyRef = useRef<string | null | undefined>(undefined);
  const bakedLorasOnLoad = useRef(false);
  useEffect(() => {
    setLoraCatalogFamily(undefined);
    if (!loraCapable) {
      // Keep the selection: it may have just been restored.
      setAvailableLoras([]);
      return;
    }
    const fam = status?.family ?? null;
    const prev = prevLoraFamilyRef.current;
    const held = heldLoraRecipe.current;
    heldLoraRecipe.current = null;
    if (prev != null && prev !== fam) {
      setLoras([]);
      // The LoRA whose recipe the pick kept is gone: an untouched form takes the model's recipe.
      if (held) {
        setSteps((cur) => (cur === held.preset.steps ? held.model.steps : cur));
        setGuidance((cur) => (cur === held.preset.guidance ? held.model.guidance : cur));
      }
    }
    prevLoraFamilyRef.current = fam;
    const deploy = pendingDeploy.current;
    if (deploy) {
      pendingDeploy.current = null;
      // The adapter runs on every family it was published for (Klein Base trains, Klein deploys).
      if (!deploy.family || (fam != null && deploy.families.includes(fam))) {
        setLoras([{ id: deploy.loraId, weight: 1 }]);
      } else {
        toast.error(
          `The trained adapter is for ${deploy.family}, but the loaded model is ` +
            `${fam ?? "a different family"}, so it was not applied.`,
        );
      }
    }
    let cancelled = false;
    listDiffusionLoras(status?.family ?? undefined)
      .then((list) => {
        if (cancelled) return;
        setAvailableLoras(list);
        setLoraCatalogFamily(fam);
      })
      .catch(() => {
        // Clear only the options: selections are valid without being in the catalog.
        if (!cancelled) setAvailableLoras([]);
      });
    return () => {
      cancelled = true;
    };
  }, [loraCapable, status?.family, loraRefreshKey]);

  // torchao int8/fp8 builds take adapters only at load time, so drop the selection rather than 400.
  const residentBuildKey = `${status?.repo_id ?? ""}|${String(
    status?.resolved?.transformer_quant?.value ?? "",
  )}`;
  const checkedBuildForBake = useRef<string | null>(null);
  useEffect(() => {
    if (!loraCapable || checkedBuildForBake.current === residentBuildKey) return;
    checkedBuildForBake.current = residentBuildKey;
    const engaged = status?.resolved?.transformer_quant?.value;
    // MiniMax-H3-Image merges adapters into its weights at load at every precision.
    if (engaged !== "int8" && engaged !== "fp8" && status?.family !== H3_IMAGE_FAMILY) return;
    if (bakedLorasOnLoad.current || loras.length === 0) return;
    setLoras([]);
    toast.info("LoRA selection cleared", {
      description:
        "This quantized build takes LoRAs only when it loads. Pick them again and Generate reloads the model with them.",
    });
  }, [loraCapable, residentBuildKey, status?.resolved, loras]);

  // Refresh the ControlNet options when the loaded family changes, and clear a stale selection.
  const controlnetSupported = Boolean(status?.loaded && status?.supports_controlnet);
  const controlnetCapable = !external && controlnetSupported;
  const controlnetNote = controlnetFitNote(controlnetId, status);
  // What Create sends as a ControlNet run (strength 0 runs plain text-to-image): its SDXL pipeline has no CFG rescale.
  const controlnetEngaged =
    controlnetCapable && Boolean(controlnetId && controlImage) && workflow === "create" && controlStrength > 0;
  const onlyMaskedSupported = (remote ?? (external ? null : status))?.supports_inpaint_only_masked === true;
  const negativeCapable = remote
    ? remote.supports_negative_prompt
    : !external && status?.supports_negative_prompt !== false;
  // A model that reads no guidance here runs at its default, which the request and recipe then carry.
  const guidanceFixed = remote
    ? !remote.supports_guidance
    : !external && status?.loaded === true && status.supports_guidance === false;
  const maxSteps = remote
    ? maxStepsFor(remote.family)
    : !external && status?.loaded === true
      ? maxStepsFor(status.family)
      : null;
  useEffect(() => {
    if (maxSteps !== null && steps > maxSteps) setSteps(maxSteps);
  }, [maxSteps, steps]);
  const effectiveGuidance = guidanceFixed
    ? ((remote ? remote.defaults : status?.generation_defaults)?.guidance ?? DEFAULT_GEN.guidance)
    : guidance;
  const fastCfgShown = fastCfgAvailable(status, effectiveGuidance, Boolean(external));
  const cfgIntervalSupported = !external && status?.loaded === true && status.supports_cfg_interval === true;
  // The guidance a negative prompt needs: 0 with no model loaded or on an older backend, the old rule.
  const negativeMinGuidance = remote
    ? remote.negative_prompt_min_guidance
    : status?.loaded && status.negative_prompt_min_guidance !== undefined
      ? status.negative_prompt_min_guidance
      : 0;
  // A connection runs none of the local engine's Hires fix / model upscalers (the route refuses both).
  const hiresCapability = !external && status?.loaded ? (status.hires ?? null) : null;
  const upscaleModels = !external && status?.loaded ? status.upscale_models : undefined;
  const livePreviewUnavailable =
    !external && status?.loaded === true && status.supports_live_preview === false;
  const samplerOptions = (!external && status?.loaded ? status.samplers : null) ?? NO_SAMPLERS;
  const sdCaps = (!external && status?.loaded ? status.sd_controls : null) ?? null;
  // The checkpoint, not residentDefaults: community SDXL files all share the SDXL base repo.
  const samplerModelKey = status?.loaded ? `${status.repo_id ?? ""}|${status.gguf_filename ?? ""}` : "";
  const samplerChoice = normalizeSamplerChoice(
    samplerOptions,
    restoredSampler ?? samplerChoices[samplerModelKey],
  );
  const changeSamplerChoice = useCallback(
    (next: Partial<SamplerChoice>) => {
      setRestoredSampler(null);
      setSamplerChoices((all) =>
        withSamplerChoice(
          all,
          samplerModelKey,
          normalizeSamplerChoice(samplerOptions, { ...samplerChoice, ...next }),
        ),
      );
    },
    [samplerChoice, samplerModelKey, samplerOptions],
  );
  const shiftControl = !external && status?.loaded ? (status.shift_control ?? null) : null;
  const [shiftState, setShiftState] = useState<{ key: string; value: ShiftValue }>({
    key: "",
    value: EMPTY_SHIFT,
  });
  const shiftValue = shiftState.key === samplerModelKey ? shiftState.value : EMPTY_SHIFT;
  const setShiftValue = useCallback(
    (value: ShiftValue) => setShiftState({ key: samplerModelKey, value }),
    [samplerModelKey],
  );
  const embeddingsEnabled = !external && status?.loaded === true && !!status.textual_inversion;
  // Detailer (face fix): off by default; its options persist, the switch does not.
  const [detailerOn, setDetailerOn] = useState(false);
  const [detailerOptions, setDetailerOptionsState] = useState<DetailerOptions>(readDetailerOptions);
  const setDetailerOptions = useCallback((next: DetailerOptions) => {
    setDetailerOptionsState(next);
    saveDetailerOptions(next);
  }, []);
  const detailerCapable = detailerModelCapable(status, Boolean(external));
  const detailerSegmenter = useDetailerSegmenter(detailerCapable, loadedModelKey(status) ?? "");
  const detailerReady = detailerAvailable(status, Boolean(external), detailerSegmenter);
  // Hires CFG or the Detailer's CFG can turn CFG on for that pass alone; it then reads the negative prompt.
  const negativeEngaged =
    negativeCapable &&
    (negativeMinGuidance === null ||
      effectiveGuidance > negativeMinGuidance ||
      hiresEngagesNegative(hires, hiresCapability, workflow, negativeMinGuidance) ||
      detailerEngagesNegative(detailerOn, detailerReady, detailerOptions, negativeMinGuidance));
  const insertEmbedding = useCallback((trigger: string, target: "prompt" | "negative") => {
    if (target === "negative") setNegativePrompt((p) => withEmbeddingTrigger(p, trigger));
    else setPrompt((p) => withEmbeddingTrigger(p, trigger));
  }, [setPrompt]);
  // Enhance prompt (FLUX.3's prompt upsampler): stored per family, defaulting to the family's own default. A
  // restore or "Use as prompt" sets a one-off override that the next toggle or family change drops.
  const upsamplerCapability = promptUpsamplerCapability(status, Boolean(external));
  const enhanceFamilyKey = upsamplerCapability.supported ? (status?.family ?? "") : "";
  // A family change consumes the override (overrideAfterFamilyChange), a switch to a model or connection without an
  // upsampler included.
  const enhanceTrackKey =
    enhanceFamilyKey || (external || status?.loaded ? ENHANCE_UNSUPPORTED_FAMILY : "");
  useEffect(() => {
    if (enhanceTrackKey) setEnhanceOverrideState((prev) => overrideAfterFamilyChange(prev, enhanceTrackKey));
  }, [enhanceTrackKey]);
  const enhanceOverride =
    enhanceOverrideState &&
    (enhanceOverrideState.family === "" || enhanceOverrideState.family === enhanceFamilyKey)
      ? enhanceOverrideState.on
      : null;
  const setEnhanceOverride = useCallback(
    (on: boolean | null) =>
      setEnhanceOverrideState(on === null ? null : { family: enhanceFamilyKey, on }),
    [enhanceFamilyKey],
  );
  const enhanceOn = resolveEnhancePrompt({
    capability: upsamplerCapability,
    stored: enhanceChoices[enhanceFamilyKey],
    override: enhanceOverride,
  });
  const changeEnhancePrompt = useCallback(
    (on: boolean) => {
      setEnhanceOverride(null);
      setEnhanceChoices((all) =>
        withEnhanceChoice(all, enhanceFamilyKey, on, upsamplerCapability.defaultOn),
      );
    },
    [enhanceFamilyKey, setEnhanceOverride, upsamplerCapability.defaultOn],
  );
  useEffect(() => {
    if (!controlnetSupported) {
      setAvailableControlNets([]);
      setControlnetId("");
      setControlImage(null);
      return;
    }
    let cancelled = false;
    listDiffusionControlNets(status?.family ?? undefined)
      .then((list) => {
        if (cancelled) return;
        setAvailableControlNets(list);
        setControlnetId((prev) => (list.some((c) => c.id === prev) ? prev : ""));
      })
      .catch(() => {
        if (!cancelled) setAvailableControlNets([]);
      });
    return () => {
      cancelled = true;
    };
  }, [controlnetSupported, status?.family]);

  const controlTypeOptions = useMemo(() => {
    const cn = availableControlNets.find((c) => c.id === controlnetId);
    const types = cn?.control_types?.length ? cn.control_types : ["passthrough", "canny"];
    return types;
  }, [availableControlNets, controlnetId]);

  useEffect(() => {
    if (!controlTypeOptions.includes(controlType)) {
      setControlType(
        controlTypeOptions.includes("passthrough") ? "passthrough" : controlTypeOptions[0],
      );
    }
  }, [controlTypeOptions, controlType]);

  // An older version picked from the edit history can sit past the strip's loaded pages.
  const [olderVersion, setOlderVersion] = useState<GalleryImage | null>(null);
  const selected = useMemo(
    () =>
      images.find((i) => i.id === selectedId) ??
      (olderVersion?.id === selectedId ? olderVersion : null) ??
      images[0] ??
      null,
    [images, olderVersion, selectedId],
  );
  const pickVersion = useCallback(
    (image: GalleryImage) => {
      setOlderVersion(image);
      pickImage(image.id);
    },
    [pickImage],
  );
  const comparable = Boolean(selected?.sources?.init);
  const { before, comparing, toggle: toggleCompare } = useSourceCompare(comparable ? (selected?.id ?? null) : null);
  const selectedSrc = selected ? srcById[selected.id] : undefined;
  const selectedThumb = selected ? thumbById[selected.id] : undefined;
  const stagePicture = useMemo<StagePicture | null>(
    () =>
      selected && {
        id: selected.id,
        thumb: selectedThumb,
        read: async () =>
          fitImageDataUrl(await blobToDataUrl(await fetchGalleryBlob(selected.url)), MAX_UPLOAD_IMAGE_SIDE),
      },
    [selected, selectedThumb],
  );
  const livePreviewSrc =
    busy === "generating" && livePreview ? (genStep?.preview ?? undefined) : undefined;
  const stagePreviewSrc = pickedDuringRun ? undefined : livePreviewSrc;
  const [viewerId, setViewerId] = useState<string | null>(null);
  const viewerImage = viewerId ? (images.find((image) => image.id === viewerId) ?? (olderVersion?.id === viewerId ? olderVersion : null)) : null;
  const viewerSrc = viewerImage ? srcById[viewerImage.id] : undefined;
  if (viewerId && (!active || !viewerImage)) setViewerId(null);
  // The strip tile whose actions menu a right-click opened. A tile's <img> would otherwise get the
  // webview's own image menu, whose Open in New Window and Copy Image cannot act on a blob: URL.
  const [tileMenuId, setTileMenuId] = useState<string | null>(null);
  if (tileMenuId && (!active || !images.some((image) => image.id === tileMenuId))) setTileMenuId(null);
  // Pruning below must not revoke the image on screen.
  const viewerIdRef = useRef<string | null>(null);
  useEffect(() => {
    viewerIdRef.current = viewerId;
  }, [viewerId]);
  const openViewer = () => selected && selectedSrc && setViewerId(selected.id);
  const navigateToChat = useNavigate();
  const revealLabel = useRevealLabel();

  const ensureSrc = useCallback(async (image: GalleryImage) => {
    if (galleryCache.srcById.has(image.id) || galleryCache.inflight.has(image.id)) return;
    galleryCache.inflight.add(image.id);
    setSrcErrors((prev) => {
      if (!prev[image.id]) return prev;
      const next = { ...prev };
      delete next[image.id];
      return next;
    });
    try {
      const { url, bytes } = await fetchGalleryObjectUrl(image.url);
      if (galleryCache.deleted.has(image.id)) {
        URL.revokeObjectURL(url);
        return;
      }
      galleryCache.srcById.set(image.id, url, bytes);
      const evicted = galleryCache.srcById.prune(
        new Set([
          image.id,
          ...visibleIds.current,
          galleryCache.selectedId ?? "",
          viewerIdRef.current ?? "",
        ]),
      );
      setSrcById((prev) => {
        const next = { ...prev, [image.id]: url };
        for (const id of evicted) delete next[id];
        return next;
      });
    } catch {
      if (!galleryCache.deleted.has(image.id)) {
        setSrcErrors((prev) => ({ ...prev, [image.id]: true }));
      }
    } finally {
      galleryCache.inflight.delete(image.id);
    }
  }, []);

  const ensureThumb = useCallback(async (image: GalleryImage) => {
    if (
      galleryCache.thumbById.has(image.id) ||
      galleryCache.srcById.has(image.id) ||
      galleryCache.thumbInflight.has(image.id)
    )
      return;
    galleryCache.thumbInflight.add(image.id);
    try {
      const { url, bytes } = await fetchGalleryObjectUrl(galleryThumbnailUrl(image.url));
      if (galleryCache.deleted.has(image.id)) {
        URL.revokeObjectURL(url);
        return;
      }
      galleryCache.thumbById.set(image.id, url, bytes);
      const evicted = galleryCache.thumbById.prune(
        new Set([image.id, ...visibleIds.current, galleryCache.selectedId ?? ""]),
      );
      setThumbById((prev) => {
        const next = { ...prev, [image.id]: url };
        for (const id of evicted) delete next[id];
        return next;
      });
    } catch {
      // Leave it without a src; the tile shows a placeholder.
    } finally {
      galleryCache.thumbInflight.delete(image.id);
    }
  }, []);

  const stripEpoch = useRef(0);
  const pageEpoch = useRef(0);
  const resyncSeq = useRef(0);
  const refreshSeq = useRef(0);
  // The epoch is an EDGE, so a page starting after the bump sees it unchanged.
  const pendingShelfMutations = useRef(0);

  const loadGallery = useCallback(async () => {
    try {
      // Fenced: tiles are actionable during the load, and a pre-pin snapshot would undo an action.
      const page = await fetchWhileStable(
        () => stripEpoch.current,
        () => getGallery(0, PAGE_SIZE),
      );
      if (!page) return;
      pageEpoch.current += 1;
      galleryCache.images = page.images;
      galleryCache.hasMore = page.has_more;
      setImages(page.images);
      setHasMore(page.has_more);
      if (typeof IntersectionObserver === "undefined") {
        page.images.forEach((image) => void ensureThumb(image));
      }
    } catch {
      // Best-effort: a failed gallery load should not block the page.
    }
  }, [ensureThumb]);

  const loadMore = useCallback(async () => {
    if (loadingMore.current || !galleryCache.hasMore) return;
    loadingMore.current = true;
    try {
      // An archive during this GET shifts a record past the page boundary, where no page returns it.
      const result = await fetchNextPage(
        () => galleryCache.images.length,
        () => stripEpoch.current,
        () => pendingShelfMutations.current,
        (offset) => getGallery(offset, PAGE_SIZE),
      );
      if (!result) return;
      const page = result.page;
      pageEpoch.current += 1;
      setImages((prev) => {
        const seen = new Set(prev.map((i) => i.id));
        const next = [...prev, ...page.images.filter((i) => !seen.has(i.id))];
        galleryCache.images = next;
        return next;
      });
      galleryCache.hasMore = page.has_more;
      setHasMore(page.has_more);
      if (typeof IntersectionObserver === "undefined") {
        page.images.forEach((image) => void ensureThumb(image));
      }
    } catch {
      // transient; the user can scroll again to retry
    } finally {
      loadingMore.current = false;
    }
  }, [ensureThumb]);

  useEffect(() => {
    const root = stripRef.current;
    if (!root || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const id = (entry.target as HTMLElement).dataset.imageId;
          if (!id) continue;
          if (!entry.isIntersecting) {
            visibleIds.current.delete(id);
            continue;
          }
          visibleIds.current.add(id);
          galleryCache.srcById.touch(id);
          galleryCache.thumbById.touch(id);
          const image = images.find((i) => i.id === id);
          if (image) void ensureThumb(image);
        }
      },
      // rootMargin applies to the ROOT box only, so the root must be the scrolling strip.
      { root, rootMargin: "600px 0px" },
    );
    for (const tile of root.querySelectorAll("[data-image-id]")) io.observe(tile);
    return () => io.disconnect();
  }, [images, ensureThumb]);

  // The preview is what the user looks at, so the selected image is fetched whether or not its tile is on screen.
  useEffect(() => {
    if (!selected) return;
    void (async () => {
      await ensureSrc(selected);
    })();
  }, [selected, ensureSrc]);

  const pendingGallery = useRef<ReturnType<typeof createGalleryIdleRefresh<GalleryImage>> | null>(null);

  // Drop an image from the strip. `discardBlob` is for a real delete: the bytes are gone, so
  // the object URL is revoked and any in-flight fetch discards. An archived image keeps both.
  const dropFromStrip = useCallback((id: string, discardBlob: boolean) => {
    if (discardBlob) {
      galleryCache.srcById.delete(id);
      galleryCache.thumbById.delete(id);
      galleryCache.deleted.add(id);
      setSrcErrors((prev) => {
        if (!prev[id]) return prev;
        const next = { ...prev };
        delete next[id];
        return next;
      });
      setSrcById((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      setThumbById((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
    }
    visibleIds.current.delete(id);
    stripEpoch.current += 1;
    // No setSelectedId inside a setImages updater: that would run a side effect during dispatch.
    const at = galleryCache.images.findIndex((i) => i.id === id);
    const next = removeGalleryItem(galleryCache.images, id);
    galleryCache.images = next;
    setImages(next);
    setSelectedId((cur) => nextSelectedId(next, id, cur, at));
  }, []);

  const handleDelete = useCallback(
    async (id: string) => {
      // Held for the whole round trip: the server shortens the shelf while processing this.
      stripEpoch.current += 1;
      pendingShelfMutations.current += 1;
      try {
        await deleteGalleryImage(id);
      } catch (err) {
        pendingShelfMutations.current -= 1;
        toast.error(err instanceof Error ? err.message : "Failed to delete image");
        return;
      }
      pendingGallery.current?.remove(id);
      dropFromStrip(id, true);
      pendingShelfMutations.current -= 1;
    },
    [dropFromStrip],
  );

  /** Unpinning can drop an image past the window and promote an unloaded one into it. */
  const resyncWindow = useCallback(
    async (count: number, stillFresh?: () => boolean) => {
      const ticket = (resyncSeq.current += 1);
      const fresh = () => resyncSeq.current === ticket && (!stillFresh || stillFresh());
      for (let attempt = 0; attempt < RESYNC_MAX_ATTEMPTS; attempt += 1) {
        const paged = pageEpoch.current;
        const result = await collectGalleryWindow(
          (offset, limit) => getGallery(offset, limit),
          galleryCache.images,
          Math.max(count, galleryCache.images.length, PAGE_SIZE),
          PAGE_SIZE,
          () => galleryCache.selectedId,
          fresh,
        );
        if (!result) return false;
        const { images: collected, hasMore: more } = result;
        if (pageEpoch.current !== paged) continue;
        galleryCache.images = collected;
        galleryCache.hasMore = more;
        setImages(collected);
        setHasMore(more);
        if (typeof IntersectionObserver === "undefined") {
          collected.forEach((image) => void ensureThumb(image));
        }
        return true;
      }
      return false;
    },
    [ensureThumb],
  );

  const refreshLoadedGallery = useCallback((select?: string) => {
    const ticket = (refreshSeq.current += 1);
    // Bumped FIRST so in-flight reads are discarded.
    stripEpoch.current += 1;
    void (async () => {
      // Retried: a pin or archive mid-fetch discards it, and nothing else refetches the new image.
      for (let attempt = 0; attempt < PAGE_MAX_ATTEMPTS && refreshSeq.current === ticket; attempt += 1) {
        // After pending pin PATCHes, or this read could undo a pin on screen.
        if (attempt > 0) await serializeById("image-pin", async () => {});
        const epoch = stripEpoch.current;
        const fresh = () => stripEpoch.current === epoch && refreshSeq.current === ticket;
        if (await resyncWindow(galleryCache.images.length, fresh)) {
          const loaded = galleryCache.images.some((image) => image.id === select);
          if (select && loaded && !pickedDuringRunRef.current) setSelectedId(select);
          return;
        }
      }
    })().catch(() => void loadGallery());
  }, [loadGallery, resyncWindow]);

  // This page stays mounted across routes, so an archive restore needs a resync.
  useEffect(() => subscribeGalleryChanged("images", refreshLoadedGallery), [refreshLoadedGallery]);

  const { isFavorite, toggleFavorite } = useLibraryFavorites();
  const pinAttempt = useRef(new Map<string, number>());
  const pinSeq = useRef(0);

  const handleTogglePin = useCallback(
    async (id: string, pinned: boolean) => {
      const loadedCount = galleryCache.images.length;
      const orderBefore = pinnedOrder(galleryCache.images);
      // A per-attempt token, not the target boolean: pin, unpin, pin stores true twice.
      const attempt = (pinSeq.current += 1);
      pinAttempt.current.set(id, attempt);
      stripEpoch.current += 1;
      const epoch = stripEpoch.current;
      setImages((prev) => {
        const next = applyPin(prev, id, pinned);
        galleryCache.images = next;
        return next;
      });
      try {
        // The server stamps `pinned_at` on PATCH, so requests run one at a time to follow click order.
        await serializeById("image-pin", () => setGalleryImageFlags(id, { pinned }));
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Failed to pin image");
        if (pinAttempt.current.get(id) === attempt) {
          pinAttempt.current.delete(id);
          stripEpoch.current += 1;
          setImages((prev) => {
            const next = pinned
              ? applyPin(prev, id, false)
              : restorePinOrder(prev, id, orderBefore);
            galleryCache.images = next;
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
          // Best-effort: the strip is still usable, just possibly short one image until a reload.
        }
      }
    },
    [resyncWindow],
  );

  const handleMove = useCallback(
    async (id: string, afterId: string | null) => {
      const next = moveGalleryItem(galleryCache.images, id, afterId);
      if (next === galleryCache.images) return;
      const guessedPinned = Boolean(next.find((i) => i.id === id)?.pinned);
      const attempt = (pinSeq.current += 1);
      pinAttempt.current.set(id, attempt);
      stripEpoch.current += 1;
      galleryCache.images = next;
      setImages(next);
      try {
        const record = await serializeById("image-pin", () => moveGalleryImage(id, afterId));
        if (pinAttempt.current.get(id) !== attempt) return;
        pinAttempt.current.delete(id);
        setImages((prev) => {
          const patched = prev.map((i) =>
            i.id === id ? { ...i, pinned: record.pinned, order_at: record.order_at } : i,
          );
          const out =
            Boolean(record.pinned) === guessedPinned ? patched : sortGalleryItems(patched);
          galleryCache.images = out;
          return out;
        });
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Failed to move image");
        stripEpoch.current += 1;
        const epoch = stripEpoch.current;
        try {
          await resyncWindow(galleryCache.images.length, () => stripEpoch.current === epoch);
        } catch {
          void loadGallery();
        }
      }
    },
    [resyncWindow, loadGallery],
  );
  const handleQuickDownload = useCallback(
    (image: GalleryImage) => downloadImage(image, "png", srcById[image.id]),
    [srcById],
  );
  const stripReorder = useStripReorder((id, afterId) => void handleMove(id, afterId), { axis: "y" });
  const imagesRef = useRef(images);
  imagesRef.current = images;
  useGalleryImageDropSource(
    useCallback(async (id: string) => {
      const image = imagesRef.current.find((item) => item.id === id);
      return image ? fetchGalleryBlob(image.url) : null;
    }, []),
  );

  const handleArchive = useCallback(
    async (id: string) => {
      stripEpoch.current += 1;
      pendingShelfMutations.current += 1;
      try {
        const archived = await setGalleryImageFlags(id, { archived: true });
        // A concurrent refresh may already have removed the record from the strip.
        pendingGallery.current?.remove(id, archived);
      } catch (err) {
        pendingShelfMutations.current -= 1;
        toast.error(err instanceof Error ? err.message : "Failed to archive image");
        return;
      }
      dropFromStrip(id, false);
      pendingShelfMutations.current -= 1;
      const toastId = toast(
        <button
          type="button"
          onClick={() => {
            toast.dismiss(toastId);
            useSettingsDialogStore.getState().openArchivedMedia("images");
          }}
          className="w-full cursor-pointer text-left"
        >
          You can view archived images in Settings
        </button>,
        { closeButton: true },
      );
    },
    [dropFromStrip],
  );

  // Counts source changes, so inputs still being read back never land on a source picked meanwhile.
  const sourceEpoch = useRef(0);
  // Remounts the painter: the same picture picked again is a fresh start too.
  const [paintRound, setPaintRound] = useState(0);
  const handleInitChange = useCallback((dataUrl: string | null, galleryId?: string) => {
    sourceEpoch.current += 1;
    setInitImage(dataUrl);
    setInitSourceId(dataUrl ? (galleryId ?? null) : null);
    setMaskImage(null);
    inpaintPaint.current = editPaint.current = null;
    setPaintRound((n) => n + 1);
    setStageView("paint");
  }, []);
  const restoreInputs = useCallback(
    async (image: GalleryImage, slots: NonNullable<ReturnType<typeof restorableSlots>>, detail?: { description: string }) => {
      const epoch = sourceEpoch.current;
      const layer = image.localized_edit;
      try {
        const kept = await readImageSources(image.id, slots);
        if (epoch !== sourceEpoch.current) return;
        handleInitChange(kept.init, image.sources?.init?.id);
        if (kept.references.length > 0) setReferenceImages(kept.references);
        const paint = kept.mask ?? kept.marks;
        if (kept.init && paint) {
          setPendingMask({ image: kept.init, dataUrl: paint, additive: false, marks: layer === "annotate" });
        }
        toast.success(
          layer && !kept.marks
            ? "Settings and images restored. Mark the area again to reproduce this image."
            : "Settings and images restored",
          detail,
        );
      } catch {
        if (epoch !== sourceEpoch.current) return;
        toast.warning("Settings restored, but the source image is no longer available", {
          description: "Add it again to reproduce this image.",
        });
      }
    },
    [handleInitChange],
  );

  // `via`: "import" names what was not applied in its own toast; "vary" restores silently for the Vary run.
  const restoreSettings = useCallback((image: GalleryImage, exactCaption = false, via: "restore" | "import" | "vary" = "restore"): boolean => {
    // An unsupported tab would fall back to Create and pair these settings with Create's draft.
    const reopened = recipeWorkflowTab(image.workflow);
    // Restoring this computer's picture brings the run back here, not to a billed provider.
    const comesHome = via === "restore" && image.model_kind !== "connection" && externalModelId !== null;
    const localTabs = comesHome ? offeredWorkflows(null, status?.loaded ? (status.workflows ?? []) : null) : null;
    const connection = image.model_kind === "connection" ? connectionForRestore(connectedImageModels, image, externalModelId, via === "import") : null;
    if (connection) {
      setExternalModelId(connectedModelId(connection));
      setConnectionChoices(image.connection_options ?? {});
      setSupported(offeredWorkflows({ workflows: connection.remote?.workflows ?? null }, null));
    } else if (!isWorkflowEnabled(reopened, comesHome ? localTabs : supported)) {
      toast.warning(`This image was made with ${recipeWorkflowLabel(image.workflow)}, which the loaded model cannot run`, {
        description: "Load a model that supports it, then restore its settings again.",
      });
      return false;
    }
    if (comesHome) {
      setExternalModelId(null);
      setSupported(localTabs);
    }
    const viaConnection = isCloudRun(image);
    if (!viaConnection) localRecipe.current = null;
    // Negative prompt only applies when guidance>0 (the base pass's, or Hires CFG's for the refine pass); do not
    // restore a hidden value.
    const restoredNegative =
      image.guidance > 0 || hiresRecordUsedNegative(image) ? (image.negative_prompt ?? "") : "";
    setNegativePrompt(restoredNegative);
    if (restoredNegative) setNegativeOpen(true);
    if (!viaConnection) {
      setSteps(image.steps);
      setGuidance(image.guidance);
    }
    const restoredChoice = {
      sampler: image.sampler ?? DEFAULT_SAMPLER,
      scheduleType: image.schedule_type ?? AUTOMATIC_SCHEDULE,
    };
    if (samplerOptions.length > 0) changeSamplerChoice(restoredChoice);
    else setRestoredSampler(restoredChoice);
    setSdChoice(sdControlsFromRecipe(image));
    // Restore from the BASE batch seed, not this image's derived seed, or a replay with batch_size
    // advances it again.
    if (!viaConnection) setSeed(String(image.batch_seed ?? image.seed));
    if (via === "restore" && image.model_kind !== "connection") {
      const precision = clipPrecisionSelection(image.transformer_quant, image.model_kind);
      if (precision) setTransformerQuant(precision);
      const encoderPrecision = clipTextEncoderPrecisionSelection(image.text_encoder_quant, image.model_kind);
      if (encoderPrecision) setTextEncoderQuant(encoderPrecision);
    }
    // A Hires fix image records its output size; the Width / Height controls take the base pass.
    const base = hiresBaseSize(image) ?? xyGridCellSize(image) ?? { width: image.width, height: image.height };
    const limits = connection
      ? sizeLimitsFrom(connectedConditioning(connection))
      : comesHome
        ? sizeLimitsFrom(loadedConditioning)
        : sizeLimits;
    const restored = restorableSize(base.width, base.height, image.workflow, limits);
    setHires(resolveRestoredHires(hiresFromRecipe(image), status?.hires));
    setUpscaleModel(image.upscale_model ?? null);
    setWidth(restored.width);
    setHeight(restored.height);
    setBatchSize(image.batch_size ?? 1);
    setShiftValue(shiftFromRecipe(image));
    const restoredFastCfgEnd = fastCfgEndFromRecipe(image);
    setFastCfgOn(restoredFastCfgEnd !== null);
    setFastCfgEnd(restoredFastCfgEnd);
    const m = matchAspect(restored.width, restored.height);
    setAspect(m.key);
    setPortrait(m.portrait);
    // Split on the LAST colon so an id containing ':' survives.
    const restoredLoras: LoraSpecInput[] = [];
    for (const entry of image.loras ?? []) {
      const idx = entry.lastIndexOf(":");
      if (idx <= 0) continue;
      const id = entry.slice(0, idx);
      const weight = Number(entry.slice(idx + 1));
      if (id && Number.isFinite(weight)) restoredLoras.push({ id, weight });
    }
    setLoras(restoredLoras);
    if (typeof image.strength === "number") {
      if (image.workflow === "upscale") setUpscaleStrength(image.strength);
      else setStrength(image.strength);
    }
    if (typeof image.upscale === "number") setUpscaleFactor(image.upscale);
    const detail = restoredDetailer(image);
    setDetailerOn(detail.enabled);
    if (detail.enabled) setDetailerOptions({ ...readDetailerOptions(), ...detail.options });
    const maskOptions = restoredInpaintMaskOptions(image);
    if (maskOptions.maskBlur !== undefined) setMaskBlur(maskOptions.maskBlur);
    if (maskOptions.onlyMasked !== undefined) setInpaintOnlyMasked(maskOptions.onlyMasked);
    if (maskOptions.padding !== undefined) setInpaintPadding(maskOptions.padding);
    setWorkflow(reopened);
    // An enhanced run restores the user's prompt with Enhance prompt on, or (exactCaption) the caption it ran with
    // the toggle off. Records without an outcome leave the toggle alone.
    const enhanceRestore = enhanceRestoreFor(image, exactCaption);
    setPromptFor(reopened, enhanceRestore.prompt);
    if (enhanceRestore.enhance !== null) setEnhanceOverride(enhanceRestore.enhance);
    handleInitChange(null);
    setReferenceImages(
      reopened === "create" ? [] : Array.from({ length: image.reference_image_count ?? 0 }, () => ""),
    );
    if (typeof image.reference_resolution === "number") {
      setReferenceResolution(image.reference_resolution);
    }
    if (reopened === "edit") setSnapback(typeof image.snapback === "boolean");
    setLocalizedMode(reopened === "edit" ? (image.localized_edit ?? null) : null);
    setLocalizedLayer(null);
    setLocalizedColors([]);
    if (reopened === "edit") setEditSizing("custom");
    setControlnetId("");
    setControlImage(null);
    const rescaled =
      restored.width !== base.width || restored.height !== base.height
        ? { description: `Size scaled to ${restored.width} × ${restored.height} to fit the ${MIN_DIM}-${limits.maxSide} range.` }
        : undefined;
    const conditioned =
      restoreInputsNote(image) ?? CONDITIONED_WORKFLOW_INPUTS[image.workflow ?? ""];
    if (via === "vary") return true;
    // An imported file names images kept on the computer that made it, so only the gallery's own can be read back.
    const slots = via === "restore" ? restorableSlots(image) : null;
    if (slots) {
      void restoreInputs(image, slots, rescaled);
    } else if (conditioned) {
      toast.success(`Settings restored. Add ${conditioned} again to reproduce this image.`, rescaled);
    } else {
      toast.success("Settings restored to inputs", rescaled);
    }
    // sd.cpp has no per-request off switch for (word:1.2), so a literal prompt can't be replayed here.
    const literal =
      via === "restore"
        ? literalPromptNotApplied(image, engineWeightsPrompt(status), sdCaps)
        : null;
    // Generate omits (or clamps) the SD controls this load lacks, so name them rather than claim a full restore.
    const notApplied = [
      ...(literal ? [literal] : []),
      ...(via === "restore" && status?.loaded ? sdControlsNotRestored(image, sdCaps) : []),
      // Restored into the hidden control, which Generate omits: say so, as an import does.
      ...(via === "restore" ? detailerNotApplied(detail.enabled, detailerReady) : []),
      ...(via === "restore" ? fastCfgNotApplied(image.cfg_interval_end, cfgIntervalSupported) : []),
    ];
    if (notApplied.length > 0) {
      toast.warning("Some settings in this image were not applied", {
        description: `Not applied: ${notApplied.join(", ")}. This model or build does not support them.`,
      });
    }
    const reloadModel = via === "restore" ? recipeModelToReload(image, status, ggufQuantLabel) : null;
    if (reloadModel) {
      toast.info(`This image was made with ${reloadModel}`, { description: recipeModelReloadNote(image, "image") });
    }
    return true;
  }, [connectedImageModels, externalModelId, handleInitChange, restoreInputs, setSnapback, setSupported, setExternalModelId, loadedConditioning, changeSamplerChoice, samplerOptions.length, sdCaps, setDetailerOptions, setEnhanceOverride, setPromptFor, setShiftValue, setFastCfgOn, setWorkflow, sizeLimits, status, supported, detailerReady, cfgIntervalSupported]);

  // Like dropping an image on ComfyUI: Unsloth's recipe first, else AUTOMATIC1111 / ComfyUI metadata.
  const importFileRef = useRef<HTMLInputElement>(null);
  // Notified once per loaded model while Only masked is on but that model's pipeline cannot crop, so
  // the hidden switch never drops the setting silently, whatever turned it on or switched the model.
  const onlyMaskedNotified = useRef<string | null>(null);
  useEffect(() => {
    const key =
      !external && status?.loaded && inpaintOnlyMasked && status.supports_inpaint_only_masked !== true
        ? onlyMaskedKeyOf(status)
        : null;
    if (key === null) {
      onlyMaskedNotified.current = null;
      return;
    }
    if (onlyMaskedNotified.current === key) return;
    onlyMaskedNotified.current = key;
    const missed = inpaintOptionsNotApplied(
      { inpaint_only_masked: true, inpaint_padding: inpaintPadding },
      false,
    );
    toast.warning("Some settings were not applied", {
      description: `Not applied: ${missed.join(", ")}. This model or build does not support them.`,
    });
  }, [status, inpaintOnlyMasked, inpaintPadding]);
  // A later import supersedes one still waiting on the LoRA lookup.
  const importSeq = useRef(0);
  // The status as of now, for an import resuming after its LoRA lookup.
  const statusRef = useRef(status);
  statusRef.current = status;
  const applyImportedRecipe = useCallback(
    async (recipe: ImportedRecipe): Promise<boolean> => {
      const seq = ++importSeq.current;
      const modelBefore = loadedModelKey(status);
      let tagged = await matchLoraTagsForImport(
        recipe.lora_tags,
        // Only a finished fetch for the loaded family: right after a load or family switch it is empty or stale.
        loraCapable && loraCatalogFamily === (status?.family ?? null),
        availableLoras,
        // A LoRA is family-specific, so a loaded model narrows the lookup like the picker does.
        () => listDiffusionLoras(status?.loaded ? (status.family ?? undefined) : undefined),
      );
      if (seq !== importSeq.current) return false;
      // A load or family switch landed during the lookup: its matches are for the old model.
      if (loadedModelKey(statusRef.current) !== modelBefore) {
        tagged = {
          loras: [],
          unmatched: [],
          notes: loraTagNames(recipe.lora_tags).map((n) => `LoRA ${n} (model changed during import)`),
        };
      }
      // TI hashes: the prompt names each embedding, so on a model that takes them an installed one applies.
      const tiNames = Array.isArray(recipe.textual_inversions)
        ? recipe.textual_inversions.filter((x): x is string => typeof x === "string")
        : [];
      let tiMatch: { installed: string[]; missing: string[] } | null = null;
      if (tiNames.length > 0 && embeddingsEnabled && status?.family) {
        const triggers = await listDiffusionEmbeddings(status.family).then(
          (r) => r.embeddings.map((e) => e.trigger),
          () => null,
        );
        if (seq !== importSeq.current) return false;
        // A list fetched for a model that is no longer loaded says nothing: the names are reported plainly.
        if (triggers && loadedModelKey(statusRef.current) === modelBefore)
          tiMatch = splitInstalledEmbeddings(tiNames, triggers);
      }
      const merged =
        tagged.loras.length > 0
          ? { ...recipe, loras: [...(Array.isArray(recipe.loras) ? recipe.loras : []), ...tagged.loras] }
          : recipe;
      const settings = recipeSettings(merged, { width, height, steps, guidance });
      const localized = settings.localized_edit;
      const restoredOk = restoreSettings(
        {
          ...settings,
          id: "",
          url: "",
          seed: settings.seed ?? 0,
          created_at: 0,
          localized_edit:
            localized === "annotate" || localized === "paint" || localized === "mask" ? localized : null,
        },
        false,
        "import",
      );
      if (!restoredOk) return false;
      if (settings.seed === null && settings.model_kind !== "connection") setSeed("");
      // A variation seed this model or workflow cannot apply is named below, not left armed (the backend refuses it).
      if (!variationApplies(merged, sdCaps))
        setSdChoice((c) => ({ ...c, variationSeed: "", variationStrength: 0 }));
      const loaded = status?.display_repo_id ?? status?.repo_id ?? null;
      const quant = typeof recipe.gguf_filename === "string" ? recipe.gguf_filename : null;
      if (settings.model && settings.model !== loaded) {
        toast(`Made with ${settings.model}${quant ? ` (${quant})` : ""}`, {
          // Loading a model applies its own default steps and guidance.
          description: "Load that model, then load settings from this image again to reproduce it.",
        });
      } else if (settings.model && status?.loaded) {
        // Same model, another build: null on either side means dense / no quant.
        const differs = (["gguf_filename", "transformer_quant", "text_encoder_quant", "transformer_cache", "attention_backend"] as const).filter(
          (key) =>
            Object.hasOwn(recipe, key) &&
            status[key] !== undefined &&
            (recipe[key] ?? null) !== (status[key] ?? null),
        );
        if (differs.length > 0) {
          toast(
            `Made with ${differs.map((key) => (key === "gguf_filename" ? String(recipe[key] ?? "the dense model") : `${key.replace(/_/g, " ")} ${String(recipe[key] ?? "off")}`)).join(", ")}`,
            { description: "Reload the model with that build to reproduce this image exactly." },
          );
        }
      }
      const notApplied = [
        ...importNotApplied(
          recipe,
          status?.loaded ? status.family : null,
          engineWeightsPrompt(status),
          sdCaps,
          Boolean(status?.loaded && isNativeEngineStatus(status)),
        ),
        ...tagged.unmatched.map((name) => `LoRA ${name} (not installed)`),
        ...lorasOverLimit(merged).map((id) => `LoRA ${id} (over the ${MAX_LORAS} adapter limit)`),
        ...tagged.notes,
        ...shiftNotApplied(recipe, shiftControl),
        ...fastCfgNotApplied(recipe.cfg_interval_end, cfgIntervalSupported),
        ...hiresNotApplied(hiresFromRecipe(settings), status?.loaded ? status.hires : null),
        ...unknownRecipeKeys(recipe),
      ];
      // Restored into the hidden control when this model cannot inpaint or SAM 3 is missing: say so.
      notApplied.unshift(...detailerNotApplied(Boolean(settings.detailer), detailerReady));
      if (tiMatch) {
        const { installed, missing } = tiMatch;
        const resolved = new Map<string, string | null>([
          ...installed.map((n): [string, null] => [textualInversionLabel(n), null]),
          ...missing.map((n): [string, string] => [textualInversionLabel(n), `${textualInversionLabel(n)} (not installed)`]),
        ]);
        const kept = notApplied.flatMap((item) => {
          if (!resolved.has(item)) return [item];
          const label = resolved.get(item);
          return label ? [label] : [];
        });
        notApplied.splice(0, notApplied.length, ...kept);
      }
      const baked = Array.isArray(recipe.baked_loras)
        ? recipe.baked_loras.filter((x): x is string => typeof x === "string")
        : [];
      if (baked.length > 0) notApplied.unshift(`baked LoRAs ${baked.join(", ")} (load-time)`);
      if (typeof recipe.controlnet === "string" && recipe.controlnet) {
        notApplied.unshift(`ControlNet ${recipe.controlnet}`);
      }
      if (status?.loaded && status.supports_lora === false && settings.loras.length > 0) {
        notApplied.unshift("LoRAs");
      }
      if (status?.loaded) {
        const missed = inpaintOptionsNotApplied(settings, status.supports_inpaint_only_masked === true);
        notApplied.unshift(...missed);
        // Named in this toast, so the Only masked effect does not repeat it for this model.
        if (missed.length > 0) onlyMaskedNotified.current = onlyMaskedKeyOf(status);
      }
      if (status?.supports_negative_prompt === false && settings.negative_prompt && settings.guidance > 0) {
        notApplied.unshift("negative prompt");
      }
      if (status?.loaded && samplerOptions.length === 0) {
        if (settings.schedule_type && settings.schedule_type !== AUTOMATIC_SCHEDULE) {
          notApplied.unshift(`schedule ${labelOf(SCHEDULE_LABELS, settings.schedule_type)}`);
        }
        if (settings.sampler && settings.sampler !== DEFAULT_SAMPLER) {
          notApplied.unshift(`sampler ${labelOf(SAMPLER_LABELS, settings.sampler)}`);
        }
      } else if (samplerOptions.length > 0) {
        const offered = samplerOptions.find((o) => o.id === (settings.sampler ?? DEFAULT_SAMPLER));
        if (!offered) {
          notApplied.unshift(`sampler ${labelOf(SAMPLER_LABELS, settings.sampler ?? DEFAULT_SAMPLER)}`);
        } else if (
          settings.schedule_type &&
          !offered.schedule_types.includes(settings.schedule_type)
        ) {
          notApplied.unshift(`schedule ${labelOf(SCHEDULE_LABELS, settings.schedule_type)}`);
        }
      }
      if (notApplied.length > 0 || newerRecipeSchema(recipe)) {
        toast.warning("Some settings in this image were not applied", {
          description:
            (notApplied.length > 0 ? `Not applied: ${notApplied.join(", ")}. ` : "") +
            (newerRecipeSchema(recipe)
              ? "It was made with a newer Unsloth; update to use every setting."
              : "This model or build does not support them."),
        });
      }
      return true;
    },
    [restoreSettings, width, height, steps, guidance, status, samplerOptions, availableLoras, loraCapable, loraCatalogFamily, sdCaps, embeddingsEnabled, shiftControl, cfgIntervalSupported, detailerReady],
  );
  const importSettingsFromFile = useCallback(
    async (file: File | Uint8Array) => {
      let recipe = null;
      try {
        const bytes = file instanceof Uint8Array ? file : new Uint8Array(await file.arrayBuffer());
        recipe = importedRecipe(readEmbeddedRecipe(bytes));
      } catch {
        recipe = null;
      }
      if (!recipe) {
        toast.error("No generation settings found in this image", {
          description: "Images saved by Unsloth, ComfyUI, or tools that write a parameters block can be loaded.",
        });
        return;
      }
      await applyImportedRecipe(recipe);
    },
    [applyImportedRecipe],
  );
  const importSettingsFromText = useCallback(
    async (text: string): Promise<boolean> => {
      const recipe = pastedParameters(text);
      if (!recipe) {
        toast.error("No generation parameters found in that text", {
          description: "Paste the prompt, the Negative prompt: line and the Steps: ... line as AUTOMATIC1111, Forge or Civitai copy them.",
        });
        return false;
      }
      return applyImportedRecipe(recipe);
    },
    [applyImportedRecipe],
  );
  // Desktop: Tauri delivers OS drops as paths and suppresses the DOM drop event.
  const importNativePath = useCallback(
    async (path: string | undefined) => {
      if (!path) return;
      if (!["png", "jpg", "jpeg", "webp"].includes(path.split(".").pop()?.toLowerCase() ?? "")) {
        toast.error("Drop a PNG, JPEG or WebP image to load its settings");
        return;
      }
      try {
        const intent = await registerNativeAttachmentPath(path);
        const file = await readNativeAttachmentFile(intent.path.token);
        await importSettingsFromFile(Uint8Array.from(atob(file.base64), (c) => c.charCodeAt(0)));
      } catch (error) {
        toast.error("Could not read the image", {
          description: error instanceof Error ? error.message : String(error),
        });
      }
    },
    [importSettingsFromFile],
  );
  const previewDropRef = useNativeDropTarget({ onDrop: (paths) => void importNativePath(paths[0]) });
  const onImportDragOver = useCallback((event: DragEvent<HTMLDivElement>) => {
    if (event.dataTransfer.types.includes("Files")) {
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
    }
  }, []);
  const onImportDrop = useCallback(
    (event: DragEvent<HTMLDivElement>) => {
      if (!event.dataTransfer.types.includes("Files")) return;
      // Claimed even for a file this cannot read, or the browser navigates away to it.
      event.preventDefault();
      const file = Array.from(event.dataTransfer.files).find((f) => f.type.startsWith("image/"));
      if (file) {
        void importSettingsFromFile(file);
      } else {
        toast.error("Drop a PNG, JPEG or WebP image to load its settings");
      }
    },
    [importSettingsFromFile],
  );

  // A locked ratio keeps the paired dimension in step; "custom" frees both, Flip swaps W/H. ratioHW is h/w for [a,b].
  const ratioHW = (a: number, b: number) => (portrait ? a / b : b / a);
  const changeAspect = (key: string) => {
    setAspect(key);
    if (key === "custom") return;
    const [a, b] = ASPECT_RATIOS[key];
    setHeight(snapDim(width * ratioHW(a, b), sizeLimits));
  };
  const changeWidth = (v: number) => {
    setWidth(v);
    if (aspect === "custom") return;
    const [a, b] = ASPECT_RATIOS[aspect];
    setHeight(snapDim(v * ratioHW(a, b), sizeLimits));
  };
  const changeHeight = (v: number) => {
    setHeight(v);
    if (aspect === "custom") return;
    const [a, b] = ASPECT_RATIOS[aspect];
    setWidth(snapDim(v / ratioHW(a, b), sizeLimits));
  };
  const flipDimensions = () => {
    setWidth(height);
    setHeight(width);
    setPortrait((p) => !p);
  };

  // Only the newest status ticket may write: an older read can answer after an eject.
  const statusTicket = useRef(0);
  const setStatusIfNewest = useCallback(
    (ticket: number, next: DiffusionStatus) => {
      if (ticket !== statusTicket.current) return;
      setStatus(next);
      // Any accepted status, not only the poll's ready branch: a load that finished while the page was closed.
      setEngineChoices((all) => rememberLoadedEngine(all, next));
    },
    [],
  );

  const refreshStatus = useCallback(async () => {
    // A read during teardown can still see the resident and supersede the unload response.
    if (pendingUnload.current) await pendingUnload.current;
    const ticket = ++statusTicket.current;
    try {
      setStatusIfNewest(ticket, ownDiffusionStatus(await getDiffusionStatus()));
    } catch {
      // Status is best-effort; a failed poll should not surface an error toast.
    }
  }, [setStatusIfNewest]);

  // Starting a training run unloads the image model, so re-read it on the way back to Create.
  const leftForTrain = useRef(false);
  useEffect(() => {
    if (pageMode === "train") {
      leftForTrain.current = true;
      return;
    }
    if (!active || !leftForTrain.current) return;
    leftForTrain.current = false;
    void refreshStatus();
  }, [active, pageMode, refreshStatus]);

  useEffect(() => {
    isMounted.current = true;
    return () => {
      isMounted.current = false;
      pendingConsent.current?.abort();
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
            galleryCache.images.find(
              (image) => image.id === galleryCache.selectedId,
            ) ?? galleryCache.images[0];
          if (initialSelection) await ensureSrc(initialSelection);
        })(),
      ]);
      if (cancelled || initialReadySent.current) return;
      initialReadySent.current = true;
      onInitialReady?.();
    })();
    return () => {
      cancelled = true;
    };
  }, [active, ensureSrc, loadGallery, onInitialReady, refreshStatus]);

  // The indicator eject does not run handleUnload, so mirror it minus the unload.
  useEffect(
    () =>
      subscribeModelEjected("image", () => {
        dropResidentState();
        // That eject cancelled the replacement load, and its progress poll is the only thing that clears
        // `busy`, which dropResidentState just stopped; leaving it set locks the page. Narrowed to
        // "loading" so a generation is left alone, and held until the start settles.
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
    setAspectOpen(false);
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

  // Poll load-progress until the background load reaches "ready" or "error", updating the persistent toast in place.
  const rememberFinishedLoad = useCallback((target: LastLoad, loaded: DiffusionStatus, recovered = false) => {
    if (!matchesRememberedModel(target, loaded)) return;
    const remembered = withEngagedFamily(target, loaded);
    rememberImageModel(remembered);
    setRememberedModel(remembered);
    const files = rememberLoadedImageComponents(target, loaded);
    if (files && recovered) {
      const fill = recoveredComponentFields(componentFieldsShown.current, componentFieldsOwner.current, files, target.kind);
      if (fill.replaceEncoders) setTextEncoderFiles((fill.shown.textEncoderFiles ?? []).join("\n"));
      if (fill.replaceVae) setVaeFile(fill.shown.vaeFile ?? "");
      componentFieldsShown.current = fill.shown;
    }
    if (files) componentFieldsOwner.current = componentFieldsOwnerAfterLoad(componentFieldsShown.current, files, componentFieldsOwner.current, target.kind);
  }, []);

  const pollLoadProgress = useCallback(async () => {
    const seq = cancelSeq.current;
    try {
      const p = await getDiffusionLoadProgress();
      if (seq !== cancelSeq.current) return;
      if (p.phase === "ready") {
        dismissLoadToast();
        const ticket = ++statusTicket.current;
        const loaded = ownDiffusionStatus(await getDiffusionStatus());
        if (seq !== cancelSeq.current) {
          // Cancelled mid-read: drop it, the unload's own response is authoritative.
          return;
        }
        setStatusIfNewest(ticket, loaded);
        if (loaded.loaded && loaded.model_kind === "gguf") {
          const key = engineModelKey(loaded.repo_id, loaded.gguf_filename);
          setEngineChoices((all) => withEngineChoice(all, key, loadedEngineChoice(loaded)));
        }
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
        const started = lastLoad.current;
        const finished = finishedLoadTarget(started, loaded);
        // An incomplete retired-copy snapshot loaded as the base it copies: Reapply and the recall name that base now.
        lastLoad.current = finished ? retiredSnapshotAsLoaded(finished, loaded) : finished;
        if (lastLoad.current) rememberFinishedLoad(lastLoad.current, loaded, finished !== started);
        setBusy(null);
        // A fallback-recipe pick takes the loaded family recipe on an untouched form (else SDXL runs 9 steps, CFG 0).
        const loadedRecipe = loadedRecipeFor(
          pickDefaults.current,
          residentDefaultsKey(
            loaded.repo_id ?? "",
            loaded.base_repo,
            loaded.resolved?.family_override,
            loaded.gguf_filename,
          ),
          loaded.generation_defaults,
        );
        pickDefaults.current = null;
        if (loadedRecipe && !pickRecipeSuperseded.current?.()) {
          setSteps((cur) => (cur === DEFAULT_GEN.steps ? loadedRecipe.steps : cur));
          setGuidance((cur) => (cur === DEFAULT_GEN.guidance ? loadedRecipe.guidance : cur));
        }
        // Load succeeded: the optimistic quant is now the real one, so drop the pending revert.
        quantRevert.current?.commitRecipeClaim?.();
        quantRevert.current = null;
        setPickInFlight(quantRevert.current !== null);
        setPendingModelDefaults(null);
        lastLoadRevert.current = null;
        return;
      }
      if (p.phase === "error") {
        clearPendingImageLoad();
        pendingRecalledGeneration.current = null;
        pendingEvicted.current = [];
        dismissLoadToast();
        if (!offerLoadAnywayFor(p.error, p.error_code)) reportLoadFailure(p.error, "Failed to load model");
        setBusy(null);
        // A load that failed AFTER starting leaves the previous pipeline loaded.
        if (quantRevert.current) {
          revertPick(quantRevert.current);
          quantRevert.current = null;
          setPickInFlight(quantRevert.current !== null);
        }
        if (lastLoadRevert.current) {
          lastLoad.current = lastLoadRevert.current.prev;
          setCanReapply(lastLoadRevert.current.prev != null);
          lastLoadRevert.current = null;
        }
        // And for the Engine select: a worker that failed before publishing leaves the resident provenance, so the
        // seed would not move and the next Reapply would replay the failed pick.
        setEngineSeed("");
        // A failed load may have freed a previously-loaded model, so resync to the real backend state, then snap the
        // Advanced selects to what that state says is loaded.
        void refreshStatus().finally(() => setFailedLoadReseed((n) => n + 1));
        return;
      }
      if (p.phase === null) {
        clearPendingImageLoad();
        pendingRecalledGeneration.current = null;
        pendingEvicted.current = [];
        // No load in flight and nothing loaded: the load was cancelled or evicted. Terminal, else this
        // loop spins forever.
        dismissLoadToast();
        setBusy(null);
        if (quantRevert.current) {
          revertPick(quantRevert.current);
          quantRevert.current = null;
          setPickInFlight(quantRevert.current !== null);
        }
        if (lastLoadRevert.current) {
          lastLoad.current = lastLoadRevert.current.prev;
          setCanReapply(lastLoadRevert.current.prev != null);
          lastLoadRevert.current = null;
        }
        void refreshStatus();
        return;
      }
      // Include bytes_total: the estimate lands as a 0->real jump while the rest holds.
      const sig = `${p.phase}:${p.bytes_downloaded}:${p.bytes_total}`;
      if (sig !== lastLoadSig.current) {
        lastLoadSig.current = sig;
        loadToast.update(p);
      }
    } catch {
      // Transient poll failure: keep trying.
    }
    if (seq !== cancelSeq.current) return;
    pollTimer.current = setTimeout(() => void pollLoadProgress(), 1000);
  }, [dismissLoadToast, refreshStatus, loadToast, offerLoadAnywayFor, rememberFinishedLoad]);

  // The unload failed, so restore the poll and toast. refreshStatus cannot: a first load is not resident.
  const restoreLoadTracking = useCallback(() => {
    loadTrackingRestored.current = true;
    setBusy("loading");
    lastLoadSig.current = null;
    loadToast.open(IDLE_PROGRESS);
    void pollLoadProgress();
  }, [pollLoadProgress, loadToast]);

  // generate-progress carries no terminal record, so refresh the gallery on completion.
  const resumeGeneratePoll = useCallback(() => {
    if (genPollTimer.current) clearInterval(genPollTimer.current);
    if (genVisibilityListener.current)
      document.removeEventListener("visibilitychange", genVisibilityListener.current);
    let pollInFlight = false;
    const watchFinished = createFinishedImageWatch(() => refreshLoadedGallery());
    const pollGenerateOnce = async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        const p = await getGenerateProgress();
        if (isMounted.current) watchFinished(p.finished);
        if (p.active) runTarget.current = p.target ?? undefined;
        if (!p.active) {
          if (genPollTimer.current) clearInterval(genPollTimer.current);
          genPollTimer.current = null;
          if (genVisibilityListener.current) {
            document.removeEventListener("visibilitychange", genVisibilityListener.current);
            genVisibilityListener.current = null;
          }
          if (!isMounted.current) return;
          setBusy((prev) => (prev === "generating" ? null : prev));
          setGenStep(null);
          refreshLoadedGallery();
          void refreshStatus();
          return;
        }
        setGenStep((prev) => {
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
    genPollTimer.current = setInterval(() => void pollGenerateOnce(), 300);
  }, [refreshLoadedGallery, refreshStatus]);

  const imageQueue = useImageQueue(active, (finished) => {
    if (finished.some((job) => job.status === "done")) refreshLoadedGallery();
    let latest: ImageQueueJob | null = null;
    for (const job of finished) {
      if (job.status === "failed") toast.error(job.error ?? "A queued generation failed");
      if (job.status === "done" && queuedHere.current.delete(job.id) && typeof job.seed_used === "number") {
        if (!latest || (job.finished_at ?? 0) > (latest.finished_at ?? 0)) latest = job;
      }
    }
    // Newer than the session seed's run (server clock both sides), as a direct Generate's would be, for Reuse last seed.
    if (latest && (latest.finished_at ?? 0) > sessionSeedAt.current) {
      sessionSeedAt.current = latest.finished_at ?? 0;
      setSessionSeed(latest.seed_used);
    }
  });
  const queueRunningId = runningJob(imageQueue.jobs)?.id ?? null;
  const queueWaiting = queuedJobs(imageQueue.jobs).length > 0;
  if (
    pickedDuringRun &&
    pickReleased({
      statusKnown: generateProbed && imageQueue.polled,
      generating: busy === "generating",
      queueBusy: queueBusy(imageQueue.jobs),
    })
  ) {
    setPickedDuringRun(false);
  }
  useEffect(() => {
    if (busy !== null) return;
    followingJob.current = null;
    localRun.current = false;
  }, [busy]);
  useEffect(() => {
    // Busy on a run this page did not start: it is the queue's running job, so Stop targets it by id.
    if (queueRunningId && busy === "generating" && !localRun.current && followingJob.current !== queueRunningId) {
      // A different job: the previous one's Stop state and in-flight acknowledgement do not carry over.
      if (followingJob.current !== null) resetStopState();
      followingJob.current = queueRunningId;
      return;
    }
    // The followed job ended while another render keeps the page busy: Stop goes back to that render.
    if (!queueRunningId && followingJob.current) followingJob.current = null;
    // Idle with a job running (also after a gap in its progress, e.g. captioning): follow it once it denoises.
    if (!queueRunningId || busy !== null) return;
    let cancelled = false;
    void (async () => {
      try {
        const p = await getGenerateProgress();
        // Not denoising yet: the next queue poll (a new jobs array) asks again.
        if (cancelled || !p.active || !isMounted.current) return;
        resetStopState();
        followingJob.current = queueRunningId;
        runTarget.current = undefined;
        setBusy("generating");
        setGenStep(p);
        resumeGeneratePoll();
      } catch {
        // best-effort, like the mount probe
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [queueRunningId, busy, resumeGeneratePoll, imageQueue.jobs, resetStopState]);

  useEffect(() => {
    void (async () => {
      await refreshStatus();
      // A load runs on the backend as a daemon thread that survives navigation, so resume tracking one still in flight.
      let inFlight = false;
      try {
        const p = await readAfterUnload(pendingUnload, () => getDiffusionLoadProgress());
        inFlight = isLoadInFlightPhase(p.phase);
        if (inFlight) {
          setBusy("loading");
          dismissLoadToast();
          lastLoadSig.current = null;
          loadToast.open(p);
          void pollLoadProgress();
        } else if (p.phase === "ready") {
          const ticket = ++statusTicket.current;
          const loaded = ownDiffusionStatus(await getDiffusionStatus());
          setStatusIfNewest(ticket, loaded);
          const resumed = finishedLoadTarget<LastLoad>(null, loaded);
          if (resumed) {
            lastLoad.current = resumed;
            rememberFinishedLoad(resumed, loaded, true);
          }
        }
      } catch {
        // Resume is best-effort; a failed probe just leaves the idle view.
      }
      if (!inFlight) clearPendingImageLoad();
      setInitialLoadProbe(inFlight ? "loading" : "idle");
      // Resume tracking a generation started elsewhere so the page shows the in-flight run. Mirrors the video page.
      try {
        const g = await readAfterUnload(pendingUnload, getGenerateProgress);
        if (g.active) {
          runTarget.current = g.target ?? undefined;
          setBusy("generating");
          setGenStep(g);
          resumeGeneratePoll();
        }
      } catch {
        // Resume is best-effort; a failed probe just leaves the idle view.
      }
      setGenerateProbed(true);
    })();
    return () => {
      if (pollTimer.current) clearTimeout(pollTimer.current);
      if (genPollTimer.current) clearInterval(genPollTimer.current);
      if (genVisibilityListener.current) {
        document.removeEventListener("visibilitychange", genVisibilityListener.current);
        genVisibilityListener.current = null;
      }
      dismissLoadToast();
    };
  }, [refreshStatus, setStatusIfNewest, dismissLoadToast, pollLoadProgress, resumeGeneratePoll, loadToast, rememberFinishedLoad]);

  // Seed from a resident model's recipe, else flux.1-dev generates garbage at 9 steps.
  const residentSeeded = useRef(false);
  useEffect(() => {
    const repoId = status?.loaded ? status.repo_id : null;
    if (!repoId) return;
    if (lastLoad.current) return;
    const seedKey = `${repoId}\0${residentDefaults}\0${residentSteps}\0${residentGuidance}`;
    if (seededResident.current === seedKey) return;
    seededResident.current = seedKey;
    // Wire Reapply to the resident model too: a pipeline by repo id, a GGUF by repo id + file (so an
    // Engine change on it can take effect). Set before the recipe decision below, a separate question.
    const resident = residentReloadTarget({
      loaded: true,
      repo_id: repoId,
      model_kind: status?.model_kind,
      gguf_filename: status?.gguf_filename,
      display_repo_id: status?.display_repo_id,
      base_repo: status?.base_repo,
      component_files: status?.component_files,
    });
    if (resident) lastLoad.current = resident;
    // A stored recipe is the user's own choice, so it outranks the resident model's defaults on the first seed.
    if (!residentSeeded.current) {
      residentSeeded.current = true;
      if (imagePresets.storedRecipe) return;
    }
    setPendingModelDefaults(null);
    // Its canvas is read from the ENGAGED build, so a declined quant request keeps 1024.
    applyRecipe(localDefaultRecipe);
    setReferenceRaise(null);
  }, [
    applyRecipe,
    localDefaultRecipe,
    imagePresets.storedRecipe,
    residentDefaults,
    residentSteps,
    residentGuidance,
    status?.display_repo_id,
    status?.loaded,
    status?.repo_id,
    status?.base_repo,
    status?.model_kind,
    status?.gguf_filename,
    status?.component_files,
  ]);

  const loadedEngineKey =
    status?.loaded && status.model_kind === "gguf" ? engineModelKey(status.repo_id, status.gguf_filename) : "";
  const loadedEngine = loadedEngineChoice(status);
  // Reseed the select when the loaded build changes, during render rather than in an effect.
  if (engineSeed !== `${loadedEngineKey}|${loadedEngine}`) {
    setEngineSeed(`${loadedEngineKey}|${loadedEngine}`);
    setEngineChoice(loadedEngine);
  }
  const engineForced = status?.engine_forced ?? null;
  const engineStatus = status;
  const engineSelection = useRef({ key: loadedEngineKey, choice: engineChoice, stored: engineChoices, forced: engineForced, status: engineStatus });
  useEffect(() => {
    engineSelection.current = { key: loadedEngineKey, choice: engineChoice, stored: engineChoices, forced: engineForced, status: engineStatus };
  }, [loadedEngineKey, engineChoice, engineChoices, engineForced, engineStatus]);
  // A load's engine: an explicit one it was handed, else the Engine select for the loaded checkpoint, else
  // the choice that checkpoint last loaded with. GGUF only; Auto omits the field.
  const engineFor = useCallback(
    (repoId: string, opts: ImageLoadOptions, advanced: LoadAdvanced) => {
      if (!sendsEngine(opts.kind, opts.filename)) return undefined;
      const { key, choice, stored, status: hostStatus } = engineSelection.current;
      if (advanced.engine) return engineRequestField(hostEngineChoice(advanced.engine, hostStatus));
      const target = engineModelKey(repoId, opts.filename);
      return engineRequestField(hostEngineChoice(target && target === key ? choice : stored[target], hostStatus));
    },
    [],
  );

  // Reseed the Advanced selects from the LOADED build, so a declined request snaps to what
  // engaged and Precision never advertises a scheme the model is not running. Keyed on the
  // LOAD-TIME half of the record: the backend rewrites the speed/attention/cache entries at
  // GENERATION time, and the whole record threw away a Precision picked but not yet loaded.
  // Schemes the loaded (else last planned) family or card refuses: disabled in Precision with the reason, and a held
  // one falls back to Auto rather than being refused at load.
  // A plan's denials die with the resident it was made beside: a load landing, an eject or an eviction drops them.
  const residentPrecisionKey = precisionResidentKey(status);
  useEffect(() => {
    setPlannedPrecisionOptions(null);
  }, [residentPrecisionKey]);
  // And with a failed load, which abandons the pick it planned (the selects snap back to the resident build).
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

  const resolvedKey = status?.loaded ? resolvedSeedKey(status.resolved) : null;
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
      setLoraFuse("auto");
      return;
    }
    if (action !== "record" || !record) return;
    const family = resolvedFamilyOverrideSelection(record.family_override);
    if (family) setFamilyOverride(family);
    const quant = resolvedSelectValue(record.transformer_quant, (v) =>
      // The engaged value spells "no quant" as "off"; the option is "none".
      (["auto", "none", "int8", "fp8", "nvfp4", "mxfp8"] as const).find(
        (o) => o === v || (o === "none" && v === "off"),
      ) ?? null,
    );
    if (quant) setTransformerQuant(quant);
    const encoder = resolvedSelectValue(record.text_encoder_quant, (v) =>
      // "off" maps to Dense, NOT Default, or a pinned Dense would silently take the family scheme.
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
    const fuse = loraFuseSelection(record.lora_fuse);
    if (fuse) setLoraFuse(fuse);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- resolvedKey stands for the record
  }, [resolvedKey, failedLoadReseed]);

  const bakedLorasFor = useCallback(
    (repoId: string, preserveSelection = false): LoraSpecInput[] => {
      const sameTarget = repoId === (lastLoad.current?.repoId ?? status?.repo_id ?? null);
      if (!sameTarget && !preserveSelection) return [];
      // The engine refuses an adapter on a family it cannot adapt, so a kept selection could not be cleared.
      if (sameTarget && status?.loaded && status.engine === "sd_cpp" && !status.supports_lora) return [];
      return loras
        .map((l) => ({ id: l.id.trim(), weight: l.weight }))
        .filter((l) => l.id && l.weight > 0);
    },
    [loras, status?.repo_id, status?.loaded, status?.engine, status?.supports_lora],
  );

  const currentLoadAdvanced = useCallback(
    (repoId: string, familyOverrideRequired = true, preserveSelection = false): LoadAdvanced => {
      const baked = bakedLorasFor(repoId, preserveSelection);
      return {
        cpu_offload: cpuOffload,
        speed_mode: speedMode === "auto" ? undefined : speedMode,
        transformer_quant: transformerQuant === "auto" ? undefined : transformerQuant,
        text_encoder_quant: textEncoderQuant === "auto" ? undefined : textEncoderQuant,
        attention_backend: attentionBackend === "auto" ? undefined : attentionBackend,
        // Always sent: the backend reads "auto" as no per-load override.
        int8_attention: int8Attention,
        // Only an explicit choice: auto leaves the env switch in charge, as on an older backend.
        lora_fuse: loraFuse === "auto" ? undefined : loraFuse,
        memory_mode: memoryMode === "auto" ? undefined : memoryMode,
        transformer_cache: transformerCache === "auto" ? undefined : transformerCache,
        family_override: familyOverrideRequired ? explicitFamily(familyOverride) : undefined,
        loras: baked.length > 0 ? baked : undefined,
        gpu_ids:
          selectedGpu !== "auto" &&
          gpuChoices.some((d) => String(d.index) === selectedGpu)
            ? [Number(selectedGpu)]
            : undefined,
        text_encoder_file: (() => {
          const files = splitComponentFileList(textEncoderFiles);
          return files.length > 0 ? files : undefined;
        })(),
        vae_file: vaeFile.trim() || undefined,
      };
    },
    [
      bakedLorasFor,
      cpuOffload,
      speedMode,
      transformerQuant,
      textEncoderQuant,
      attentionBackend,
      int8Attention,
      loraFuse,
      memoryMode,
      transformerCache,
      familyOverride,
      selectedGpu,
      gpuChoices,
      textEncoderFiles,
      vaeFile,
    ],
  );

  // With the picker hidden, a restored selection the engine refuses would block every retry.
  const dropRefusedLoras = useCallback(
    (err: unknown) => {
      if (loraCapable || !(err instanceof Error) || !isLoraEngineRefusal(err.message)) return;
      setLoras([]);
      toast.info("LoRA selection cleared", {
        description: "Load the model or press Generate again to continue without LoRAs.",
      });
    },
    [loraCapable],
  );

  const handleLoad = useCallback(
    async (
      repoId: string,
      opts: ImageLoadOptions,
      // A staged download plans its files at pick time, so the load must use those values.
      pinned?: LoadAdvanced,
      pickToastId?: string,
      reload = false,
    ): Promise<boolean> => {
      if (reload && pinned) {
        // Baking a LoRA can require dense weights even with both precisions on Auto; a new component file needs fetching.
        if (pinned.loras?.length || pinned.text_encoder_quant || pinned.transformer_quant ||
          pinned.text_encoder_file?.length || pinned.vae_file ||
          status?.resolved?.text_encoder_quant?.source === "explicit" ||
          status?.resolved?.transformer_quant?.source === "explicit") {
          const pending = pendingRecalledGeneration.current;
          if (pending) pending.load = "next";
          const started = await replanReloadRef.current?.(repoId, opts, pinned) ?? false;
          if (!started && pendingRecalledGeneration.current === pending) pendingRecalledGeneration.current = null;
          return started;
        }
        pinned = { ...pinned, local_files_only: true };
      }
      setExternalModelId(null);
      // Cancel any prior poll loop so two cannot run at once.
      if (pollTimer.current) clearTimeout(pollTimer.current);
      // Read BEFORE the start request: a Cancel's unload can reach the backend first and stop nothing.
      const startSeq = cancelSeq.current;
      const startLoad = ++loadSeq.current;
      if (pendingRecalledGeneration.current?.load === "next") pendingRecalledGeneration.current.load = startLoad;
      // An older pick's Load anyway prompt would retry a model this load supersedes.
      dismissLoadAnyway();
      // Published now and settled in the finally below, so a cancel waits for the WHOLE path.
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
      // Snapshot first: a load that fails to START leaves the previous model resident.
      const prevLastLoad = lastLoad.current;
      // A torchao int8/fp8 transformer takes adapters only at LOAD time and /images/generate then
      // rejects a new set, so a reload must keep the selection. Ignored by bf16 / bnb-4bit.
      const picked = pinned ?? currentLoadAdvanced(repoId);
      // A native pick drops what the native engine refuses (explicit precision, separate component files).
      const advanced = nativeLoadAdvanced(
        picked,
        engineFor(repoId, opts, picked),
        engineSelection.current.forced,
        sendsEngine(opts.kind, opts.filename),
      );
      const bakeLoras = advanced.loras ?? [];
      bakedLorasOnLoad.current = bakeLoras.length > 0;
      const componentFiles = componentFileFields(opts.kind, advanced.text_encoder_file, advanced.vae_file);
      const fieldFiles = componentFileFields(opts.kind, picked.text_encoder_file, picked.vae_file);
      opts = { kind: opts.kind, filename: opts.filename, displayRepoId: opts.displayRepoId, baseRepo: opts.baseRepo };
      lastLoad.current = {
        repoId,
        kind: opts.kind,
        filename: opts.filename,
        displayRepoId: opts.displayRepoId,
        baseRepo: opts.baseRepo,
        textEncoderFiles: componentFiles.text_encoder_file,
        vaeFile: componentFiles.vae_file,
        fieldFiles: { textEncoderFiles: fieldFiles.text_encoder_file, vaeFile: fieldFiles.vae_file },
      };
      rememberPendingImageLoad(lastLoad.current);
      setCanReapply(true);
      lastLoadRevert.current = { prev: prevLastLoad };
      const overrideSent = advanced.allow_oversized_load === true || readAllowOversizedLoad();
      const retryPick = pickSeq.current;
      const retryOversized = retryWhileCurrent(
        () => retryPick === pickSeq.current && startLoad === loadSeq.current,
        () => void retryLoadRef.current?.(repoId, opts, { ...picked, allow_oversized_load: true }),
      );
      lastLoadAttempt.current = { overrideSent, retry: retryOversized };
      // The POST may first save the chat model's context; show that on this load's toast meanwhile.
      const savePoll = watchSavingPhase(getDiffusionLoadProgress, () => {
        if (startSeq === cancelSeq.current && startLoad === loadSeq.current) {
          loadToast.update(SAVING_PROGRESS);
        }
      });
      try {
        const startRequest = loadDiffusionModel({
          model_path: repoId,
          display_repo_id: opts.displayRepoId,
          model_kind: opts.kind,
          gguf_filename: opts.filename,
          base_repo: opts.baseRepo,
          hf_token: hfApiToken(getHfToken()),
          engine: engineFor(repoId, opts, advanced),
          cpu_offload: advanced.cpu_offload,
          speed_mode: advanced.speed_mode,
          transformer_quant: sendsTransformerQuant(opts.kind, repoId)
            ? advanced.transformer_quant
            : undefined,
          text_encoder_quant: advanced.text_encoder_quant,
          require_cached_text_encoder: advanced.require_cached_text_encoder,
          planned_te_bf16_auto: advanced.planned_te_bf16_auto,
          local_files_only: advanced.local_files_only,
          attention_backend: advanced.attention_backend,
          int8_attention: advanced.int8_attention,
          lora_fuse: advanced.lora_fuse,
          memory_mode: advanced.memory_mode,
          transformer_cache: advanced.transformer_cache,
          family_override: advanced.family_override,
          loras: bakeLoras.length > 0 ? bakeLoras : undefined,
          gpu_ids: advanced.gpu_ids,
          allow_oversized_load: advanced.allow_oversized_load,
          ...componentFiles,
        });
        const answer = await startRequest;
        pendingEvicted.current = evictedSlotsFrom(answer);
        resyncEvicted(pendingEvicted.current, "image");
      } catch (err) {
        pendingEvicted.current = [];
        clearPendingImageLoad();
        lastLoad.current = prevLastLoad;
        setCanReapply(prevLastLoad != null);
        lastLoadRevert.current = null;
        // A refused load keeps the resident model and its provenance, so the seed would not move: reseed the
        // Engine select from the resident build rather than replay the refused pick on the next Reapply.
        setEngineSeed("");
        dismissLoadToast();
        if (!offerLoadAnywayFor(err)) reportLoadFailure(err, "Failed to start load");
        dropRefusedLoras(err);
        setBusy(null);
        void refreshStatus().finally(() => setFailedLoadReseed((n) => n + 1));
        return settle(false);
      } finally {
        savePoll.stop();
      }
      if (startSeq !== cancelSeq.current) {
        pendingEvicted.current = [];
        // Cancelled during the start request: the unload it sent may have landed before this load
        // registered, leaving it running with no toast and no Cancel. The load exists as of this
        // line, so unload once more, unless a NEWER load has taken the page.
        if (startLoad === loadSeq.current) {
          try {
            await unloadDiffusionModel();
          } catch {
            // Not best-effort: this is the only request that can still stop the load.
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
    [pollLoadProgress, refreshStatus, dismissLoadToast, currentLoadAdvanced, loadToast, pickToast, engineFor, offerLoadAnywayFor, dismissLoadAnyway, dropRefusedLoras, status],
  );

  const applyEditSource = useCallback(
    (dataUrl: string, galleryId?: string) => {
      // FLUX.2 klein edits through Reference; without this fallback the source lands hidden on Create.
      const target: WorkflowId | null = isWorkflowEnabled("edit", supported)
        ? "edit"
        : isWorkflowEnabled("transform", supported)
          ? "transform"
          : isWorkflowEnabled("reference", supported)
            ? "reference"
            : null;
      if (target) setWorkflow(target);
      handleInitChange(dataUrl, galleryId);
      if (target === "edit") {
        toast.success("Image added to Edit. Describe the change and hit Generate.");
      } else if (target === "transform") {
        toast.success("Image added to Transform", {
          description: "The loaded model cannot follow edit instructions, so it redraws the image from your prompt.",
        });
      } else if (target === "reference") {
        toast.success("Image added to Reference. Describe the change and hit Generate.");
      } else {
        toast.info("Image set as the source", {
          description: "The loaded model cannot edit images. Load an edit model, then pick Edit.",
        });
      }
    },
    [supported, setWorkflow, handleInitChange],
  );
  // Only the newest click applies: the gallery fetch can outlive a second one.
  const editRequest = useRef(0);
  const editGalleryImage = useCallback(
    async (image: GalleryImage) => {
      const claimed = ++editRequest.current;
      let dataUrl: string;
      try {
        const blob = await fetchGalleryBlob(image.url);
        dataUrl = await fitImageDataUrl(await blobToDataUrl(blob), MAX_UPLOAD_IMAGE_SIDE);
      } catch (error) {
        if (claimed === editRequest.current) {
          toast.error("Could not open the image for editing", {
            description: error instanceof Error ? error.message : String(error),
          });
        }
        return;
      }
      if (claimed === editRequest.current) applyEditSource(dataUrl, image.id);
    },
    [applyEditSource],
  );
  const makeVideoFrom = async (image: GalleryImage) => {
    const claimed = ++editRequest.current;
    try {
      const dataUrl = await fitImageDataUrl(await blobToDataUrl(await fetchGalleryBlob(image.url)), MAX_UPLOAD_IMAGE_SIDE);
      if (claimed !== editRequest.current) return;
      useVideoStartHandoffStore.getState().offer({ dataUrl });
      void navigateToChat({ to: "/video" });
    } catch (error) {
      if (claimed !== editRequest.current) return;
      toast.error("Could not open the image", {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  };
  const pendingLibraryEdit = useImageEditHandoffStore((s) => s.pending);
  // Held until the loaded model's workflows are known, or a later snap to Create drops the source.
  const capabilitiesKnown = external
    ? supported !== null
    : status !== null && (!status.loaded || supported !== null);
  useEffect(() => {
    if (!pendingLibraryEdit || !capabilitiesKnown) return;
    const source = useImageEditHandoffStore.getState().take();
    if (!source) return;
    editRequest.current += 1;
    applyEditSource(source.dataUrl, source.galleryId);
  }, [pendingLibraryEdit, capabilitiesKnown, applyEditSource]);
  const handleStarter = (entry: StarterEntry, option: StarterOption) => {
    if (busy !== null) return;
    handleModelSelect(option.id, option.meta);
    const target = entry.workflow ?? "create";
    setWorkflow(target);
    setPromptFor(target, (current) => promptAfterStarter(current, entry, currentMediaCatalog().starters));
    if (entry.width && entry.height) {
      setWidth(entry.width);
      setHeight(entry.height);
    }
  };
  const emptyNote = (
    <div className="flex flex-col items-center gap-3 text-muted-foreground">
      <HugeiconsIcon icon={ImageIcon} className="size-12" strokeWidth={1.5} />
      <p className="text-sm">
        {status?.loaded || external ? "Enter a prompt and hit Generate." : "Select image model to create an image"}
      </p>
    </div>
  );
  const emptyStage =
    status !== null && !status.loaded && !external && busy === null ? (
      <StarterGallery scope="image" host={hostClass} onStart={handleStarter} fallback={emptyNote} />
    ) : (
      emptyNote
    );
  const editImageItem = (image: GalleryImage) => (
    <EditImageMenuItem
      onClick={() => void editGalleryImage(image)}
      onMakeVideo={() => void makeVideoFrom(image)}
    />
  );
  // Refreshed after every commit, read only from tile event handlers, so new page closures never re-render a tile.
  const [stripTileActions] = useState(() => new StripTileActionsBox());
  useLayoutEffect(() => {
    stripTileActions.set({
      tileProps: stripReorder.tileProps,
      select: pickImage,
      setMenuId: setTileMenuId,
      togglePin: (id, pinned) => void handleTogglePin(id, pinned),
      archive: (id) => void handleArchive(id),
      remove: (id) => void handleDelete(id),
      download: (image) => void handleQuickDownload(image),
      addToProject: addGalleryImageToProject,
      toggleFavorite,
      editImage: (image) => void editGalleryImage(image),
      makeVideo: (image) => void makeVideoFrom(image),
    });
  });
  const { openCrop: openInpaintCrop, cropDialog: inpaintCropDialog } = useImageCrop(
    initImage,
    handleInitChange,
    "Source image",
  );

  const pendingStagedLoad = useRef<{
    repoId: string;
    opts: ImageLoadOptions;
    // Staging does not set `busy`, so the user can change settings while the download runs.
    advanced: LoadAdvanced;
    token: number;
    toastId?: string;
  } | null>(null);
  const handleLoadRef = useRef(handleLoad);
  useEffect(() => {
    retryLoadRef.current = handleLoad;
  }, [handleLoad]);
  handleLoadRef.current = handleLoad;
  // Both diffusion pages stay mounted and a load evicts the GPU holder, so defer until visible.
  const stagedLoadDeferred = useRef(false);
  // `owned` is read BEFORE the call, so a newer pick's label is left alone.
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
          setPickInFlight(quantRevert.current !== null);
        }
        if (stagedQuantRevert.current === owned) stagedQuantRevert.current = null;
      });
    },
    [pickGuard, revertPick, pickToast],
  );
  const downloadOnlyPlans = useRef<StagedDownloadEntry[][]>([]);
  const pendingLoadEntries = useRef<StagedDownloadEntry[] | null>(null);
  const stagedPlan = useRef<"download" | { token: number } | null>(null);

  const { stage, progress: stagedProgress } = useStagedDownload({
    scopeId: "diffusion",
    onReady: () => {
      if (stagedPlan.current === "download") {
        finishDownloadOnlyPlan();
        return;
      }
      const finished =
        pendingStagedLoad.current?.token === stagedPlan.current?.token
          ? pendingStagedLoad.current
          : null;
      if (finished) {
        pendingLoadEntries.current = null;
      }
      stagedPlan.current = null;
      if (startQueuedDownload()) {
        pickToast.setPhase(finished?.toastId, "waiting");
        return;
      }
      resumePendingLoad();
    },
    onCancelled: () => {
      const cancelled = stagedPlan.current;
      if (cancelled === "download") {
        finishDownloadOnlyPlan();
        return;
      }
      stagedPlan.current = null;
      if (pendingStagedLoad.current?.token !== cancelled?.token) {
        startQueuedDownload();
        return;
      }
      pendingLoadEntries.current = null;
      if (pendingRecalledGeneration.current?.load === "next") pendingRecalledGeneration.current = null;
      pickToast.dismiss(pendingStagedLoad.current?.toastId);
      pendingStagedLoad.current = null;
      stagedLoadDeferred.current = false;
      // The canceled pick planned the Precision denials; the resident build's status describes the next load again.
      setPlannedPrecisionOptions(null);
      // Staging starts no load, so the optimistic label must be reverted here, for this job's pick only.
      if (quantRevert.current && quantRevert.current === stagedQuantRevert.current) {
        revertPick(quantRevert.current);
        quantRevert.current = null;
        setPickInFlight(quantRevert.current !== null);
      }
      stagedQuantRevert.current = null;
      startQueuedDownload();
    },
  });
  usePickToastProgress(pickToast, stagedProgress);

  function planKey(entries: StagedDownloadEntry[]) {
    return JSON.stringify(
      entries.map((e) => [e.repoId, e.ggufFilename ?? "", [...e.files].sort()]).sort(),
    );
  }

  function queuedDownloadKeys() {
    return new Set(downloadOnlyPlans.current.map(planKey));
  }

  function startQueuedDownload() {
    const next = downloadOnlyPlans.current[0];
    if (!next) return false;
    stagedPlan.current = "download";
    stage(next);
    return true;
  }

  function finishDownloadOnlyPlan() {
    stagedPlan.current = null;
    downloadOnlyPlans.current.shift();
    if (startQueuedDownload()) return;
    resumePendingLoad();
  }

  function resumePendingLoad() {
    const entries = pendingLoadEntries.current;
    const pending = pendingStagedLoad.current;
    if (!pending || !pickGuard.isLatest(pending.token)) {
      pendingLoadEntries.current = null;
      pickToast.dismiss(pending?.toastId);
      return;
    }
    if (entries) {
      stagedPlan.current = { token: pending.token };
      pickToast.setPhase(pending.toastId, "downloading", stage(entries));
    } else if (!active) {
      stagedLoadDeferred.current = true;
      pickToast.setPhase(pending.toastId, "ready");
    } else {
      runStagedLoad(pending);
    }
  }

  useEffect(() => {
    if (!active || !stagedLoadDeferred.current) return;
    stagedLoadDeferred.current = false;
    const pending = pendingStagedLoad.current;
    if (pending) runStagedLoad(pending);
  }, [active, runStagedLoad]);

  // Image models can need a separate text encoder/VAE repo, so plan on every Hub pick.
  const requestDownloadPlan = useCallback(
    (
      repoId: string,
      opts: ImageLoadOptions,
      picked: LoadAdvanced,
      displayRepoId?: string,
    ) => {
      // Normalised exactly as handleLoad does, so the plan describes the load that will run.
      const advanced = nativeLoadAdvanced(
        picked,
        engineFor(repoId, opts, picked),
        engineSelection.current.forced,
        sendsEngine(opts.kind, opts.filename),
      );
      return getDiffusionDownloadPlan({
        model_path: repoId,
        // A retired copy's snapshot plans as its path: the display id lets the plan redirect it as the load will.
        ...(displayRepoId ? { display_repo_id: displayRepoId } : {}),
        gguf_filename: opts.filename,
        base_repo: opts.baseRepo,
        model_kind: opts.kind,
        // Must match what handleLoad sends, or a gated base plans no companion.
        hf_token: hfApiToken(getHfToken()),
        engine: engineFor(repoId, opts, advanced),
        cpu_offload: advanced.cpu_offload,
        speed_mode: advanced.speed_mode,
        transformer_quant: sendsTransformerQuant(opts.kind, repoId)
          ? advanced.transformer_quant
          : undefined,
        text_encoder_quant: advanced.text_encoder_quant,
        memory_mode: advanced.memory_mode,
        family_override: advanced.family_override,
        // A baked LoRA always runs the dense build path, which changes the file set.
        loras: advanced.loras,
        gpu_ids: advanced.gpu_ids,
        // A Load anyway retry sends it on the plan too, or the plan refuses the pick again.
        allow_oversized_load: advanced.allow_oversized_load,
        ...componentFileFields(opts.kind, advanced.text_encoder_file, advanced.vae_file),
      });
    },
    [engineFor],
  );

  const loadOrStage = useCallback(
    async (
      repoId: string,
      opts: ImageLoadOptions,
      source: ModelSelectorChangeMeta["source"] = "hub",
      token?: number,
      familyOverrideRequired = false,
      downloadSnapshot?: LoadAdvanced,
      // A reload of the resident model loads whatever the picker's Load / Download only action says.
      forceLoad = false,
      reloadSnapshot?: LoadAdvanced,
    ): Promise<boolean> => {
      const downloadOnly =
        downloadSnapshot !== undefined || (!forceLoad && modelSelectionAction === "download");
      // Read before the first await: a confirmed Load anyway retry sets it only around this call.
      const oversizedRetry = oversizedLoadOnce.current && !downloadOnly;
      // Staging never sets `busy`, so a second pick passes the guard while this plan is in flight, and
      // plans resolve in response order rather than pick order. Bumped before the non-hub return too, so
      // a local pick invalidates an in-flight hub plan. Never for a download-only pick: it supersedes
      // nothing, and retiring the sequence made the load it interrupted fail its own stale check below
      // and return silently, leaving the selected model neither staged nor loaded.
      const pick = downloadOnly ? pickSeq.current : ++pickSeq.current;
      if (!downloadOnly) dismissLoadAnyway();
      // The previous pick's staged intent dies with it: a pick that stages nothing never calls
      // stage(), so the queue keeps the older job and its onReady loads the abandoned model.
      // Only load intents have an owner; a download-only pick holds no token and answers true.
      const owns = () => token === undefined || downloadOnly || pickGuard.holds(token);
      // Hidden mid-plan (pickGuard.release) and still the newest pick: nothing else settles it, so take it back.
      const dropReleasedPick = (owned: PickRevert | null) => {
        if (downloadOnly || downloadSnapshot || pick !== pickSeq.current) return;
        if (!pickReleasedWhileNewest(pickGuard, token)) return;
        if (owned && quantRevert.current === owned) {
          revertPick(owned);
          quantRevert.current = null;
          setPickInFlight(quantRevert.current !== null);
        }
      };
      // A download-only pick must not retire a staged load, or that model never loads.
      if (!downloadSnapshot && !downloadOnly) {
        pendingStagedLoad.current = null;
        pendingLoadEntries.current = null;
        stagedLoadDeferred.current = false;
        stagedQuantRevert.current = null;
        pickToast.dismissAll();
        if (!owns()) {
          dropReleasedPick(quantRevert.current);
          return true;
        }
      }
      const picked = reloadSnapshot || downloadSnapshot || downloadOnly ? null : pickComponentFiles({ repoId, ...opts });
      const withPicked = (a: LoadAdvanced): LoadAdvanced =>
        picked
          ? {
              ...a,
              text_encoder_file: picked.textEncoderFiles?.length ? picked.textEncoderFiles : undefined,
              vae_file: picked.vaeFile || undefined,
            }
          : a;
      // ONE snapshot for the plan and the load it fires: the download runs for minutes without setting `busy`.
      let advanced = reloadSnapshot ?? downloadSnapshot ?? withPicked(currentLoadAdvanced(repoId, familyOverrideRequired));
      // Only the backend knows if a retired FLUX.3 copy is complete: plan it so an incomplete one stages its base.
      const retiredSnapshot = isRetiredCopySnapshot({ repoId, displayRepoId: opts.displayRepoId });
      if (retiredSnapshot) source = "hub";
      const localPipeline = source === "local" && opts.kind === "pipeline" && !downloadOnly;
      // The retry's override rides the same snapshot, so its plan and its load both carry it.
      if (oversizedRetry) advanced = { ...advanced, allow_oversized_load: true };
      // Resolve the engine into the snapshot, so the plan and the load it fires cannot read different selects.
      if (!advanced.engine && sendsEngine(opts.kind, opts.filename)) {
        advanced = { ...advanced, engine: engineFor(repoId, opts, advanced) ?? "auto" };
      }
      if (source !== "hub" && !downloadOnly) {
        // Even a self-contained local pipeline can have a new Hub adapter.
        if (source !== "local" || (localPipeline && !advanced.loras?.length)) {
          return handleLoadRef.current(repoId, opts, reloadSnapshot ? { ...advanced, local_files_only: true } : advanced);
        }
      }
      // Label with the repo actually fetched (a vendor id's unsloth mirror), not the picked id.
      const showPickToast = () => pickToast.show(downloadRepoIdFor(opts.displayRepoId ?? repoId, currentMediaCatalog().image));
      let pickToastId = downloadOnly ? undefined : showPickToast();
      // Read before the await: a pick made meanwhile replaces quantRevert. Download-only owns no slot.
      const ownRevert = downloadSnapshot || downloadOnly ? null : quantRevert.current;
      // Acted on outside the try: a throwing refusal would otherwise fall through to the load.
      let incompatible: string | null = null;
      let incompatibleCode: string | null = null;
      const controller = downloadOnly ? null : new AbortController();
      if (controller) {
        pendingConsent.current?.abort();
        pendingConsent.current = controller;
      }
      const superseded = () => !downloadOnly && (controller?.signal.aborted || pick !== pickSeq.current || !owns());
      const planFor = async (advanced: LoadAdvanced) => {
        const plan = await withSettledVramBudget(() =>
          retiredSnapshot
            ? requestDownloadPlan(repoId, opts, advanced, opts.displayRepoId)
            : requestDownloadPlan(localPipeline ? repoId : opts.displayRepoId ?? repoId, opts, advanced),
        );
        // A pinned snapshot needs only its companions. A retired snapshot needs every returned file.
        const entries = retiredSnapshot
          ? diffusionStagingEntries(plan.entries, repoId, { filename: opts.filename })
          : diffusionStagingEntries(plan.entries, repoId, opts);
        return { plan, entries };
      };
      let planned = false;
      try {
        let { plan, entries } = await planFor(advanced);
        planned = true;
        if (controller && !superseded() && !plan.incompatible_reason) {
          if (plan.plan_failed && entries.length > 0) {
            pickToast.dismiss(pickToastId);
            setPlannedPrecisionOptions(null);
            toast.error("Some required files could not be checked. Try selecting the model again.");
            return false;
          }
          // A pinned pipeline plans by logical id but loads a local folder with its own encoder.
          const pinnedPipeline = localPipeline || (opts.kind === "pipeline" && opts.displayRepoId && !retiredSnapshot);
          const canUpgrade = !pinnedPipeline && canChooseImageEncoder(plan)
            && (!advanced.text_encoder_quant || advanced.text_encoder_quant === "auto")
            && !advanced.text_encoder_file?.length && advanced.engine !== "sd_cpp";
          if (plan.planned_te_bf16_auto && !plan.plan_failed && !pinnedPipeline) {
            advanced = { ...advanced, planned_te_bf16_auto: true, local_files_only: true };
          }
          if (canUpgrade || entries.length > 0) {
            pickToast.dismiss(pickToastId);
            pickToastId = undefined;
            const choice = await requestConsent({
              model: opts.displayRepoId ?? repoId,
              plan,
              entries,
              signal: controller.signal,
              getUpgrade: canUpgrade ? () => planFor({ ...advanced, text_encoder_quant: "int8" }) : undefined,
            });
            if (!choice && !superseded()) {
              setPlannedPrecisionOptions(null);
              return false;
            }
            if (choice) {
              ({ plan, entries } = choice);
              // Once the approved files are staged, the load must not fetch anything else.
              advanced = { ...advanced, local_files_only: true };
              if (canUpgrade) {
                advanced = choice.upgrade
                  ? { ...advanced, text_encoder_quant: "int8", require_cached_text_encoder: "int8" }
                  : { ...advanced, require_cached_text_encoder: "fp8" };
              }
            }
          }
        }
        // Only load intents are superseded; accepted downloads keep their own plans.
        if (superseded()) {
          pickToast.dismiss(pickToastId);
          dropReleasedPick(ownRevert);
          return true;
        }
        if (!downloadOnly) {
          setPlannedPrecisionOptions({
            gpu: gpuSelectionKey(advanced.gpu_ids),
            options: plan.precision_options ?? null,
            repos: [repoId, opts.displayRepoId],
          });
        }
        if (downloadOnly && plan.plan_failed) {
          throw new Error("Required asset metadata is incomplete. Retry when it is available.");
        }
        incompatible = plan.incompatible_reason ?? null;
        incompatibleCode = plan.incompatible_code ?? null;
        if (!incompatible && entries.length > 0) {
          if (!downloadOnly) {
            pickToastId ??= showPickToast();
            pendingStagedLoad.current = {
              repoId,
              opts,
              advanced,
              token: token ?? pickGuard.claim(),
              toastId: pickToastId,
            };
            stagedQuantRevert.current = ownRevert;
          }
          if (downloadOnly) {
            // Same files queued twice would download twice and the second start could come back "busy".
            if (queuedDownloadKeys().has(planKey(entries))) return true;
            downloadOnlyPlans.current.push(entries);
            if (stagedPlan.current === null) {
              stagedPlan.current = "download";
              stage(entries);
            }
          } else {
            pendingLoadEntries.current = entries;
            const pending = pendingStagedLoad.current;
            // Keep companion downloads tied to the pick even when hosted in a different repo.
            const downloadName = stagedDownloadLabel(entries, opts.displayRepoId ?? repoId);
            if (downloadOnlyPlans.current.length === 0 && pending) {
              stagedPlan.current = { token: pending.token };
              pickToast.setPhase(pickToastId, "downloading", stage(entries), downloadName);
            } else {
              pickToast.setPhase(pickToastId, "queued", undefined, downloadName);
            }
          }
          return true;
        }
      } catch (error) {
        if (superseded()) {
          pickToast.dismiss(pickToastId);
          dropReleasedPick(ownRevert);
          return true;
        }
        // Not a plan failure: the fallback load below would run on the budget the user replaced.
        if (error instanceof VramBudgetSaveError) {
          pickToast.dismiss(pickToastId);
          if (ownRevert && quantRevert.current === ownRevert) {
            revertPick(ownRevert);
            quantRevert.current = null;
            setPickInFlight(quantRevert.current !== null);
          }
          toast.error(error.message);
          return true;
        }
        if (downloadOnly) {
          toast.error("Could not plan the download", {
            description: error instanceof Error ? error.message : "Try selecting the model again.",
          });
          dropRefusedLoras(error);
          return true;
        }
        // A dialog or staging error must never fall through to an unapproved inline download.
        if (planned) {
          pickToast.dismiss(pickToastId);
          setPlannedPrecisionOptions(null);
          toast.error("Some required files could not be checked. Try selecting the model again.");
          return false;
        }
      } finally {
        if (pendingConsent.current === controller) pendingConsent.current = null;
      }
      if (incompatible) {
        pickToast.dismiss(pickToastId);
        const overrideSent = advanced.allow_oversized_load === true || readAllowOversizedLoad();
        if (!downloadOnly && shouldOfferLoadAnyway({ code: incompatibleCode, overrideSent })) {
          const retrySource = source;
          offerLoadAnyway(incompatible, retryWhileCurrent(() => pick === pickSeq.current, () => {
            oversizedLoadOnce.current = true;
            try {
              void loadOrStageRef.current(repoId, opts, retrySource, undefined, familyOverrideRequired, undefined, true, reloadSnapshot);
            } finally {
              oversizedLoadOnce.current = false;
            }
          }));
        } else {
          toast.error(incompatible);
        }
        return downloadOnly;
      }
      if (downloadOnly) {
        toast.info("No downloads were planned for this selection");
        return true;
      }
      // No approved transfer: load cached files only, even if the Hub is reachable again.
      advanced = { ...advanced, local_files_only: true };
      return handleLoadRef.current(repoId, opts, advanced, pickToastId);
    },
    [stage, currentLoadAdvanced, pickComponentFiles, requestDownloadPlan, requestConsent, modelSelectionAction, pickGuard, revertPick, pickToast, engineFor, offerLoadAnyway, dismissLoadAnyway, dropRefusedLoras],
  );
  const loadOrStageRef = useRef(loadOrStage);
  useEffect(() => {
    loadOrStageRef.current = loadOrStage;
    replanReloadRef.current = (repoId, opts, snapshot) =>
      loadOrStage(repoId, opts, reloadSource(repoId), undefined, true, undefined, true, snapshot);
  }, [loadOrStage]);

  const resolveDownloadFootprint = useCallback(
    async (repoId: string, meta: ModelSelectorChangeMeta) => {
      if (!meta.ggufFilename) return null;
      const opts = { kind: "gguf", filename: meta.ggufFilename } as const;
      const advanced = currentLoadAdvanced(repoId, false);
      const { files } = componentFilesForModel(
        { textEncoderFiles: splitComponentFileList(textEncoderFiles), vaeFile: vaeFile.trim() },
        componentFieldsOwner.current,
        { repoId, ...opts },
      );
      const plan = await requestDownloadPlan(
        repoId,
        opts,
        modelSelectionAction === "download"
          ? advanced
          : {
              ...advanced,
              text_encoder_file: files.textEncoderFiles?.length ? files.textEncoderFiles : undefined,
              vae_file: files.vaeFile || undefined,
            },
      );
      const requiredBytes = plan.required_bytes ?? 0;
      if (requiredBytes <= 0) return null;
      return {
        requiredBytes,
        checkpointBytes:
          plan.checkpoint_bytes ?? meta.expectedBytes ?? 0,
      };
    },
    [currentLoadAdvanced, requestDownloadPlan, pickGuard, stage, modelSelectionAction, textEncoderFiles, vaeFile],
  );

  const beginPick = useCallback(() => {
    pendingRecalledGeneration.current = null;
    pickSeq.current += 1;
    pendingStagedLoad.current = null;
    pendingLoadEntries.current = null;
    stagedLoadDeferred.current = false;
    stagedQuantRevert.current = null;
    pickToast.dismissAll();
    dismissLoadAnyway();
  }, [pickToast, dismissLoadAnyway]);

  // The backend rejects a gguf load with no filename, so name the file from the listing first.
  const loadGgufRepoPick = useCallback(
    async (
      repoId: string,
      quantHint: string | null,
      source: ModelSelectorChangeMeta["source"] = "hub",
      localPath?: string | null,
      effectiveFamilyOverride = familyOverride,
    ): Promise<boolean> => {
      const downloadOnly = modelSelectionAction === "download";
      const token = downloadOnly ? 0 : pickGuard.claim();
      const downloadSnapshot = downloadOnly ? currentLoadAdvanced(repoId, false) : undefined;
      const isCurrent = () => isMounted.current &&
        (downloadOnly || pickGuard.holds(token));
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
          toast.error(downloadOnly
            ? "Pick a quantization for this model to download it"
            : "Pick a quantization for this model to load it"),
        onResolved: (filename) => {
          if (downloadOnly) return;
          quantRevert.current = revert;
          setPickInFlight(quantRevert.current !== null);
          setQuant(quantHint ?? filename);
          applyImageModelDefaults(repoId, effectiveFamilyOverride, false, filename);
        },
        onNotStarted: () => {
          if (!downloadOnly && quantRevert.current === revert) {
            revertPick(revert);
            quantRevert.current = null;
            setPickInFlight(quantRevert.current !== null);
          }
        },
        load: (filename) =>
          loadOrStage(repoId, { kind: "gguf", filename }, source, token, false, downloadSnapshot),
      });
    },
    [applyImageModelDefaults, currentLoadAdvanced, loadOrStage, modelSelectionAction, pickGuard, quant, revertPick],
  );

  // Both pages stay mounted, so a hidden page must not load after the user switched.
  useEffect(() => {
    if (!active) {
      pickGuard.release();
      pendingConsent.current?.abort();
    }
  }, [active, pickGuard]);

  // Not `strict: false`: that resolves the ROOT match, and /hub uses the same param.
  const routeSearch = useSearch({ from: "/images", shouldThrow: false });
  const navigateSelf = useNavigate();
  const handledRouteModel = useRef<string | null>(null);
  useEffect(() => {
    if (!active) return;
    if (!imagePresets.hydrated) return;
    const wanted = routeSearch?.model;
    // Release the marker once the query is gone, or re-picking the same file is a dead click.
    if (!wanted) {
      handledRouteModel.current = null;
      return;
    }
    // `routeSearch` is rebuilt every render, so depend on the two fields.
    const routed = { quant: routeSearch?.quant, ggufQuant: routeSearch?.ggufQuant };
    const routedFilename = routedImageFilename(routed);
    const routedLabel = routedFilename ? null : routedGgufLabel(routed);
    const key = `${wanted}|${routeSearch?.quant ?? ""}|${routeSearch?.ggufQuant ?? ""}`;
    if (handledRouteModel.current === key) return;
    handledRouteModel.current = key;
    if (modelLinkedFromOutside(wanted)) {
      const linked = { model: wanted, quant: routeSearch?.quant, ggufQuant: routeSearch?.ggufQuant };
      void navigateSelf({ to: "/images", search: {}, replace: true });
      confirmLinkedModel(wanted, () => void navigateSelf({ to: "/images", search: linked, replace: true }));
      return;
    }
    // A Download only arrival owns nothing and must leave a staging load its claim.
    const downloadOnlyPick = modelSelectionAction === "download";
    const token = downloadOnlyPick ? undefined : pickGuard.claim();
    if (!downloadOnlyPick) {
      setFamilyOverride("auto");
      setExternalModelId(null);
    }
    void navigateSelf({ to: "/images", search: {}, replace: true });
    if (routedLabel) {
      void Promise.resolve().then(() =>
        loadGgufRepoPick(wanted, routedLabel, "hub", null, "auto"),
      );
      return;
    }
    const pick = diffusionRoutePick(
      wanted,
      routedFilename ?? undefined,
      loadSpecFor(wanted, currentMediaCatalog().image),
    );
    if (pick.opts.kind === "gguf" && !pick.opts.filename) {
      void Promise.resolve().then(() => loadGgufRepoPick(pick.repoId, null, "hub", null, "auto"));
      return;
    }
    const revert: PickRevert | null = downloadOnlyPick
      ? null
      : (quantRevert.current ?? { prev: quant, steps, guidance });
    if (revert) {
      quantRevert.current = revert;
      setPickInFlight(quantRevert.current !== null);
      setQuant(pick.opts.kind === "pipeline" ? null : (pick.opts.filename ?? null));
      applyImageModelDefaults(
        wanted,
        "auto",
        false,
        pick.opts.kind === "pipeline" ? null : (pick.opts.filename ?? null),
      );
    }
    void loadOrStage(pick.repoId, pick.opts, "hub", token).then((started) => {
      if (!started && revert && token !== undefined && pickGuard.holds(token) && quantRevert.current === revert) {
        revertPick(revert);
        quantRevert.current = null;
        setPickInFlight(quantRevert.current !== null);
      }
    });
  }, [
    active,
    applyImageModelDefaults,
    imagePresets.hydrated,
    routeSearch?.model,
    routeSearch?.quant,
    routeSearch?.ggufQuant,
    loadOrStage,
    loadGgufRepoPick,
    modelSelectionAction,
    navigateSelf,
    pickGuard,
    quant,
    revertPick,
  ]);

  // A counter, not effect cleanup, retires a lookup: clearing the query must not cancel its own.
  const routedItem = active ? routeSearch?.item : undefined;
  const routedLookup = useRef(0);
  useEffect(() => {
    if (!active) routedLookup.current += 1;
  }, [active]);
  useEffect(() => {
    if (!routedItem) return;
    const lookup = ++routedLookup.current;
    void navigateSelf({ to: "/images", search: {}, replace: true });
    void loadGalleryUntil({
      has: () => galleryCache.images.some((entry) => entry.id === routedItem),
      count: () => galleryCache.images.length,
      hasMore: () => galleryCache.hasMore,
      refresh: loadGallery,
      loadMore,
      busy: () => loadingMore.current,
      cancelled: () => lookup !== routedLookup.current,
    }).then((found) => {
      if (lookup !== routedLookup.current) return;
      if (found) {
        pickImage(routedItem);
        setStageOpen(true);
      } else {
        toast(translate("library.toast.imageNotFound"), {
          description: translate("library.toast.notFoundDescription"),
        });
      }
    });
  }, [routedItem, navigateSelf, loadGallery, loadMore, pickImage]);

  // `keepLoras` carries the selection even when this page did not load the resident model.
  const reapplyLoad = useCallback((keepLoras: boolean): boolean => {
    // Against the current status: another client may have replaced the model this page last loaded.
    const l = reapplyTarget(lastLoad.current, status);
    if (!l) return false;
    const opts = { kind: l.kind, filename: l.filename, displayRepoId: l.displayRepoId, baseRepo: l.baseRepo };
    // An engine change reads the other engine's companion files: plan and stage them first.
    if (reapplyChangesEngine(engineChoice, status)) {
      void loadOrStage(l.repoId, opts, reloadSource(l.repoId), undefined, true, undefined, true).then((started) => {
        // A stage that never loads must not leave a Generate waiting for some later load.
        if (!started && pendingRecalledGeneration.current?.load === "next") pendingRecalledGeneration.current = null;
      });
      return true;
    }
    const files = pickComponentFiles({ repoId: l.repoId, kind: l.kind, filename: l.filename });
    void handleLoad(l.repoId, opts, {
      ...currentLoadAdvanced(l.repoId, true, keepLoras),
      text_encoder_file: files.textEncoderFiles?.length ? files.textEncoderFiles : undefined,
      vae_file: files.vaeFile || undefined,
    }, undefined, true);
    return true;
  }, [currentLoadAdvanced, engineChoice, handleLoad, loadOrStage, pickComponentFiles, status]);
  const handleReapply = useCallback(() => {
    reapplyLoad(false);
  }, [reapplyLoad]);

  const reloadPending = usePendingReload({
    loaded: status?.loaded === true,
    loading: busy === "loading",
    build: `${status?.resident_load_id ?? ""}|${status?.repo_id}|${status?.gguf_filename ?? ""}|${resolvedKey}`,
    settings: {
      cpuOffload,
      speedMode,
      transformerQuant,
      textEncoderQuant,
      attentionBackend,
      int8Attention,
      loraFuse,
      memoryMode,
      transformerCache,
      familyOverride,
      selectedGpu,
      engineChoice,
      textEncoderFiles,
      vaeFile,
    },
    engaged: {
      transformerQuant: clipPrecisionSelection(status?.transformer_quant, status?.model_kind),
      textEncoderQuant: clipTextEncoderPrecisionSelection(status?.text_encoder_quant, status?.model_kind),
    },
  });

  // INT8 / FP8 builds take LoRAs only at load: reload via the Reapply path, then generate.
  const reloadWithLoras = useCallback(
    (thenGenerate: boolean) => {
      if (busy !== null || !status?.loaded || !status.repo_id) return;
      const kind = status.model_kind;
      const resumable =
        kind === "pipeline" || ((kind === "gguf" || kind === "single_file") && Boolean(status.gguf_filename));
      if (thenGenerate && resumable) {
        const model = withEngagedFamily(
          lastLoad.current && matchesRememberedModel(lastLoad.current, status)
            ? lastLoad.current
            : { repoId: status.repo_id, kind, filename: status.gguf_filename ?? undefined },
          status,
        );
        pendingRecalledGeneration.current = {
          model,
          load: "next",
          workflow,
          allowOversized: oversizedOnce.current,
        };
      }
      if (!reapplyLoad(true)) {
        pendingRecalledGeneration.current = null;
        toast.error(LORA_RELOAD_TITLE, { description: "Load the model again with the LoRAs selected." });
        return;
      }
      toast.info("Reloading the model with your LoRAs", {
        id: "images-lora-reload",
        description:
          thenGenerate && resumable
            ? "Quantized builds take LoRAs only when they load. Generate runs once the model is ready."
            : "Quantized builds take LoRAs only when they load.",
      });
    },
    [busy, status, workflow, reapplyLoad],
  );

  // The LoRA note's action: the same GGUF pick, on the native engine. A resident model the page did not load
  // reloads from its status, which names the checkpoint.
  const handleNativeReload = useCallback(() => {
    const l = nativeReloadTarget(lastLoad.current, status);
    if (!l) return;
    setEngineChoice("sd_cpp");
    // Now, not on the next render: the plan and the staged snapshot read the select through this ref.
    engineSelection.current = { ...engineSelection.current, choice: "sd_cpp" };
    // Through the plan, which stages the native companions (VAE / text encoders) the diffusers load never fetched.
    void loadOrStage(
      l.repoId,
      { kind: l.kind, filename: l.filename, displayRepoId: l.displayRepoId, baseRepo: l.baseRepo },
      reloadSource(l.repoId),
      undefined,
      true,
      undefined,
      true,
    );
  }, [loadOrStage, status]);

  // Every pick supersedes the previous one; direct-local branches bypass loadOrStage.
  const abandonPick = useCallback(() => {
    if (quantRevert.current) {
      revertPick(quantRevert.current);
      quantRevert.current = null;
      setPickInFlight(quantRevert.current !== null);
    }
  }, [revertPick]);

  const handleModelSelect = useCallback(
    (id: string, meta: ModelSelectorChangeMeta) => {
      // A Download only selection does not take over the page, or a staged load never loads.
      const downloadOnlyPick = modelSelectionAction === "download";
      // The backend 409s a second load; download-only picks submit none, so allow them.
      if (busy !== null && !downloadOnlyPick) return;
      if (!downloadOnlyPick || meta.source === "external") pendingConsent.current?.abort();
      if (meta.source === "external") {
        if (busy !== null) return;
        if (quantRevert.current && quantRevert.current === stagedQuantRevert.current) {
          revertPick(quantRevert.current);
          quantRevert.current = null;
          setPickInFlight(quantRevert.current !== null);
        }
        pickGuard.cancel();
        pickToast.dismissAll();
        beginPick();
        pickExternal(id);
        return;
      }
      if (!downloadOnlyPick) setExternalModelId(null);
      if (!downloadOnlyPick) beginPick();
      // Before any branch, since staging never sets `busy`.
      const token = downloadOnlyPick ? undefined : pickGuard.claim();
      const stillOwnsPick = (): boolean => token !== undefined && pickGuard.holds(token);
      const pipelineTarget = diffusionPipelineLoadTarget(id, meta);
      const { displayRepoId } = pipelineTarget;
      const familyOverrideRequired = meta.familyOverrideRequired === true;
      const nextFamilyOverride = familyOverrideRequired ? familyOverride : "auto";
      if (!downloadOnlyPick && !familyOverrideRequired) setFamilyOverride("auto");
      const spec = loadSpecFor(id, currentMediaCatalog().image);
      if (spec && spec.kind !== "gguf") {
      // Carried forward: a superseded staged pick left its optimistic state, which must not be snapshotted.
        // Download only relabels nothing and claims no revert: quantRevert is ONE slot a staged load may own.
        const revert: PickRevert | null = downloadOnlyPick
          ? null
          : (quantRevert.current ?? { prev: quant, steps, guidance });
        if (revert) {
          quantRevert.current = revert;
          setPickInFlight(quantRevert.current !== null);
          setQuant(null);
          applyImageModelDefaults(id, nextFamilyOverride, false, null, spec.filename);
        }
        void loadOrStage(
          pipelineTarget.repoId,
          { kind: spec.kind, filename: spec.filename, displayRepoId },
          pipelineTarget.source,
          token,
        ).then((started) => {
            if (!started && revert && stillOwnsPick()) {
              revertPick(revert);
              quantRevert.current = null;
              setPickInFlight(quantRevert.current !== null);
            }
          });
        return;
      }
      if (meta.ggufVariant && meta.ggufFilename) {
        const revert: PickRevert | null = downloadOnlyPick
          ? null
          : (quantRevert.current ?? { prev: quant, steps, guidance });
        if (revert) {
          quantRevert.current = revert;
          setPickInFlight(quantRevert.current !== null);
          setQuant(meta.ggufVariant);
          applyImageModelDefaults(id, nextFamilyOverride, false, meta.ggufFilename);
        }
        void loadOrStage(
          id,
          { kind: "gguf", filename: meta.ggufFilename },
          meta.source,
          token,
        ).then((started) => {
          if (!started && revert && stillOwnsPick()) {
            revertPick(revert);
            quantRevert.current = null;
            setPickInFlight(quantRevert.current !== null);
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
        const revert: PickRevert | null = downloadOnlyPick
          ? null
          : (quantRevert.current ?? { prev: quant, steps, guidance });
        if (revert) {
          quantRevert.current = revert;
          setPickInFlight(quantRevert.current !== null);
          setQuant(filename);
          applyImageModelDefaults(id, nextFamilyOverride, false, filename);
        }
        void loadOrStage(dir, { kind: "gguf", filename }, meta.source, token).then((started) => {
          if (!started && revert && stillOwnsPick()) {
            revertPick(revert);
            quantRevert.current = null;
            setPickInFlight(quantRevert.current !== null);
          }
        });
        return;
      }
      // The pipeline route rejects a bare file, and only after evicting the resident model.
      if (meta.source === "local" && id.toLowerCase().endsWith(".safetensors")) {
        const norm = id.replace(/\\/g, "/");
        const slash = norm.lastIndexOf("/");
        const filename = slash >= 0 ? norm.slice(slash + 1) : norm;
        const dir = slash >= 0 ? norm.slice(0, slash) : ".";
        const revert: PickRevert | null = downloadOnlyPick
          ? null
          : (quantRevert.current ?? { prev: quant, steps, guidance });
        if (revert) {
          quantRevert.current = revert;
          setPickInFlight(quantRevert.current !== null);
          setQuant(filename);
          applyImageModelDefaults(id, nextFamilyOverride, false, filename);
        }
        void loadOrStage(dir, { kind: "single_file", filename }, meta.source, token).then((started) => {
          if (!started && revert && stillOwnsPick()) {
            revertPick(revert);
            quantRevert.current = null;
            setPickInFlight(quantRevert.current !== null);
          }
        });
        return;
      }
      // The backend rejects a pipeline load of a single-file GGUF repo.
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
        // A refused Download only pick retires nothing: it never claimed the page.
        toast.error("Only unsloth or on-device image models can be loaded here");
        if (!downloadOnlyPick) abandonPick();
        return;
      }
      const revert: PickRevert | null = downloadOnlyPick
        ? null
        : (quantRevert.current ?? { prev: quant, steps, guidance });
      if (revert) {
        quantRevert.current = revert;
        setPickInFlight(quantRevert.current !== null);
        setQuant(null);
        applyImageModelDefaults(id, nextFamilyOverride);
      }
      void loadOrStage(pipelineTarget.repoId, { kind: "pipeline", displayRepoId }, pipelineTarget.source, token, familyOverrideRequired).then((started) => {
        if (!started && revert && stillOwnsPick()) {
          revertPick(revert);
          quantRevert.current = null;
          setPickInFlight(quantRevert.current !== null);
        }
      });
    },
    [
      abandonPick,
      applyImageModelDefaults,
      beginPick,
      busy,
      currentLoadAdvanced,
      familyOverride,
      handleLoad,
      loadGgufRepoPick,
      loadOrStage,
      pickGuard,
      pickToast,
      quant,
      revertPick,
      pickExternal,
    ],
  );

  const handleDeployAdapter = useCallback(
    (args: {
      baseRepo: string;
      family: string;
      families?: string[];
      catalogPath: string;
      trigger: string;
    }) => {
      if (busy !== null) {
        toast.error("Finish the current model load before deploying the adapter.");
        return;
      }
      // The picker keys a local adapter by its filename stem (see diffusion_lora scan).
      const base = args.catalogPath.replace(/\\/g, "/").split("/").pop() ?? "";
      const stem = base.replace(/\.(safetensors|gguf)$/i, "");
      if (!stem) {
        toast.error("Could not resolve the trained adapter's name.");
        return;
      }
      pickGuard.cancel();
      pickToast.dismissAll();
      setExternalModelId(null);
      pendingDeploy.current = {
        loraId: stem,
        family: args.family,
        families: args.families?.length ? args.families : [args.family],
      };
      if (args.trigger.trim()) setPrompt(args.trigger.trim());
      setPageMode("create");
      const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
      quantRevert.current = revert;
      setPickInFlight(quantRevert.current !== null);
      setQuant(null);
      applyImageModelDefaults(args.baseRepo, "auto", true);
      // Sent with the load: an int8 / fp8 build takes adapters only at load time and refuses one picked after.
      const deployLoras: LoraSpecInput[] = [{ id: stem, weight: 1 }];
      const prevLoras = loras;
      setLoras(deployLoras);
      void handleLoad(args.baseRepo, { kind: "pipeline" }, {
        ...currentLoadAdvanced(args.baseRepo),
        loras: deployLoras,
      }).then((started) => {
        if (!started) {
          pendingDeploy.current = null;
          setLoras(prevLoras);
          if (quantRevert.current === revert) {
            revertPick(revert);
            quantRevert.current = null;
            setPickInFlight(quantRevert.current !== null);
          }
        }
      });
    },
    [
      applyImageModelDefaults,
      busy,
      currentLoadAdvanced,
      handleLoad,
      loras,
      pickGuard,
      pickToast,
      quant,
      revertPick,
      setPageMode,
    ],
  );
  const deployFromVideo = useImageWorkflowStore((s) => s.pendingDeploy);
  useEffect(() => {
    if (!active || !deployFromVideo) return;
    const request = useImageWorkflowStore.getState().takeDeploy();
    if (request) handleDeployAdapter(request);
  }, [active, deployFromVideo, handleDeployAdapter]);
  const trainingCompletions = useImageWorkflowStore((s) => s.trainingCompletions);
  useEffect(() => {
    if (trainingCompletions > 0) setLoraRefreshKey((k) => k + 1);
  }, [trainingCompletions]);

  const handleUnload = useCallback((): Promise<boolean> => {
    if (pendingUnload.current) return pendingUnload.current;

    pendingRecalledGeneration.current = null;
    dropResidentState();
    loadTrackingRestored.current = false;
    setBusy("unloading");

    async function unload(): Promise<boolean> {
      try {
        setStatusIfNewest(++statusTicket.current, await unloadDiffusionModel());
        setQuant(null);
        // Wait for any in-flight load start to finish, compensating unload included, or the older load
        // keeps running with no toast or cancel control.
        const pending = pendingStart.current;
        if (pending) {
          try {
            await pending;
          } catch {
            // Its own handler reports the failure; this only waits for the window to close.
          }
        }
        // Tracking RESTORED means the compensating unload failed and the load is still running.
        return !loadTrackingRestored.current;
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Failed to unload model");
        void refreshStatus();
        return false;
      }
    }

    pendingUnload.current = unload().finally(() => {
      pendingUnload.current = null;
      // Not an unconditional clear: a restore may have set "loading" deliberately.
      setBusy((prev) => (prev === "unloading" ? null : prev));
    });
    return pendingUnload.current;
  }, [refreshStatus, dropResidentState, setStatusIfNewest]);

  const ejecting = useRef(false);
  const handleEject = useCallback(() => ejectWithToast(ejecting, handleUnload), [handleUnload]);

  // The unload cancels the load; it leaves only cache, so reloading resumes.
  const handleCancelLoad = useCallback(async () => {
    const wasLoading = busy === "loading";
    if (await handleUnload()) {
      toast.info("Stopped loading the model", {
        description: "Anything already downloaded stays cached, so loading it again resumes.",
      });
      return;
    }
    // Already restored in handleUnload; a second restore would duplicate the toast and poll.
    if (!wasLoading || loadTrackingRestored.current) return;
    restoreLoadTracking();
  }, [busy, handleUnload, restoreLoadTracking]);

  useEffect(() => {
    loadToast.setCancel(() => void handleCancelLoad());
  }, [loadToast, handleCancelLoad]);

  const buildKey = status?.loaded
    ? [
        status.repo_id,
        status.base_repo,
        status.model_kind,
        status.transformer_quant,
        status.resolved?.transformer_quant?.source ?? "",
        (status.conditioning?.reference_resolutions ?? []).join(","),
        status.conditioning?.edit_output_resolution ?? "",
      ].join("|")
    : null;
  const [seededBuild, setSeededBuild] = useState<string | null>(null);
  if (buildKey !== seededBuild) {
    setSeededBuild(buildKey);
    if (status?.loaded) {
      const tier = resolutionFor(status.base_repo ?? status.repo_id ?? "", {
        modelKind: status.model_kind,
        transformerQuant: status.transformer_quant,
        transformerQuantSource: status.resolved?.transformer_quant?.source,
      }).width;
      setReferenceResolution(
        seedReferenceResolution(status.conditioning?.reference_resolutions ?? [], tier),
      );
      setMatchResolution(
        seedMatchResolution(
          tier,
          status.conditioning?.edit_output_resolution,
          sizeLimitsFrom(status.conditioning ?? null).maxSide,
        ),
      );
    }
  }

  // Fit before the Reference raise so it starts from the fitted size.
  const limitsKey = `${sizeLimits.multiple}|${sizeLimits.maxSide}|${sizeLimits.maxPixels}`;
  const [fittedLimits, setFittedLimits] = useState(limitsKey);
  let fittedWidth = width;
  let fittedHeight = height;
  if (limitsKey !== fittedLimits) {
    setFittedLimits(limitsKey);
    const fitted = fitSize(width, height, sizeLimits);
    if (fitted.width !== width) setWidth(fitted.width);
    if (fitted.height !== height) setHeight(fitted.height);
    fittedWidth = fitted.width;
    fittedHeight = fitted.height;
  }

  // Width / Height are shared with Create: raise once per load on Reference, restore on leaving unless changed.
  const referenceKey = workflow === "reference" && buildKey ? buildKey : null;
  if (referenceKey !== null && referenceKey !== referenceRaise?.key) {
    const raised = raiseToEditResolution(
      fittedWidth,
      fittedHeight,
      status?.conditioning?.edit_output_resolution,
      sizeLimits,
    );
    setReferenceRaise({
      key: referenceKey,
      raised: raised ?? undefined,
      from: raised ? { width: fittedWidth, height: fittedHeight, aspect, portrait } : undefined,
    });
    if (raised) {
      setWidth(raised.width);
      setHeight(raised.height);
      const m = matchAspect(raised.width, raised.height);
      setAspect(m.key);
      setPortrait(m.portrait);
    }
  } else if (referenceKey === null && referenceRaise?.from) {
    const restore = sizeAfterReference(width, height, referenceRaise);
    setReferenceRaise(restore ? null : { key: referenceRaise.key });
    if (restore) {
      setWidth(restore.width);
      setHeight(restore.height);
      setAspect(restore.aspect);
      setPortrait(restore.portrait);
    }
  }

  const [sourceRead, setSourceRead] = useState<{
    src: string;
    width: number;
    height: number;
  } | null>(null);
  const sourceDims = sourceRead && sourceRead.src === initImage ? sourceRead : null;
  useEffect(() => {
    if (!initImage) return;
    let live = true;
    loadImage(initImage)
      .then((img) => {
        if (live) setSourceRead({ src: initImage, width: img.naturalWidth, height: img.naturalHeight });
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [initImage]);

  const loadedFamily = (external ? remote?.family : status?.family) ?? null;
  const editSize = useMemo(
    () =>
      resolveEditSize(
        editSizing,
        sourceDims,
        matchResolution,
        { width, height },
        sizeLimits,
        loadedFamily,
      ),
    [editSizing, sourceDims, matchResolution, width, height, sizeLimits, loadedFamily],
  );
  const officialPresets = useMemo(
    () => familyPresetsWithin(loadedFamily, sizeLimits),
    [loadedFamily, sizeLimits],
  );
  const presetsCopy = familyPresetsCopy(loadedFamily);
  const showOfficialPresets = !external && sizeLimits.maxSide > MAX_OUTPUT_DEFAULT && officialPresets.length > 0;
  // "Picture" where the family's prompts name the inputs <Picture N> (MiniMax-H3-Image), else "Image".
  const imageWord = inputImageWord(cloud ? null : loadedFamily);
  const painter: "inpaint" | "localized" | null = !initImage
    ? null
    : workflow === "inpaint"
      ? "inpaint"
      : workflow === "edit" && unifiedEdit && localizedMode
        ? "localized"
        : null;
  const paintShown = painter !== null && stageView === "paint" && busy !== "generating";
  const openPainter = () => {
    setStageView("paint");
    requestAnimationFrame(() =>
      document.querySelector('[data-tour="images-preview"]')?.scrollIntoView({ block: "end", behavior: "smooth" }),
    );
  };
  const unifiedEditActive = workflow === "edit" && unifiedEdit;
  const onLocalizedLayer = useCallback((dataUrl: string | null) => setLocalizedLayer(dataUrl), []);
  const onLocalizedColors = useCallback((names: string[]) => setLocalizedColors(names), []);

  const renderAdditionalImages = (numberOf: (i: number) => number, hint: string) => (
    <>
      {referenceImages.map((img, i) => (
        <Field key={i} label={`${imageWord} ${numberOf(i)}`} hint={hint}>
          <div className="space-y-1.5">
            <ImageDropzone
              value={img}
              onChange={(v) =>
                setReferenceImages((prev) => prev.map((p, j) => (j === i ? (v ?? "") : p)))
              }
              removeLabel={`Remove ${imageWord.toLowerCase()} ${numberOf(i)}`}
              cropSubject={`${imageWord} ${numberOf(i)}`}
            />
            <Button
              type="button"
              variant="secondary"
              size="sm"
              className="w-full"
              onClick={() => setReferenceImages((prev) => prev.filter((_, j) => j !== i))}
            >
              <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
              Remove {imageWord.toLowerCase()} {numberOf(i)}
            </Button>
          </div>
        </Field>
      ))}
      {referenceImages.length > maxExtras && (
        <p className="text-xs text-destructive">
          This model takes {maxExtras} additional image{maxExtras === 1 ? "" : "s"} here. Remove{" "}
          {referenceImages.length - maxExtras} to generate.
        </p>
      )}
      {referenceImages.length < maxExtras && (
        <Button
          type="button"
          variant="secondary"
          size="sm"
          className="w-fit self-start"
          disabled={!initImage}
          onClick={() => setReferenceImages((prev) => [...prev, ""])}
        >
          Add {imageWord.toLowerCase()}
        </Button>
      )}
    </>
  );

  const engineNotes = conditioning?.notes?.length ? (
    <ul className="space-y-1 text-ui-11 leading-snug text-muted-foreground">
      {conditioning.notes.map((note) => (
        <li key={note}>{note}</li>
      ))}
    </ul>
  ) : null;

  const referenceDetailControl =
    referenceResolutions.length > 0 && referenceResolution != null ? (
      <Field
        label="Reference detail"
        hint="The resolution every input image is resized to (by area) before the model reads it. Separate from the output size: higher keeps more detail from the inputs and costs more memory and time for every image. High (2048) with many images needs a large GPU."
      >
        <Select
          value={String(referenceResolution)}
          onValueChange={(v) => setReferenceResolution(Number(v))}
        >
          <SelectTrigger aria-label="Reference detail">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {referenceResolutions.map((r) => (
              <SelectItem key={r} value={String(r)}>
                {REFERENCE_DETAIL_LABELS[r] ?? String(r)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </Field>
    ) : null;

  const resolutionField = (
    <Field
      label="Resolution"
      hint={
        workflow === "transform"
          ? "Caps the output size. The source image is scaled down to fit inside this box, keeping its aspect ratio, so the result may be smaller than the values shown."
          : workflow === "inpaint" ||
              workflow === "extend" ||
              workflow === "upscale" ||
              (workflow === "edit" && !unifiedEdit)
            ? "Not used by this workflow: the output size comes from the source image. Upload a smaller image to generate at a smaller size."
            : `Width and height in pixels. Sizes run from ${MIN_DIM} to ${sizeLimits.maxSide} in steps of ${sizeLimits.multiple}${sizeLimits.maxPixels < sizeLimits.maxSide * sizeLimits.maxSide ? `, up to ${(sizeLimits.maxPixels / 1e6).toFixed(1)} megapixels` : ""}. Most models are trained around 1 megapixel, so much larger sizes can look worse.`
      }
    >
      <div className="flex items-center gap-2">
        <DimensionSelect
          icon={ArrowLeftRightIcon}
          label="Width"
          value={width}
          open={active && widthOpen}
          onOpenChange={(o) => setWidthOpen(active && o)}
          onChange={changeWidth}
          options={dimOptions(sizeLimits)}
          snap={(n) => snapDim(n, sizeLimits)}
        />
        <DimensionSelect
          icon={ArrowUpDownIcon}
          label="Height"
          value={height}
          open={active && heightOpen}
          onOpenChange={(o) => setHeightOpen(active && o)}
          onChange={changeHeight}
          options={dimOptions(sizeLimits)}
          snap={(n) => snapDim(n, sizeLimits)}
        />
      </div>
    </Field>
  );
  const sizeControls = (
    <>
      <Field
        label="Aspect ratio"
        hint="Pick a ratio to lock the proportions, then set the size below. Flip swaps width and height."
      >
        <AspectRatioSelect
          value={aspect}
          onValueChange={changeAspect}
          open={active && aspectOpen}
          onOpenChange={(o) => setAspectOpen(active && o)}
          portrait={portrait}
          onFlip={flipDimensions}
        />
      </Field>
      {(!hosted || hosted.size_limits) && resolutionField}
      {showOfficialPresets && (
        <Field label={presetsCopy.label} hint={presetsCopy.hint}>
          <Select
            value=""
            onValueChange={(v) => {
              const preset = officialPresets.find((p) => `${p.width}x${p.height}` === v);
              if (!preset) return;
              setWidth(preset.width);
              setHeight(preset.height);
              const m = matchAspect(preset.width, preset.height);
              setAspect(m.key);
              setPortrait(m.portrait);
            }}
          >
            <SelectTrigger aria-label={presetsCopy.label}>
              <SelectValue placeholder="Choose a size" />
            </SelectTrigger>
            <SelectContent>
              {officialPresets.map((p) => (
                <SelectItem key={`${p.width}x${p.height}`} value={`${p.width}x${p.height}`}>
                  {`${p.label} (${p.width} × ${p.height})`}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
      )}
    </>
  );

  const tierNow = { width, height, steps, guidance: effectiveGuidance };
  const recommended = shownSettings?.recommended;
  const tiers = qualityTiers(
    recommended
      ? { ...recommended, width: recommended.width ?? 1024, height: recommended.height ?? 1024 }
      : imageDefaultRecipe,
    maxSteps ?? STEPS_REQUEST_MAX,
  );
  const defaultArea = imageDefaultRecipe.width * imageDefaultRecipe.height;
  const settingsChanged =
    steps !== imageDefaultRecipe.steps ||
    effectiveGuidance !== imageDefaultRecipe.guidance ||
    !sameArea(width * height, defaultArea);
  // Reset keeps the shape; saved settings bring their own.
  const applyModelSettings = (recipe: Recipe) => {
    const size =
      recipe.width && recipe.height
        ? { width: recipe.width, height: recipe.height }
        : { width: DEFAULT_RESOLUTION.width, height: DEFAULT_RESOLUTION.height };
    if (recipe.source === "saved") {
      applyRecipe({ ...recipe, ...size });
      return;
    }
    const next = tierSettings(
      { id: "recommended", label: "", steps: recipe.steps, guidance: recipe.guidance, area: size.width * size.height },
      tierNow,
      sizeLimits,
    );
    applyRecipe(next);
  };
  // Enhancing redraws the draft through Upscale, so a model without it gets no drafts.
  const canDraft = !external && workflow === "create" && Boolean(status?.loaded) && isWorkflowEnabled("upscale", supported);
  const drafting = draftFirst && canDraft;
  const shownTiers = tiers.filter((tier) => tier.id !== "draft");
  const applyTier = (id: string) => {
    const tier = tiers.find((t) => t.id === id);
    if (!tier) return;
    const next = tierSettings(tier, tierNow, sizeLimits);
    setSteps(next.steps);
    setGuidance(next.guidance);
    setWidth(next.width);
    setHeight(next.height);
  };

  // toQueue: the runs go to the server queue instead of running here.
  const computerProblem = lost
    ? `${lost.provider_name} cannot make images right now. Pick another model under Run on, or wait for it.`
    : checkingPick
      ? "Checking the connected model…"
      : null;
  const runsHere = externalModelId === null;
  const handleGenerate = useCallback(async (toQueue = false) => {
    // Vary, Compare and Queue land here too: none may run here for a computer that went away.
    if (computerProblem) {
      varyOnce.current = null;
      toast.error(computerProblem);
      return;
    }
    // A model switch in flight replaces the resident model; the backend refuses the run meanwhile (409).
    if (!external && quantRevert.current) {
      toast.info("Finish switching models first", { description: "Generate turns back on once the new model has loaded." });
      return;
    }
    // Compare, Vary and Queue land here too: none of them can run a selection the build did not bake.
    if (!external && loraReload) {
      toast.error(LORA_RELOAD_TITLE, {
        description: loraReload,
        action: { label: LORA_RELOAD_ACTION, onClick: () => reloadWithLoras(false) },
      });
      return;
    }
    const allowOversizedSent = allowOversizedField(allowOversized, oversizedOnce.current) === true;
    oversizedOnce.current = false;
    const vary = sdCaps?.variation_seed ? varyOnce.current : null;
    varyOnce.current = null;
    if (!prompt.trim()) {
      toast.error("Prompt is empty");
      return;
    }
    if (restoredSampler && samplerOptions.length > 0) {
      setRestoredSampler(null);
      setSamplerChoices((all) => withSamplerChoice(all, samplerModelKey, samplerChoice));
    }
    const isTransform = workflow === "transform";
    const isInpaint = workflow === "inpaint";
    const isExtend = workflow === "extend";
    const isUpscale = workflow === "upscale";
    const isReference = workflow === "reference";
    const isEdit = workflow === "edit";
    const usesInit = isTransform || isInpaint || isExtend || isUpscale || isReference || isEdit;
    const tabLabel = isInpaint
      ? "Inpaint"
      : isExtend
        ? "Extend"
        : isUpscale
          ? "Upscale"
          : isReference
            ? "Reference"
            : isEdit
              ? "Edit"
              : "Transform";
    if (usesInit && !initImage) {
      toast.error(`Upload a source image for ${tabLabel}`);
      return;
    }
    if (isInpaint && !maskImage) {
      toast.error("Paint a mask over the region to regenerate");
      return;
    }
    const unifiedEditRun = isEdit && unifiedEdit;
    if (unifiedEditRun && localizedMode && !localizedLayer) {
      toast.error(
        localizedMode === "annotate"
          ? "Draw the annotations on the source image, or turn Localize off"
          : "Paint the region on the source image, or turn Localize off",
      );
      return;
    }
    const multiEditRun = isEdit && multiImageEdit;
    const emptySlot = (isReference || unifiedEditRun || multiEditRun) ? referenceImages.findIndex((img) => !img) : -1;
    if (emptySlot >= 0) {
      const n = unifiedEditRun ? additionalImageNumber(emptySlot, localizedMode) : emptySlot + 2;
      toast.error(`Image ${n} is empty. Add it, or remove that slot.`);
      return;
    }
    if ((isReference || unifiedEditRun || multiEditRun) && referenceImages.filter(Boolean).length > maxExtras) {
      toast.error(
        `This model takes at most ${maxExtras + 1 + (unifiedEditRun && localizedMode === "mask" ? 1 : 0)} input images in total. Remove ${referenceImages.filter(Boolean).length - maxExtras}.`,
      );
      return;
    }
    if (isExtend && !(extendSides.left || extendSides.right || extendSides.top || extendSides.bottom)) {
      toast.error("Pick at least one side to extend");
      return;
    }

    let condInit: string | undefined;
    let condMask: string | undefined;
    let condStrength: number | undefined;
    let condUpscale: number | undefined;
    let condFields: ReturnType<typeof conditionedRequestFields> | undefined;
    let condInpaint: InpaintMaskRequestFields = {};
    try {
      if (isTransform) {
        condInit = initImage ?? undefined;
        condStrength = strength;
      } else if (isInpaint) {
        condInit = initImage ?? undefined;
        condMask = maskImage ?? undefined;
        condStrength = strength;
        condInpaint = inpaintMaskRequestFields(
          { maskBlur, onlyMasked: inpaintOnlyMasked, padding: inpaintPadding },
          onlyMaskedSupported,
        );
      } else if (isExtend) {
        const built = await buildOutpaint(initImage!, extendSides, extendPct);
        condInit = built.image;
        condMask = built.mask;
        condStrength = 1;
        condFields = { workflow: "outpaint" };
      } else if (isUpscale) {
        condInit = initImage ?? undefined;
        condUpscale = upscaleFactor;
        condStrength = upscaleStrength;
      } else if (isReference || unifiedEditRun || multiEditRun) {
        condFields = conditionedRequestFields({
          workflow: isReference ? "reference" : "edit",
          initImage: initImage!,
          extras: referenceImages,
          referenceResolution,
          conditioning,
          localized:
            unifiedEditRun && localizedMode && localizedLayer
              ? { mode: localizedMode, image: localizedLayer }
              : null,
        });
      } else if (isEdit) {
        condFields = { workflow: "edit", init_image: initImage ?? undefined };
      }
    } catch {
      toast.error("Could not prepare the source image");
      return;
    }
    let baseSeed: number;
    const seedPicked = Boolean(vary) || Boolean(seed.trim() && !cloud);
    if (vary) {
      baseSeed = vary.seed;
    } else if (seed.trim() && !cloud) {
      const n = Number(seed);
      if (!Number.isInteger(n) || n < 0 || n > Number.MAX_SAFE_INTEGER) {
        toast.error("Seed must be a non-negative integer");
        return;
      }
      baseSeed = n;
    } else {
      baseSeed = Math.floor(Math.random() * 2 ** 32);
    }
    const runChoice: SdControlsChoice = vary
      ? { ...sdChoice, variationSeed: String(vary.variationSeed), variationStrength: vary.strength }
      : sdChoice;
    const varying = Boolean(sdCaps?.variation_seed) && workflow === "create" && runChoice.variationStrength > 0;
    // A compare grid checks it at any form strength: a Var. strength axis can engage it with the form's at 0.
    const checkVariation = varying || (compareOnce.current !== null && Boolean(sdCaps?.variation_seed));
    if (checkVariation && runChoice.variationSeed.trim() && parseVariationSeed(runChoice.variationSeed) === null) {
      toast.error("Variation seed must be an integer from 0 to 4294967295");
      return;
    }
    const baseVariationSeed = varying
      ? (parseVariationSeed(runChoice.variationSeed) ?? randomVariationSeed())
      : null;

    const sent = unifiedEditRun ? editSize : fitSize(width, height, sizeLimits);
    const w = sent.width;
    const h = sent.height;
    const omitSize = unifiedEditRun && editSizing === "source" && matchSizeOmitted(loadedFamily);
    if (!unifiedEditRun || editSizing === "custom") {
      if (w !== width) setWidth(w);
      if (h !== height) setHeight(h);
    }

    const runs = Number.isFinite(count) && count >= 1 ? Math.floor(count) : 1;
    if (runs !== count) setCount(runs);
    // A compare grid sends one request per cell, in the order compare/ chose.
    const compare = compareOnce.current;
    const runTotal = compare ? compare.cellCount : runs;

    // An explicit seed near the 2**53-1 backend cap can overflow once the per-run and in-batch
    // offsets are added, 422ing a later run after earlier images generated. Fail before GPU work. A compare grid adds
    // no offset (every cell runs at batch size 1 on the base seed or its Seed axis value, both already in range).
    if (!compare && baseSeed > Number.MAX_SAFE_INTEGER - (runs * batchSize - 1)) {
      toast.error("Seed too large for this run count and batch size; use a smaller seed");
      return;
    }

    const draft =
      drafting && !compare && !vary
        ? draftSettings({ width: w, height: h, steps, guidance: effectiveGuidance }, sizeLimits)
        : null;

    // One run's request; Generate sends them here one by one, Queue hands them all to the server queue.
    const requestFor = (i: number): DiffusionGenerateRequest => {
      const runBaseSeed = varying ? baseSeed : baseSeed + i * batchSize;
      return compareRequest(compare, i, baseSeed, {
        prompt: prompt.trim(),
        // Only send a negative prompt when guidance uses it, so the recipe does not record one the model ignored.
        negative_prompt: negativeEngaged ? negativePrompt.trim() || undefined : undefined,
        width: omitSize ? undefined : (draft?.width ?? w),
        height: omitSize ? undefined : (draft?.height ?? h),
        steps: draft?.steps ?? steps,
        draft: draft ? { width: w, height: h, steps } : undefined,
        guidance: effectiveGuidance,
        seed: runBaseSeed,
        seed_is_random: seedPicked || compare ? undefined : true,
        batch_size: batchSize,
        source_image_id: usesInit ? (initSourceId ?? undefined) : undefined,
        snapback: isEdit && snapback ? true : undefined,
        // Transform/Inpaint/Extend send the source image (and mask) with a strength; the backend
        // derives output size from the image.
        init_image: condInit,
        mask_image: condMask,
        strength: condStrength,
        ...condInpaint,
        upscale: condUpscale,
        upscale_model: isUpscale ? upscaleModelRequest(upscaleModel, upscaleModels) : undefined,
        hires: draft ? undefined : hiresRequest(hires, hiresCapability, workflow),
        allow_oversized: allowOversizedSent ? true : undefined,
        live_preview: livePreview,
        ...samplerRequestFields(samplerOptions, samplerChoice),
        ...sdControlsRequestFields(
          sdCaps,
          runChoice,
          // A compare grid keeps the form's variation seed for every cell (its axis, if any, replaces it), so
          // only the swept setting differs between cells.
          baseVariationSeed !== null ? (baseVariationSeed + (compare ? 0 : i * batchSize)) % 2 ** 32 : null,
          varying,
          !controlnetEngaged,
        ),
        ...shiftRequestFields(shiftControl, shiftValue),
        ...fastCfgRequestFields(fastCfgShown, fastCfgOn, fastCfgEnd),
        ...enhancePromptRequestField(upsamplerCapability, enhanceOn),
        ...condFields,
        ...detailerRequestField(detailerOn, detailerReady, detailerOptions),
        // Drop empty and zero-weight rows and trim hand-typed repo ids, so the recipe records only
        // adapters that applied. Gated on loraCapable, since a restore can leave adapters in state.
        loras: (() => {
          if (!loraCapable) return undefined;
          const active = loras
            .map((l) => ({ id: l.id.trim(), weight: l.weight }))
            .filter((l) => l.id && l.weight > 0);
          // [] (not omitted): the server reads an omitted list as the load's adapters, as /v1 does.
          return active;
        })(),
        // ControlNet: sent only when a model + control image are chosen; v1 conditions plain text-to-image only.
        controlnet:
          controlnetCapable && controlnetId && controlImage && workflow === "create"
            ? {
                id: controlnetId,
                image: controlImage,
                control_type: controlType,
                strength: controlStrength,
              }
            : undefined,
        ...(external && {
          provider_id: external.providerId,
          model: external.modelId,
          ...connectionOptionsField(hosted, connectionChoices),
        }),
      });
    };

    // Saved only once the request passes validation, so a rejected attempt is not kept.
    saveLastPrompt(`images:${workflow}`, prompt);
    if (toQueue && !compare && !external) {
      try {
        for (let i = 0; i < runs; i++) queuedHere.current.add((await enqueueDiffusionImage(requestFor(i))).id);
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Could not queue the generation");
      }
      return;
    }
    followingJob.current = null;
    localRun.current = true;
    setPickedDuringRun(false);
    setStageView("result");
    setBusy("generating");
    setGenDone(0);
    setGenStep(null);
    cancelRequested.current = false;
    setStopping(false);
    cancelAcked.current = false;
    cancelInFlight.current = null;
    cancelAbort.current?.abort();
    cancelAbort.current = null;
    runToken.current += 1;
    runTarget.current = external ? "connection" : undefined;
    // Poll the backend's per-step progress across the whole run. A named poll body also serves the
    // visibilitychange listener, so a throttled tab catches up when visible.
    let pollInFlight = false;
    // As the response does at the end: the first image of the batch is the one on the stage.
    const watchFinished = createFinishedImageWatch(refreshLoadedGallery);
    const pollGenerateOnce = async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        const pending = pendingGallery.current;
        const p = await getGenerateProgress();
        // A slow poll can outlive its POST or land during the next run.
        if (!isMounted.current || pending !== pendingGallery.current) return;
        pending?.poll(p.active);
        watchFinished(p.finished);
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
    if (genVisibilityListener.current)
      document.removeEventListener("visibilitychange", genVisibilityListener.current);
    genVisibilityListener.current = () => {
      if (document.visibilityState === "visible") void pollGenerateOnce();
    };
    document.addEventListener("visibilitychange", genVisibilityListener.current);
    genPollTimer.current = setInterval(() => void pollGenerateOnce(), 300);
    // Captured BEFORE the first POST: settleLostGeneration needs a record outside it as proof.
    const knownIds = new Set(galleryCache.images.map((image) => image.id));
    // Not crypto.randomUUID: a LAN Studio over plain http is not a secure context.
    const sequenceId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    const endSequence = !external && runTotal > 1 ? endSequenceWithPage(sequenceId) : null;
    let runsLeft = runTotal;
    try {
      for (let i = 0; i < runTotal; i++) {
        // Stop issuing more GPU generations once the page unmounted or Stop was pressed: the backend
        // cancel only reaches the denoise in flight, so a count > 1 request would run on.
        if (
          !shouldContinueGenerating({
            mounted: isMounted.current,
            stopRequested: cancelRequested.current,
          })
        )
          break;
        // Include pages loaded during earlier runs before freezing this POST's baseline.
        galleryCache.images.forEach((image) => knownIds.add(image.id));
        const probeBaseline = newRecordProbeBaseline(
          galleryCache.images,
          galleryCache.hasMore,
          knownIds,
        );
        // Offset runs by the batch size: the native engine seeds image j at seed+j, so a +1 offset
        // would regenerate batch-mates.
        const runBaseSeed = varying ? baseSeed : baseSeed + i * batchSize;
        let res: DiffusionGenerateResponse;
        const pending = createGalleryIdleRefresh<GalleryImage>(refreshLoadedGallery);
        pendingGallery.current = pending;
        try {
          res = await generateDiffusionImage(requestFor(i), { id: sequenceId, more: i < runTotal - 1 });
        } catch (err) {
          // The tunnel caps the response near 100s; retrying would duplicate the work.
          if (!(err instanceof GenerateResponseLostError)) throw err;
          runsLeft -= 1;
          await settleLostGeneration(() => isMounted.current, probeBaseline, pending.sawActive);
          if (!isMounted.current) break;
          await loadGallery();
          // A compare cell takes its record from what the gallery gained (matched by seed in compare/).
          const gained = recoveredGalleryItems(probeBaseline, [...galleryCache.images, ...pending.archived()]);
          compare?.onImages(i, gained);
          gained.forEach((image) => knownIds.add(image.id));
          // No records came back: Reuse last seed takes the sent seed, unless a later queued run already set one.
          const gainedAt = Math.max(0, ...gained.map((image) => image.created_at));
          if (!cloud && gainedAt >= sessionSeedAt.current) {
            sessionSeedAt.current = gainedAt;
            setSessionSeed(compare?.sentSeed(i) ?? runBaseSeed);
          }
          setGenDone(i + 1);
          continue;
        } finally {
          // Archive and delete requests can finish while a lost response is settling.
          pendingGallery.current = null;
        }
        runsLeft -= 1;
        if (!isMounted.current) break;
        // Sorted, not prepended: new images are unpinned and go after the pinned group.
        stripEpoch.current += 1;
        // Deduplicated: a resync may already have fetched the record.
        const visibleImages = pending.remaining(res.images);
        setImages((prev) => mergeGenerated(prev, visibleImages));
        res.images.forEach((image) => knownIds.add(image.id));
        if (visibleImages[0] && !pickedDuringRunRef.current) setSelectedId(visibleImages[0].id);
        const runSeed = lastSeedOf(res.images);
        const runAt = Math.max(0, ...res.images.map((image) => image.created_at));
        // A late reply never replaces the seed of a queued run that finished after it.
        if (runSeed !== null && runAt >= sessionSeedAt.current) {
          sessionSeedAt.current = runAt;
          setSessionSeed(runSeed);
        }
        // Asked for enhancement and did not get it: say so once, without blocking the result.
        if (enhanceOn && upsamplerCapability.supported) {
          const notice = enhancementNotice(res.images[0]?.prompt_enhancement);
          if (notice) toast.info(notice.title, { id: "prompt-enhancement-notice", description: notice.description });
        }
        if (res.images.some((image) => image.snapback === false)) {
          toast.info("Unchanged areas were not restored", {
            id: "snapback-notice",
            description:
              "The edit was too faint to tell apart, changed everything, or changed the picture's shape, so it was kept as the model drew it.",
          });
        }
        visibleImages.forEach((image) => void ensureSrc(image));
        const detailFailed = detailerErrors(res.images);
        if (detailFailed.length > 0) {
          toast.warning("The Detailer did not run on this image", {
            id: "images-detailer-error",
            description: detailFailed.join("; "),
          });
        }
        if (hosted && res.images.length < batchSize) {
          toast.warning(`${hosted.label} made ${res.images.length} of ${batchSize} images`, {
            description: "The others were refused or failed.",
          });
        }
        compare?.onImages(i, pending.available(res.images));
        setGenDone(i + 1);
      }
    } catch (err) {
      setStageView("paint");
      // A stopped or failed batch keeps the images it had finished.
      if (batchSize > 1 && isMounted.current) refreshLoadedGallery();
      const msg = err instanceof Error ? err.message : "Image generation failed";
      // Only a Stop the backend confirmed explains an error away.
      const report = shouldReportGenerateError({
        message: msg,
        stopRequested: cancelRequested.current && cancelAcked.current,
      });
      const offerAnyway = report && shouldOfferGenerateAnyway({ error: err, allowOversizedSent });
      // Not for a compare cell: the queued retry would run after the grid has ended, as a plain form generation.
      if (offerAnyway && compare) {
        toast.error(MEMORY_REFUSAL_TITLE, {
          description: `${msg} To run the grid anyway, turn on "${ALLOW_OVERSIZED_LABEL}" and generate it again.`,
          duration: 20_000,
        });
      } else if (report && err instanceof LoraReloadRefusalError) {
        toast.error(LORA_RELOAD_TITLE, {
          description: msg,
          duration: 20_000,
          action: { label: LORA_RELOAD_ACTION, onClick: () => reloadWithLoras(false) },
        });
      } else if (offerAnyway) {
        toast.error(MEMORY_REFUSAL_TITLE, {
          description: msg,
          duration: 20_000,
          action: {
            label: GENERATE_ANYWAY_LABEL,
            onClick: () => {
              varyOnce.current = vary;
              setOversizedRetryQueued(true);
            },
          },
        });
      } else if (report)
        modelErrorToast(msg, { action: generationFailureLogsAction(msg) });
    } finally {
      endSequence?.(runsLeft === 0);
      if (genPollTimer.current) clearInterval(genPollTimer.current);
      genPollTimer.current = null;
      if (genVisibilityListener.current) {
        document.removeEventListener("visibilitychange", genVisibilityListener.current);
        genVisibilityListener.current = null;
      }
      cancelRequested.current = false;
      // Await on EVERY exit: a run can change status (compile, cancelled native run), so Generate could 409.
      if (isMounted.current) await refreshStatus();
      setBusy((prev) => (prev === "generating" ? null : prev));
      setGenDone(null);
      setGenStep(null);
      setStopping(false);
    }
  }, [computerProblem, external, cloud, hosted, connectionChoices, initSourceId, snapback, loraReload, reloadWithLoras, allowOversized, livePreview, enhanceOn, upsamplerCapability, prompt, negativePrompt, negativeEngaged, restoredSampler, samplerModelKey, samplerOptions, samplerChoice, sdCaps, sdChoice, shiftControl, shiftValue, fastCfgShown, fastCfgOn, fastCfgEnd, width, height, steps, effectiveGuidance, seed, batchSize, count, workflow, initImage, maskImage, strength, maskBlur, inpaintOnlyMasked, inpaintPadding, onlyMaskedSupported, extendPct, extendSides, upscaleFactor, upscaleStrength, upscaleModel, upscaleModels, hires, hiresCapability, referenceImages, loras, loraCapable, controlnetCapable, controlnetEngaged, controlnetId, controlImage, controlType, controlStrength, ensureSrc, loadGallery, refreshLoadedGallery, refreshStatus, unifiedEdit, multiImageEdit, localizedMode, localizedLayer, maxExtras, referenceResolution, conditioning, editSize, editSizing, sizeLimits, detailerOn, detailerReady, detailerOptions, loadedFamily, drafting]);

  // Latch FIRST, so a multi-run request stops even if the POST races the finishing run.
  const handleCancelGenerate = useCallback(async () => {
    cancelRequested.current = true;
    setStopping(true);
    // One Stop on the wire at a time: a second POST would target whatever is active when it arrives.
    const token = runToken.current;
    if (cancelInFlight.current === token) return;
    cancelInFlight.current = token;
    const abort = new AbortController();
    cancelAbort.current = abort;
    try {
      const followed = followingJob.current;
      const { cancelled } = followed
        ? { cancelled: (await cancelDiffusionQueueJob(followed)).status !== "done" }
        : runTarget.current
          ? await cancelConnectionImageGeneration(abort.signal)
          : await cancelDiffusionGeneration(abort.signal);
      // The page moved on to another job meanwhile: this answer is about the old one.
      if (runToken.current !== token) return;
      cancelAcked.current = Boolean(cancelled);
      if (!cancelled) setStopping(false);
    } catch {
      if (!abort.signal.aborted && runToken.current === token) {
        cancelAcked.current = false;
        setStopping(false);
        toast.error("Could not reach the server to stop this generation; it is still running");
      }
    } finally {
      if (cancelInFlight.current === token) cancelInFlight.current = null;
      if (cancelAbort.current === abort) cancelAbort.current = null;
    }
  }, []);

  const handleQueue = useCallback(async () => {
    if (!imagePresets.hydrated) return;
    await handleGenerate(true);
    await imageQueue.refresh();
  }, [handleGenerate, imagePresets.hydrated, imageQueue.refresh]);
  const queueAction = useCallback(
    async (action: () => Promise<unknown>) => {
      try {
        await action();
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Could not update the queue");
      }
      await imageQueue.refresh();
    },
    [imageQueue.refresh],
  );
  const handleCancelQueued = useCallback(
    (job: ImageQueueJob) => void queueAction(() => cancelDiffusionQueueJob(job.id)),
    [queueAction],
  );
  const handleMoveQueued = useCallback(
    (job: ImageQueueJob, index: number) => void queueAction(() => moveDiffusionQueueJob(job.id, index)),
    [queueAction],
  );
  const handleClearQueue = useCallback(() => void queueAction(clearDiffusionQueue), [queueAction]);

  // Compare grid: handleGenerate reads the run from compareOnce, so a grid shares Stop, progress and the gallery
  // merge with Generate. Text-to-image on a loaded local model only.
  const [compareRun, setCompareRun] = useState<CompareRun | null>(null);
  const runCompare = useCallback(
    async (run: CompareRun) => {
      // Like Generate: the stored preset must replace the default steps / size before any request is sent.
      if (busy !== null || !imagePresets.hydrated) return;
      compareOnce.current = run;
      setCompareRun(run);
      try {
        await handleGenerate();
      } finally {
        compareOnce.current = null;
        setCompareRun(null);
      }
    },
    [busy, handleGenerate, imagePresets.hydrated],
  );
  const compareAvailable = runsHere && Boolean(status?.loaded) && workflow === "create";
  const canQueue = runsHere && Boolean(status?.loaded);
  const generateButton = generateGate({
    busy,
    presetsHydrated: imagePresets.hydrated,
    loaded: Boolean(status?.loaded),
    canRecallModel: Boolean(rememberedModel),
    external: Boolean(external),
    switching: pickInFlight,
    loraReload,
    queueWaiting,
    canQueue,
    computerProblem,
  });
  const estimate = useMemo(() => {
    if (detailerOn || controlnetEngaged || workflow === "upscale" || workflow === "extend") return null;
    if (hiresRequest(hires, hiresCapability, workflow) !== undefined) return null;
    const size =
      workflow === "create" || workflow === "reference"
        ? { width, height }
        : workflow === "edit" && unifiedEdit
          ? editSize
          : sourceDims;
    if (!size || (!external && !status?.loaded)) return null;
    const history = images.filter((image) =>
      external
        ? image.model_kind === "connection" && image.model === external.modelId
        : image.model_kind !== "connection" && recipeModelToReload(image, status, ggufQuantLabel) === null,
    );
    const full = { ...size, steps: maxSteps !== null ? Math.min(steps, maxSteps) : steps, guidance: 0 };
    const run = drafting ? draftSettings(full, sizeLimits) : full;
    return estimateSeconds(
      {
        width: run.width,
        height: run.height,
        steps: run.steps,
        batch: batchSize,
        runs: count,
        workflow: WORKFLOW_TABS.find((tab) => tab.id === workflow)?.requires ?? "txt2img",
      },
      history,
      cloud,
    );
  }, [cloud, batchSize, controlnetEngaged, count, detailerOn, drafting, editSize, external, height, hires, hiresCapability, images, maxSteps, sizeLimits, sourceDims, status, steps, unifiedEdit, width, workflow]);
  const compareSdControls = sdCaps;
  const compareContext = useMemo<CompareContext>(
    () => ({
      prompt,
      negativePrompt,
      negativeCapable,
      negativeMinGuidance,
      guidanceFixed,
      guidance: effectiveGuidance,
      samplers: samplerOptions,
      samplerChoice,
      shift: shiftControl,
      cfgInterval: cfgIntervalSupported,
      loraCapable,
      loras: loras
        .filter((l) => l.id.trim())
        .map((l) => ({
          id: l.id,
          weight: l.weight,
          label: availableLoras.find((a) => a.id === l.id)?.display_name ?? l.id.split(/[\\/]/).pop() ?? l.id,
        })),
      sdControls: compareSdControls,
      hiresEngagesNegative: hiresEngagesNegative(hires, hiresCapability, workflow, negativeMinGuidance),
      detailerEngagesNegative: detailerEngagesNegative(detailerOn, detailerReady, detailerOptions, negativeMinGuidance),
      // The predicate the request uses (strength 0 runs plain text-to-image, where CFG rescale applies).
      controlnetEngaged,
    }),
    // samplerChoice is rebuilt every render; its two fields are what matter.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [prompt, negativePrompt, negativeCapable, negativeMinGuidance, guidanceFixed, effectiveGuidance, samplerOptions, samplerChoice.sampler, samplerChoice.scheduleType, shiftControl, cfgIntervalSupported, loraCapable, loras, availableLoras, compareSdControls, controlnetEngaged, hires, hiresCapability, workflow, detailerOn, detailerReady, detailerOptions],
  );

  const handleGenerateWithRecall = useCallback(async () => {
    if (busy !== null || !imagePresets.hydrated) return;
    if (external) {
      await handleGenerate();
      return;
    }
    if (status?.loaded && loraReload) {
      reloadWithLoras(true);
      return;
    }
    if (status?.loaded) {
      const kind = status.model_kind;
      if (
        status.repo_id &&
        (kind === "pipeline" ||
          ((kind === "gguf" || kind === "single_file") && status.gguf_filename))
      ) {
        const model = withEngagedFamily(
          lastLoad.current &&
            matchesRememberedModel(lastLoad.current, status) &&
            componentFilesMatch(lastLoad.current, status.component_files)
            ? lastLoad.current
            : rememberedModel &&
                matchesRememberedModel(rememberedModel, status) &&
                componentFilesMatch(rememberedModel, status.component_files)
              ? rememberedModel
              : { repoId: status.repo_id, kind, filename: status.gguf_filename ?? undefined },
          status,
        );
        forgetStaleImageComponents(model, status);
        rememberImageModel(model);
        setRememberedModel(model);
      }
      await handleGenerate();
      return;
    }
    if (!rememberedModel || !prompt.trim()) {
      toast.info(
        rememberedModel
          ? "Enter a prompt first."
          : "Pick an image model first.",
      );
      return;
    }
    pendingRecalledGeneration.current = {
      model: rememberedModel,
      load: loadSeq.current + 1,
      workflow,
      allowOversized: oversizedOnce.current,
    };
    const recalled = recalledComponentFiles(rememberedModel);
    const started = await handleLoad(
      rememberedModel.repoId,
      { kind: rememberedModel.kind, filename: rememberedModel.filename },
      // Only the family the remembered load engaged; the live selection belongs to whatever is picked next.
      {
        ...currentLoadAdvanced(rememberedModel.repoId, false, true),
        family_override: rememberedModel.familyOverride,
        // The recalled build's own encoder / VAE files, not whatever the fields hold now.
        text_encoder_file: recalled.textEncoderFiles,
        vae_file: recalled.vaeFile,
      },
      undefined,
      true,
    );
    if (!started) pendingRecalledGeneration.current = null;
  }, [
    busy,
    currentLoadAdvanced,
    external,
    handleGenerate,
    handleLoad,
    imagePresets.hydrated,
    loraReload,
    prompt,
    reloadWithLoras,
    rememberedModel,
    status,
    workflow,
  ]);
  useEffect(() => {
    if (!shouldRunQueuedOversizedRetry({ queued: oversizedRetryQueued, busy })) return;
    setOversizedRetryQueued(false);
    oversizedOnce.current = true;
    void handleGenerateWithRecall().finally(() => {
      oversizedOnce.current = false;
    });
  }, [oversizedRetryQueued, busy, handleGenerateWithRecall]);

  const canVary =
    runsHere && Boolean(status?.loaded && sdCaps?.variation_seed) && workflow === "create" && selected !== null &&
    canVaryImage(selected, status?.display_repo_id ?? status?.repo_id ?? null);
  const varyBlocked = canVary && selected ? varyBlockedReason(selected, loraCapable, sdCaps, status ?? {}) : null;
  // Vary runs the SELECTED image's recipe, not the form: restore it, then generate once the form has rendered.
  const [varyQueued, setVaryQueued] = useState(false);
  const handleVary = useCallback(() => {
    if (busy !== null || !selected || !sdCaps?.variation_seed || varyBlocked) return;
    varyOnce.current = {
      seed: selected.seed,
      variationSeed: randomVariationSeed(),
      strength: sdCaps.vary_strength ?? FALLBACK_VARY_STRENGTH,
    };
    restoreSettings(selected, true, "vary");
    setVaryQueued(true);
  }, [busy, restoreSettings, sdCaps, selected, varyBlocked]);
  useEffect(() => {
    if (!varyQueued || busy !== null) return;
    setVaryQueued(false);
    void handleGenerate();
  }, [varyQueued, busy, handleGenerate]);

  useEffect(() => {
    const pending = pendingRecalledGeneration.current;
    if (!pending) return;
    if (!active || (pending.load !== "next" && pending.load !== loadSeq.current)) {
      pendingRecalledGeneration.current = null;
      return;
    }
    if (pending.load === "next") return;
    if (busy !== null || !status?.loaded) return;
    pendingRecalledGeneration.current = null;
    const tab = WORKFLOW_TABS.find(
      (candidate) => candidate.id === pending.workflow,
    );
    if (
      pending.workflow !== workflow ||
      !tab ||
      !(status.workflows ?? []).includes(tab.requires ?? "txt2img")
    ) {
      toast.info(
        "Choose a workflow supported by the loaded model before generating.",
      );
      return;
    }
    if (!matchesRememberedModel(pending.model, status)) return;
    oversizedOnce.current = pending.allowOversized === true;
    void handleGenerate().finally(() => {
      oversizedOnce.current = false;
    });
  }, [active, busy, handleGenerate, status, workflow]);

  useEffect(() => {
    setSupported(
      offeredWorkflows(
        external && { workflows: remote?.workflows ?? null },
        status?.loaded ? (status.workflows ?? []) : null,
      ),
    );
  }, [external, remote, status?.loaded, status?.workflows, setSupported]);

  useEffect(() => {
    if (supported === null || pageMode !== "create") return;
    if (!supported.includes(workflow) && supported[0]) {
      setWorkflow(supported[0]);
    }
  }, [supported, workflow, setWorkflow, pageMode]);

  const activeWorkflowTab =
    WORKFLOW_TABS.find((t) => t.id === workflow) ?? WORKFLOW_TABS[0];

  const advancedControls = (
    <>
      <AdvancedSelect {...familySelect} badge={<ResolvedBadge status={status} controlKey="family_override" />} />
      <AdvancedSelect
        label="On model selection"
        hint="Choose Download only to prepare the selected model and its required assets without loading it. Applies to the next model you select; progress and cancellation appear in Downloads."
        value={modelSelectionAction}
        onValueChange={(v) => setModelSelectionAction(v as typeof modelSelectionAction)}
        options={[
          ["load", "Download and load"],
          ["download", "Download only"],
        ]}
      />
      {!external && engineSelectVisible(status) && (
        <AdvancedSelect
          label="Engine"
          hint={
            status?.gguf_diffusers_allowed === false
              ? ENGINE_HINT_CPU_ONLY
              : status?.engine_forced
                ? `${ENGINE_HINT} The server pins UNSLOTH_DIFFUSION_ENGINE=${status.engine_forced}, which wins over this choice.`
                : ENGINE_HINT
          }
          badge={<ResolvedBadge status={status} controlKey="engine" />}
          value={hostEngineChoice(engineChoice, status) ?? "auto"}
          onValueChange={(v) => setEngineChoice(v as EngineChoice)}
          options={engineOptionsFor(status)}
        />
      )}
      <AdvancedSelect
        label="Speed"
        hint="Auto picks per model: GGUF compiles at load; a dense model keeps the first two images exact and eager, then compiles from the 3rd (~2x from there). eager = fused kernels, no compile. default/max add torch.compile (max also TF32 + fused QKV, plus the step cache on 20+ step models)."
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
      {!status?.loaded
      || (sendsTransformerQuant(status.model_kind, status.repo_id ?? "")
          && !isNativeEngineStatus(status)) ? (
        <AdvancedSelect
          label="Precision"
          hint="How the model computes. Auto picks per model and GPU: usually INT8 (or FP8 where the card has it), quantising the transformer onto low-precision tensor cores, but it keeps BF16 for models where quantising was measured as no faster or visibly different, so Auto is not always the fastest choice. The loaded build reports what Auto picked. A GGUF pick reaches it by loading the FULL base model instead of the GGUF, and falls back to the GGUF as-is when the device, VRAM or disk can't take it; an official pipeline is already dense and is quantised in place, falling back to plain BF16. Off runs the checkpoint as-is."
          badge={<ResolvedBadge status={status} controlKey="transformer_quant" />}
          value={transformerQuant}
          onValueChange={(v) => setTransformerQuant(v as typeof transformerQuant)}
          options={[
            ["auto", "Auto (per model and GPU)"],
            ["none", "Off (run the checkpoint as-is)"],
            // Mac and CPU-only hosts cannot run the dense tensor-core path these schemes need.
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
          <span className="text-xs text-muted-foreground/60">
            Runs this checkpoint's own precision
          </span>
        </div>
      )}
      <AdvancedSelect
        label="Text encoder precision"
        hint={`Shrinks the text encoder to save memory, at some cost to image quality. Default selects an encoder based on the model and available hardware. This may require additional files. Choose Dense (bf16) to use the original encoder. FP8 (storage) supports CPU offload. FP8 (compute) needs an RTX 40 series or newer.${nvfp4Diffusion ? " NVFP4 is the smallest." : ""} The loaded build below reports what was applied.`}
        badge={<ResolvedBadge status={status} controlKey="text_encoder_quant" />}
        value={textEncoderQuant}
        onValueChange={(v) => setTextEncoderQuant(v as typeof textEncoderQuant)}
        options={withNvfp4Option(
          [
            ["auto", "Default"],
            // Omitting the field no longer means dense, since a family default can pick a scheme.
            ["none", "Dense (bf16)"],
            ["fp8", "FP8 (storage)"],
            ["fp8_dynamic", "FP8 (compute)"],
            ["int8", "INT8"],
            ["nvfp4", "NVFP4"],
          ] as SelectOption[],
          nvfp4Diffusion,
        )}
      />
      <AdvancedTextField
        label="Text encoder file(s)"
        hint={COMPONENT_FILES_HINT}
        multiline
        placeholder="../text_encoders/clip_l.safetensors"
        value={textEncoderFiles}
        onValueChange={setTextEncoderFiles}
      />
      <AdvancedTextField
        label="VAE file"
        hint={COMPONENT_FILES_HINT}
        placeholder="../vae/ae.safetensors"
        value={vaeFile}
        onValueChange={setVaeFile}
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
      {!external && imageGpuDevices.length > 0 && (
        <VramBudgetControl image modelLoading={busy === "loading"} />
      )}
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
      {gpuChoices.length > 0 && (
        <AdvancedSelect
          label="GPU"
          hint={`Which card this model loads on. Auto starts on whichever device torch is pointing at, which on a mixed box is not necessarily the largest, and on a computer with several GPUs may put the text encoder, or a copy of the model for the guidance pass, on a second card. Picking a card keeps the whole model on that card. Multi-GPU means the cards inside this one computer: using two machines (for example two DGX Sparks) for one image is not part of this release. ${MULTI_GPU_BATCH_NOTE}`}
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
        hint="Static skip extrapolates middle steps on a fixed schedule (12+ steps) and keeps the compile and CUDA graph. Auto uses it for text-to-image, at or above the step count it was measured at, on the models where it stayed close to the full render: Qwen-Image, Qwen-Image-2.1, FLUX.1 Krea dev, FLUX.2 klein base 4B on every speed tier but Off/Eager, and FLUX.1 dev and HunyuanImage 2.1 on Max only. First-Block-Cache reuses the transformer tail across steps (~1.4x, larger quality cost); Auto turns it on for other many-step models on Max only. UNSLOTH_DIFFUSION_AUTO_STEP_SKIP=0 stops Auto from picking Static skip."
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
          CPU offload
          <InfoHint>Offload to CPU to fit low-VRAM cards (slower). Overridden by Memory mode when that is not Auto.</InfoHint>
          <ResolvedBadge status={status} controlKey="cpu_offload" />
        </span>
        <Switch checked={cpuOffload} onCheckedChange={setCpuOffload} />
      </div>
      {isOwner && swapSetting && (
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
            Swap models for chat images
            <InfoHint>{swapSetting.managed_by_env
              ? "Configured by UNSLOTH_CHAT_IMAGE_SWAP."
              : "Let chat load an image generator when you ask for an image, then resume with the same chat model."}</InfoHint>
          </span>
          <Switch
            aria-label="Swap models for chat images"
            checked={swapSetting.enabled}
            disabled={savingSwap || swapSetting.managed_by_env}
            onCheckedChange={toggleChatImageSwap}
          />
        </div>
      )}
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
          {ALLOW_OVERSIZED_LABEL}
          <InfoHint>{ALLOW_OVERSIZED_HINT}</InfoHint>
        </span>
        <Switch
          checked={allowOversized}
          onCheckedChange={setAllowOversized}
          aria-label={ALLOW_OVERSIZED_LABEL}
        />
      </div>
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
          Live preview
          <InfoHint>
            {livePreviewUnavailable
              ? "The loaded model shows no preview while it denoises on this engine."
              : "Show a rough preview of the image while it denoises. Costs no measurable speed and never changes the final image."}
          </InfoHint>
        </span>
        <Switch
          checked={livePreview && !livePreviewUnavailable}
          onCheckedChange={(on) => setLivePreviewOff(!on)}
          disabled={livePreviewUnavailable}
          aria-label="Live preview"
        />
      </div>
      {sdCaps && (
        <>
          {sdCaps.prompt_weighting && (
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
                Prompt weighting
                <InfoHint>
                  AUTOMATIC1111 syntax: (word:1.2) weights a word, (word) is 1.1x, [word] is 1/1.1x,
                  \( and \) type a literal bracket, BREAK starts a new 75-token chunk. Prompts past 75
                  tokens are encoded in chunks instead of cut off. A prompt without this syntax that fits in
                  75 tokens renders exactly as before. Off reads brackets as plain text.
                </InfoHint>
              </span>
              <Switch
                checked={sdChoice.promptWeighting}
                onCheckedChange={(on) => setSdChoice((c) => ({ ...c, promptWeighting: on }))}
                aria-label="Prompt weighting"
              />
            </div>
          )}
          {sdCaps.clip_skip && (
            <SliderField
              label="CLIP skip"
              hint={`AUTOMATIC1111 numbering: 1 uses the model's own text-encoder layer. SDXL already reads the penultimate layer, so 1 and 2 render the same (Pony and Illustrious cards often say 2). ${sdCaps.clip_skip.max > 2 ? "3 and up read earlier layers." : ""}`}
              value={sdChoice.clipSkip}
              min={1}
              max={sdCaps.clip_skip.max}
              step={1}
              onChange={(v) => setSdChoice((c) => ({ ...c, clipSkip: v }))}
            />
          )}
          {sdCaps.cfg_rescale && (
            <SliderField
              label="CFG rescale"
              hint={
                controlnetEngaged
                  ? "Not available with a ControlNet: the SDXL ControlNet pipeline has no CFG rescale. Set the ControlNet strength to 0 or clear it to use this."
                  : sdCaps.cfg_rescale.recommended
                  ? `Rescales the guided prediction to fix overexposure. This is a v-prediction model: ${sdCaps.cfg_rescale.recommended} is the value from the zero-terminal-SNR paper. 0 = off.`
                  : "Rescales the guided prediction to fix overexposure, mostly for v-prediction checkpoints (0.7 there). 0 = off."
              }
              value={sdChoice.cfgRescale}
              min={0}
              max={sdCaps.cfg_rescale.max}
              step={0.05}
              onChange={(v) => setSdChoice((c) => ({ ...c, cfgRescale: v }))}
              disabled={controlnetEngaged}
            />
          )}
          {sdCaps.variation_seed && workflow === "create" && (
            <>
              <SliderField
                label="Variation strength"
                hint="Blends the seed's starting noise toward the variation seed's (AUTOMATIC1111 Variation seed): 0 = off, small values keep the composition, 1 = the variation seed alone. Text to image only. A batch keeps one seed and steps the variation seed."
                value={sdChoice.variationStrength}
                min={0}
                max={1}
                step={0.01}
                onChange={(v) => setSdChoice((c) => ({ ...c, variationStrength: v }))}
              />
              {sdChoice.variationStrength > 0 && (
                <Field label="Variation seed" hint="Leave empty for a random variation seed each run.">
                  <Input
                    placeholder="Random if empty"
                    value={sdChoice.variationSeed}
                    onChange={(e) => setSdChoice((c) => ({ ...c, variationSeed: e.target.value }))}
                    aria-label="Variation seed"
                  />
                </Field>
              )}
            </>
          )}
        </>
      )}
      <LoadedBuildSummary status={status} />
    </>
  );
  const stageShown = stageOpen || workflow !== "create";
  const showWall = () => {
    setStageOpen(false);
    if (workflow !== "create") setWorkflow("create");
  };
  const openWallItem = (item: LibraryItem) => {
    const media = wallMedia(item.id);
    const id = item.id.slice(item.id.indexOf(":") + 1);
    if (media === "video") void navigateToChat({ to: "/video", search: { item: id } });
    else if (media === "audio") void navigateToChat({ to: "/audio", search: { item: id } });
    else if (images.some((image) => image.id === id)) {
      pickImage(id);
      setStageOpen(true);
    } else void navigateSelf({ to: "/images", search: { item: id } });
  };
  const wallMenu = (item: LibraryItem) => {
    const id = wallMedia(item.id) === "image" ? item.id.slice("image:".length) : null;
    const image = id ? images.find((candidate) => candidate.id === id) : undefined;
    if (!image) return null;
    return (
      <GalleryItemMenu
        variant="overlay"
        noun="image"
        active={active}
        pinned={Boolean(image.pinned)}
        archived={Boolean(image.archived)}
        favorite={isFavorite(item.id)}
        onToggleFavorite={() => toggleFavorite(item.id)}
        onTogglePin={() => void handleTogglePin(image.id, !image.pinned)}
        onToggleArchive={() => void handleArchive(image.id)}
        onDelete={() => void handleDelete(image.id)}
        onDownload={() => void handleQuickDownload(image)}
        onAddToProject={(projectId) => addGalleryImageToProject(image.id, projectId)}
        leadingItems={editImageItem(image)}
      />
    );
  };
  const outputRatio =
    workflow === "create" || workflow === "reference"
      ? width / height
      : sourceDims
        ? sourceDims.width / sourceDims.height
        : 1;
  const wallPending: WallPending[] =
    busy === "generating"
      ? Array.from({ length: Math.min(batchSize, MAX_PENDING_TILES) }, (_, index) => ({
          id: `pending-${index}`,
          ratio: outputRatio,
          label: genStep ? wallStepLabel(genStep) : "Starting…",
          progress: genStep ? genStep.fraction : null,
          preview: index === 0 ? livePreviewSrc : undefined,
        }))
      : [];
  const toolList: CreateTool[] = WORKFLOW_TABS.map(({ id, label, icon }) => ({
    id,
    label,
    icon,
    blocked: isWorkflowEnabled(id, supported) ? undefined : "The loaded model cannot do this. Pick another model.",
  }));
  const pickTool = (id: string) => {
    const next = id as WorkflowId;
    setStageOpen(true);
    setWorkflow(next);
    if (next === "create" || !stagePicture || (initImage && initSourceId === stagePicture.id)) return;
    const claimed = ++editRequest.current;
    stagePicture
      .read()
      .then((dataUrl) => claimed === editRequest.current && handleInitChange(dataUrl, stagePicture.id))
      .catch(() => toast.error("Could not read the image"));
  };
  const addPicture = async (file: File) => {
    const dataUrl = await readPicture(file, MAX_UPLOAD_IMAGE_SIDE);
    if (!dataUrl) return;
    if (workflow === "create") applyEditSource(dataUrl);
    else if (!initImage) handleInitChange(dataUrl);
    else if (takesMoreImages) setReferenceImages((prev) => [...prev.filter(Boolean), dataUrl]);
    else handleInitChange(dataUrl);
  };
  const removePicture = (index: number) => {
    if (index === 0) handleInitChange(null);
    else setReferenceImages((prev) => prev.filter((_, i) => i !== index - 1));
  };
  const takesMoreImages =
    (workflow === "reference" || (workflow === "edit" && (unifiedEdit || multiImageEdit))) &&
    referenceImages.length < maxExtras;
  const composerImages = workflow === "create" || !initImage ? [] : [initImage, ...referenceImages.filter(Boolean)];
  const generateNow = () => {
    if (generateButton.disabled) return;
    if (busy === "generating") {
      if (canQueue && compareRun === null) handleQueue();
    } else if (generateButton.action === "queue") handleQueue();
    else void handleGenerateWithRecall();
  };
  const enhanceable = (image: GalleryImage | null | undefined) =>
    Boolean(image?.draft) && !external && Boolean(status?.loaded) && isWorkflowEnabled("upscale", supported);
  const [enhanceQueued, setEnhanceQueued] = useState(false);
  const enhanceDraft = async (image: GalleryImage) => {
    const full = image.draft;
    if (!full || busy !== null) return;
    const claimed = ++editRequest.current;
    let source: string;
    try {
      source = await fitImageDataUrl(await blobToDataUrl(await fetchGalleryBlob(image.url)), MAX_UPLOAD_IMAGE_SIDE);
    } catch {
      toast.error("Could not read the draft");
      return;
    }
    if (claimed !== editRequest.current) return;
    setWorkflow("upscale");
    setPromptFor("upscale", image.prompt);
    handleInitChange(source, image.id);
    setUpscaleFactor(Math.min(4, Math.max(1, full.width / image.width)));
    setUpscaleStrength(DRAFT_DETAIL);
    setUpscaleModel(null);
    setSteps(full.steps);
    setGuidance(image.guidance);
    setEnhanceQueued(true);
  };
  useEffect(() => {
    if (!enhanceQueued || busy !== null || workflow !== "upscale" || !initImage) return;
    setEnhanceQueued(false);
    void handleGenerate();
    setWorkflow("create");
  }, [enhanceQueued, busy, workflow, initImage, handleGenerate, setWorkflow]);
  // Enter flushes the typed prompt first; the run starts from the render that has it.
  const [submitAsk, setSubmitAsk] = useState(0);
  const submitDone = useRef(0);
  useEffect(() => {
    if (submitAsk === submitDone.current) return;
    submitDone.current = submitAsk;
    generateNow();
  });

  const sizePopover = (
    <>
      <RatioTiles
        value={aspect}
        portrait={portrait}
        onPick={(key, turned) => {
          const [a, b] = ASPECT_RATIOS[key];
          const next = matchSourceSize(turned ? b : a, turned ? a : b, Math.sqrt(width * height), sizeLimits);
          setWidth(next.width);
          setHeight(next.height);
          setAspect(key);
          setPortrait(turned);
        }}
      />
      {(!hosted || hosted.size_limits) && resolutionField}
    </>
  );
  const strengthControls = (
    <SliderField
      label="Strength"
      hint="How much to redraw the source. Low keeps the original composition; high reimagines it from the prompt."
      value={strength}
      min={0.1}
      max={1}
      step={0.05}
      onChange={setStrength}
    />
  );
  const extendControls = (
    <>
      <SliderField
        label="Expand by"
        hint="How far to grow each selected side, as a percent of the image's size."
        value={extendPct}
        min={10}
        max={100}
        step={5}
        onChange={setExtendPct}
      />
      <Field label="Sides" hint="Which edges to extend.">
        <div className="grid grid-cols-2 gap-1.5">
          {(
            [
              ["top", "Top"],
              ["bottom", "Bottom"],
              ["left", "Left"],
              ["right", "Right"],
            ] as Array<[keyof ExtendSides, string]>
          ).map(([key, label]) => {
            const on = extendSides[key];
            return (
              <button
                key={key}
                type="button"
                aria-pressed={on}
                onClick={() => setExtendSides((s) => ({ ...s, [key]: !s[key] }))}
                className={cn(
                  // No border in either mode: the fill alone marks the state, and a ring would not survive
                  // mouse focus anyway (index.css blanks it).
                  "rounded-full px-2 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  on
                    ? "bg-wash-15 text-foreground hover:bg-wash-20 dark:bg-wash-25 dark:hover:bg-wash-30"
                    : "bg-muted text-muted-foreground hover:bg-muted/70 hover:text-foreground dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]",
                )}
              >
                {label}
              </button>
            );
          })}
        </div>
      </Field>
    </>
  );
  const upscaleControls = (
    <>
      <SliderField
        label="Scale"
        hint="How much larger to make the image. The output size is the source size times this factor (capped and rounded to a multiple of 16)."
        value={upscaleFactor}
        min={1.5}
        max={4}
        step={0.5}
        onChange={setUpscaleFactor}
      />
      <SliderField
        label="Detail strength"
        hint="How much new detail to add while upscaling. Low keeps the image faithful to the source; high adds more (and may drift). 0.35 is a good hires-fix default."
        value={upscaleStrength}
        min={0.1}
        max={0.6}
        step={0.05}
        onChange={setUpscaleStrength}
      />
      <UpscaleModelField models={upscaleModels} value={upscaleModel} onChange={setUpscaleModel} />
    </>
  );
  const countControls = (
    <>
      <SliderField
        label={cloud ? "Images" : "Batch size"}
        hint={
          cloud
            ? "How many images to ask for at once."
            : "How many images to make at once. Faster than running them one by one, but uses more VRAM. They share a seed but each one is different."
        }
        value={batchSize}
        min={1}
        max={maxBatch}
        step={1}
        onChange={setBatchSize}
      />
      <SliderField
        label="Runs"
        hint={
          cloud
            ? "How many times to repeat the request, one after another."
            : "How many times to repeat the generation, one after another. Each run uses the next seed, so the images differ and can be reproduced."
        }
        value={count}
        min={1}
        max={RUNS_SLIDER_MAX}
        step={1}
        onChange={setCount}
      />
    </>
  );

  return (
    <div
      {...{ [MEDIA_RAIL_ROOT_ATTR]: "" }}
      style={railRootStyle}
      className="diffusion-surface media-header-layout @container relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden pt-[var(--studio-content-top-inset,0px)]"
    >
      {active && <GuidedTour {...tour.tourProps} />}
      {pageMode === "train" ? (
        <>
          <MediaRailResizeHandle kind="images" placement="page" className="hidden @[50rem]:block" />
          <div className="pointer-events-none relative z-40 grid h-[var(--studio-chat-header-height,48px)] shrink-0 grid-cols-[minmax(0,var(--media-rail-width,calc(408px*var(--ui-space-scale,1))))_minmax(var(--media-header-min-width),1fr)] @max-[30rem]:grid-cols-[minmax(0,1fr)_auto] @max-[30rem]:pr-3">
            <div
              className={cn(
                "pointer-events-none flex h-full min-w-0 items-start overflow-hidden pr-3 @[50rem]:border-r @[50rem]:border-border/60",
                isMobile
                  ? "pl-12"
                  : !pinned && isTauri
                    ? "pl-[var(--studio-collapsed-chat-controls-inset,0.75rem)]"
                    : "pl-[var(--studio-media-header-left-inset,1.5rem)]",
              )}
            >
              <div className="pointer-events-auto flex min-w-0 max-w-full items-center gap-2 overflow-hidden pt-[var(--studio-chat-header-padding-top,11px)]">
                <TrainBaseSelector
                  families={trainFamilies}
                  familyName={trainFamilyName}
                  base={trainBaseChoice}
                  onSelect={(family, repo) => {
                    setTrainFamilyName(family);
                    setTrainBaseChoice(repo);
                  }}
                />
              </div>
            </div>
            <div className="grid h-full min-w-0 grid-cols-[minmax(0,1fr)_auto_minmax(max-content,1fr)]">
              <div data-media-header-centre className="pointer-events-auto col-start-2 justify-self-center pt-[calc(var(--studio-chat-header-padding-top,11px)-2px*var(--ui-space-scale,1))]">
                <PillTabs
                  dataTour="images-mode"
                  ariaLabel="Page mode"
                  value={pageMode}
                  onValueChange={(v) => setPageMode(v as "create" | "train")}
                  fit={true}
                  className="h-[calc(34px*var(--ui-space-scale,1))] [&>button]:h-[calc(34px*var(--ui-space-scale,1))] [&>button]:px-7 @[68rem]:[&>button]:px-14 [[data-media-header-tight]_&]:[&>button]:px-4 @max-[30rem]:[&>button]:px-2.5 @max-[30rem]:[&>button>[data-pill-tab-label]]:sr-only"
                  tabs={[
                    { value: "create", label: "Create", icon: <HugeiconsIcon icon={SparklesIcon} className="size-3.5" /> },
                    { value: "train", label: "Train", icon: <HugeiconsIcon icon={TestTubeOutlineIcon} className="size-3.5" /> },
                  ]}
                />
              </div>
              {/* The chat header's right inset. */}
              <MediaHeaderActions className="pr-[calc(var(--thread-scrollbar-gutter,10px)+0.5rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))]">
                <MediaApiButton
                  kind="images"
                  model={status?.loaded ? (status.repo_id ?? null) : null}
                />
                <LibraryPageLink tab="images" iconOnly={true} />
                <SiblingMediaPageLink to="/video" />
              </MediaHeaderActions>
            </div>
          </div>
        </>
      ) : (
        <CreateHeader back={stageShown ? { label: "All results", onClick: showWall } : undefined}>
          <MediaApiButton
            kind="images"
            model={status?.loaded ? (status.repo_id ?? null) : null}
          />
          <LibraryPageLink tab="images" iconOnly={true} />
          <span data-tour="images-mode" className="flex">
            <HeaderButton label="Train on your own pictures" icon={TestTubeOutlineIcon} onClick={() => setPageMode("train")} />
          </span>
        </CreateHeader>
      )}
      {trainMounted && (
        <div className={pageMode === "train" ? "contents" : "hidden"} inert={pageMode !== "train" || undefined}>
          <DiffusionTrainPanel
            active={active && pageMode === "train"}
            loadedFamily={status?.family ?? null}
            loadedBaseRepo={
              // For a GGUF load repo_id is a checkpoint path, not a trainable base.
              status?.base_repo ?? status?.repo_id ?? null
            }
            onTrainingComplete={() => setLoraRefreshKey((k) => k + 1)}
            onDeploy={handleDeployAdapter}
            // Video-family adapters bake into the Video loader, which takes the request on arrival.
            onDeployVideo={(args) => {
              useVideoDeployStore.getState().requestDeploy(args);
              void navigateSelf({ to: "/video" });
            }}
            familyName={trainFamilyName}
            onFamilyNameChange={setTrainFamilyName}
            baseChoice={trainBaseChoice}
            onBaseChoiceChange={setTrainBaseChoice}
            onFamiliesChange={setTrainFamilies}
            savedPresets={true}
          />
        </div>
      )}
      {pageMode !== "train" && (
        <div className="relative flex min-h-0 w-full min-w-0 flex-1">
          <div
            ref={previewDropRef}
            data-tour="images-preview"
            className="relative flex min-w-0 flex-1 flex-col overflow-hidden"
            onDragOver={onImportDragOver}
            onDrop={onImportDrop}
          >
            <input
              ref={importFileRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              className="hidden"
              data-testid="images-import-settings-input"
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.target.value = "";
                if (file) void importSettingsFromFile(file);
              }}
            />
            {viewerImage && viewerSrc && (
              <MediaViewer
                open={true}
                onOpenChange={(open) => !open && setViewerId(null)}
                title={viewerImage.prompt || t("library.viewer.untitledImage")}
                meta={`Generated · ${viewerImage.width} × ${viewerImage.height}`}
                media={true}
                noun="image"
                actions={{
                  primary: {
                    label: t("library.menu.chatAboutThis"),
                    icon: MessageCircleIcon,
                    onClick: () =>
                      void chatAboutMedia(
                        navigateToChat,
                        // WebKit shows the object URL but cannot refetch it.
                        () => fetchGalleryResponse(viewerImage.url),
                        viewerImage.prompt,
                        "image",
                      ),
                  },
                  onDownload: () => void handleQuickDownload(viewerImage),
                  reveal: revealLabel
                    ? { label: revealLabel, onClick: () => revealInFolder(`image:${viewerImage.id}`) }
                    : undefined,
                  favorite: isFavorite(`image:${viewerImage.id}`),
                  onToggleFavorite: () => toggleFavorite(`image:${viewerImage.id}`),
                  onAddToProject: (projectId) => addGalleryImageToProject(viewerImage.id, projectId),
                  onDelete: () => {
                    setViewerId(null);
                    void handleDelete(viewerImage.id);
                  },
                }}
              >
                <img src={viewerSrc} alt={viewerImage.prompt} className="size-full object-contain" />
              </MediaViewer>
            )}
            <div className={cn("flex min-h-0 flex-1 flex-col", stageShown && "hidden")} inert={stageShown || undefined}>
              <MediaWall
                active={active && !stageShown}
                pending={wallPending}
                onOpen={openWallItem}
                onUsePrompt={(item) => setPromptFor("create", wallPrompt(item))}
                tileMenu={wallMenu}
                onEnhance={
                  external || busy !== null || !status?.loaded || !isWorkflowEnabled("upscale", supported)
                    ? undefined
                    : (item) => {
                        const draft = images.find((image) => `image:${image.id}` === item.id);
                        if (draft) void enhanceDraft(draft);
                      }
                }
                empty={
                  <div className="flex flex-col items-center gap-8 pt-[max(2rem,10vh)] text-center">
                    <h1 className="text-balance font-heading text-3xl font-medium">What do you want to make?</h1>
                    {busy === "generating" ? null : emptyStage}
                  </div>
                }
              />
            </div>
            <div
              className={cn(
                "flex min-h-0 flex-1 pb-[calc(var(--create-dock-height,180px)+0.25rem)]",
                !stageShown && "hidden",
              )}
            >
              <div className="relative flex min-h-0 min-w-0 flex-1 flex-col">
                {painter && initImage && (
                  <PaintStage
                    key={`${painter}-${paintRound}`}
                    image={initImage}
                    mode={painter === "inpaint" ? "mask" : (localizedMode ?? "mask")}
                    hidden={!paintShown || !active}
                    memoryRef={painter === "inpaint" ? inpaintPaint : editPaint}
                    applyMask={pendingMask}
                    onMaskApplied={onMaskApplied}
                    onLayerChange={painter === "inpaint" ? setMaskImage : onLocalizedLayer}
                    onColorsChange={painter === "inpaint" ? undefined : onLocalizedColors}
                  />
                )}
                <div
                  className={cn(
                    "hover-scrollbar relative flex flex-1 items-center justify-center overflow-auto p-6 px-10 @[50rem]:pt-[calc(60px*var(--ui-space-scale,1))] @[70rem]:pl-[calc(128px*var(--ui-space-scale,1))]",
                    paintShown && "hidden",
                  )}
                >
                  {painter && !paintShown && busy !== "generating" && (
                    <Button
                      type="button"
                      variant="secondary"
                      size="sm"
                      className="absolute bottom-4 left-4 z-10 h-10 gap-1.5 rounded-full px-4 shadow-lg"
                      onClick={openPainter}
                    >
                      <HugeiconsIcon icon={PaintbrushIcon} className="size-3.5" />
                      {painter === "inpaint" ? "Edit mask" : "Edit region"}
                    </Button>
                  )}
                  {selected && !stagePreviewSrc && (
                    <EditHistory image={selected} images={images} thumbs={thumbById} onPick={pickVersion} />
                  )}
                  {stagePreviewSrc ? (
                    <img
                      src={stagePreviewSrc}
                      alt="Live preview of the image being generated"
                      data-testid="images-live-preview"
                      style={{ maxWidth: width, maxHeight: height }}
                      className="media-stage-shadow size-full object-contain shadow-sm"
                    />
                  ) : selected && selectedSrc ? (
                    <>
                      {comparing && before ? (
                        <CompareSlider before={before} after={selectedSrc} width={selected.width} height={selected.height} />
                      ) : (
                        <img
                          src={selectedSrc}
                          alt={selected.prompt}
                          style={TRANSPARENCY_CHECKER}
                          role="button"
                          tabIndex={0}
                          aria-label={openImageLabel(t, selected.prompt)}
                          onClick={openViewer}
                          onKeyDown={(event) => {
                            if (event.key === "Enter" || event.key === " ") {
                              event.preventDefault();
                              openViewer();
                            }
                          }}
                          className="media-stage-shadow max-h-full max-w-full cursor-zoom-in object-contain shadow-sm"
                        />
                      )}
                      {/* Actions grouped in one glass toolbar so they stay legible over any image. Size and seed
                          live in the Recipe popover. */}
                      {/* No button borders: focus returning from a menu would draw one. Keyboard focus tints instead. */}
                      <div className="absolute bottom-4 right-4 z-10 flex items-center gap-0.5 rounded-full bg-background/80 @[50rem]:bottom-auto @[50rem]:top-2 p-1 shadow-lg ring-1 ring-border backdrop-blur [&_[data-slot=button]]:border-0 [&_[data-slot=button]:focus-visible]:bg-muted">
                        <Button
                          size="icon-sm"
                          variant="ghost"
                          aria-label={t("library.viewer.openImage")}
                          title={t("library.viewer.openImage")}
                          onClick={(event) => {
                            // Safari does not focus a clicked button, and the viewer returns focus to what had it.
                            event.currentTarget.focus();
                            openViewer();
                          }}
                        >
                          <HugeiconsIcon icon={ExpandArrowsIcon} strokeWidth={1.5} className="size-4" />
                        </Button>
                        <RecipePopover image={selected} onRestore={restoreSettings} active={active} />
                        {enhanceable(selected) && (
                          <Button
                            size="sm"
                            variant="ghost"
                            className="gap-1.5"
                            title="Finish this draft at full size. Small details may change."
                            disabled={busy !== null}
                            onClick={() => void enhanceDraft(selected)}
                          >
                            <HugeiconsIcon icon={SparklesIcon} strokeWidth={1.75} className="size-4" />
                            Enhance
                          </Button>
                        )}
                        {comparable && (
                          <Button
                            size="sm"
                            variant="ghost"
                            className="gap-1.5 aria-pressed:bg-muted"
                            title="Compare with the image this was made from"
                            aria-pressed={comparing}
                            onClick={toggleCompare}
                          >
                            <HugeiconsIcon icon={ViewIcon} strokeWidth={1.75} className="size-4" />
                            Before
                          </Button>
                        )}
                        <DropdownMenu>
                          <DropdownMenuTrigger asChild={true}>
                            <Button size="sm" variant="ghost" className="gap-1.5">
                              <HugeiconsIcon icon={Download01Icon} className="size-4" />
                              Download
                            </Button>
                          </DropdownMenuTrigger>
                          <DropdownMenuContent align="end">
                            <DropdownMenuItem
                              onClick={() => void downloadImage(selected, "png", selectedSrc)}
                            >
                              PNG (lossless)
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              onClick={() => void downloadImage(selected, "jpeg", selectedSrc)}
                            >
                              JPEG (smaller)
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              onClick={() => void downloadImage(selected, "webp", selectedSrc)}
                            >
                              WebP
                            </DropdownMenuItem>
                            <DropdownMenuSeparator />
                            <DropdownMenuItem
                              onClick={() => useSettingsDialogStore.getState().openDialog("library")}
                              className="justify-between gap-4 text-muted-foreground"
                            >
                              Info stamp
                              <span className="text-xs">{imageInfoStamp ? "On" : "Off"}</span>
                            </DropdownMenuItem>
                          </DropdownMenuContent>
                        </DropdownMenu>
                        <GalleryItemMenu
                          noun="image"
                          active={active}
                          pinned={Boolean(selected.pinned)}
                          archived={Boolean(selected.archived)}
                          favorite={isFavorite(`image:${selected.id}`)}
                          onToggleFavorite={() => toggleFavorite(`image:${selected.id}`)}
                          onTogglePin={() =>
                            void handleTogglePin(selected.id, !selected.pinned)
                          }
                          onToggleArchive={() => void handleArchive(selected.id)}
                          onDelete={() => void handleDelete(selected.id)}
                          onDownload={() => void handleQuickDownload(selected)}
                          onAddToProject={(projectId) => addGalleryImageToProject(selected.id, projectId)}
                          leadingItems={editImageItem(selected)}
                        />
                      </div>
                    </>
                  ) : selected ? (
                    <>
                      {selectedThumb && (
                        <img
                          src={selectedThumb}
                          alt={selected.prompt}
                          style={{ maxWidth: selected.width, maxHeight: selected.height }}
                          className="size-full object-contain"
                        />
                      )}
                      <div className="absolute bottom-4 right-4 z-10 flex items-center gap-0.5 rounded-full bg-background/80 @[50rem]:bottom-auto @[50rem]:top-2 p-1 shadow-lg ring-1 ring-border backdrop-blur [&_[data-slot=button]]:border-0 [&_[data-slot=button]:focus-visible]:bg-muted">
                        {srcErrors[selected.id] ? (
                          <>
                            <span role="alert" className="sr-only">Full-resolution download failed.</span>
                            <Button
                              variant="ghost"
                              size="sm"
                              className="gap-1.5"
                              title="Full-resolution download failed. Retry downloading."
                              onClick={() => void ensureSrc(selected)}
                            >
                              <HugeiconsIcon icon={ReloadIcon} className="size-4" />
                              Retry download
                            </Button>
                          </>
                        ) : (
                          <Button
                            size="sm"
                            variant="ghost"
                            className="gap-1.5"
                            disabled
                            title="Loading full-resolution image…"
                          >
                            <Spinner className="size-4" label="Loading full-resolution image" />
                            Loading image…
                          </Button>
                        )}
                      </div>
                    </>
                  ) : busy === "generating" ? null : (
                    emptyStage
                  )}

                  {busy === "generating" && (
                    <div
                      className={cn(
                        "pointer-events-none absolute flex justify-center px-4",
                        selectedSrc || livePreviewSrc ? "inset-x-0 bottom-4" : "inset-0 items-center",
                      )}
                    >
                      <div className="w-72 max-w-full rounded-xl bg-background/85 p-3 shadow-lg ring-1 ring-border backdrop-blur">
                        <ModelLoadDescription
                          className="min-h-0"
                          title={
                            compareRun && genDone != null
                              ? compareRun.title(genDone)
                              : genDone != null && count > 1
                                ? `Run ${genDone + 1}/${count}`
                                : null
                          }
                          message="Starting…"
                          progressPercent={genStep ? genStep.fraction * 100 : null}
                          progressLabel={genStep ? genStepLabel(genStep) : null}
                        />
                      </div>
                    </div>
                  )}
                </div>
              </div>
              {(images.length > 0 || busy === "generating") && (
                <div
                  ref={stripRef}
                  {...stripReorder.stripProps}
                  aria-label="History"
                  className="flex min-h-0 shrink-0 flex-col gap-2 overflow-y-auto px-3 py-2 [scrollbar-width:none] @max-[40rem]:hidden"
                  onScroll={(e) => {
                    const el = e.currentTarget;
                    if (el.scrollHeight - el.scrollTop - el.clientHeight < 400) void loadMore();
                  }}
                >
                  {busy === "generating" && (
                    <button
                      type="button"
                      data-testid="images-live-tile"
                      aria-label="Follow the running generation"
                      title="Follow the running generation"
                      onClick={() => setPickedDuringRun(false)}
                      className="flex size-16 shrink-0 animate-pulse items-center justify-center overflow-hidden rounded-lg bg-muted/50 outline-none ring-2 ring-wash-30 focus-visible:ring-ring"
                    >
                      {livePreviewSrc ? (
                        <img src={livePreviewSrc} alt="" className="size-full object-cover" />
                      ) : (
                        <Spinner className="size-5 text-muted-foreground" />
                      )}
                    </button>
                  )}
                  {images.map((image) => (
                    <GalleryStripTile
                      key={image.id}
                      image={image}
                      src={thumbById[image.id] ?? srcById[image.id]}
                      selected={!stagePreviewSrc && image.id === selected?.id}
                      menuOpen={tileMenuId === image.id}
                      active={active}
                      favorite={isFavorite(`image:${image.id}`)}
                      dragging={stripReorder.draggingId === image.id}
                      cueEdge={stripReorder.cue?.id === image.id ? stripReorder.cue.edge : null}
                      promptBoundary={promptBoundaries.has(image.id)}
                      actions={stripTileActions}
                    />
                  ))}
                  {hasMore && (
                    <div className="flex size-16 shrink-0 items-center justify-center">
                      <Spinner className="size-4 text-muted-foreground" />
                    </div>
                  )}
                </div>
              )}
            </div>
            <CreateDock>
              <GenerationQueuePanel
                jobs={imageQueue.jobs}
                onCancel={handleCancelQueued}
                onMove={handleMoveQueued}
                onClear={handleClearQueue}
              />
              {stageShown && (
                <CreateTools label="Change this image" tools={toolList} value={workflow} onPick={pickTool} />
              )}
              <form
                data-tour="images-settings"
                data-testid="images-composer"
                className={COMPOSER_CARD}
                onSubmit={(event) => {
                  event.preventDefault();
                  generateNow();
                }}
              >
                {workflow !== "create" && (
                  <ComposerSources
                    images={composerImages}
                    word={imageWord}
                    stage={stagePicture}
                    onRemove={removePicture}
                    onUseStage={handleInitChange}
                  />
                )}
                <ComposerPrompt hint={(external ? remote : status)?.prompt_hint || undefined}>
                  <DeferredTextarea
                    data-type-to-activate="prompt"
                    rows={1}
                    aria-label={workflow === "edit" ? "Instruction" : "Prompt"}
                    className={COMPOSER_INPUT}
                    placeholder={
                      examplesDismissed[workflow] ? undefined : WORKFLOW_EXAMPLE_PROMPTS[workflow]
                    }
                    value={prompt}
                    onFocus={() => {
                      if (examplesDismissed[workflow]) return;
                      dismissExample(`images:${workflow}`);
                      setExamplesDismissed((prev) => ({ ...prev, [workflow]: true }));
                    }}
                    onValueChange={setPrompt}
                    onKeyDown={(e) => {
                      if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return;
                      e.preventDefault();
                      const typed = e.currentTarget.value;
                      flushSync(() => setPrompt(typed));
                      setSubmitAsk((n) => n + 1);
                    }}
                    onPaste={(e) => {
                      const picture = e.clipboardData.files[0];
                      if (picture?.type.startsWith("image/")) {
                        e.preventDefault();
                        void addPicture(picture);
                        return;
                      }
                      // A whole AUTOMATIC1111 / Forge / Civitai block fills the form instead of the prompt.
                      const text = e.clipboardData.getData("text/plain");
                      if (isGenerationParametersPaste(text)) {
                        e.preventDefault();
                        void importSettingsFromText(text);
                      }
                    }}
                  />
                </ComposerPrompt>
                <div className={COMPOSER_ROW}>
                  <AddPictureButton
                    label={composerImages.length > 0 && !takesMoreImages ? "Replace the picture" : "Add a picture"}
                    onFile={(file) => void addPicture(file)}
                  />
                  {!stageShown && <MediaSwitch kind="images" />}
                  <div className={COMPOSER_CHIPS}>
                    <ModelSelector
                      triggerDataTour="images-model"
                      models={imageModels}
                      externalModels={externalModels}
                      value={(external && externalModelId) || selectorModelId}
                      loadedModelIdOverride={selectorModelId}
                      loadedPrecisionOverride={
                        !external && busy !== "unloading" ? loadedTransformerPrecisionLabel(status) : null
                      }
                      activeGgufVariant={quant}
                      onValueChange={handleModelSelect}
                      resolveDownloadFootprint={resolveDownloadFootprint}
                      loaded={busy === "unloading" ? false : undefined}
                      onEject={status?.loaded && busy !== "unloading" ? handleEject : undefined}
                      variant="ghost"
                      className="min-w-24 max-w-56 shrink overflow-hidden rounded-full !pl-3 !pr-2 !h-[calc(34px*var(--ui-space-scale,1))] hover:bg-accent [&_.text-ui-16]:!text-ui-13"
                      task={IMAGE_GEN_TASKS}
                      catalog={imageCatalog}
                      rowNote={(id) => imageModelNote(id, imageCatalog, recommendedSettingsFor(id, "image"))}
                      opaqueKind={opaqueKind}
                      hubCapability="image-gen"
                      placeholder="Select image model"
                      open={active && selectorOpen}
                      onOpenChange={(o) => setSelectorOpen(active && o)}
                    />
                    {busy === "loading" && (
                      <Tooltip>
                        <TooltipTrigger asChild={true}>
                          <Button
                            type="button"
                            variant="outline"
                            size="sm"
                            aria-label="Cancel load"
                            className="!h-[var(--studio-chat-control-height,34px)] shrink-0 rounded-full text-xs"
                            onClick={() => void handleCancelLoad()}
                          >
                            Cancel load
                          </Button>
                        </TooltipTrigger>
                        <TooltipContent>Stop loading this model</TooltipContent>
                      </Tooltip>
                    )}
                    {busy === "loading" && closedLoad && (
                      <LoadInlineStatus p={closedLoad} />
                    )}
                    {workflow === "transform" ? (
                      <ComposerChip icon={<HugeiconsIcon icon={MagicWand01Icon} strokeWidth={1.75} className="size-4" />} label="Strength" popover={strengthControls}>
                        {strength}
                      </ComposerChip>
                    ) : workflow === "extend" ? (
                      <ComposerChip icon={<HugeiconsIcon icon={ExpandArrowsIcon} strokeWidth={1.75} className="size-4" />} label="Expand by" popover={extendControls}>
                        {extendPct}%
                      </ComposerChip>
                    ) : workflow === "upscale" ? (
                      <ComposerChip icon={<HugeiconsIcon icon={ZoomInAreaIcon} strokeWidth={1.75} className="size-4" />} label="Scale" popover={upscaleControls}>
                        {upscaleFactor}×
                      </ComposerChip>
                    ) : workflow === "inpaint" || (cloud && workflow === "edit") || unifiedEditActive || (workflow === "edit" && !unifiedEdit) ? null : (
                      <ComposerChip icon={<RatioGlyph ratio={width / height} />} label="Size" popover={sizePopover}>
                        {aspect === "custom" ? `${width} × ${height}` : portrait ? aspect.split(":").reverse().join(":") : aspect}
                      </ComposerChip>
                    )}
                    <ComposerChip
                      icon={<HugeiconsIcon icon={Layers01Icon} strokeWidth={1.75} className="size-4" />}
                      label="How many"
                      popover={countControls}
                    >
                      {batchSize * count}
                    </ComposerChip>
                  </div>
                  {workflow !== "edit" && (
                    <DescribeImageButton
                      iconOnly={true}
                      active={active}
                      stageImage={
                        selected
                          ? async () =>
                              fitImageDataUrl(await blobToDataUrl(await fetchGalleryBlob(selected.url)), DESCRIBE_IMAGE_SIDE)
                          : null
                      }
                      onUse={setPrompt}
                    />
                  )}
                  <SettingsToggle />
                  <div className="flex shrink-0 items-center gap-1.5">
                    {busy === "generating" ? (
                      /* Replaces Generate while a run is in flight. Every workflow funnels through the same
                         handler, so one control stops all of them. */
                      <>
                        <Button
                          className="relative z-10 text-ui-13 hover:bg-muted dark:hover:bg-muted"
                          variant="outline"
                          onClick={handleCancelGenerate}
                        >
                          <Spinner className="mr-2 size-4" />
                          {stopButtonLabel({ stopping, done: genDone, count })}
                        </Button>
                        {canQueue && compareRun === null && (
                          <Button className="relative z-10 text-ui-13" onClick={handleQueue} disabled={!imagePresets.hydrated}>
                            Queue
                          </Button>
                        )}
                      </>
                    ) : (
                      <>
                        <Button variant="primary"
                          type="submit" className="h-[calc(36px*var(--ui-space-scale,1))] px-5 py-0 text-ui-13 font-semibold bg-control-accent text-control-accent-foreground hover:bg-control-accent/85 disabled:bg-muted disabled:text-muted-foreground disabled:opacity-100"
                          // Jobs still waiting: a new one lines up behind them instead of jumping the queue.
                          onClick={generateButton.action === "queue" ? handleQueue : handleGenerateWithRecall}
                          disabled={generateButton.disabled}
                        >
                          {drafting && generateButton.action !== "queue" && generateButton.label === "Generate" ? (batchSize * count > 1 ? "Generate drafts" : "Generate draft") : generateButton.label}
                        </Button>
                        {canVary && (
                          <Tooltip>
                            <TooltipTrigger asChild={true}>
                              {/* A disabled button gets no pointer events; the span keeps the reason reachable. */}
                              <span className="relative z-10 inline-flex">
                                <Button
                                  className="text-ui-13"
                                  variant="secondary"
                                  disabled={busy !== null || varyBlocked !== null}
                                  onClick={handleVary}
                                >
                                  Vary
                                </Button>
                              </span>
                            </TooltipTrigger>
                            <TooltipContent>
                              {varyBlocked ?? (
                                <>
                                  Restore the selected image&apos;s settings and re-run its seed with a new variation seed at
                                  strength {sdCaps?.vary_strength ?? FALLBACK_VARY_STRENGTH}: same composition, small changes
                                </>
                              )}
                            </TooltipContent>
                          </Tooltip>
                        )}
                        {reloadPending && !external && status?.loaded && (canReapply || residentReloadTarget(status) !== null) && (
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
                                {reloadPending && <span aria-hidden={true} className="size-1.5 rounded-full bg-control-accent" />}
                              </Button>
                            </TooltipTrigger>
                            <TooltipContent>Reload the current model with the advanced options</TooltipContent>
                          </Tooltip>
                        )}
                      </>
                    )}
                  </div>
                </div>
                <div className="flex flex-col gap-1 empty:hidden [&>*]:pt-2">
                  {reloadPending && !external && busy === null && (canReapply || residentReloadTarget(status) !== null) && (
                    <ReloadPendingNote />
                  )}
                  {!external && busy === null && heldByOtherAccount(status) && (
                    <p role="status" className="w-full text-center text-ui-11 leading-snug text-muted-foreground">
                      {HELD_BY_OTHER_ACCOUNT_NOTICE}
                    </p>
                  )}
                  {generateButton.notice && (
                    <p role="status" data-testid="images-generate-notice" className="w-full text-center text-ui-11 leading-snug text-muted-foreground">
                      {generateButton.notice}
                    </p>
                  )}
                  {busy === null && !generateButton.disabled && estimate !== null && (
                    <p
                      data-testid="images-time-estimate"
                      title="From how long your earlier images took with this model"
                      className="w-full text-center text-ui-11 leading-snug tabular-nums text-muted-foreground"
                    >
                      {estimateLabel(estimate)}
                      {count * batchSize > 1 ? ` for ${count * batchSize} images` : ""}
                    </p>
                  )}
                  {jsonNote && (
                    <div
                      data-testid="json-caption-note"
                      className="space-y-2 rounded-lg border border-dashed px-3 py-2 text-xs text-muted-foreground"
                    >
                      <p>
                        {jsonNote === "invalid"
                          ? JSON_CAPTION_INVALID_HINT
                          : jsonNote === "unfilled"
                            ? JSON_CAPTION_UNFILLED_HINT
                            : JSON_CAPTION_HINT}{" "}
                        <a
                          href={JSON_CAPTION_GUIDE_URL}
                          target="_blank"
                          rel="noreferrer"
                          className="underline underline-offset-2 hover:text-foreground"
                        >
                          Prompting guide
                        </a>
                      </p>
                      {jsonNote === "plain" && (
                        <Button
                          size="sm"
                          variant="secondary"
                          className="text-xs"
                          onClick={() => setPrompt((p) => jsonCaptionTemplate(p))}
                        >
                          Use JSON template
                        </Button>
                      )}
                    </div>
                  )}
                </div>
              </form>
            </CreateDock>
          </div>
          <CreatePanel
            kind="images"
            title={workflow === "create" ? "Image settings" : `${activeWorkflowTab.label} settings`}
            action={
              workflow === "create" && (
                <MediaGenerationPresetControl
                  kind="image"
                  presets={imagePresets.presets}
                  activePreset={imagePresets.activePreset}
                  ready={imagePresets.presetsReady}
                  hasUnsavedChanges={imagePresets.hasUnsavedChanges}
                  onSelect={imagePresets.selectPreset}
                  onSave={imagePresets.savePreset}
                  onDelete={imagePresets.deletePreset}
                  onImportFromFile={() => importFileRef.current?.click()}
                  onPasteParameters={() => setPasteOpen(true)}
                />
              )
            }
          >
            <div className={CREATE_PANEL_BODY}>
              <PasteParametersDialog
                open={pasteOpen}
                onOpenChange={setPasteOpen}
                text={pasteText}
                onTextChange={setPasteText}
                onApply={importSettingsFromText}
              />
              {workflow === "transform" && (
                <>
                  <Field
                    label="Source image"
                    hint="The image to transform. Generation redraws it guided by your prompt; the Strength below controls how far."
                  >
                    <SourceDropzone stage={stagePicture} value={initImage} onChange={handleInitChange} cropSubject="Source image" />
                  </Field>
                  {strengthControls}
                </>
              )}

              {workflow === "inpaint" && (
                <>
                  {!initImage ? (
                    <Field
                      label="Source image"
                      hint="The image to edit. After uploading, paint over the area you want to regenerate; the rest is kept."
                    >
                      <SourceDropzone stage={stagePicture} value={null} onChange={handleInitChange} />
                    </Field>
                  ) : (
                    <>
                      <Field
                        label="Mask"
                        hint="Paint over the area to regenerate on the large image. It is repainted from your prompt; everything else is preserved."
                      >
                        <PaintPreview
                          image={initImage}
                          layer={maskImage}
                          mode="mask"
                          painting={paintShown}
                          onOpen={openPainter}
                        />
                      </Field>
                      <MaskFromTextPanel image={initImage} onMask={onTextMask} />
                      <div className="flex gap-2">
                        <Button
                          type="button"
                          variant="secondary"
                          size="sm"
                          className="flex-1"
                          onClick={openInpaintCrop}
                        >
                          <HugeiconsIcon icon={ImageCropIcon} className="size-3.5" />
                          Crop
                        </Button>
                        {inpaintCropDialog}
                        <Button
                          type="button"
                          variant="secondary"
                          size="sm"
                          className="flex-1"
                          onClick={() => handleInitChange(null)}
                        >
                          <HugeiconsIcon icon={ImageAdd02Icon} className="size-3.5" />
                          Replace image
                        </Button>
                      </div>
                      <SliderField
                        label="Strength"
                        hint="How much to redraw the masked region. Low blends with the source; high fully reimagines it from the prompt."
                        value={strength}
                        min={0.1}
                        max={1}
                        step={0.05}
                        onChange={setStrength}
                      />
                      <SliderField
                        label="Mask blur"
                        hint="Softens the mask edge by this many pixels so the repainted region blends into the source. 0 keeps the hard edge."
                        value={maskBlur}
                        min={0}
                        max={MASK_BLUR_MAX}
                        step={1}
                        onChange={setMaskBlur}
                      />
                      {onlyMaskedSupported && (
                        <>
                          <div className="flex items-center justify-between">
                            <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
                              Only masked
                              <InfoHint>
                                Repaint just the masked area plus padding at full resolution, then paste it back. Sharper small edits on big images; the model sees less of the surroundings.
                              </InfoHint>
                            </span>
                            <Switch
                              checked={inpaintOnlyMasked}
                              onCheckedChange={setInpaintOnlyMasked}
                              aria-label="Only masked"
                            />
                          </div>
                          {inpaintOnlyMasked && (
                            <SliderField
                              label="Padding"
                              hint="Pixels of context kept around the mask when repainting only the masked area."
                              value={inpaintPadding}
                              min={0}
                              max={INPAINT_PADDING_MAX}
                              step={4}
                              onChange={setInpaintPadding}
                            />
                          )}
                        </>
                      )}
                    </>
                  )}
                </>
              )}

              {workflow === "extend" && (
                <>
                  <Field
                    label="Source image"
                    hint="The image to outpaint. The canvas grows on the selected sides and the new area is filled from your prompt; the original is kept."
                  >
                    <SourceDropzone stage={stagePicture} value={initImage} onChange={handleInitChange} cropSubject="Source image" />
                  </Field>
                  {extendControls}
                </>
              )}

              {workflow === "upscale" && (
                <>
                  <Field
                    label="Source image"
                    hint="The image to upscale. It is enlarged by the factor below, then re-detailed at higher resolution guided by your prompt; keep the prompt describing the same content."
                  >
                    <SourceDropzone stage={stagePicture} value={initImage} onChange={handleInitChange} cropSubject="Source image" />
                  </Field>
                  {upscaleControls}
                </>
              )}

              {workflow === "reference" && (
                <>
                  <Field
                    label={unifiedEdit ? `${imageWord} 1` : "Reference image"}
                    hint="A reference the model draws on (subject, style, or composition) while generating a NEW image from your prompt at the size below. Unlike Transform, it is not a redraw of this image, so there is no strength."
                  >
                    <SourceDropzone stage={stagePicture} value={initImage} onChange={handleInitChange} cropSubject={unifiedEdit ? `${imageWord} 1` : "Reference image"} />
                  </Field>
                  {renderAdditionalImages(
                    (i) => i + 2,
                    "An extra reference combined with the others (e.g. one for the subject, one for the style). Refer to it in the prompt by its number.",
                  )}
                  {referenceDetailControl}
                  {engineNotes}
                </>
              )}

              {workflow === "edit" && !unifiedEdit && (
                <>
                  <Field
                    label={multiImageEdit ? "Image 1 (source)" : "Source image"}
                    hint="The image to edit. Describe the change in the prompt below (e.g. 'make it night', 'add a red hat', 'change the background to a beach')."
                  >
                    <SourceDropzone
                      stage={stagePicture}
                      value={initImage}
                      onChange={handleInitChange}
                      cropSubject={multiImageEdit ? "Image 1" : "Source image"}
                    />
                  </Field>
                  {multiImageEdit &&
                    renderAdditionalImages(
                      (i) => i + 2,
                      "Another input the instruction can refer to by its number, such as a person, product or style to bring into the source. The output keeps the source's size.",
                    )}
                </>
              )}

              {unifiedEditActive && (
                <>
                  {initImage && localizedMode ? (
                    <Field
                      label="Image 1 (source)"
                      hint={
                        localizedMode === "annotate"
                          ? "Draw outlines or marks around what to change on the large image, in the colours your instruction names."
                          : localizedMode === "paint"
                            ? "Paint the area to change in white on the large image. The model sees the white paint on the source."
                            : "Paint the area to change on the large image. It is sent as a white-on-black mask, Image 2, right after the source."
                      }
                    >
                      <div className="space-y-1.5">
                        <PaintPreview
                          image={initImage}
                          layer={localizedLayer}
                          mode={localizedMode}
                          painting={paintShown}
                          onOpen={openPainter}
                        />
                        {localizedMode !== "annotate" && (
                          <MaskFromTextPanel image={initImage} onMask={onTextMask} />
                        )}
                        <Button
                          type="button"
                          variant="secondary"
                          size="sm"
                          className="w-full"
                          onClick={() => handleInitChange(null)}
                        >
                          <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
                          Remove source image
                        </Button>
                      </div>
                    </Field>
                  ) : (
                    <Field
                      label={`${imageWord} 1 (source)`}
                      hint={
                        imageWord === "Picture"
                          ? "The image to edit. Describe the change in the instruction below; add up to 15 more pictures and refer to them as <Picture 1>, <Picture 2> and so on, saying what to keep and what to change."
                          : "The image to edit. Describe the change in the instruction below; add more images to combine them, and refer to them as Image 2, Image 3 and so on."
                      }
                    >
                      <SourceDropzone stage={stagePicture} value={initImage} onChange={handleInitChange} cropSubject={`${imageWord} 1`} />
                    </Field>
                  )}
                  {conditioning?.localized_edit_modes?.length ? (
                    <Field
                      label="Localize"
                      hint="Point the edit at a region. It guides a generative edit: the model redraws the whole image and is asked to change the marked area, so pixels outside it are not guaranteed to stay identical."
                    >
                      <Select
                        value={localizedMode ?? "off"}
                        onValueChange={(v) => {
                          setLocalizedMode(v === "off" ? null : (v as LocalizedEditMode));
                          setStageView("paint");
                          setLocalizedLayer(null);
                          setLocalizedColors([]);
                        }}
                      >
                        <SelectTrigger aria-label="Localize">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="off">Off (whole image)</SelectItem>
                          {conditioning.localized_edit_modes.includes("annotate") && (
                            <SelectItem value="annotate">Colour annotations</SelectItem>
                          )}
                          {conditioning.localized_edit_modes.includes("paint") && (
                            <SelectItem value="paint">White paint on the source</SelectItem>
                          )}
                          {conditioning.localized_edit_modes.includes("mask") && (
                            <SelectItem value="mask">Separate mask (Image 2)</SelectItem>
                          )}
                        </SelectContent>
                      </Select>
                    </Field>
                  ) : null}
                  {localizedMode && (
                        <Button
                          type="button"
                          variant="secondary"
                          size="sm"
                          className="flex-1"
                          onClick={() =>
                            setPrompt((p) => withLocalizedHint(p, localizedMode, localizedColors))
                          }
                        >
                          <HugeiconsIcon icon={PlusSignIcon} data-icon="inline-start" />
                          Add region wording
                        </Button>
                  )}
                  {renderAdditionalImages(
                    (i) => additionalImageNumber(i, localizedMode),
                    "Another input the instruction can refer to by its number, such as a person, product or style to bring into the source.",
                  )}
                  <Field
                    label="Output size"
                    hint="Match Image 1 keeps the source's proportions at the chosen size. Custom uses the aspect ratio and resolution below. The size shown is the size generated."
                  >
                    <div className="flex items-center gap-2">
                      <Select
                        value={editSizing}
                        onValueChange={(v) => setEditSizing(v as EditSizing)}
                      >
                        <SelectTrigger aria-label="Output size" className="flex-1">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="source">Match Image 1</SelectItem>
                          <SelectItem value="custom">Custom</SelectItem>
                        </SelectContent>
                      </Select>
                      {editSizing === "source" && matchSizeChoosable(loadedFamily) && (
                        <Select
                          value={String(matchResolution)}
                          onValueChange={(v) => setMatchResolution(Number(v))}
                        >
                          <SelectTrigger aria-label="Match size" className="w-[calc(120px*var(--ui-space-scale,1))]">
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            {[512, 768, 1024, 1536, 2048]
                              .filter((r) => r <= sizeLimits.maxSide)
                              .map((r) => (
                                <SelectItem key={r} value={String(r)}>
                                  {r === 2048 ? "2K" : `${r} px`}
                                </SelectItem>
                              ))}
                          </SelectContent>
                        </Select>
                      )}
                    </div>
                    <p className="text-ui-11 tabular-nums text-muted-foreground">
                      {editSizing === "source" && !sourceDims
                        ? "Add Image 1 to size the output from it."
                        : `${editSize.width} × ${editSize.height}`}
                    </p>
                  </Field>
                  {editSizing === "custom" && sizeControls}
                  {referenceDetailControl}
                  {engineNotes}
                  {localizedEdit && (
                    <Button
                      type="button"
                      variant="secondary"
                      size="sm"
                      className="w-full"
                      onClick={() => setPrompt((p) => withTransparencyPrompt(p))}
                    >
                      Ask for a transparent background
                    </Button>
                  )}
                </>
              )}

              {workflow === "edit" && (
                <div className="flex items-center justify-between gap-3">
                  <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
                    Keep unchanged areas
                    <InfoHint>
                      Edit models redraw the whole picture, so colours and small details drift even where you asked for
                      nothing. This puts the source&apos;s own pixels back wherever the edit left the picture alone. Turn it
                      off for edits that change everything, such as a new style.
                    </InfoHint>
                  </span>
                  <Switch checked={snapback} onCheckedChange={setSnapback} aria-label="Keep unchanged areas" />
                </div>
              )}
              <RunTarget
                models={externalModels}
                unreachable={unreachableComputers}
                value={external || lost || checkingPick ? externalModelId : null}
                checking={checkingPick}
                hosted={hosted}
                disabled={busy !== null}
                onPick={(id) => handleModelSelect(id, { source: "external", isLora: false })}
                onLocal={() => pickExternal(null)}
              />
              {!cloud && !external && shownModel && shownSettings && (status?.loaded || pendingModelDefaults) && (
                <ModelSettingsBar
                  kind="image"
                  model={shownModel}
                  settings={shownSettings}
                  current={{ steps, guidance, width, height }}
                  changed={settingsChanged}
                  onApply={applyModelSettings}
                />
              )}
              {!unifiedEditActive && !(cloud && workflow === "edit") && sizeControls}
              {!cloud && (
                <>
                {!external && workflow === "create" && (status?.loaded || pendingModelDefaults) && shownTiers.length > 1 && (
                  <Field
                    label="Quality"
                    hint={
                      <>
                        Ready-made settings from the model&apos;s own recipe. They set size, steps and guidance and keep
                        your aspect ratio.
                        {shownTiers.map((tier) => (
                          <span key={tier.id} className="mt-1 block">
                            {tier.label}: {tier.steps} steps, about {(tier.area / 1e6).toFixed(1)} megapixels
                          </span>
                        ))}
                      </>
                    }
                  >
                    <PillTabs
                      compact
                      ariaLabel="Quality"
                      className="w-full"
                      value={activeTier(tiers, tierNow) ?? ""}
                      onValueChange={applyTier}
                      tabs={shownTiers.map((tier) => ({ value: tier.id, label: tier.label }))}
                    />
                  </Field>
                )}
              <AtLevel level="advanced" inUse={shownSettings !== null && (steps !== startSteps || effectiveGuidance !== startGuidance)}>
                {!cloud && (
                  <>
                  <div className="pt-2">
                    <SliderField
                      label="Steps"
                      hint={
                        maxSteps !== null
                          ? `The loaded model is distilled to ${maxSteps} steps, one output head per step: it runs 1 to ${maxSteps}, and the reference workflows use ${maxSteps}.`
                          : "Number of denoising steps. Start with the selected model's default; more steps take longer and may not improve quality."
                      }
                      value={maxSteps !== null ? Math.min(steps, maxSteps) : steps}
                      min={1}
                      max={maxSteps ?? stepsSliderMax(startSteps, steps)}
                      step={1}
                      onChange={setSteps}
                      initial={shownSettings?.start.steps}
                    />
                  </div>
                  <SliderField
                    label="Guidance"
                    hint={
                      guidanceFixed
                        ? "The loaded model is distilled to run without guidance, so this value has no effect and stays at its default."
                        : "Controls how strongly the model follows the prompt. Start with the selected model's default; distilled models may require low or zero guidance."
                    }
                    value={effectiveGuidance}
                    min={0}
                    max={15}
                    step={0.5}
                    onChange={setGuidance}
                    initial={guidanceFixed ? undefined : shownSettings?.start.guidance}
                    disabled={guidanceFixed}
                  />
                  </>
                )}
              </AtLevel>
                {canDraft && (
                  <div className="flex items-center justify-between gap-3">
                    <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
                      Draft first
                      <InfoHint>
                        Makes small, quick versions. Pick the one you like and press Enhance to redraw it at full size.
                        Small details may change.
                      </InfoHint>
                    </span>
                    <Switch checked={draftFirst} onCheckedChange={setDraftFirst} aria-label="Draft first" />
                  </div>
                )}
                </>
              )}
              {hosted && (
                <ConnectedModelSettings
                  model={hosted}
                  values={connectionChoices}
                  onChange={(field, value) => setConnectionChoices((prev) => ({ ...prev, [field]: value }))}
                />
              )}
              {countControls}
              <AtLevel level="advanced">
                {upsamplerCapability.supported && (
                  <EnhancePromptControls
                    enabled={enhanceOn}
                    onEnabledChange={changeEnhancePrompt}
                    modelKey={`${status?.repo_id ?? ""}|${status?.gguf_filename ?? ""}|${loadEpoch}`}
                    family={status?.family ?? null}
                    prompt={prompt}
                    previewRequest={() => {
                      // Edit and Reference condition on their images, so the caption describes them too.
                      const conditioned = workflow === "edit" || workflow === "reference";
                      const images = conditioned
                        ? [initImage, ...referenceImages].filter((src): src is string => Boolean(src))
                        : [];
                      return {
                        prompt: prompt.trim(),
                        variant: upsamplerVariantFor(status?.family),
                        ...(status?.family ? { family: status.family } : {}),
                        ...(images.length ? { reference_images: images } : {}),
                      };
                    }}
                    onUseCaption={(caption) => {
                      setPrompt(caption);
                      setEnhanceOverride(false);
                    }}
                  />
                )}
              </AtLevel>
              {!cloud && (
              <Field
                label="Seed"
                hint="Leave empty for a fresh random seed each run."
                className="pt-2"
              >
                <div className="flex items-center gap-2">
                  <Input
                    placeholder="Random if empty"
                    value={seed}
                    onChange={(e) => setSeed(e.target.value)}
                    className="flex-1"
                  />
                  <div className="flex shrink-0 items-center">
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="size-9 rounded-full text-muted-foreground hover:text-foreground"
                    aria-label="Random seed"
                    title="Random seed each run"
                    disabled={seed === ""}
                    onClick={() => setSeed("")}
                  >
                    <Shuffle className="size-4" strokeWidth={1.5} />
                  </Button>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="size-9 rounded-full text-muted-foreground hover:text-foreground"
                    aria-label="Reuse last seed"
                    title={lastSeed === null ? "No image generated yet" : `Reuse last seed (${lastSeed})`}
                    disabled={lastSeed === null}
                    onClick={() => {
                      if (lastSeed !== null) setSeed(String(lastSeed));
                    }}
                  >
                    <HugeiconsIcon icon={HistoryIcon} className="size-4" strokeWidth={1.5} />
                  </Button>
                  </div>
                </div>
              </Field>
              )}
              <AtLevel level="advanced" inUse={negativePrompt.trim() !== ""}>
                {negativeCapable && (
                  <NegativePromptField
                    value={negativePrompt}
                    onChange={setNegativePrompt}
                    open={negativeOpen}
                    onOpenChange={setNegativeOpen}
                    hint={
                      negativeMinGuidance === null
                        ? "What to steer the image away from."
                        : `What to steer the image away from. Only used when guidance is above ${negativeMinGuidance}.`
                    }
                  />
                )}
              </AtLevel>
              {!external && !loraCapable && offersNativeLoraReload(status) && (
                <div className="flex items-center justify-between gap-2 rounded-lg border border-dashed px-3 py-2 text-xs text-muted-foreground">
                  <span>LoRAs are off on this load; the native engine applies them to this GGUF.</span>
                  <Button size="sm" variant="secondary" className="shrink-0 text-xs" disabled={busy !== null} onClick={handleNativeReload}>
                    Reload with native engine
                  </Button>
                </div>
              )}
              {!external && !loraCapable && offersCompiledLoraReload(status) && (
                <div className="flex items-center justify-between gap-2 rounded-lg border border-dashed px-3 py-2 text-xs text-muted-foreground">
                  <span>Speed compiled this model after a few images, so LoRAs are off. Reload it to add LoRAs.</span>
                  {(canReapply || residentReloadTarget(status) !== null) && (
                    <Button size="sm" variant="secondary" className="shrink-0 text-xs" disabled={busy !== null} onClick={handleReapply}>
                      Reload model
                    </Button>
                  )}
                </div>
              )}
              {loraOffNote && (
                <div className="rounded-lg border border-dashed px-3 py-2 text-xs text-muted-foreground">{loraOffNote}</div>
              )}
              {loraWaitNote && (
                <div className="flex items-center justify-between gap-2 rounded-lg border border-dashed px-3 py-2 text-xs text-muted-foreground">
                  <span className="min-w-0 break-words">{loraWaitNote}</span>
                  <Button size="sm" variant="secondary" className="shrink-0 text-xs" disabled={busy !== null} onClick={() => setLoras([])}>
                    Remove
                  </Button>
                </div>
              )}
              <AtLevel level="advanced" inUse={loras.length > 0}>
                {/* LoRA adapters: shown whenever the loaded model + quant can apply them. Each carries a 0-2 weight. */}
                {loraCapable && (
                  <Field
                    label="LoRAs"
                    hint="Style or character adapters applied on top of the model. Pick one from Add LoRA, enter a Hugging Face repo id, or add a folder of LoRA files, then set the strength (1.0 = full effect, 0 disables). Stack several."
                  >
                    <div className="space-y-2">
                      {availableLoras.length > 0 && (
                        <datalist id="diffusion-lora-suggestions">
                          {/* A datalist has no groups, so the label carries the fine-tuned mark. */}
                          {sortedLoras.map((a) => (
                            <option key={a.id} value={a.id}>
                              {a.fine_tuned ? `${a.display_name} (fine-tuned)` : a.display_name}
                            </option>
                          ))}
                        </datalist>
                      )}
                      {loras.map((sel, i) => (
                        <div
                          // Key on the index: sel.id is the editable input value, so keying on it drops focus.
                          key={i}
                          className="space-y-1.5 rounded-lg border border-border bg-muted/30 p-2"
                        >
                          <div className="flex items-center gap-2">
                            <Input
                              value={sel.id}
                              autoFocus={i === focusLoraRow}
                              // One-shot, so a later row mounting at this index (recipe restore) stays unfocused.
                              onFocus={i === focusLoraRow ? () => setFocusLoraRow(null) : undefined}
                              list={availableLoras.length > 0 ? "diffusion-lora-suggestions" : undefined}
                              placeholder="owner/name or owner/name:file.safetensors"
                              spellCheck={false}
                              autoCapitalize="none"
                              autoCorrect="off"
                              className="h-8 flex-1 text-xs"
                              onChange={(e) =>
                                setLoras((prev) =>
                                  prev.map((p, j) => (j === i ? { ...p, id: e.target.value } : p)),
                                )
                              }
                            />
                            <Button
                              type="button"
                              variant="ghost"
                              size="icon"
                              className="size-8 shrink-0"
                              aria-label={`Remove LoRA ${i + 1}`}
                              onClick={() => setLoras((prev) => prev.filter((_, j) => j !== i))}
                            >
                              <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
                            </Button>
                          </div>
                          <SliderField
                            label="Weight"
                            value={sel.weight}
                            min={0}
                            max={2}
                            step={0.05}
                            onChange={(v) =>
                              setLoras((prev) => prev.map((p, j) => (j === i ? { ...p, weight: v } : p)))
                            }
                          />
                        </div>
                      ))}
                      <div className="flex gap-2">
                        {loras.length < 8 && (
                          <LoraAddMenu
                            catalog={sortedLoras}
                            takenIds={takenLoraIds}
                            onAdd={(spec, focusRow) => {
                              setFocusLoraRow(focusRow ? loras.length : null);
                              setLoras((prev) => [...prev, spec]);
                              // A step-distilled adapter runs its own recipe (e.g. 8 steps at CFG 1).
                              const preset = loraPresetRecipe([spec], sortedLoras);
                              if (preset) {
                                setSteps(preset.steps);
                                setGuidance(preset.guidance);
                              }
                            }}
                          />
                        )}
                        <Button
                          type="button"
                          variant="ghost"
                          size="sm"
                          title="Add a custom models folder. Image LoRA .safetensors files in it show up here."
                          onClick={() => setLoraFoldersOpen(true)}
                        >
                          <HugeiconsIcon icon={FolderAddIcon} className="size-3.5" />
                          Folders
                        </Button>
                      </div>
                    </div>
                    <div className="mt-2">
                      <AdvancedSelect
                        label={LORA_FUSE_CONTROL_LABEL}
                        hint={LORA_FUSE_CONTROL_HINT}
                        badge={<ResolvedBadge status={status} controlKey="lora_fuse" />}
                        value={loraFuse}
                        onValueChange={(v) => setLoraFuse(v as LoraFuseChoice)}
                        options={LORA_FUSE_OPTIONS}
                      />
                    </div>
                    <OnDeviceFoldersDialog
                      open={loraFoldersOpen}
                      onOpenChange={setLoraFoldersOpen}
                      onInventoryChange={() => setLoraRefreshKey((k) => k + 1)}
                    />
                  </Field>
                )}
              </AtLevel>
              <AtLevel level="advanced" inUse={controlnetId !== ""}>
                {controlnetCapable && availableControlNets.length > 0 && workflow === "create" && (
                  <Field
                    label="ControlNet"
                    hint="Condition the image on a control map (edges / depth / pose). Union models cover many types. Use 'Canny' to trace edges from your image, or 'Passthrough' if it is already a control map."
                  >
                    <div className="space-y-2 rounded-lg border border-border bg-muted/30 p-2">
                      <Select value={controlnetId || undefined} onValueChange={setControlnetId}>
                        <SelectTrigger className="h-8 w-full text-xs">
                          <SelectValue placeholder="Select a ControlNet" />
                        </SelectTrigger>
                        <SelectContent>
                          {availableControlNets.map((c) => (
                            <SelectItem key={c.id} value={c.id}>
                              {c.display_name}
                              {c.downloaded === false && c.size_bytes ? ` (${formatBytes(c.size_bytes)} download)` : ""}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                      {controlnetNote && <p className="text-xs text-muted-foreground">{controlnetNote}</p>}
                      {controlnetId && (
                        <>
                          <ImageDropzone value={controlImage} onChange={setControlImage} cropSubject="Control image" />
                          <div className="flex items-center gap-2">
                            <span className="shrink-0 text-xs text-muted-foreground">Control type</span>
                            <Select value={controlType} onValueChange={setControlType}>
                              <SelectTrigger className="h-8 flex-1 text-xs">
                                <SelectValue />
                              </SelectTrigger>
                              <SelectContent>
                                {controlTypeOptions.map((t) => (
                                  <SelectItem key={t} value={t}>
                                    {CONTROL_TYPE_LABELS[t] ??
                                      `${t.charAt(0).toUpperCase()}${t.slice(1)} (map)`}
                                  </SelectItem>
                                ))}
                              </SelectContent>
                            </Select>
                          </div>
                          <SliderField
                            label="Strength"
                            value={controlStrength}
                            min={0}
                            max={2}
                            step={0.05}
                            onChange={setControlStrength}
                          />
                        </>
                      )}
                    </div>
                  </Field>
                )}
              </AtLevel>
              <AtLevel level="advanced" inUse={detailerOn || samplerChoice.sampler !== (samplerOptions[0]?.id ?? samplerChoice.sampler)}>
                {/* A slider row ends flush with its track, so the label below needs room. */}
                {samplerOptions.length > 1 && (
                  <Field
                    label="Sampler"
                    hint="How each denoising step is taken. Model default keeps the scheduler the model ships with. Community checkpoints often name one, such as DPM++ 2M with Karras."
                    className="pt-2"
                  >
                    <div className="flex items-center gap-2">
                      <Select
                        value={samplerChoice.sampler}
                        onValueChange={(v) => changeSamplerChoice({ sampler: v })}
                      >
                        <SelectTrigger className="h-8 flex-1 text-xs" aria-label="Sampler">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          {samplerOptions.map((o) => (
                            <SelectItem key={o.id} value={o.id}>
                              {o.label}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                      <Select
                        value={samplerChoice.scheduleType}
                        onValueChange={(v) => changeSamplerChoice({ scheduleType: v })}
                      >
                        <SelectTrigger className="h-8 w-32 text-xs" aria-label="Schedule type">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          {(
                            samplerOptions.find((o) => o.id === samplerChoice.sampler)
                              ?.schedule_types ?? [AUTOMATIC_SCHEDULE]
                          ).map((t) => (
                            <SelectItem key={t} value={t}>
                              {SCHEDULE_LABELS[t] ?? t}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>
                  </Field>
                )}
                <ShiftField control={shiftControl} value={shiftValue} onChange={setShiftValue} />
                <FastCfgField available={fastCfgShown} enabled={fastCfgOn} onChange={changeFastCfg} />
                {hiresVisible(hiresCapability, workflow) ? (
                  <HiresControls capability={hiresCapability} choice={hires} onChange={setHires} width={width} height={height} />
                ) : !external && workflow === "create" && status?.hires_unavailable_reason ? (
                  <p className="pt-2 text-xs text-muted-foreground">{status.hires_unavailable_reason}</p>
                ) : null}
                <EmbeddingsField
                  family={status?.family}
                  enabled={embeddingsEnabled}
                  onInsert={insertEmbedding}
                />
                <DetailerField
                  available={detailerReady}
                  enabled={detailerOn}
                  onEnabledChange={setDetailerOn}
                  options={detailerOptions}
                  onOptionsChange={setDetailerOptions}
                />
                {!cloud && (
                  <>
                {compareAvailable && (
                  <ComparePanel
                    context={compareContext}
                    busy={busy !== null || compareRun !== null || !imagePresets.hydrated}
                    seedFieldEmpty={!seed.trim()}
                    variationSeed={sdCaps?.variation_seed ? parseVariationSeed(sdChoice.variationSeed) : null}
                    modelName={status?.repo_id ?? null}
                    width={width}
                    height={height}
                    steps={steps}
                    guidance={effectiveGuidance}
                    onRun={runCompare}
                  />
                )}
                  </>
                )}
              </AtLevel>
              {!cloud && !external && (
                <AtLevel level="all">
                  <section aria-label="How the model loads" className="grid gap-4 border-t border-border/60 pt-4">
                    <h3 className="font-heading text-sm font-medium">How the model loads</h3>
                    {advancedControls}
                    {status?.loaded && (canReapply || residentReloadTarget(status) !== null) && (
                      <Button type="button" variant="secondary" size="sm" className="w-full" disabled={busy !== null} onClick={handleReapply}>
                        <HugeiconsIcon icon={Refresh01Icon} className="size-4" />
                        Reapply
                      </Button>
                    )}
                  </section>
                </AtLevel>
              )}
            </div>
          </CreatePanel>
        </div>
      )}
      {active && consentDialog}
      {loadAnywayDialog}
    </div>
  );
}
