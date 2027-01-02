// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useIsAccountOwner } from "@/features/auth";
import {
  dismissLoadFailureToasts,
  LOAD_FAILURE_TOAST_DURATION,
  trackLoadFailureToast,
} from "@/lib/load-failure-toasts";
import { offersOf as mediaOffersOf } from "@/lib/media-offers";
import { cardForRow } from "@/lib/media-load-cards";
import { modelErrorToast } from "@/lib/model-error-toast";
import { generationFailureLogsAction } from "@/features/settings/lib/view-logs-action";
import { isRetiredCopySnapshot, loadedElsewhere, readImageModel, retiredSnapshotAsLoaded, rememberImageModel, matchesRememberedModel, componentFilesMatch, componentFieldsOwnerAfterLoad, componentFilesForModel, forgetStaleImageComponents, forgetStaleResidentComponents, recalledComponentFiles, reconcileRememberedComponents, rememberLoadedImageComponents, recoveredComponentFields, seedImageComponents, rememberPendingImageLoad, clearPendingImageLoad, finishedLoadTarget, type ImageComponentFiles, type ImageModelKey, type RememberedImageModel } from "./image-model-recall";
import { componentFileFields, splitComponentFileList } from "./component-files";
import { LoraAddMenu } from "./lora-add-menu";
import type { CompareContext } from "./compare/compare-axes";
import type { CompareRun } from "./compare/compare-run";
// Static on purpose: a nested import() adds startup chunks.
import { CompareGridDialog } from "./compare/compare-grid-dialog";
import ComparePanel from "./compare/compare-panel";
import {
  type ComponentProps,
  type DragEvent,
  type KeyboardEvent as ReactKeyboardEvent,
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
  ScanImageIcon,
  Edit03Icon,
  FlimSlateIcon,
  Copy01Icon,
  ImageAdd01Icon,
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
import { ImagesIcon, TrashIcon } from "@/lib/hugeicons-derived";
import {
  ReloadPendingNote,
} from "@/components/media-generate-bar";
import { openImageViewer } from "@/components/image-viewer";
import { ViewerPill } from "@/components/media-viewer";
import { shortPrompt } from "@/lib/prompt-text";

import { ImageDropzone, useGalleryImageDropSource } from "@/components/image-dropzone";
import {
  readNativeAttachmentFile,
  registerNativeAttachmentPath,
  useNativeDropTarget,
} from "@/features/native-intents";
import { usePyTorchCanBeAdded } from "@/hooks/use-full-install-upgrade";
import { useImageCrop } from "@/hooks/use-image-crop";
import { useOnReturn } from "@/hooks/use-on-return";
import { usePendingReload } from "@/hooks/use-pending-reload";
import { useOfferedPrecision } from "@/hooks/use-offered-precision";
import { useRestoredPrecision } from "@/hooks/use-restored-precision";
import { GuidedTour, useGuidedTourController } from "@/features/tour";
import { buildImagesTourSteps } from "./tour";
import { Button } from "@/components/ui/button";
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
import { Textarea } from "@/components/ui/textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { InfoHint } from "@/components/ui/info-hint";
// eslint-disable-next-line no-restricted-imports -- leaf import; the UI barrels would cycle.
import { VramBudgetControl } from "@/features/settings/components/vram-budget-control";
import { NATIVE_IMAGE_GPU_HINT, takesVramBudget, useDiffusionGpuChoices, useGpuDevices } from "@/hooks/use-gpu-info";
import { useMediaLoadCards } from "@/hooks/use-media-load-cards";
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
  hostOffersDensePrecision,
} from "@/features/model-picker/components/model-selector/host-artifact-policy";
import {
  catalogToModelOptions,
  curatedArtifactTakesDenseQuant,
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
import { reseedAction } from "@/lib/failed-load-reseed";
import { remainingSeed } from "@/lib/remaining-seed";
import { clipPrecisionSelection, clipTextEncoderPrecisionSelection } from "@/lib/clip-precision";
import {
  type RestoredRecipe,
  pickKeepsRestored,
  recipeModelReloadNote,
  recipeModelToReload,
  restoredModelLanded,
} from "@/lib/recipe-precision";
import { ggufQuantLabel } from "@/features/model-picker";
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
  ExternalModelOption,
  ModelOption,
  ModelSelectorChangeMeta,
} from "@/features/model-picker/components/model-selector/types";
import {
  type AddChoice,
  type ExampleUse,
  type WallExample,
  ExampleViewer,
  ViewerPlace,
  exampleKeyOf,
  AddMenu,
  AdvancedSettings,
  COMPOSER_CARD,
  COMPOSER_CHIPS,
  COMPOSER_ESTIMATE,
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
  type CreateTool,
  type DropTarget,
  type DroppedPicture,
  MediaWall,
  PictureStrip,
  WallViewer,
  WallDownload,
  RatioGlyph,
  RatioTiles,
  StopRing,
  TOOL_STRIP_PANE,
  ToolBar,
  ToolRail,
  useToolRailPane,
  WallControls,
  DictateButton,
  RunArrow,
  TRAIN_TOOL,
  useTrainBlocked,
  useTrainNeedsPyTorch,
  useTrainUnchecked,
  PanelCount,
  PanelField,
  PanelGroup,
  PanelRow,
  PanelSeed,
  PanelSelect,
  PanelSlider,
  PanelSwitch,
  SizeBoxes,
  type WallPending,
  showComposer,
  panelShown,
  useCreateView,
  usePromptHistory,
  useOverPictures,
  usePromptIdeas,
  keptExamples,
  useLoadedExampleMarks,
  IdeasButton,
  IdeasLine,
  ModelSettingsBar,
  announceModelSettings,
  dismissModelSettings,
  loadedModelRef,
  sameSettings,
  useModelSettings,
  CREATE_PANEL_BODY,
  ComposerPrompt,
  ComposerSlot,
  thumbClass,
} from "@/features/create";
import { LibraryFileTooLarge, type LibraryItem, libraryItemFile } from "@/features/library";
import { MediaRailResizeHandle } from "@/components/media-rail-resize-handle";
import { MEDIA_RAIL_ROOT_ATTR, useMediaRailWidth } from "@/hooks/use-media-rail-width";
import { translate, useT } from "@/i18n";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import {
  type NewRecordProbeBaseline,
  PAGE_MAX_ATTEMPTS,
  fetchWhileStable,
  hasUnknownRecord,
  mergeGenerated,
  newRecordProbeBaseline,
  recoveredGalleryItems,
  subscribeArchiveChanged,
  notifyGalleryChanged,
  subscribeGalleryChanged,
} from "@/lib/gallery-flags";
import { readLastPrompt, saveLastPrompt } from "@/lib/last-prompt";
import { useKeptPrompts } from "@/hooks/use-kept-prompts";
import { usePersistedToggle } from "@/hooks/use-persisted-toggle";
import { type ImageEditTool, useImageEditHandoffStore } from "@/stores/image-edit-handoff";
import { isWorkflowEnabled, useImageWorkflowStore } from "./stores/image-workflow-store";
import { useVideoDeployStore } from "@/features/video/video-deploy-store";
import {
  PICTURE_TOOLS,
  offeredWorkflows,
  blockedToolHint,
  missingToolNotice,
  toolForModel,
  toolForPicture,
  workflowTabsFor,
  WORKFLOW_PLACEHOLDERS,
  EXAMPLE_SLOTS,
  WORKFLOW_SLOTS,
  WORKFLOW_TABS,
  madeByHand,
  recipeWorkflowLabel,
  recipeWorkflowTab,
  type WorkflowId,
} from "./workflows";
import {
  buildExternalModelId,
  isDecisionConnection,
  parseExternalModelId,
  useExternalProvidersStore,
} from "@/features/chat";
import { ModelLoadCompactStatus, ModelLoadDescription } from "@/features/chat/components/model-load-status";
import { useImageConnections } from "./connected-models-api";
import { cancelConnectionImageGeneration } from "./connection-cancel";
import {
  ORDERED_NOTICE,
  followOrder,
  forgetConnectionRun,
  stillOrderedNotice,
  storeConnectionRun,
  storedConnectionRun,
  watchArrivingImages,
} from "./connection-run";
import {
  choiceOptionLabel,
  connectedConditioning,
  connectedModelId,
  connectionForRestore,
  connectionOptionsField,
  findConnectedModel,
  type ImageConnections,
  lostComputer,
  pickUnconfirmed,
  recipeForPick,
  replacedOnComputer,
} from "./lib/connected-models";
import { isCloudRun } from "./lib/connection-run";
import { ExtendPreview, type ExtendSides } from "./tool-stage";
import { imageSourceUrl, listImageVersions, readImageSources } from "./image-sources-api";
import { CompareSlider } from "./compare-slider";
import { explainedEdit, restorableSlots } from "./lib/edit-history";
import {
  currentMediaCatalog,
  HOST_RAM_REFUSAL,
  type DownloadOffer,
  type OfferPlan,
  offerPickMeta,
  offersInstead,
  refusalOf,
  promptAfterStarter,
  type ModelRef,
  type Recipe,
  recommendedSettingsFor,
  savedSettingsFor,
  type StarterEntry,
  type StarterOption,
  useDownloadOffers,
  useImageCatalog,
} from "@/features/media-catalog";
import { useExampleHandoff } from "@/features/create/library-examples";
import { IMAGE_EXAMPLES } from "./examples";
import { StarterGallery } from "./starter-gallery";
import { imageModelNote } from "./lib/model-note";
import { ModelAbilities } from "./model-abilities";
import { missingTool, useModelTools } from "./use-model-tools";
import { activeTier, draftEnhancement, draftSettings, qualityTiers, sizeChanged, tierSettings } from "./lib/quality-tiers";
import { estimateLabel, estimateSeconds } from "./lib/time-estimate";
import { useComputerLoad, useComputerModels } from "./computer-models-api";
import { type ComputerLoad, computerRows, findOffer, isLoadPick, loadChoice, loadingLine, parseLoadChoice } from "./lib/computer-models";
import { ConnectedModelSettings, RunTarget } from "./run-target";
import { SourceDropzone, type StagePicture } from "./source-dropzone";
import {
  DEFAULT_PRESET_NAME,
  type ImageGenerationPresetParams,
  MediaGenerationPresetControl,
  useMediaGenerationPresets,
} from "@/features/generation-presets";
import { publicModelId } from "@/features/hub";
import { keptMediaDownloadPlan } from "@/features/hub/lib/media-download-plan";
import { getInventoryVersion } from "@/features/hub/stores/inventory-events";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { formatBytes, formatEta } from "@/features/hub/lib/format";
import { OnDeviceFoldersDialog } from "@/features/hub/catalog/on-device-folders-dialog";
import { generatePhaseLabel, sameGenerateProgress } from "@/lib/media-generate-phase";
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
import { cn } from "@/lib/utils";
import { isTauri } from "@/lib/api-base";
import { BlobUrlCache } from "@/lib/blob-url-cache";
import {
  downloadFile,
  downloadUrl,
  isDownloadCancelled,
  urlToBlob,
} from "@/lib/native-files";
import { resolveDiffusionGgufFilename } from "@/lib/diffusion-gguf-filename";
import { createPickGuard, runGgufRepoPick } from "@/lib/diffusion-gguf-pick";
import { diffusionRoutePick } from "@/lib/diffusion-route-pick";
import { useDiffusionPickToast } from "@/lib/use-diffusion-pick-toast";
import {
  INT8_OPTION,
  PRECISION_REFUSAL_TITLE,
  denseTextEncoderBuildLabel,
  denseTransformerBuildLabel,
  engineWeightsPrompt,
  isNativeEngineStatus,
  engagedAttentionBackend,
  formatResolvedValue,
  isDenseQuantKind,
  isPrecisionRefusal,
  denoiserPlacement,
  memoryRecipeValue,
  resolvedBadge,
  resolvedSeedKey,
  resolvedRequestSelectValue,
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
  canChooseImageEncoder,
  needsOnlyAssets,
  diffusionStagingEntries,
  pinnedPipelinePath,
  stagedDownloadLabel,
} from "@/lib/diffusion-pipeline-load-target";
import {
  routedImageFilename,
  routedGgufLabel,
} from "@/lib/diffusion-route-search";
import { createMediaLoadToast } from "@/lib/media-load-toast";
import { type RunProgress, createRunProgress, useRunProgress } from "@/lib/run-progress";
import { showSlowerNotice } from "@/lib/slower-notice-toast";
import { toast } from "@/lib/toast";
import { ejectWithToast } from "@/lib/media-eject";
import { useLoadAnywayPrompt } from "@/components/load-anyway-dialog";
import { readAllowOversizedLoad, retryWhileCurrent, shouldOfferLoadAnyway } from "@/lib/unified-memory-load-refusal";
import { evictedSlotsFrom, evictedToastOptions, resyncEvicted, type EvictedSlot } from "@/lib/evicted-toast";
import { planRefusal, refusalTitle } from "@/lib/plan-refusal";
import { failureMessage, isFilesNotHereRefusal, isLoadCancelled, isMultiModelRefusal, MULTI_MODEL_REFUSAL_TITLE, refusalHeadersOf } from "@/lib/multi-model-refusal";
import { isLoadInFlightPhase, watchSavingPhase } from "@/lib/swap-save-phase";
import { modelMemorySettingsAction } from "@/features/settings/lib/model-memory-action";
import { MAX_UPLOAD_IMAGE_SIDE, blobToDataUrl, fitImageDataUrl, uploadDataUrl } from "@/lib/image-fit";
import { subscribeModelEjected } from "@/lib/model-lifecycle-events";
import {
  DEFAULT_GEN,
  DEFAULT_RESOLUTION,
  defaultSizeFor,
  defaultsFor,
  defaultsKeyFor,
  maxStepsFor,
  loadedRecipeFor,
  residentDefaultsKey,
  storedRecipeIsChosen,
  type PageSize,
  sameSize,
  startSizeAfterPick,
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
  sizeLimitsFrom,
  snapDim,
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
  ownCanvas,
  type SizeChange,
  editOutputSize,
  snapbackRequest,
  resolveEditSize,
  restoreInputsNote,
  processorEditNote,
  seedMatchResolution,
  seedReferenceResolution,
  sizeForModel,
  smallEditStart,
  withLocalizedHint,
  withTransparencyPrompt,
} from "./edit-conditioning";
import { toPng, vanishesOnWhite } from "./edit-bar/edit-canvas";
import type { AppliedMask } from "./lib/mask-from-text";
import { PaintStage, type PaintedLayer, type PaintMemory } from "./paint-stage";
import { paintForSource } from "./lib/paint-ops";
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
  endSequenceWithPage,
  enqueueDiffusionImage,
  fetchGalleryBlob,
  fetchGalleryObjectUrl,
  galleryThumbnailUrl,
  generateDiffusionImage,
  getDiffusionLoadProgress,
  getDiffusionStatus,
  getGallery,
  getGenerateProgress,
  listDiffusionLoras,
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
import { createFinishedImageWatch, createGalleryIdleRefresh } from "./lib/gallery-idle-refresh";
import { pickReleased, queueBusy, queuedJobs, runningJob } from "./lib/generation-queue";
import { useImageQueue } from "./use-image-queue";
import { isSecondClick, submitsOnEnter } from "@/lib/second-click";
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
  INPAINT_STRENGTH,
  type InpaintMaskRequestFields,
  extendCanvasOf,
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
  completeImport,
  literalPromptNotApplied,
  variationApplies,
  textualInversionLabel,
  isGenerationParametersPaste,
  loraTagNames,
  matchLoraTagsForImport,
  MAX_LORAS,
  lorasOverLimit,
  newerRecipeSchema,
  notAppliedNote,
  pastedParameters,
  pngRecipe,
  readEmbeddedRecipe,
  recipeSettings,
  unknownRecipeKeys,
  withJpegExif,
  withWebpExif,
} from "./lib/image-metadata";
import { useLibrarySettingsStore } from "@/features/library/settings-store";
import { ArrivingNote, openPicture, usePressWhileArriving, type PictureSource } from "@/features/create/arriving-pictures";
import { downloadLibraryItems, galleryIdOf } from "@/features/library/actions";
import { useLibraryStore } from "@/features/library/store";
import { useVideoStartHandoffStore } from "@/stores/video-start-handoff";
import {
  ALLOW_OVERSIZED_HINT,
  ALLOW_OVERSIZED_LABEL,
  allowOversizedField,
  GENERATE_ANYWAY_LABEL,
  MEMORY_REFUSAL_TITLE,
  shouldOfferGenerateAnyway,
  shouldRunQueuedOversizedRetry,
} from "./lib/memory-refusal";
import { type WaitingForm, submittedForm, withModelDefaults } from "./lib/submitted-form";
import { LORA_MAY_FIT_NOTE, LORA_RELOAD_ACTION, LORA_RELOAD_TITLE, LoraReloadRefusalError, isLoraEngineRefusal, loraReloadReason, lorasMayFit, waitingLorasNote } from "./lib/lora-reload";
import { type HeldRecipe, loraPresetRecipe, pickRecipe, recipeForLoras } from "./lib/lora-preset";
import { generateGate, pickReleasedWhileNewest } from "./lib/generate-gate";
import { controlnetFitNote } from "./lib/controlnet-note";
import { controlnetFromRecipe } from "./lib/controlnet-record";
import { fullRecipeOf } from "./lib/draft-recipe";
import { lorasFromRecipe } from "./lib/recipe-loras";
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
import { listDiffusionControlNets } from "./images-page-api";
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
  hiresEngagesNegative,
  hiresFromRecipe,
  hiresRecordUsedNegative,
  hiresNotApplied,
  hiresRequest,
  hiresSummary,
  hiresVisible,
  upscaleModelRequest,
  type HiresChoice,
} from "./lib/hires-choice";
import { type RecipeForm, recipeForm } from "./lib/recipe-form";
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
import { getPromptUpsamplerStatus } from "./prompt-upsampler-api";
import { recipeTimeLabel } from "./lib/recipe-time";
import { type ToolSource, ToolSources, offersStagePicture, stripPickShowsOnly, toolTakesStage } from "./lib/tool-source";
import { upscaledSize } from "./lib/upscale-size";
import {
  LORA_FUSE_CONTROL_HINT,
  LORA_FUSE_CONTROL_LABEL,
  LORA_FUSE_OPTIONS,
  loraFuseLabel,
  loraFuseSelection,
  type LoraFuseChoice,
} from "./lib/lora-fuse";
import { loadedSpeedControls } from "./lib/loaded-controls";
import { MULTI_GPU_BATCH_NOTE, multiGpuPlacementRow } from "@/lib/multi-gpu-placement";
import {
  ENGINE_HINT,
  ENGINE_HINT_CPU_ONLY,
  ENGINE_HINT_NO_PYTORCH,
  engineOptionsFor,
  hostEngineChoice,
  type EngineChoice,
  type PickedEngine,
  engineModelKey,
  engineRequestField,
  engineSelectVisible,
  loadedEngineChoice,
  leadingEnginePlan,
  loraUnavailableNote,
  nativeLoadAdvanced,
  nativeReloadTarget,
  offersNativeLoraReload,
  reapplyChangesEngine,
  reapplyTarget,
  readEngineChoices,
  reloadSource,
  residentReloadTarget,
  rememberLoadedEngine,
  sendsEngine,
  unusedOnNativeEngine,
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
import { takeMediaPick, useHandedMediaPick } from "@/lib/media-pick-handoff";
import { useStagedDownload, type StagedDownloadEntry } from "@/features/hub/download-manager";
import { DiffusionTrainPanel } from "./train/diffusion-train-panel";
import { FIRST_FAMILY } from "./train/train-families";
import {
  TrainBaseSelector,
  type TrainFamilyOption,
} from "./train/train-base-selector";
import { ExpandArrowsIcon } from "@/lib/expand-icons";

function withEngagedFamily(
  { repoId, kind, filename, displayRepoId, textEncoderFiles, vaeFile }: RememberedImageModel,
  status: Pick<DiffusionStatus, "resolved" | "display_repo_id" | "generation_defaults" | "default_size">,
): RememberedImageModel {
  const family = explicitFamily(resolvedFamilyOverrideSelection(status.resolved?.family_override));
  const name = displayRepoId ?? status.display_repo_id;
  const { steps, guidance } = status.generation_defaults ?? {};
  return {
    repoId,
    kind,
    ...(name ? { displayRepoId: name } : {}),
    ...(typeof steps === "number" && typeof guidance === "number" ? { generationDefaults: { steps, guidance } } : {}),
    ...(status.default_size ? { defaultSize: status.default_size } : {}),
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

function useImageModels({ hostClass, denseQuantSchemes, slowRows, mediaOffers }: MediaHost): ModelOption[] {
  const catalog = useImageCatalog();
  const withPyTorchRows = usePyTorchCanBeAdded();
  return useMemo(
    () => catalogToModelOptions(catalog, hostClass, denseQuantSchemes, slowRows, mediaOffers, withPyTorchRows),
    [catalog, hostClass, denseQuantSchemes, slowRows, mediaOffers, withPyTorchRows],
  );
}

// Own keys only: an imported id like "constructor" must not read Object.prototype.
const labelOf = (labels: Record<string, string>, id: string) =>
  Object.hasOwn(labels, id) ? labels[id] : id;

const samplerKeyOf = (s: DiffusionStatus): string => `${s.repo_id ?? ""}|${s.gguf_filename ?? ""}`;
const buildKeyOf = (s: DiffusionStatus | null): string | null =>
  s?.loaded
    ? [
        s.repo_id,
        s.base_repo,
        s.model_kind,
        s.transformer_quant,
        s.resolved?.transformer_quant?.source ?? "",
        (s.conditioning?.reference_resolutions ?? []).join(","),
        s.conditioning?.edit_output_resolution ?? "",
      ].join("|")
    : null;
const openModelKey = (connectedId: string | null, s: DiffusionStatus | null): string | null =>
  connectedId ? `connected:${connectedId}` : buildKeyOf(s);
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

const CONTROL_TYPE_LABELS: Record<string, string> = {
  passthrough: "Passthrough (already a map)",
  canny: "Canny (trace edges)",
  depth: "Depth (map)",
  pose: "Pose (map)",
};

const STAGE_PILL =
  "flex items-center gap-0.5 rounded-full bg-background/80 p-1 shadow-lg ring-1 ring-border backdrop-blur [&_[data-slot=button]]:border-0 [&_[data-slot=button]:focus-visible]:bg-muted";
const STAGE_BAR = cn("absolute bottom-7 left-1/2 z-10 -translate-x-1/2", STAGE_PILL);
const pictureFoot = ({ width, height }: { width: number; height: number }) => ({
  bottom: `calc(1.75rem + (100cqh - min(100cqh, 100cqw * ${height / width}, ${height}px)) / 2)`,
});
// The number box purposely allows higher typed values.
const RUNS_SLIDER_MAX = 128;
const COUNTS = [1, 2, 4, 8];
const DIM_OPTIONS = [
  256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1152, 1280,
  1408, 1536, 1664, 1792, 1920, 2048, 2304, 2560, 2752,
];

const MAX_OUTPUT_DEFAULT = DEFAULT_SIZE_LIMITS.maxSide;

function dimOptions(limits: SizeLimits): number[] {
  return DIM_OPTIONS.filter((n) => n <= limits.maxSide && n % limits.multiple === 0);
}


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
} = {
  images: [],
  hasMore: false,
  selectedId: null,
  quant: null,
  srcById: new BlobUrlCache(IMAGE_BLOB_BUDGET_BYTES),
  inflight: new Set(),
  thumbById: new BlobUrlCache(32 * 1024 * 1024),
  thumbInflight: new Set(),
};

const PAGE_SIZE = 20;
const MAX_PENDING_TILES = 8;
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
    // Byte 25 of a PNG: 6 = it can be transparent.
    ctx.fillStyle = original[25] === 6 && vanishesOnWhite(el) ? "#000000" : "#ffffff";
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
    // WebKit can silently return PNG bytes when an encoder is missing.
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
      // WebKit may fail to refetch a cached object URL, so Tauri refetches the original.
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
    await downloadFile(output, filename, output.type || "image/png");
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
  if ((p.phase ?? "denoise") === "denoise" && p.total_steps <= 0) return "Making your image…";
  return generatePhaseLabel({ ...p, total: p.total_steps }, { formatEta });
}

const timeLeft = (p: DiffusionGenerateProgress | null) => (p?.eta_seconds ? formatEta(p.eta_seconds) : null);

function wallSteps(p: DiffusionGenerateProgress | null): WallPending["steps"] {
  if (!p || (p.phase ?? "denoise") !== "denoise" || p.total_steps <= 0) return undefined;
  return [Math.min(p.step, p.total_steps), p.total_steps];
}

const wholeStep = (p: DiffusionGenerateProgress | null) => p;
const stepPreview = (p: DiffusionGenerateProgress | null) => p?.preview ?? null;
const hasStepPreview = (p: DiffusionGenerateProgress | null) => Boolean(p?.preview);
const stepFraction = (p: DiffusionGenerateProgress | null) => p?.fraction ?? null;

function LivePreviewImage({
  progress,
  ...props
}: { progress: RunProgress<DiffusionGenerateProgress> } & Omit<ComponentProps<"img">, "src">) {
  return <img src={useRunProgress(progress, stepPreview) ?? undefined} {...props} />;
}

/** The run in progress as the first strip picture, so the live preview can be opened again. */
function RunStripTile({
  progress,
  current,
  onPick,
}: {
  progress: RunProgress<DiffusionGenerateProgress>;
  current: boolean;
  onPick: () => void;
}) {
  const src = useRunProgress(progress, stepPreview);
  return (
    <button
      type="button"
      aria-label="Live preview"
      aria-pressed={current}
      data-current={current || undefined}
      data-testid="images-strip-live-preview"
      title="Live preview"
      onClick={onPick}
      className={thumbClass(current)}
    >
      {src && <img src={src} alt="" draggable={false} className="size-full object-cover" />}
    </button>
  );
}

function GenerateProgressStatus({
  progress,
  title,
}: { progress: RunProgress<DiffusionGenerateProgress>; title: string | null }) {
  const step = useRunProgress(progress, wholeStep);
  return (
    <ModelLoadDescription
      className="min-h-0"
      title={title}
      message="Starting…"
      progressPercent={step ? step.fraction * 100 : null}
      progressLabel={step ? genStepLabel(step) : null}
    />
  );
}


function RunWall({
  progress,
  waiting,
  ratio,
  preview,
  run,
  ...wall
}: {
  progress: RunProgress<DiffusionGenerateProgress>;
  run?: string;
  waiting: number;
  ratio: number;
  preview: boolean;
} & Omit<ComponentProps<typeof MediaWall>, "pending">) {
  const step = useRunProgress(progress, wholeStep);
  const left = waiting > 0 ? Math.min(Math.max(1, waiting - (step?.finished?.length ?? 0)), MAX_PENDING_TILES) : 0;
  const pending = useMemo<WallPending[]>(
    () =>
      Array.from({ length: left }, (_, index) => ({
        id: `pending-${index}`,
        ratio,
        label: step ? genStepLabel(step) : "Starting…",
        progress: step && step.fraction > 0 ? step.fraction : null,
        run,
        steps: wallSteps(step),
        left: timeLeft(step) ?? undefined,
        preview: index === 0 && preview ? (step?.preview ?? undefined) : undefined,
      })),
    [left, ratio, step, preview, run],
  );
  return <MediaWall {...wall} pending={pending} />;
}

function RunStopRing({ progress }: { progress: RunProgress<DiffusionGenerateProgress> }) {
  return <StopRing progress={useRunProgress(progress, stepFraction)} />;
}

const SETTLE_POLL_MS = 1000;
const STATUS_RETRY_MS = 1000;
const SETTLE_MAX_MS = 6 * 60 * 60 * 1000;
const SETTLE_MAX_FAILS = 5;

/** Idle progress is ambiguous: success needs progress seen active or a new gallery record. */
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
      const sawNew = await hasUnknownRecord(baseline, async () => (await getGallery(0, 1)).images);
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
  if (p.waiting_for_hub) {
    return {
      title: "Waiting for Hugging Face…",
      brief: "Waiting for Hugging Face",
      message: "Hugging Face does not answer. Trying again for a few minutes.",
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
// H3 merges LoRAs into its weights at load, so changing them reloads.
const H3_IMAGE_FAMILY = "minimax-h3-image";

const IDLE_PROGRESS: DiffusionLoadProgress = {
  phase: null,
  bytes_downloaded: 0,
  bytes_total: 0,
  fraction: 0,
  error: null,
};

const SAVING_PROGRESS: DiffusionLoadProgress = { ...IDLE_PROGRESS, phase: "saving_chat_context" };


function compareRequest(
  run: CompareRun | null,
  i: number,
  baseSeed: number,
  body: DiffusionGenerateRequest,
): DiffusionGenerateRequest {
  return run ? run.request(i, body, baseSeed) : body;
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

const COMPONENT_FILES_HINT =
  "Optional. Use separate ComfyUI text encoder / VAE .safetensors files instead of downloading the base model's. Absolute path, or relative to the model folder (e.g. ../text_encoders/clip_l.safetensors). Only for single-file or GGUF transformers.";

async function imageRecord(id: string): Promise<GalleryImage> {
  const found =
    galleryCache.images.find((image) => image.id === id) ??
    (await listImageVersions(id)).find((image) => image.id === id);
  if (!found) throw new Error("This image is no longer in the gallery");
  return found;
}

const stampedFile: typeof libraryItemFile = async (item, maxBytes = Infinity) => {
  const original = await libraryItemFile(item, maxBytes);
  const src = URL.createObjectURL(original);
  let stamped: File;
  try {
    const bytes = new Uint8Array(await original.arrayBuffer());
    const image: GalleryImage = JSON.parse(pngRecipe(bytes).recipe!);
    const blob = await encodeExport(src, bytes, image, "png", true);
    stamped = new File([blob], original.name, { type: blob.type });
  } catch {
    return original;
  } finally {
    URL.revokeObjectURL(src);
  }
  if (stamped.size > maxBytes) throw new LibraryFileTooLarge(item.name);
  return stamped;
};

const stampReader = (item: LibraryItem) => (galleryIdOf(item) && !madeByHand(item.media ?? {}) ? stampedFile : undefined);

const downloadStamped: typeof downloadLibraryItems = (items, examples) => downloadLibraryItems(items, examples, stampReader);

function ViewerRecipe({ id, onRestore }: { id: string; onRestore: (image: GalleryImage, exactCaption?: boolean) => void }) {
  const [image, setImage] = useState<GalleryImage | null>(null);
  useEffect(() => {
    let live = true;
    imageRecord(id).then(
      (found) => live && setImage(found),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [id]);
  return image?.id === id && !madeByHand(image) ? <RecipePopover image={image} onRestore={onRestore} active={true} /> : null;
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


function scaleToCanvas(source: CanvasImageSource, w: number, h: number): HTMLCanvasElement {
  const dst = document.createElement("canvas");
  dst.width = w;
  dst.height = h;
  const dctx = dst.getContext("2d");
  if (!dctx) throw new Error("Could not scale the extended canvas");
  dctx.drawImage(source, 0, 0, w, h);
  return dst;
}

async function outpaintFields(
  picture: HTMLCanvasElement,
  area: HTMLCanvasElement,
): Promise<{ image: string; mask: string }> {
  const image = await uploadDataUrl(picture);
  if (!image.startsWith("data:image/")) throw new Error("Could not save the extended canvas");
  return { image, mask: await toPng(area) };
}

async function buildOutpaint(
  src: string,
  sides: ExtendSides,
  pct: number,
): Promise<{ image: string; mask: string }> {
  const source = await loadImage(src);
  // Scale the source first: oversized canvases make drawImage a no-op.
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
    return outpaintFields(scaleToCanvas(ic, sw, sh), scaleToCanvas(mc, sw, sh));
  }

  return outpaintFields(ic, mc);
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
  // PopoverContent portals to body, escaping the inert page wrapper.
  const [open, setOpen] = useState(() => useCreateView.getState().recipeOpen);
  const recipePlacement =
    image.offload_policy === "group" ? denoiserPlacement(image.denoiser_offload) : null;
  useEffect(() => {
    if (!active) setOpen(false);
  }, [active]);
  const viaConnection = isCloudRun(image);
  const restore = (exactCaption?: boolean) => {
    setOpen(false);
    onRestore(image, exactCaption);
  };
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
            <RecipeRow label="Transformer" value={formatResolvedValue("transformer_quant", image.transformer_quant)} />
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
    <div className="flex items-center justify-between gap-3 text-ui-12">
      <span className="flex shrink-0 items-center gap-1 whitespace-nowrap text-muted-foreground">
        {label}
        {badge}
      </span>
      <span className="min-w-0 truncate text-foreground">{value}</span>
    </div>
  );
}

function LoadedBuildSummary({ status }: { status: DiffusionStatus | null }) {
  if (!status?.loaded) return null;
  const offload = status.offload_policy ?? "none";
  const placement = offload === "group" ? denoiserPlacement(status.denoiser_offload) : null;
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
            // sd.cpp reports no attention backend, so "Native SDPA" would be wrong.
            :
              isNativeEngineStatus(status)
              ? "sd.cpp built-in"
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
  trackLoadFailureToast(modelErrorToast(text || fallback, { duration: LOAD_FAILURE_TOAST_DURATION }));
}

type Busy = "loading" | "unloading" | "generating" | null;
type GenerateForm = {
  workflow: WorkflowId;
  prompt: string;
  negativeChoice: NegativeChoice;
  width: number;
  height: number;
  steps: number;
  guidance: number;
  seed: string;
  pickedBatchSize: number;
  count: number;
  loras: LoraSpecInput[];
  input: ToolSource | null;
  maskImage: PaintedLayer | null;
  referenceImages: string[];
  strength: number;
  inpaintStrength: number;
  extendPct: number;
  extendSides: ExtendSides;
  upscaleFactor: number;
  upscaleStrength: number;
  upscaleModel: string | null;
  editSizing: EditSizing;
  matchResolution: number;
  referenceResolution: number | null;
  pickedLocalizedMode: LocalizedEditMode | null;
  localizedLayer: PaintedLayer | null;
  maskBlur: number;
  inpaintOnlyMasked: boolean;
  inpaintPadding: number;
  hires: HiresChoice;
  detailerOn: boolean;
  detailerOptions: DetailerOptions;
  sdChoice: SdControlsChoice;
  controlnetId: string;
  controlImage: string | null;
  controlType: string;
  controlStrength: number;
  draftFirst: boolean;
};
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
  appliedSteps?: number;
  appliedGuidance?: number;
  held?: HeldRecipe | null;
  canvas?: {
    width: number;
    height: number;
    aspect: string;
    portrait: boolean;
    page: PageSize | null;
    change?: SizeChange | null;
    chosen: boolean;
    applied: { width: number; height: number };
  };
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
  | "download_dir"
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
  const pendingRecalledGeneration = useRef<{ model: RememberedImageModel; load: number | "next"; form: WaitingForm<GenerateForm>; allowOversized?: boolean } | null>(null);
  const nvfp4Diffusion = useNvfp4Diffusion();
  const nvfp4DiffusionKnown = useNvfp4DiffusionKnown();
  const connections = useExternalProvidersStore((s) => s.providers);
  const imageConnections = useImageConnections(active);
  const { models: connectedImageModels, unreachable: unreachableComputers } = imageConnections;
  const externalModels = useMemo<ExternalModelOption[]>(
    () => [
      ...connectedImageModels.map((m, order) => ({
        order,
        id: connectedModelId(m),
        name: m.label,
        description: m.remote ? `Runs on ${m.provider_name}` : m.note,
        mark: m.remote ? "Loaded" : undefined,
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
    ],
    [connectedImageModels, connections],
  );
  const [runOn, setRunOn] = usePersistedChoice("unsloth_images_run_on", "");
  const externalModelId = runOn || null;
  const setExternalModelId = useCallback((id: string | null) => setRunOn(id ?? ""), [setRunOn]);
  // A run followed after a reload has no known sequence.
  const connectionRun = useRef<{ sequence?: string } | null>(null);
  // Unset for a run this page only follows: Stop then ends whatever is drawing.
  const ownRun = useRef<string | null>(null);
  const leaveOrder = useRef<(() => void) | null>(null);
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
  const { rootStyle: railRootStyle } = useMediaRailWidth("images");
  const [quant, setQuant] = useState<string | null>(galleryCache.quant);
  const trainBlocked = useTrainBlocked("images");
  const needsPyTorch = useTrainNeedsPyTorch("images");
  const trainUnchecked = useTrainUnchecked("images");
  const [drawnPrompts] = useState<Record<WorkflowId, string>>(() =>
    Object.fromEntries(
      WORKFLOW_TABS.map(({ id }) => [id, readLastPrompt(`images:${id}`)]),
    ) as Record<WorkflowId, string>,
  );
  const [prompts, setPrompts] = useState<Record<WorkflowId, string>>(() =>
    Object.fromEntries(
      WORKFLOW_TABS.map(({ id }) => [id, readLastPrompt(`images:draft:${id}`, drawnPrompts[id])]),
    ) as Record<WorkflowId, string>,
  );
  const usedPrompts = useRef(drawnPrompts);
  const latestPrompts = useRef(prompts);
  latestPrompts.current = prompts;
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
  const promptUndo = useRef<Partial<Record<WorkflowId, { seq: number; toastId?: string | number }>>>({});
  const replacePrompt = useCallback(
    (id: WorkflowId, next: string, alsoUndo?: () => void, offerUndo = true) => {
      const before = latestPrompts.current[id];
      setPromptFor(id, next);
      if (before === next) return;
      const prev = promptUndo.current[id];
      const seq = (prev?.seq ?? 0) + 1;
      if (prev?.toastId != null) toast.dismiss?.(prev.toastId);
      promptUndo.current[id] = { seq };
      if (!offerUndo || !before.trim()) return;
      const toastId = toast("Your text was replaced", {
        action: {
          label: "Undo",
          onClick: () => {
            if (promptUndo.current[id]?.seq !== seq || latestPrompts.current[id] !== next) return;
            promptUndo.current[id] = { seq: seq + 1 };
            setPromptFor(id, (now) => (now === next ? before : now));
            alsoUndo?.();
          },
        },
      });
      promptUndo.current[id] = { seq, toastId };
    },
    [setPromptFor],
  );
  const takePrompt = useCallback(
    (tool: WorkflowId, next: string, sent = true) => {
      const used = usedPrompts.current[tool];
      const keepUsed = (text: string) => {
        usedPrompts.current = { ...usedPrompts.current, [tool]: text };
        saveLastPrompt(`images:${tool}`, text);
      };
      const unsent = latestPrompts.current[tool].trim() !== used.trim();
      replacePrompt(tool, next, () => keepUsed(used), unsent);
      if (sent && next.trim()) keepUsed(next);
    },
    [replacePrompt],
  );
  const [negativeChoice, setNegativeChoice] = useState<NegativeChoice>(null);
  const [negativeOpen, setNegativeOpen] = useState(false);
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [aspect, setAspect] = useState("1:1");
  const [portrait, setPortrait] = useState(false);
  const [steps, setSteps] = useState(DEFAULT_GEN.steps);
  const [guidance, setGuidance] = useState(DEFAULT_GEN.guidance);
  const [samplerChoices, setSamplerChoices] = useState(readSamplerChoices);
  const [engineChoices, setEngineChoices] = useState(readEngineChoices);
  const [enhanceChoices, setEnhanceChoices] = useState(readEnhanceChoices);
  // family "" (set before any load) applies to the next family loaded.
  const [enhanceOverrideState, setEnhanceOverrideState] = useState<{ family: string; on: boolean } | null>(null);
  const [restoredSampler, setRestoredSampler] = useState<Partial<SamplerChoice> | null>(null);
  const pickRecipeSuperseded = useRef<(() => boolean) | null>(null);
  const pickDefaults = useRef<{ steps: number; guidance: number } | null>(null);
  const pickAwaitsSize = useRef(false);
  const pageSize = useRef<PageSize | null>({ ...DEFAULT_RESOLUTION, fromLoad: false });
  const quantRevert = useRef<PickRevert | null>(null);
  const [loras, setLoras] = useState<LoraSpecInput[]>([]);
  const lorasRef = useRef(loras);
  const sortedLorasRef = useRef<DiffusionLoraInfo[]>([]);
  const heldLoraRecipe = useRef<HeldRecipe | null>(null);
  const followLoras = useCallback(() => {
    const held = heldLoraRecipe.current;
    if (!held) return;
    const shown = recipeForLoras(held, lorasRef.current, sortedLorasRef.current);
    heldLoraRecipe.current = { ...held, shown };
    setSteps((cur) => (cur === held.shown.steps ? shown.steps : cur));
    setGuidance((cur) => (cur === held.shown.guidance ? shown.guidance : cur));
    const pick = quantRevert.current;
    if (pick?.appliedSteps === held.shown.steps) pick.appliedSteps = shown.steps;
    if (pick?.appliedGuidance === held.shown.guidance) pick.appliedGuidance = shown.guidance;
  }, []);
  const [sizeChange, setSizeChange] = useState<SizeChange | null>(null);
  const [fittedLimits, setFittedLimits] = useState<string | null>(null);
  const formSize = useRef({ width, height, aspect, portrait, change: sizeChange });
  useLayoutEffect(() => {
    formSize.current = { width, height, aspect, portrait, change: sizeChange };
    if (!sameSize(pageSize.current, ownCanvas(formSize.current, sizeChange))) pageSize.current = null;
    const pick = quantRevert.current;
    if (pick?.canvas && !sameSize(pick.canvas.applied, formSize.current)) pick.canvas = undefined;
  }, [width, height, aspect, portrait, sizeChange]);
  // Picking the shown size changes no state, so the effect above misses it.
  const sizeChosen = useRef(false);
  // The size chosen on the last visit: the stored recipe does not say who set its size.
  const [storedHandSize, storeHandSize] = usePersistedChoice("unsloth_image_hand_size", "");
  const handSize = useRef(storedHandSize);
  const chooseSize = useCallback(() => {
    if (quantRevert.current) quantRevert.current.canvas = undefined;
    pageSize.current = null;
    sizeChosen.current = true;
    const byHand = useImageWorkflowStore.getState().workflow === "reference";
    setSizeChange((cur) => ({ key: cur?.key ?? null, byHand }));
  }, []);
  const setPageSize = useCallback((size: PageSize | null) => {
    pageSize.current = size;
    sizeChosen.current = false;
    setSizeChange((cur) => cur && { key: cur.key });
  }, []);
  const restoredRecipe = useRef<(RestoredRecipe<GalleryImage> & { shown: RecipeForm }) | null>(null);
  const restoredFrom = useRef<GalleryImage | null>(null);
  const cloudBeforePick = useRef<string | null>(null);
  const leaveCloud = useCallback(() => {
    cloudBeforePick.current = externalModelId ?? (quantRevert.current ? cloudBeforePick.current : null);
    setExternalModelId(null);
  }, [externalModelId, setExternalModelId]);
  const returnToCloud = useCallback(() => {
    if (cloudBeforePick.current) setExternalModelId(cloudBeforePick.current);
    cloudBeforePick.current = null;
  }, [setExternalModelId]);
  const revertPick = useCallback((r: PickRevert) => {
    returnToCloud();
    setQuant(r.prev);
    if (restoredRecipe.current) restoredRecipe.current.step = "waiting";
    setPendingModelDefaults(null);
    pickDefaults.current = null;
    pickAwaitsSize.current = false;
    // Equality alone cannot tell "nobody touched this" from "the user chose the same number": a
    // preset selected after the pick owns these fields.
    if (!pickRecipeSuperseded.current?.()) {
      setSteps((cur) => (cur === r.appliedSteps ? r.steps : cur));
      setGuidance((cur) => (cur === r.appliedGuidance ? r.guidance : cur));
      heldLoraRecipe.current = r.held ?? null;
      followLoras();
      if (r.canvas) {
        pageSize.current = r.canvas.page;
        sizeChosen.current = r.canvas.chosen;
        setWidth(r.canvas.width);
        setHeight(r.canvas.height);
        setAspect(r.canvas.aspect);
        setPortrait(r.canvas.portrait);
        setSizeChange(r.canvas.change ?? null);
      }
    }
    pickRecipeSuperseded.current = null;
    dismissModelSettings("image");
    r.releaseRecipeClaim?.();
    r.releaseRecipeClaim = undefined;
  }, [followLoras, returnToCloud]);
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
  // Batch size = images per forward pass; count = sequential loops.
  const [pickedBatchSize, setBatchSize] = useState(1);
  const maxBatch = hosted?.max_images ?? BATCH_SLIDER_MAX;
  const batchSize = Math.min(pickedBatchSize, maxBatch);
  const [count, setCount] = useState(1);
  const workflow = useImageWorkflowStore((s) => s.workflow);
  const prompt = prompts[workflow];
  const setWorkflow = useImageWorkflowStore((s) => s.setWorkflow);
  const autoPicked = useImageWorkflowStore((s) => s.autoPicked);
  const autoPickWorkflow = useImageWorkflowStore((s) => s.autoPickWorkflow);
  const supported = useImageWorkflowStore((s) => s.supported);
  const setSupported = useImageWorkflowStore((s) => s.setSupported);
  const [input, setInput] = useState<ToolSource | null>(null);
  const viewerEdit = explainedEdit(input?.viewerEdit, prompt, workflow);
  const initImage = viewerEdit?.marked ?? input?.image ?? null;
  const initSourceId = input?.galleryId ?? null;
  const [strength, setStrength] = useState(0.6);
  const [inpaintStrength, setInpaintStrength] = useState(INPAINT_STRENGTH);
  const [maskImage, setMaskImage] = useState<PaintedLayer | null>(null);
  const inpaintPaint = useRef<PaintMemory | null>(null);
  const editPaint = useRef<PaintMemory | null>(null);
  const leftPaint = useRef(new Map<object, PaintMemory | null>());
  const [stageView, setStageView] = useState<"paint" | "result">("paint");
  const [uploadOnStage, setUploadOnStage] = useState(false);
  // An upload left the stage only so that another picture could be looked at. A run's result ends it.
  const uploadAside = useRef(false);
  const [sources] = useState(() => new ToolSources());
  useEffect(() => useLibraryStore.subscribe(({ items }) => sources.seen(items)), [sources]);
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
  // "" holds a cleared reference slot so the others do not renumber.
  const [referenceImages, setReferenceImages] = useState<string[]>([]);
  const latestReferences = useRef(referenceImages);
  latestReferences.current = referenceImages;
  const [referenceResolution, setReferenceResolution] = useState<number | null>(null);
  const [keepReferenceDetail, setKeepReferenceDetail] = useState(false);
  const [chosenDetail, setChosenDetail] = useState<number | null>(null);
  const [editSizing, setEditSizing] = useState<EditSizing>("source");
  const [matchResolution, setMatchResolution] = useState(1024);
  const [chosenMatch, setChosenMatch] = useState<number | null>(null);
  const [pickedLocalizedMode, setLocalizedMode] = useState<LocalizedEditMode | null>(null);
  const [localizedLayer, setLocalizedLayer] = useState<PaintedLayer | null>(null);
  const [localizedColors, setLocalizedColors] = useState<string[]>([]);
  const [availableLoras, setAvailableLoras] = useState<DiffusionLoraInfo[]>([]);
  // undefined while no LoRA catalog is current (loading, failed, no model).
  const [loraCatalogFamily, setLoraCatalogFamily] = useState<string | null | undefined>(undefined);
  const sortedLoras = useMemo(
    () => [...availableLoras].sort((a, b) => Number(Boolean(b.fine_tuned)) - Number(Boolean(a.fine_tuned))),
    [availableLoras],
  );
  // Trimmed like the request payload, whose duplicate-id check this mirrors.
  const takenLoraIds = useMemo(() => new Set(loras.map((l) => l.id.trim())), [loras]);
  useEffect(() => {
    lorasRef.current = loras;
    // A model without LoRAs empties the list; a selected LoRA still needs its steps on the way back.
    if (sortedLoras.length > 0) sortedLorasRef.current = sortedLoras;
  }, [loras, sortedLoras]);
  useEffect(() => followLoras(), [followLoras, loras]);
  const typedLoraId = useRef("");
  const applyLoraRecipe = (spec: { id: string }) => {
    const recipe = loraPresetRecipe([spec], sortedLoras);
    if (!recipe) return;
    const held = heldLoraRecipe.current;
    const now = { steps, guidance };
    heldLoraRecipe.current = { shown: recipe, model: held ? withModelDefaults(now, held.shown, held.model) : now };
    setSteps(recipe.steps);
    setGuidance(recipe.guidance);
  };
  const [focusLoraRow, setFocusLoraRow] = useState<number | null>(null);
  const pageMode = useImageWorkflowStore((s) => s.pageMode);
  // Stays mounted once visited, so the training form survives.
  const [trainMounted, setTrainMounted] = useState(false);
  if (pageMode === "train" && !trainMounted) setTrainMounted(true);
  const setPageMode = useImageWorkflowStore((s) => s.setPageMode);
  const recipeOpen = useCreateView((s) => s.recipeOpen);
  useEffect(() => {
    if (active && recipeOpen) setPageMode("create");
  }, [active, recipeOpen, setPageMode]);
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
  const [trainFamilyName, setTrainFamilyName] = useState(FIRST_FAMILY.image);
  const [trainModelPicked, setTrainModelPicked] = useState(false);
  const [trainBaseChoice, setTrainBaseChoice] = useState("");
  const [loraRefreshKey, setLoraRefreshKey] = useState(0);
  const [loraFoldersOpen, setLoraFoldersOpen] = useState(false);
  const [controlnetId, setControlnetId] = useState<string>("");
  const [controlImage, setControlImage] = useState<string | null>(null);
  const [controlType, setControlType] = useState<string>("passthrough");
  const [controlStrength, setControlStrength] = useState(0.7);
  const [availableControlNets, setAvailableControlNets] = useState<DiffusionControlNetInfo[]>([]);
  const advancedOpen = useCreateView((s) => panelShown(s) && s.advancedOpen);
  const [allowOversized, setAllowOversized] = usePersistedToggle(
    "unsloth_images_allow_oversized",
  );
  const [livePreviewOff, setLivePreviewOff] = usePersistedToggle("unsloth_images_live_preview_off");
  const livePreview = !livePreviewOff;
  const [draftFirst, setDraftFirst] = usePersistedToggle("unsloth_images_draft_first");
  const [fastCfgOn, setFastCfgOn, showFastCfg] = usePersistedToggle(FAST_CFG_STORAGE_KEY);
  // A restored recipe's Fast CFG stop, sent until the switch is touched; null means the preset's.
  const [fastCfgEnd, setFastCfgEnd] = useState<number | null>(null);
  const changeFastCfg = useCallback(
    (next: boolean) => {
      setFastCfgOn(next);
      setFastCfgEnd(null);
    },
    [setFastCfgOn],
  );
  const oversizedOnce = useRef(false);
  const compareOnce = useRef<CompareRun | null>(null);
  // Stop must end the followed job, never the one the queue starts next.
  const followingJob = useRef<string | null>(null);
  const localRun = useRef(false);
  const queuedHere = useRef(new Set<string>());
  // Server time, so a late queue poll never replaces a newer direct run's seed.
  const sessionSeedAt = useRef(0);
  const [sdChoice, setSdChoice] = useState<SdControlsChoice>(DEFAULT_SD_CONTROLS);
  // Set by Vary for the next Generate only: the seed to keep and the variation seed to slerp toward.
  const exactCaption = useRef<string | null>(null);
  const varyOnce = useRef<{ seed: number; batchSize: number; variationSeed: number; strength: number } | null>(null);
  const oversizedLoadOnce = useRef(false);
  const lastLoadAttempt = useRef<{ overrideSent: boolean; retry: () => void } | null>(null);
  // Synced after render (handleLoadRef is written during render).
  const retryLoadRef = useRef<((repoId: string, opts: ImageLoadOptions, pinned?: LoadAdvanced, pickToastId?: string, reload?: boolean) => Promise<boolean>) | null>(null);
  const replanReloadRef = useRef<((repoId: string, opts: ImageLoadOptions, snapshot: LoadAdvanced) => Promise<boolean>) | null>(null);
  const { offer: offerLoadAnyway, dismiss: dismissLoadAnyway, dialog: loadAnywayDialog } = useLoadAnywayPrompt();
  // Queued: "Generate anyway" is clickable before the refused run releases busy.
  const [oversizedRetryQueued, setOversizedRetryQueued] = useState<GenerateForm | null>(null);
  const [loraRefusal, setLoraRefusal] = useState<{ message: string; form: GenerateForm } | null>(null);
  const [modelSelectionAction, setModelSelectionAction] = useState<"load" | "download">("load");
  const [speedMode, setSpeedMode] = useState<"auto" | "off" | "eager" | "default" | "max">("auto");
  const [engineChoice, setEngineChoice] = useState<EngineChoice>("auto");
  // Loaded build that last seeded Engine; a failed load clears it to reseed.
  const [engineSeed, setEngineSeed] = useState("");
  // Reseeds Advanced selects after a failed load leaves the record unchanged.
  const [failedLoadReseed, setFailedLoadReseed] = useState(0);
  const handledFailedLoadReseed = useRef(0);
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
  // Persisted as status does not say which card; a stale id is dropped on send.
  const [selectedGpu, setSelectedGpu] = usePersistedChoice(
    "unsloth_image_gpu_choice",
    "auto",
  );
  const gpuChoices = useDiffusionGpuChoices();
  const imageGpuDevices = useGpuDevices(true);
  const [transformerCache, setTransformerCache] = useState<"auto" | "off" | "fbcache" | "static">("auto");
  const [cpuOffload, setCpuOffload] = useState(false);
  const lastLoad = useRef<LastLoad | null>(null);
  const [canReapply, setCanReapply] = useState(false);
  const seededResident = useRef<string | null>(null);
  const seededModel = useRef<{ ref: string | null; loadingHere?: boolean; restored?: string | null }>({ ref: null });

  const [busy, setBusy] = useState<Busy>(null);
  // A reload stops the backend upsampler; this re-warms it.
  const [loadEpoch, setLoadEpoch] = useState(0);
  const [unenhancedRuns, setUnenhancedRuns] = useState(0);
  const wasLoading = useRef(false);
  useEffect(() => {
    if (wasLoading.current && busy !== "loading") setLoadEpoch((n) => n + 1);
    wasLoading.current = busy === "loading";
  }, [busy]);
  const [genDone, setGenDone] = useState<number | null>(null);
  const [genTotal, setGenTotal] = useState(1);
  const [stopping, setStopping] = useState(false);
  const [genProgress] = useState(() => createRunProgress<DiffusionGenerateProgress>());
  const setGenStep = genProgress.set;
  const hasPreview = useRunProgress(genProgress, hasStepPreview);
  const genPollTimer = useRef<ReturnType<typeof setInterval> | null>(null);
  // Background tabs clamp setInterval, so returning fires one immediate poll.
  const genVisibilityListener = useRef<(() => void) | null>(null);
  const [status, setStatus] = useState<DiffusionStatus | null>(null);
  const otherEngineTools = useMemo(
    () => workflowTabsFor((!external && status?.workflows_on_other_engine) || []),
    [external, status?.workflows_on_other_engine],
  );
  const { showPrecisionOf, precisionFor, residentPrecision, reseedPrecision, restoredModel } = useRestoredPrecision(
    { transformerQuant, textEncoderQuant },
    (choice) => {
      setTransformerQuant(choice.transformerQuant);
      setTextEncoderQuant(choice.textEncoderQuant);
    },
    status,
    ggufQuantLabel,
  );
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
  const loadedConditioning = status?.loaded ? (status.conditioning ?? null) : null;
  const conditioning = useMemo(
    () => (external ? connectedConditioning(hosted) : loadedConditioning),
    [external, hosted, loadedConditioning],
  );
  const sizeLimits = useMemo(() => sizeLimitsFrom(conditioning), [conditioning]);
  const unifiedEdit = Boolean(conditioning?.unified_edit);
  const modelSnapback = Boolean(conditioning?.restores_unchanged_areas);
  const snapbackDefault = modelSnapback && editSizing === "source";
  const [snapback, setSnapback, showSnapback] = usePersistedToggle("unsloth_images_snapback", snapbackDefault);
  const localizedEdit = Boolean(conditioning?.localized_edit_modes?.length);
  const localizedModeFor = useCallback(
    (picked: LocalizedEditMode | null) => (picked && conditioning?.localized_edit_modes?.includes(picked) ? picked : null),
    [conditioning],
  );
  const localizedMode = viewerEdit ? null : localizedModeFor(pickedLocalizedMode);
  const multiImageEdit = !unifiedEdit && Boolean(conditioning?.multi_image_edit);
  const referenceResolutions = conditioning?.reference_resolutions ?? [];
  const maxExtras = maxAdditionalImages(conditioning, workflow === "edit" && unifiedEdit ? localizedMode : null);
  const [selectorOpen, setSelectorOpen] = useState(false);
  const imageCatalog = useImageCatalog();
  const mediaCards = useMediaLoadCards("image", {
    open: active && selectorOpen,
    catalog: imageCatalog,
    gpu: selectedGpu,
    transformerQuant,
    textEncoderQuant,
    speedMode,
  });
  const mediaCard = cardForRow(mediaCards.answer);
  const hostClass = useHostClass(mediaCard);
  const mediaHost = useMediaHost(mediaCard, selectorOpen);
  const { mediaOffers } = mediaHost;
  const imageModels = useImageModels(mediaHost);
  const offersOf = useDownloadOffers("image", mediaCard);
  const [images, setImages] = useState<GalleryImage[]>(() => galleryCache.images);
  const [hasMore, setHasMore] = useState(() => galleryCache.hasMore);
  const [selectedId, setSelectedId] = useState<string | null>(() => galleryCache.selectedId);
  const [pickedDuringRun, setPickedDuringRun] = useState(false);
  const pickedDuringRunRef = useRef(false);
  useEffect(() => {
    pickedDuringRunRef.current = pickedDuringRun;
  }, [pickedDuringRun]);
  const pickImage = useCallback((id: string) => {
    // Set before the render: an in-flight gallery refresh reads it.
    galleryCache.selectedId = id;
    setSelectedId(id);
    setUploadOnStage(false);
    setPickedDuringRun(true);
    setStageView("result");
  }, []);
  // The base seed of this session's last run, for "Reuse last seed"; before one, the newest record's.
  const [sessionSeed, setSessionSeed] = useState<number | null>(null);
  // The newest image may be archived, so seed fallback needs an empty archive.
  const [archivedEmpty, setArchivedEmpty] = useState<boolean | null>(null);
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
  const isMounted = useRef(true);
  // The backend cancel only reaches the current denoise, so later runs must be stopped here.
  const cancelRequested = useRef(false);
  // True only once the backend answered {cancelled: true}; otherwise later errors are real.
  const cancelAcked = useRef(false);
  const runToken = useRef(0);
  const startedAt = useRef<number | null>(null);
  // Stops a late duplicate Stop from hitting the next run; a token, since the clear is async.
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
  const lastLoadSig = useRef<string | null>(null);
  // Keeps Generate off, since busy is not set while a pick plans or downloads.
  const [pickInFlight, setPickInFlight] = useState(false);
  // Staging does not set `busy`, so a second pick can overwrite quantRevert meanwhile.
  const stagedQuantRevert = useRef<PickRevert | null>(null);
  const pickSeq = useRef(0);
  const { requestConsent, consentDialog } = useImageDownloadConsent();
  // The files of an offer taken in that window: its own load does not ask again.
  const agreedOffer = useRef<string | null>(null);
  const takeOfferRef = useRef<(offer: DownloadOffer) => void>(() => {});
  const pendingConsent = useRef<AbortController | null>(null);
  const lastLoadRevert = useRef<{ prev: typeof lastLoad.current } | null>(null);
  const pendingDeploy = useRef<{ loraId: string; family: string; families: string[]; loras: LoraSpecInput[]; before: LoraSpecInput[] } | null>(
    null,
  );
  const dropDeploy = useCallback(() => {
    const deploy = pendingDeploy.current;
    pendingDeploy.current = null;
    if (deploy) setLoras((now) => (now === deploy.loras ? deploy.before : now));
  }, []);
  const [pickGuard] = useState(createPickGuard);

  const imagePresetParams = useMemo<ImageGenerationPresetParams>(() => {
    const { negativePrompt, negativeCleared } = storedNegative(negativeChoice);
    return {
      negativePrompt,
      width,
      height,
      steps,
      guidance,
      batchSize,
      runs: count,
      negativeCleared,
    };
  }, [batchSize, count, guidance, height, negativeChoice, steps, width]);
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
  const loadWidth = status?.default_size?.width;
  const loadHeight = status?.default_size?.height;
  const loadStartSize = useMemo(
    () => (loadWidth && loadHeight ? { width: loadWidth, height: loadHeight } : null),
    [loadWidth, loadHeight],
  );
  const loadedStartSize = useRef(loadStartSize);
  useEffect(() => {
    loadedStartSize.current = loadStartSize;
  }, [loadStartSize]);
  const residentModel = loadedModelRef(
    status,
    explicitFamily(resolvedFamilyOverrideSelection(status?.resolved?.family_override)),
  );
  const shownModel = external ? null : (pendingModelDefaults?.model ?? residentModel);
  // With nothing loaded, Generate loads the last model again: Default is that model's.
  const recall = external || shownModel ? null : rememberedModel;
  const shownSettings = useModelSettings(
    "image",
    recall
      ? { repoId: recall.displayRepoId ?? recall.repoId, filename: recall.filename, family: recall.familyOverride }
      : shownModel,
    recall ? recall.generationDefaults : (pendingModelDefaults ?? { steps: residentSteps, guidance: residentGuidance }),
  );
  const { steps: startSteps, guidance: startGuidance, width: startWidth, height: startHeight } =
    shownSettings?.start ?? { steps: residentSteps, guidance: residentGuidance };
  const ownStartSize = shownSettings?.start.source === "saved";
  const localDefaultRecipe = useMemo<ImageGenerationPresetParams>(() => {
    const known = startWidth && startHeight ? { width: startWidth, height: startHeight } : null;
    // Resident build's canvas: a constant size could exceed a 24 GB card.
    const size = resolutionFor(status?.base_repo ?? status?.repo_id ?? "", {
      modelKind: status?.model_kind,
      transformerQuant: status?.transformer_quant,
      transformerQuantSource: status?.resolved?.transformer_quant?.source,
      defaultSize: ownStartSize && known ? known : (loadStartSize ?? recall?.defaultSize ?? known),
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
    loadStartSize,
    recall?.defaultSize,
    ownStartSize,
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
  const ownSize = ownCanvas({ width, height, aspect, portrait }, sizeChange);
  const localRecipe = useRef<{ steps: number; guidance: number; width: number; height: number; sizeChosen?: boolean } | null>(null);
  const pickExternal = useCallback(
    (id: string | null, models = connectedImageModels) => {
      const defaults = findConnectedModel(models, id)?.remote?.defaults;
      const { apply, kept } = recipeForPick<NonNullable<typeof localRecipe.current>>({
        computer: defaults,
        leavesComputer: Boolean(remote || lost),
        kept: localRecipe.current,
        now: { steps, guidance, width: ownSize.width, height: ownSize.height, sizeChosen: sizeChosen.current },
        local: localDefaultRecipe,
      });
      localRecipe.current = kept;
      if (apply) {
        sizeChosen.current = apply.sizeChosen ?? false;
        applyRecipe(apply);
        setSizeChange(null);
      }
      cloudBeforePick.current = null;
      setExternalModelId(id);
    },
    [applyRecipe, connectedImageModels, localDefaultRecipe, lost, remote, setExternalModelId, steps, guidance, ownSize.width, ownSize.height],
  );
  useEffect(() => {
    if (externalModelId === null) localRecipe.current = null;
  }, [externalModelId]);
  const { computers: downloadedThere, look: lookForDownloaded } = useComputerModels();
  const computerName = (load: ComputerLoad) => connections.find((c) => c.id === load.provider_id)?.name ?? "the other computer";
  const computerLoads = useComputerLoad(externalModelId, (load: ComputerLoad, { models }: ImageConnections) => {
    const ready = load.phase === "ready" && models.find((m) => m.remote && m.provider_id === load.provider_id);
    if (load.phase === "error") toast.error(`Could not load ${load.label} on ${computerName(load)}`, { description: load.error });
    if (!ready) return;
    if (isLoadPick(load, externalModelId)) pickExternal(connectedModelId(ready), models);
    else toast.success(`${ready.label} is ready on ${ready.provider_name}`);
  });
  const loadsPick = isLoadPick(computerLoads.load, externalModelId);
  useEffect(() => {
    if (active && selectorOpen) lookForDownloaded();
  }, [active, lookForDownloaded, selectorOpen]);
  const loadKnown = computerLoads.known;
  const lostId = lost?.provider_id;
  useEffect(() => {
    if (active && lostId) lookForDownloaded();
  }, [active, lostId, lookForDownloaded]);
  useEffect(() => {
    const next = busy === null && loadKnown && !loadsPick ? replacedOnComputer(connectedImageModels, externalModelId) : null;
    if (!next) return;
    pickExternal(connectedModelId(next));
    toast.info(`${next.provider_name} now has ${next.label} loaded`, {
      description: "Steps, guidance and size were set to that model's defaults.",
    });
  }, [busy, connectedImageModels, externalModelId, loadKnown, loadsPick, pickExternal]);
  const pickGone =
    externalModelId !== null &&
    loadKnown &&
    !loadsPick &&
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
  const applyImagePresetParams = useCallback((params: ImageGenerationPresetParams, named?: boolean) => {
    restoredRecipe.current = null;
    heldLoraRecipe.current = null;
    setNegativeChoice(negativeFromStored(params));
    if (params.negativePrompt) setNegativeOpen(true);
    const chosen = named ?? handSize.current === `${params.width}x${params.height}`;
    if (named) chooseSize();
    else {
      setPageSize(
        !chosen && sameSize(params, DEFAULT_RESOLUTION) && !loadedStartSize.current
          ? { ...DEFAULT_RESOLUTION, fromLoad: false }
          : null,
      );
      sizeChosen.current = chosen;
    }
    if (named === false) storeHandSize("");
    setWidth(params.width);
    setHeight(params.height);
    setFittedLimits(null);
    const matched = matchAspect(params.width, params.height);
    setAspect(matched.key);
    setPortrait(matched.portrait);
    setSteps(params.steps);
    setGuidance(params.guidance);
    setBatchSize(params.batchSize);
    setCount(params.runs);
    return params;
  }, [chooseSize, setPageSize, storeHandSize]);
  // Until the load starts, the form's recipe is only on trial: a closed page comes back with the one before it.
  const planningPick = pickInFlight && busy !== "loading";
  const deferRecipeSave = useCallback(
    () => planningPick && !pickRecipeSuperseded.current?.(),
    [planningPick],
  );
  const negativeCapable = remote
    ? remote.supports_negative_prompt
    : !external && status?.supports_negative_prompt !== false;
  const negativeSource = negativeCapable ? (remote ?? (status?.loaded ? status : null)) : null;
  const familyNegative = negativeSource?.default_negative_prompt || "";
  const normalizeImagePresetParams = useCallback(
    (params: ImageGenerationPresetParams) => ({
      ...params,
      negativeCleared: (familyNegative && params.negativeCleared) || null,
    }),
    [familyNegative],
  );
  // Reopening in Create keeps the size from before Reference raised it.
  const keptParams = useMemo(
    () => {
      const kept = { ...imagePresetParams, width: ownSize.width, height: ownSize.height };
      const held = heldLoraRecipe.current;
      return held && loras.length > 0 ? withModelDefaults(kept, held.shown, held.model) : kept;
    },
    // A pick changes the held recipe, not always the fields.
    [imagePresetParams, loras, ownSize.width, ownSize.height, pendingModelDefaults],
  );
  const imagePresets = useMediaGenerationPresets({
    deferRecipeSave,
    kind: "image",
    defaultParams: imageDefaultRecipe,
    currentParams: imagePresetParams,
    keptParams,
    applyParams: applyImagePresetParams,
    normalizeParams: normalizeImagePresetParams,
  });
  useEffect(() => {
    if (!imagePresets.hydrated || deferRecipeSave()) return;
    storeHandSize(sizeChosen.current ? `${ownSize.width}x${ownSize.height}` : "");
  }, [deferRecipeSave, imagePresets.hydrated, ownSize.height, ownSize.width, sizeChange, storeHandSize]);
  const claimImageRecipe = imagePresets.claimRecipe;
  const formSettings = useRef(UNTOUCHED_SETTINGS);
  useLayoutEffect(() => {
    formSettings.current = { steps, guidance, width, height };
  }, [steps, guidance, width, height]);
  const namedPreset = useRef(false);
  useEffect(() => {
    namedPreset.current = imagePresets.activePreset !== DEFAULT_PRESET_NAME;
  }, [imagePresets.activePreset]);
  const imageFormClaimId = imagePresets.formClaimId;
  const applyImageModelDefaults = useCallback(
    (
      repoId: string,
      effectiveFamilyOverride = familyOverride,
      forceLoad = false,
      ggufFilename: string | null = null,
      modelFile = ggufFilename,
    ) => {
      if (modelSelectionAction === "download" && !forceLoad) return;
      const revert = quantRevert.current;
      const repick = revert?.releaseRecipeClaim !== undefined;
      if (revert && !revert.releaseRecipeClaim) {
        const claim = claimImageRecipe();
        revert.held = heldLoraRecipe.current;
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
      setPendingModelDefaults({ ...defaultsFor(recipeKey), model });
      if (pickKeepsRestored(restoredRecipe.current, repick, repoId, ggufFilename)) {
        pickRecipeSuperseded.current = () => true;
        pickDefaults.current = null;
        pickAwaitsSize.current = false;
        heldLoraRecipe.current = null;
        return;
      }
      // Saved settings are the user's own: no loaded file corrects them.
      pickDefaults.current = saved ? null : recommended;
      pickAwaitsSize.current = true;
      // A form still at the loaded model's start size is not a user choice.
      if (!sizeChosen.current && loadedStartSize.current && sameSize(formSize.current, loadedStartSize.current)) {
        pageSize.current = { ...formSize.current, fromLoad: true };
      }
      const applied = pickRecipe(recommended, lorasRef.current, sortedLorasRef.current);
      heldLoraRecipe.current = { shown: applied, model: recommended };
      setSteps(applied.steps);
      setGuidance(applied.guidance);
      // Only settings saved for this model replace a size chosen by hand.
      const keepsSize = sizeChosen.current && !(saved?.width && saved.height);
      const page = pageSize.current;
      const lastModelsSize = page && !page.fromLoad && !sameSize(page, DEFAULT_RESOLUTION);
      const nativeSize = keepsSize
        ? null
        : published?.width && published.height
          ? { width: published.width, height: published.height }
          : (defaultSizeFor(recipeKey) ?? (lastModelsSize ? DEFAULT_RESOLUTION : null));
      if (nativeSize) {
        // Re-picks share one rollback to the size before the first pick.
        const beforeSize = revert?.canvas ?? {
          ...formSize.current,
          page: pageSize.current,
          chosen: sizeChosen.current,
        };
        if (saved?.width && saved.height) {
          // Its load keeps this size, but the next model does not inherit it.
          chooseSize();
          sizeChosen.current = false;
          pageSize.current = { ...nativeSize, fromLoad: false };
          pickAwaitsSize.current = false;
        } else setPageSize({ ...nativeSize, fromLoad: false });
        if (revert) revert.canvas = { ...beforeSize, applied: nativeSize };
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
      const { change } = formSize.current;
      const after = { ...before, ...applied, ...nativeSize };
      if (sameSettings(before, after) || sameSettings(before, UNTOUCHED_SETTINGS)) return;
      announceModelSettings("image", model, after, () => {
        claimImageRecipe().commit();
        pickDefaults.current = null;
        heldLoraRecipe.current = null;
        chooseSize();
        applyRecipe(before);
        setSizeChange(change);
      });
    },
    [applyRecipe, claimImageRecipe, chooseSize, familyOverride, imageFormClaimId, modelSelectionAction, setPageSize],
  );

  const [loadToast] = useState(() =>
    createMediaLoadToast<DiffusionLoadProgress>({
      toastOptions: loadToastArgs,
      onClosedChange: setClosedLoad,
    }),
  );
  const dismissLoadToast = loadToast.dismiss;
  const pickToast = useDiffusionPickToast();

  const cancelSeq = useRef(0);
  // The compensating unload has no identity, so it must not fire once a newer load owns the page.
  const loadSeq = useRef(0);
  // Settles only after handleLoad finishes: begin_load refuses a second load while one is live.
  const pendingStart = useRef<Promise<unknown> | null>(null);
  const pendingUnload = useRef<Promise<boolean> | null>(null);

  // Set when the compensating unload failed, so the cancelled load is STILL running.
  const loadTrackingRestored = useRef(false);

  const dropResidentState = useCallback(() => {
    pendingConsent.current?.abort();
    pickGuard.cancel();
    pickToast.dismissAll();
    // Clearing the poll timer does not stop requests awaiting a response.
    cancelSeq.current += 1;
    pendingDeploy.current = null;
    if (pollTimer.current) clearTimeout(pollTimer.current);
    pollTimer.current = null;
    dismissLoadToast();
    lastLoadSig.current = null;
    lastLoad.current = null;
    clearPendingImageLoad();
    setCanReapply(false);
    // Stopping the poll skips its revert branch, so revert here.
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

  const loraCapable = Boolean(!external && status?.loaded && status?.supports_lora);
  const loraOffNote = external ? null : loraUnavailableNote(status);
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
    if (prev != null && prev !== fam) setLoras([]);
    prevLoraFamilyRef.current = fam;
    const deploy = pendingDeploy.current;
    if (deploy) {
      pendingDeploy.current = null;
      // An adapter runs on every family it was published for (Klein Base trains, Klein deploys).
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

  // torchao int8/fp8 builds take adapters only at load, so drop the selection rather than 400.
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

  const controlnetSupported = Boolean(status?.loaded && status?.supports_controlnet);
  const controlnetCapable = !external && controlnetSupported;
  const controlnetNote = controlnetFitNote(controlnetId, status);
  // What Create sends as a ControlNet run (strength 0 runs plain text-to-image): its SDXL pipeline has no CFG rescale.
  // An empty list may still be loading, so it counts as offered.
  const controlnetOffered = useCallback(
    (id: string) =>
      id !== "" && (availableControlNets.length === 0 || availableControlNets.some((c) => c.id === id)),
    [availableControlNets],
  );
  const controlnetRuns = useCallback(
    (form: Pick<GenerateForm, "workflow" | "controlnetId" | "controlImage" | "controlStrength">) =>
      controlnetCapable && controlnetOffered(form.controlnetId) && Boolean(form.controlImage) && form.workflow === "create" && form.controlStrength > 0,
    [controlnetCapable, controlnetOffered],
  );
  const controlnetEngaged = controlnetRuns({ workflow, controlnetId, controlImage, controlStrength });
  const onlyMaskedSupported = (remote ?? (external ? null : status))?.supports_inpaint_only_masked === true;
  const guidanceFixed = remote
    ? !remote.supports_guidance
    : !external && status?.loaded === true && status.supports_guidance === false;
  const maxSteps = remote
    ? maxStepsFor(remote.family)
    : !external && !pickInFlight && status?.loaded === true
      ? maxStepsFor(status.family)
      : null;
  // Never written back to the form: during a pick it already holds the next model's steps.
  const effectiveSteps = maxSteps === null ? steps : Math.min(steps, maxSteps);
  const effectiveGuidance = guidanceFixed
    ? ((remote ? remote.defaults : status?.generation_defaults)?.guidance ?? DEFAULT_GEN.guidance)
    : guidance;
  const fastCfgShown = fastCfgAvailable(status, effectiveGuidance, Boolean(external));
  const cfgIntervalSupported = !external && status?.loaded === true && status.supports_cfg_interval === true;
  const negativeMinGuidance = remote
    ? remote.negative_prompt_min_guidance
    : status?.loaded && status.negative_prompt_min_guidance !== undefined
      ? status.negative_prompt_min_guidance
      : 0;
  const hiresCapability = !external && status?.loaded ? (status.hires ?? null) : null;
  const upscaleModels = !external && status?.loaded ? status.upscale_models : undefined;
  const livePreviewUnavailable =
    !external && status?.loaded === true && status.supports_live_preview === false;
  const samplerOptions = (!external && status?.loaded ? status.samplers : null) ?? NO_SAMPLERS;
  const sdCaps = (!external && status?.loaded ? status.sd_controls : null) ?? null;
  // Keyed by checkpoint, since community SDXL files all share the SDXL base repo.
  const residentKey = status?.loaded ? `${status.repo_id}|${status.gguf_filename}|${status.model_kind}` : "";
  useEffect(() => {
    const from = restoredFrom.current;
    if (!residentKey || !from) return;
    if (from.model_kind !== "connection" && recipeModelToReload(from, status, ggufQuantLabel) === null) return;
    restoredFrom.current = null;
    setRestoredSampler(null);
    showFastCfg(null);
    setFastCfgEnd(null);
    showSnapback(null);
    setDetailerOptionsState(readDetailerOptions());
    // eslint-disable-next-line react-hooks/exhaustive-deps -- residentKey stands for the status
  }, [residentKey]);
  const samplerModelKey = status?.loaded ? samplerKeyOf(status) : "";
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
  const negativeEngagedFor = useCallback(
    (cfg: number, form: Pick<GenerateForm, "workflow" | "hires" | "detailerOn" | "detailerOptions">) =>
      negativeCapable &&
      (negativeMinGuidance === null ||
        cfg > negativeMinGuidance ||
        hiresEngagesNegative(form.hires, hiresCapability, form.workflow, negativeMinGuidance) ||
        detailerEngagesNegative(form.detailerOn, detailerReady, form.detailerOptions, negativeMinGuidance)),
    [negativeCapable, negativeMinGuidance, hiresCapability, detailerReady],
  );
  const negativeTool = hiresRequest(hires, hiresCapability, workflow)
    ? "hires"
    : controlnetEngaged
      ? "controlnet"
      : (WORKFLOW_TABS.find((tab) => tab.id === workflow)?.requires ?? "txt2img");
  const toolNegative = negativeSource?.default_negative_prompt_workflows?.includes(negativeTool) ? familyNegative : "";
  const modelNegative = negativeEngagedFor(effectiveGuidance, { workflow, hires, detailerOn, detailerOptions })
    ? toolNegative
    : "";
  const insertEmbedding = useCallback((trigger: string, target: "prompt" | "negative") => {
    if (target === "negative") setNegativeChoice((c) => withEmbeddingTrigger(shownNegative(c, toolNegative), trigger));
    else setPrompt((p) => withEmbeddingTrigger(p, trigger));
  }, [toolNegative, setPrompt]);
  const upsamplerCapability = promptUpsamplerCapability(status, Boolean(external));
  const enhanceFamilyKey = upsamplerCapability.supported ? (status?.family ?? "") : "";
  // Switching to a model or connection without an upsampler must also consume the override.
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
    if (availableControlNets.length > 0 && !controlTypeOptions.includes(controlType)) {
      setControlType(
        controlTypeOptions.includes("passthrough") ? "passthrough" : controlTypeOptions[0],
      );
    }
  }, [availableControlNets.length, controlTypeOptions, controlType]);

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
      setOlderVersion(galleryCache.images.some(({ id }) => id === image.id) ? null : image);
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
  const arriving = usePressWhileArriving<{ form: GenerateForm; toQueue: boolean }>("Your image is made");
  const { drop: dropArriving, pressed, press, forget: dropPress } = arriving;
  const pictureComing = arriving.busy;
  useEffect(() => {
    if (!controlnetSupported) dropArriving("control");
  }, [controlnetSupported, dropArriving]);
  // An added picture lands after the one added before it and after the newest picture to work on.
  const addedLanding = useRef<Promise<unknown>>(Promise.resolve());
  const sourceLanding = useRef<Promise<unknown>>(Promise.resolve());
  /** The place in the settings panel of each additional picture that was read there. */
  const referencePlaces = useRef(new Map<string, number>());
  const livePreviewShown = busy === "generating" && livePreview && hasPreview;
  const stagePreviewShown = livePreviewShown && !pickedDuringRun;
  const setViewing = useCreateView((s) => s.setViewing);
  const startRun = useCreateView((s) => s.startRun);
  const fullWidth = useCreateView((s) => s.fullWidth);
  const railPane = useToolRailPane(fullWidth);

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
      galleryCache.srcById.set(image.id, url, bytes);
      const evicted = galleryCache.srcById.prune(
        new Set([image.id, galleryCache.selectedId ?? ""]),
      );
      setSrcById((prev) => {
        const next = { ...prev, [image.id]: url };
        for (const id of evicted) delete next[id];
        return next;
      });
    } catch {
      setSrcErrors((prev) => ({ ...prev, [image.id]: true }));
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
      galleryCache.thumbById.set(image.id, url, bytes);
      const evicted = galleryCache.thumbById.prune(
        new Set([image.id, galleryCache.selectedId ?? ""]),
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

  const loadGallery = useCallback(async () => {
    try {
      // Fenced because a pre-pin snapshot could undo a tile action made during the load.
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
    } catch {
      // Best-effort: a failed gallery load should not block the page.
    }
  }, []);

  useEffect(() => {
    if (!selected) return;
    void ensureSrc(selected);
    void ensureThumb(selected);
  }, [selected, ensureSrc, ensureThumb]);

  const pendingGallery = useRef<ReturnType<typeof createGalleryIdleRefresh<GalleryImage>> | null>(null);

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
        // Shelved from the wall while a run is out: its late reply must not bring it back.
        const listed = new Set(collected.map((image) => image.id));
        for (const image of galleryCache.images) if (!listed.has(image.id)) pendingGallery.current?.remove(image.id, image);
        for (const id of listed) pendingGallery.current?.restore(id);
        galleryCache.images = collected;
        galleryCache.hasMore = more;
        setImages(collected);
        setHasMore(more);
        return true;
      }
      return false;
    },
    [],
  );

  const refreshLoadedGallery = useCallback((select?: string) => {
    const ticket = (refreshSeq.current += 1);
    // Bumped FIRST so in-flight reads are discarded.
    stripEpoch.current += 1;
    void (async () => {
      for (let attempt = 0; attempt < PAGE_MAX_ATTEMPTS && refreshSeq.current === ticket; attempt += 1) {
        const epoch = stripEpoch.current;
        const fresh = () => stripEpoch.current === epoch && refreshSeq.current === ticket;
        if (await resyncWindow(galleryCache.images.length, fresh)) {
          const loaded = galleryCache.images.find((image) => image.id === select);
          if (select && loaded && !pickedDuringRunRef.current) {
            setSelectedId(select);
            setUploadOnStage(false);
            uploadAside.current = false;
            sources.finished(loaded.id, recipeWorkflowTab(loaded.workflow), useImageWorkflowStore.getState().workflow);
          }
          return;
        }
      }
    })().catch(() => void loadGallery());
  }, [loadGallery, resyncWindow, sources]);

  const showFinished = useCallback(
    (first?: string) => {
      refreshLoadedGallery(first);
      void useLibraryStore.getState().refresh();
    },
    [refreshLoadedGallery],
  );
  // This page stays mounted across routes, so an archive restore needs a resync.
  useEffect(() => subscribeGalleryChanged("images", refreshLoadedGallery), [refreshLoadedGallery]);

  useGalleryImageDropSource(
    useCallback((id: string) => fetchGalleryBlob(`/api/inference/images/gallery/${id}/file`), []),
  );

  // Counts source changes, so inputs still being read back never land on a source picked meanwhile.
  const sourceEpoch = useRef(0);
  const [paintRound, setPaintRound] = useState(0);
  const showInit = useCallback((source: ToolSource | null) => {
    sourceEpoch.current += 1;
    setInput(source);
    const dataUrl = source?.image ?? null;
    setUploadOnStage(Boolean(source && (!source.galleryId || source.viewerEdit)));
    uploadAside.current = false;
    setMaskImage(null);
    for (const paint of [inpaintPaint, editPaint]) {
      const { now, left } = paintForSource(paint.current, leftPaint.current.get(paint) ?? null, dataUrl);
      paint.current = now;
      leftPaint.current.set(paint, left);
    }
    setPaintRound((n) => n + 1);
    setStageView("paint");
  }, []);
  const changeInit = useCallback(
    (dataUrl: string | null, galleryId: string | undefined, picked: boolean, viewerEdit?: ToolSource["viewerEdit"]) => {
      const { workflow: tool } = useImageWorkflowStore.getState();
      const source = dataUrl ? { image: dataUrl, galleryId: galleryId ?? null, viewerEdit } : null;
      sources.put(tool, source, picked);
      showInit(source);
    },
    [showInit, sources],
  );
  const handleInitChange = useCallback(
    (dataUrl: string | null, galleryId?: string) => changeInit(dataUrl, galleryId, true),
    [changeInit],
  );
  const restoreInputs = useCallback(
    async (image: GalleryImage, slots: NonNullable<ReturnType<typeof restorableSlots>>, detail?: { description: string }) => {
      const epoch = sourceEpoch.current;
      const layer = image.localized_edit;
      try {
        const kept = await readImageSources(image.id, slots);
        if (epoch !== sourceEpoch.current) return;
        const notes = image.sources?.viewer_marked && kept.marks
          ? { marked: kept.marks, instruction: image.enhanced_prompt ?? image.prompt, title: image.prompt }
          : undefined;
        flushSync(() => {
          changeInit(kept.init, image.sources?.init?.id, true, notes);
          if (kept.references.length > 0) setReferenceImages(kept.references);
        });
        const paint = notes ? null : kept.mask ?? kept.marks;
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
    [changeInit],
  );

  const restoreSettings = useCallback((made: GalleryImage, exactCaption = false, via: "restore" | "import" | "vary" = "restore"): boolean => {
    const image = via === "vary" ? made : fullRecipeOf(made);
    if (madeByHand(image)) {
      toast.info("This picture was changed by hand", { description: "There are no settings that would make it again." });
      return false;
    }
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
    restoredRecipe.current = null;
    if (pickRecipeSuperseded.current) pickRecipeSuperseded.current = () => true;
    if (comesHome) {
      setExternalModelId(null);
      setSupported(localTabs);
    }
    restoredRecipe.current = null;
    heldLoraRecipe.current = null;
    // Newer than a pick still loading, whose defaults and rollback must not land on it.
    if (pickRecipeSuperseded.current) pickRecipeSuperseded.current = () => true;
    const viaConnection = isCloudRun(image);
    if (!viaConnection) localRecipe.current = null;
    // Negative prompt only applies when guidance>0 (the base pass's, or Hires CFG's for the refine pass); do not
    // restore a hidden value.
    const restoredNegative =
      image.guidance > 0 || hiresRecordUsedNegative(image)
        ? negativeFromRecord(image.negative_prompt, image.guidance > 1 || hiresRecordUsedNegative(image))
        : null;
    setNegativeChoice(restoredNegative);
    if (restoredNegative) setNegativeOpen(true);
    if (!viaConnection) {
      setSteps(image.steps);
      setGuidance(image.guidance);
    }
    const restoredChoice = {
      sampler: image.sampler ?? DEFAULT_SAMPLER,
      scheduleType: image.schedule_type ?? AUTOMATIC_SCHEDULE,
    };
    // Another model's picture must not change the sampler the loaded model keeps.
    if (samplerOptions.length > 0 && recipeModelToReload(image, status, ggufQuantLabel) === null) changeSamplerChoice(restoredChoice);
    else setRestoredSampler(restoredChoice);
    setSdChoice(sdControlsFromRecipe(image));
    // Restore the base batch seed, or a batched replay advances the derived seed again.
    if (!viaConnection) setSeed(String(image.batch_seed ?? image.seed));
    restoredFrom.current = image;
    if (via === "restore" && image.model_kind !== "connection") {
      // MLX picks its own precision; an explicit one would load without MLX.
      const mlx = image.engine === "mlx";
      showPrecisionOf(image, {
        transformerQuant: mlx ? null : clipPrecisionSelection(image.transformer_quant, image.model_kind),
        textEncoderQuant: mlx ? null : clipTextEncoderPrecisionSelection(image.text_encoder_quant, image.model_kind),
      });
    }
    const limits = connection
      ? sizeLimitsFrom(connectedConditioning(connection))
      : comesHome
        ? sizeLimitsFrom(loadedConditioning)
        : sizeLimits;
    const shown = recipeForm(image, limits, status?.hires);
    const { base, size: restored, overLimit } = shown;
    setHires(shown.hires);
    setUpscaleModel(image.upscale_model ?? null);
    chooseSize();
    setWidth(restored.width);
    setHeight(restored.height);
    if (via !== "vary") setBatchSize(image.batch_size ?? 1);
    setShiftValue(shiftFromRecipe(image));
    const restoredFastCfgEnd = fastCfgEndFromRecipe(image);
    showFastCfg(restoredFastCfgEnd !== null);
    setFastCfgEnd(restoredFastCfgEnd);
    const m = matchAspect(restored.width, restored.height);
    setAspect(m.key);
    setPortrait(m.portrait);
    setLoras(lorasFromRecipe(image.loras));
    if (typeof image.strength === "number") {
      if (image.workflow === "upscale") setUpscaleStrength(image.strength);
      else if (image.workflow === "inpaint") setInpaintStrength(image.strength);
      else if (image.workflow !== "outpaint") setStrength(image.strength);
    }
    const canvas = reopened === "extend" ? extendCanvasOf(image.extend_canvas) : undefined;
    if (canvas) {
      const { percent, ...sides } = canvas;
      setExtendPct(percent);
      setExtendSides(sides);
    }
    if (typeof image.upscale === "number") setUpscaleFactor(image.upscale);
    const detail = restoredDetailer(image);
    setDetailerOn(detail.enabled);
    if (detail.enabled) setDetailerOptionsState({ ...readDetailerOptions(), ...detail.options });
    const maskOptions = restoredInpaintMaskOptions(image);
    if (maskOptions.maskBlur !== undefined) setMaskBlur(maskOptions.maskBlur);
    if (maskOptions.onlyMasked !== undefined) setInpaintOnlyMasked(maskOptions.onlyMasked);
    if (maskOptions.padding !== undefined) setInpaintPadding(maskOptions.padding);
    showComposer();
    setWorkflow(reopened);
    const enhanceRestore = enhanceRestoreFor(image, exactCaption);
    if (enhanceRestore.enhance !== null) setEnhanceOverride(enhanceRestore.enhance);
    dropArriving();
    sourceLanding.current = Promise.resolve();
    if (reopened === "create") {
      sourceEpoch.current += 1;
      if (via !== "vary") setDraftFirst(Boolean(image.draft));
    } else {
      handleInitChange(null);
      setReferenceImages(Array.from({ length: image.reference_image_count ?? 0 }, () => ""));
      setLocalizedMode(reopened === "edit" ? (image.localized_edit ?? null) : null);
      setLocalizedLayer(null);
      setLocalizedColors([]);
    }
    if (typeof image.reference_resolution === "number") {
      setReferenceResolution(image.reference_resolution);
      setChosenDetail(null);
    }
    // The recorded size is the picture's own, so opening Reference must not raise it.
    const connectedId = connection ? connectedModelId(connection) : external && !comesHome ? externalModelId : null;
    setSizeChange((cur) => ({ key: reopened === "reference" ? (openModelKey(connectedId, status) ?? "") : (cur?.key ?? null) }));
    if (reopened === "edit") showSnapback(typeof image.snapback === "boolean");
    if (shown.editSizing) setEditSizing(shown.editSizing);
    const control = controlnetFromRecipe(image.controlnet);
    setControlnetId(control?.id ?? "");
    if (control) {
      setControlType(control.type);
      setControlStrength(control.strength);
    }
    setControlImage(null);
    const rescaled = overLimit
      ? { description: `${base.width} × ${base.height} is over this model's limit, so the output matches Image 1.` }
      : reopened === "extend" && !canvas
        ? { description: "This image did not record Sides and Expand by. Check both." }
      // Inpaint and Extend take their size from the picture.
      : reopened !== "extend" && reopened !== "inpaint" && shown.editSizing !== "source" && (restored.width !== base.width || restored.height !== base.height)
        ? { description: `Size scaled to ${restored.width} × ${restored.height} to fit the ${MIN_DIM}-${limits.maxSide} range.` }
        : undefined;
    const conditioned =
      restoreInputsNote(image) ?? CONDITIONED_WORKFLOW_INPUTS[image.workflow ?? ""];
    if (via === "vary") {
      takePrompt(reopened, enhanceRestore.prompt);
      return true;
    }
    if (via === "import" && image.model_kind === "connection" && !connection) {
      toast.warning("The original connection is unavailable. Check where the image will run.");
    }
    // An imported file names images kept on the computer that made it, so only the gallery's own can be read back.
    const slots = via === "restore" ? restorableSlots(image) : null;
    if (slots) {
      sourceLanding.current = restoreInputs(image, slots, rescaled);
    } else if (conditioned) {
      toast.success(`Settings restored. Add ${conditioned} again to reproduce this image.`, rescaled);
    } else {
      toast.success("Settings restored to inputs", rescaled);
    }
    // sd.cpp cannot disable (word:1.2) weighting per request, so literal prompts can't be replayed.
    const literal =
      via === "restore"
        ? literalPromptNotApplied(image, engineWeightsPrompt(status), sdCaps)
        : null;
    const notApplied = [
      ...(literal ? [literal] : []),
      ...(via === "restore" && status?.loaded ? sdControlsNotRestored(image, sdCaps) : []),
      ...(via === "restore" ? detailerNotApplied(detail.enabled, detailerReady) : []),
      ...(via === "restore" ? fastCfgNotApplied(image.cfg_interval_end, cfgIntervalSupported) : []),
    ];
    if (notApplied.length > 0) {
      toast.warning("Some settings in this image were not applied", {
        description: notAppliedNote(notApplied),
      });
    }
    const reloadModel = via === "restore" ? recipeModelToReload(image, status, ggufQuantLabel) : null;
    if (reloadModel) {
      restoredRecipe.current = { recipe: image, step: "waiting", shown };
      toast.info(`This image was made with ${reloadModel}`, { description: recipeModelReloadNote(image, "image") });
    }
    // After the settings notices, so Undo stays on top. An import adds its own notices first.
    if (via === "restore") takePrompt(reopened, enhanceRestore.prompt);
    return true;
  }, [connectedImageModels, dropArriving, external, externalModelId, handleInitChange, restoreInputs, setDraftFirst, showSnapback, setSupported, setExternalModelId, loadedConditioning, changeSamplerChoice, chooseSize, samplerOptions.length, sdCaps, setEnhanceOverride, takePrompt, setShiftValue, showFastCfg, setWorkflow, sizeLimits, status, supported, detailerReady, cfgIntervalSupported, showPrecisionOf]);

  // Like dropping an image on ComfyUI: Unsloth's recipe first, else AUTOMATIC1111 / ComfyUI metadata.
  const importFileRef = useRef<HTMLInputElement>(null);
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
  const importSeq = useRef(0);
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
      const { settings, missed: notInFile } = completeImport(
        recipe,
        recipeSettings(merged, { width, height, steps, guidance }),
        (tool) => isWorkflowEnabled(tool, supported),
        latestPrompts.current[useImageWorkflowStore.getState().workflow],
        (tool) => latestPrompts.current[recipeWorkflowTab(tool)],
      );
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
      if (settings.seed === null && !isCloudRun(settings)) setSeed("");
      // The backend refuses an inapplicable variation seed, so it must not stay armed.
      if (!variationApplies(merged, sdCaps))
        setSdChoice((c) => ({ ...c, variationSeed: "", variationStrength: 0 }));
      const loaded = status?.display_repo_id ?? status?.repo_id ?? null;
      const quant = typeof recipe.gguf_filename === "string" ? recipe.gguf_filename : null;
      const localModel = settings.model_kind !== "connection" && settings.model;
      if (localModel && localModel !== loaded) {
        toast(`Made with ${settings.model}${quant ? ` (${quant})` : ""}`, {
          description: "Load that model, then load settings from this image again to reproduce it.",
        });
      } else if (localModel && status?.loaded) {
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
      notApplied.unshift(...notInFile);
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
          description: notAppliedNote(notApplied, newerRecipeSchema(recipe)),
        });
      }
      // When no prompt could be read, completeImport kept the user's unsent text.
      takePrompt(recipeWorkflowTab(settings.workflow), settings.prompt, settings.prompt === recipe.prompt);
      return true;
    },
    [restoreSettings, width, height, supported, steps, takePrompt, guidance, status, samplerOptions, availableLoras, loraCapable, loraCatalogFamily, sdCaps, embeddingsEnabled, shiftControl, cfgIntervalSupported, detailerReady],
  );
  const importSettingsFromFile = useCallback(
    async (file: File | Uint8Array) => {
      let recipe = null;
      try {
        const bytes = file instanceof Uint8Array ? file : new Uint8Array(await file.arrayBuffer());
        recipe = importedRecipe(readEmbeddedRecipe(bytes), external ? null : status?.family);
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
    [applyImportedRecipe, external, status?.family],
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
  // Tauri delivers OS drops as paths and suppresses the DOM drop event.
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
        const bytes = Uint8Array.from(atob(file.base64), (c) => c.charCodeAt(0));
        const name = path.split(/[\\/]/).pop() ?? "picture.png";
        const type = `image/${/jpe?g$/i.test(name) ? "jpeg" : (name.split(".").pop()?.toLowerCase() ?? "png")}`;
        if (!takeDrop.current(new File([bytes], name, { type }), false)) await importSettingsFromFile(bytes);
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
  const takeDrop = useRef<(file: File, onComposer: boolean) => boolean>(() => false);
  const onImportDrop = useCallback(
    (event: DragEvent<HTMLDivElement>) => {
      if (!event.dataTransfer.types.includes("Files")) return;
      // Claimed even for unreadable files, or the browser navigates away to them.
      event.preventDefault();
      const file = Array.from(event.dataTransfer.files).find((f) => f.type.startsWith("image/"));
      if (file) {
        const onComposer = (event.target as Element).closest('[data-testid="images-composer"]') !== null;
        if (!takeDrop.current(file, onComposer)) void importSettingsFromFile(file);
      } else {
        toast.error("Drop a PNG, JPEG or WebP image to load its settings");
      }
    },
    [importSettingsFromFile],
  );

  const applyDimensions = (nextWidth: number, nextHeight: number) => {
    chooseSize();
    const matched = matchAspect(nextWidth, nextHeight);
    setWidth(nextWidth);
    setHeight(nextHeight);
    setAspect(matched.key);
    setPortrait(matched.portrait);
  };
  const flipDimensions = () => {
    chooseSize();
    setWidth(height);
    setHeight(width);
    setPortrait((p) => !p);
  };

  const pageActive = useRef(active);
  pageActive.current = active;
  // Only the newest status ticket may write: an older read can answer after an eject.
  const statusTicket = useRef(0);
  const keepRestoredOn = useCallback((loaded: DiffusionStatus) => {
    const restored = restoredRecipe.current;
    if (!restored || !restoredModelLanded(restored, loaded, ggufQuantLabel)) return;
    restoredRecipe.current = null;
    // Also when another window or device loaded it.
    seededModel.current.restored = loaded.model_ref;
    const { recipe, shown } = restored;
    // Its LoRAs are this family's, so the family change must not drop them.
    prevLoraFamilyRef.current = loaded.family ?? null;
    setShiftState((cur) => ({ ...cur, key: samplerKeyOf(loaded) }));
    if (promptUpsamplerCapability(loaded).supported) {
      setEnhanceOverrideState((cur) => cur && { ...cur, family: loaded.family ?? "" });
    }
    setKeepReferenceDetail(typeof recipe.reference_resolution === "number");
    if (recipeWorkflowTab(recipe.workflow) === "reference") setSizeChange({ key: buildKeyOf(loaded) ?? "" });
    const own = recipeForm(recipe, sizeLimitsFrom(loaded.conditioning), loaded.hires);
    setHires((cur) => (cur === shown.hires ? own.hires : cur));
    setEditSizing((cur) => (own.editSizing && cur === shown.editSizing ? own.editSizing : cur));
    if ([shown.size, fitSize(shown.size.width, shown.size.height)].some((size) => sameSize(size, formSize.current))) {
      setWidth(own.size.width);
      setHeight(own.size.height);
      const matched = matchAspect(own.size.width, own.size.height);
      setAspect(matched.key);
      setPortrait(matched.portrait);
    }
  }, []);
  const setStatusIfNewest = useCallback(
    (ticket: number, next: DiffusionStatus) => {
      if (ticket !== statusTicket.current) return;
      keepRestoredOn(next);
      setStatus(next);
      // Any accepted status, not only the poll's ready branch: a load that finished while the page was closed.
      setEngineChoices((all) => rememberLoadedEngine(all, next));
    },
    [keepRestoredOn],
  );

  const refreshStatus = useCallback(async function read(): Promise<void> {
    // A read during teardown can still see the resident and supersede the unload response.
    if (pendingUnload.current) await pendingUnload.current;
    const ticket = ++statusTicket.current;
    try {
      setStatusIfNewest(ticket, ownDiffusionStatus(await getDiffusionStatus()));
    } catch {
      // No error toast. Asked again until answered: Studio may be restarting, and then no model is loaded.
      setTimeout(() => {
        if (isMounted.current && pageActive.current && ticket === statusTicket.current) void read();
      }, STATUS_RETRY_MS);
    }
  }, [setStatusIfNewest]);

  useOnReturn(active && pageMode !== "train" && busy === null, refreshStatus);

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

  useEffect(
    () =>
      subscribeModelEjected("image", () => {
        dropResidentState();
        // The eject cancelled a replacement load, so clear "loading" once the start settles, or the page locks.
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
        showSlowerNotice("Pictures take longer on this computer", loaded);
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
        const started = lastLoad.current;
        const finished = finishedLoadTarget(started, loaded);
        lastLoad.current = finished ? retiredSnapshotAsLoaded(finished, loaded) : finished;
        if (lastLoad.current) rememberFinishedLoad(lastLoad.current, loaded, finished !== started);
        setBusy(null);
        // Without the family recipe, a fallback pick can run SDXL at 9 steps, CFG 0.
        const picked = pickDefaults.current ?? DEFAULT_GEN;
        const loadedRecipe = loadedRecipeFor(
          pickDefaults.current,
          residentDefaultsKey(
            loaded.repo_id ?? "",
            loaded.base_repo,
            loaded.resolved?.family_override,
            loaded.gguf_filename,
          ),
          loaded.generation_defaults,
          loaded.generation_defaults_from_header,
        );
        pickDefaults.current = null;
        if (restoredRecipe.current?.step === "passed") restoredRecipe.current = null;
        const held = heldLoraRecipe.current;
        const lastFamily = prevLoraFamilyRef.current;
        const keepsLoras =
          loaded.supports_lora && (lastFamily == null || lastFamily === loaded.family);
        if (held && !pickRecipeSuperseded.current?.()) {
          const model = loadedRecipe ? withModelDefaults(held.model, picked, loadedRecipe) : held.model;
          const own = recipeForLoras({ shown: held.shown, model }, keepsLoras ? lorasRef.current : [], sortedLorasRef.current);
          heldLoraRecipe.current = { shown: own, model, off: !loaded.supports_lora };
          setSteps((cur) => (cur === held.shown.steps ? own.steps : cur));
          setGuidance((cur) => (cur === held.shown.guidance ? own.guidance : cur));
          const waiting = pendingRecalledGeneration.current?.form;
          if (waiting) waiting.atPress = withModelDefaults(waiting.atPress, held.shown, own);
        }
        const awaitsSize = pickAwaitsSize.current;
        pickAwaitsSize.current = false;
        if (awaitsSize && !namedPreset.current && !pickRecipeSuperseded.current?.()) {
          const start = startSizeAfterPick(
            formSize.current,
            pageSize.current,
            loaded.default_size,
            resolutionFor(loaded.base_repo ?? loaded.repo_id ?? "", {
              modelKind: loaded.model_kind,
              transformerQuant: loaded.transformer_quant,
              transformerQuantSource: loaded.resolved?.transformer_quant?.source,
            }),
          );
          if (start) {
            setPageSize(start);
            setWidth(start.width);
            setHeight(start.height);
            const matched = matchAspect(start.width, start.height);
            setAspect(matched.key);
            setPortrait(matched.portrait);
            toast.info(`Picture size set to ${start.width}x${start.height}`, {
              description: start.fromLoad
                ? "This model runs on the processor here, so it starts small: 1024x1024 takes more than three times as long. You can choose a larger size at any time."
                : "This is the usual size for this model.",
            });
          }
        }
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
        // A worker failing before publishing leaves the Engine seed unmoved, so Reapply would replay the failed pick.
        setEngineSeed("");
        // A failed load may have freed the previous model, so resync before reseeding the selects.
        void refreshStatus().finally(() => setFailedLoadReseed((n) => n + 1));
        return;
      }
      if (p.phase === null) {
        clearPendingImageLoad();
        pendingRecalledGeneration.current = null;
        pendingEvicted.current = [];
        // No load in flight and nothing loaded means cancelled or evicted.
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
      const sig = `${p.phase}:${p.waiting_for_hub ?? false}:${p.bytes_downloaded}:${p.bytes_total}`;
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

  // refreshStatus cannot restore tracking: a first load is not yet resident.
  const restoreLoadTracking = useCallback(() => {
    loadTrackingRestored.current = true;
    setBusy("loading");
    lastLoadSig.current = null;
    loadToast.open(IDLE_PROGRESS);
    void pollLoadProgress();
  }, [pollLoadProgress, loadToast]);

  const arrivingWatch = useRef(0);
  const watchArriving = useCallback(() => {
    const turn = (arrivingWatch.current += 1);
    void watchArrivingImages(
      () => notifyGalleryChanged("images"),
      () => isMounted.current && arrivingWatch.current === turn,
    );
  }, []);

  // generate-progress has no terminal record, so refresh the gallery on completion.
  const resumeGeneratePoll = useCallback(() => {
    if (genPollTimer.current) clearInterval(genPollTimer.current);
    if (genVisibilityListener.current)
      document.removeEventListener("visibilitychange", genVisibilityListener.current);
    let pollInFlight = false;
    const watchFinished = createFinishedImageWatch(() => showFinished());
    const pollGenerateOnce = async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        const followed = connectionRun.current?.sequence;
        const p = await getGenerateProgress(followed);
        if (isMounted.current) watchFinished(p.finished);
        const over = !p.active || (followed !== undefined && p.run !== followed);
        if (!over) connectionRun.current = p.target ? { sequence: p.run ?? undefined } : null;
        if (over) {
          if (followed) forgetConnectionRun(followed);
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
  }, [setGenStep, refreshLoadedGallery, refreshStatus]);

  const imageQueue = useImageQueue(active, (finished) => {
    if (finished.some((job) => job.status === "done")) showFinished();
    let latest: ImageQueueJob | null = null;
    for (const job of finished) {
      if (job.status === "failed") toast.error(job.error ?? "A queued generation failed");
      if (job.status === "done" && queuedHere.current.delete(job.id) && typeof job.seed_used === "number") {
        if (!latest || (job.finished_at ?? 0) > (latest.finished_at ?? 0)) latest = job;
      }
    }
    if (latest && (latest.finished_at ?? 0) > sessionSeedAt.current) {
      sessionSeedAt.current = latest.finished_at ?? 0;
      setSessionSeed(latest.seed_used);
    }
  });
  const queueRunningId = runningJob(imageQueue.jobs)?.id ?? null;
  const queueWaiting = queuedJobs(imageQueue.jobs).length > 0;
  // A queued run cannot reload the model when its LoRA does not fit.
  const tryLoras = loraCapable && !queueWaiting && lorasMayFit(status, loras);
  const loraReloadFor = useCallback(
    (picked: LoraSpecInput[]) =>
      loraCapable && (queueWaiting || !lorasMayFit(status, picked)) ? loraReloadReason(status, picked) : null,
    [loraCapable, queueWaiting, status],
  );
  const loraReload = loraReloadFor(loras);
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
    // A run this page did not start is the queue's running job, so Stop targets it by id.
    if (queueRunningId && busy === "generating" && !localRun.current && followingJob.current !== queueRunningId) {
      if (followingJob.current !== null) resetStopState();
      followingJob.current = queueRunningId;
      return;
    }
    if (!queueRunningId && followingJob.current) followingJob.current = null;
    if (!queueRunningId || busy !== null) return;
    let cancelled = false;
    void (async () => {
      try {
        const p = await getGenerateProgress();
        if (cancelled || !p.active || !isMounted.current) return;
        resetStopState();
        followingJob.current = queueRunningId;
        connectionRun.current = null;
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
  }, [setGenStep, queueRunningId, busy, resumeGeneratePoll, imageQueue.jobs, resetStopState]);

  useEffect(() => {
    void (async () => {
      await refreshStatus();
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
        // Resume is best-effort; a failed probe leaves the idle view.
      }
      if (!inFlight) clearPendingImageLoad();
      setInitialLoadProbe(inFlight ? "loading" : "idle");
      try {
        const g = await readAfterUnload(pendingUnload, () => getGenerateProgress(storedConnectionRun()));
        if (g.arriving) watchArriving();
        if (g.active) {
          connectionRun.current = g.target ? { sequence: g.run ?? undefined } : null;
          setBusy("generating");
          setGenStep(g);
          resumeGeneratePoll();
        }
      } catch {
        // Resume is best-effort; a failed probe leaves the idle view.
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
  }, [setGenStep, refreshStatus, setStatusIfNewest, dismissLoadToast, pollLoadProgress, resumeGeneratePoll, watchArriving, loadToast, rememberFinishedLoad]);

  // Without the resident model's recipe, flux.1-dev generates garbage at 9 steps.
  const residentSeeded = useRef(false);
  useEffect(() => {
    if (busy === "loading") seededModel.current.loadingHere = true;
    const repoId = status?.loaded ? status.repo_id : null;
    const { ref, loadingHere, restored } = seededModel.current;
    if (!status || !repoId || external || (ref && busy !== null)) return;
    seededModel.current = { ref: status.model_ref ?? null };
    const own = lastLoad.current;
    if (loadedElsewhere(ref, status.model_ref, Boolean(loadingHere) || (own !== null && matchesRememberedModel(own, status)))) {
      // Its own steps and guidance, as after a reload of the page.
      lastLoad.current = null;
      seededResident.current = null;
      residentSeeded.current = true;
    }
    if (lastLoad.current) return;
    const seedKey = `${repoId}\0${residentDefaults}\0${residentSteps}\0${residentGuidance}`;
    if (seededResident.current === seedKey) return;
    seededResident.current = seedKey;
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
    if (restored && restored === status.model_ref) {
      residentSeeded.current = true;
      return;
    }
    // A stored recipe is the user's choice, so it outranks resident defaults on the first seed.
    if (!residentSeeded.current) {
      residentSeeded.current = true;
      if (imagePresets.storedRecipe) {
        const { width, height } = loadStartSize ?? localDefaultRecipe;
        if (sizeChosen.current || !sameSize(formSize.current, { width, height })) {
          pageSize.current = null;
          sizeChosen.current = true;
        } else setPageSize({ width, height, fromLoad: loadStartSize !== null && !ownStartSize });
        if (!storedRecipeIsChosen(formSettings.current)) {
          setSteps(localDefaultRecipe.steps);
          setGuidance(localDefaultRecipe.guidance);
        }
        return;
      }
    }
    heldLoraRecipe.current = null;
    setPendingModelDefaults(null);
    if (sizeChosen.current && !ownStartSize) {
      setSteps(localDefaultRecipe.steps);
      setGuidance(localDefaultRecipe.guidance);
      return;
    }
    // Its canvas is read from the engaged build, so a declined quant request keeps 1024.
    setPageSize({
      width: localDefaultRecipe.width,
      height: localDefaultRecipe.height,
      fromLoad: loadStartSize !== null && !ownStartSize,
    });
    applyRecipe(localDefaultRecipe);
    setSizeChange(null);
  }, [
    applyRecipe,
    localDefaultRecipe,
    imagePresets.storedRecipe,
    residentDefaults,
    residentSteps,
    residentGuidance,
    busy,
    external,
    status?.model_ref,
    status?.display_repo_id,
    status?.loaded,
    status?.repo_id,
    status?.base_repo,
    status?.model_kind,
    status?.gguf_filename,
    status?.component_files,
    loadStartSize,
    ownStartSize,
    setPageSize,
  ]);

  const loadedEngineKey =
    status?.loaded && status.model_kind === "gguf" ? engineModelKey(status.repo_id, status.gguf_filename) : "";
  const loadedEngine = loadedEngineChoice(status);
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
  const engineFor = useCallback(
    (repoId: string, opts: ImageLoadOptions, advanced: LoadAdvanced) => {
      if (!sendsEngine(opts.kind, opts.filename)) return undefined;
      const { key, choice, stored, status: hostStatus } = engineSelection.current;
      if (advanced.engine) return engineRequestField(hostEngineChoice(advanced.engine, hostStatus));
      const target = engineModelKey(repoId, opts.filename);
      return engineRequestField(hostEngineChoice(target && target === key ? choice : readEngineChoices()[target] ?? stored[target], hostStatus));
    },
    [],
  );

  const weighsEngines = useCallback(
    (repoId: string, opts: ImageLoadOptions, advanced: LoadAdvanced) =>
      opts.kind === "gguf" && mediaOffersOf(mediaOffers, repoId)?.weighEngines === true && !engineFor(repoId, opts, advanced),
    [engineFor, mediaOffers],
  );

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
  const unusedSettings = unusedOnNativeEngine(status, engineChoice, {
    withoutPyTorch: needsPyTorch,
    otherModel: restoredModel !== null,
  });
  const asideFor = `${residentPrecisionKey}|${status?.engine ?? ""}|${restoredModel ?? ""}`;
  const encoderDenials = unusedSettings?.text_encoder_quant ?? activeEncoderDenials(
    status,
    plannedPrecisionOptions,
    selectedGpu !== "auto" && gpuChoices.some((d) => String(d.index) === selectedGpu) ? selectedGpu : "auto",
    restoredModel,
  );
  useOfferedPrecision("Text encoder precision", "Default", textEncoderQuant, setTextEncoderQuant, encoderDenials, asideFor);
  useOfferedPrecision("Speed", "Auto", speedMode, setSpeedMode, unusedSettings?.speed_mode, asideFor);
  useOfferedPrecision("Attention", "Auto", attentionBackend, setAttentionBackend, unusedSettings?.attention_backend, asideFor);
  useOfferedPrecision(INT8_ATTENTION_LABEL, "Auto", int8Attention, setInt8Attention, unusedSettings?.int8_attention, asideFor);
  useOfferedPrecision("Step cache", "Auto", transformerCache, setTransformerCache, unusedSettings?.transformer_cache, asideFor);
  useOfferedPrecision(LORA_FUSE_CONTROL_LABEL, "Auto", loraFuse, setLoraFuse, unusedSettings?.lora_fuse, asideFor);

  const resolvedKey = status?.loaded ? resolvedSeedKey(status.resolved) : null;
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
    const encoder = resolvedSelectValue(record.text_encoder_quant, (v) =>
      // "off" maps to Dense, NOT Default, or a pinned Dense would silently take the family scheme.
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
    const { speedMode: speed, transformerCache: cache, cpuOffload: offload } = loadedSpeedControls(record);
    if (speed) setSpeedMode(speed);
    if (cache) setTransformerCache(cache);
    if (offload !== null) setCpuOffload(offload);
    const fuse = loraFuseSelection(record.lora_fuse);
    if (fuse) setLoraFuse(fuse);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- resolvedKey stands for the record
  }, [resolvedKey, failedLoadReseed]);

  const bakedLorasFor = useCallback(
    (repoId: string, preserveSelection = false): LoraSpecInput[] => {
      const sameTarget = repoId === (lastLoad.current?.repoId ?? status?.repo_id ?? null);
      if (!sameTarget && !preserveSelection) return [];
      // The engine refuses adapters on unsupported families, so a kept selection could not be cleared.
      if (sameTarget && status?.loaded && status.engine === "sd_cpp" && !status.supports_lora) return [];
      return loras
        .map((l) => ({ id: l.id.trim(), weight: l.weight }))
        .filter((l) => l.id && l.weight > 0);
    },
    [loras, status?.repo_id, status?.loaded, status?.engine, status?.supports_lora],
  );

  const currentLoadAdvanced = useCallback(
    (
      repoId: string,
      familyOverrideRequired = true,
      preserveSelection = false,
      file?: { filename?: string | null; displayRepoId?: string },
    ): LoadAdvanced => {
      const baked = bakedLorasFor(repoId, preserveSelection);
      const precision = precisionFor(repoId, file?.filename, file?.displayRepoId);
      return {
        cpu_offload: cpuOffload,
        speed_mode: speedMode === "auto" ? undefined : speedMode,
        transformer_quant: precision.transformerQuant === "auto" ? undefined : precision.transformerQuant,
        text_encoder_quant: precision.textEncoderQuant === "auto" ? undefined : precision.textEncoderQuant,
        attention_backend: attentionBackend === "auto" ? undefined : attentionBackend,
        // The backend reads "auto" as no per-load override.
        int8_attention: int8Attention,
        // Only an explicit choice is sent: auto leaves the env switch in charge.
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
      precisionFor,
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
      pinned?: LoadAdvanced,
      pickToastId?: string,
      reload = false,
    ): Promise<boolean> => {
      const snapshot = pinned;
      const replanReload = async (settings: LoadAdvanced): Promise<boolean> => {
        const pending = pendingRecalledGeneration.current;
        if (pending) pending.load = "next";
        const started = await replanReloadRef.current?.(repoId, opts, settings) ?? false;
        if (!started && pendingRecalledGeneration.current === pending) pendingRecalledGeneration.current = null;
        return started;
      };
      if (reload && pinned) {
        // Baked LoRAs can require dense weights even on Auto, and new component files need fetching.
        if (pinned.loras?.length || pinned.text_encoder_quant || pinned.transformer_quant ||
          pinned.text_encoder_file?.length || pinned.vae_file ||
          status?.resolved?.text_encoder_quant?.source === "explicit" ||
          status?.resolved?.transformer_quant?.source === "explicit") {
          return replanReload(pinned);
        }
        pinned = { ...pinned, local_files_only: true };
      }
      cloudBeforePick.current = null;
      setExternalModelId(null);
      // Cancel any prior poll loop so two cannot run at once.
      if (pollTimer.current) clearTimeout(pollTimer.current);
      // Read BEFORE the start request: a Cancel's unload can reach the backend first and stop nothing.
      const startSeq = cancelSeq.current;
      const startLoad = ++loadSeq.current;
      if (pendingRecalledGeneration.current?.load === "next") pendingRecalledGeneration.current.load = startLoad;
      dismissLoadAnyway();
      // Settled on every exit, so a cancel waits for the whole load-start path.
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
      // torchao int8/fp8 takes adapters only at load time, so a reload must keep the LoRA selection.
      const picked = pinned ?? currentLoadAdvanced(repoId, true, false, opts);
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
        () => void retryLoadRef.current?.(repoId, opts, { ...picked, allow_oversized_load: true }, undefined, reload),
      );
      lastLoadAttempt.current = { overrideSent, retry: retryOversized };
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
          download_dir: advanced.download_dir,
          same_folder: advanced.download_dir === undefined || undefined,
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
        // Reset the Engine seed or Reapply would replay the refused pick.
        setEngineSeed("");
        dismissLoadToast();
        if (reload && snapshot && startSeq === cancelSeq.current && isFilesNotHereRefusal(err)) {
          setBusy(null);
          settle(false);
          if (await replanReload({ ...snapshot, local_files_only: undefined })) return true;
          const loaded = loadedSpeedControls(status?.resolved);
          if (loaded.speedMode) setSpeedMode(loaded.speedMode);
          if (loaded.transformerCache) setTransformerCache(loaded.transformerCache);
          if (loaded.cpuOffload !== null) setCpuOffload(loaded.cpuOffload);
          void refreshStatus().finally(() => setFailedLoadReseed((n) => n + 1));
          return false;
        }
        // This page's own Cancel says "Stopped loading the model" already.
        const cancelledHere = startSeq !== cancelSeq.current && isLoadCancelled(err);
        if (!cancelledHere && !offerLoadAnywayFor(err)) reportLoadFailure(err, "Failed to start load");
        dropRefusedLoras(err);
        setBusy(null);
        void refreshStatus().finally(() => setFailedLoadReseed((n) => n + 1));
        return settle(false);
      } finally {
        savePoll.stop();
      }
      if (startSeq !== cancelSeq.current) {
        pendingEvicted.current = [];
        // The cancel's unload may have preceded this load's registration, so unload again unless superseded.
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

  // Only the newest click applies: the gallery fetch can outlive a second one.
  const editRequest = useRef(0);
  const showSource = useCallback(
    (galleryId?: string, then?: (image: GalleryImage) => void) => {
      if (!galleryId) return;
      const claimed = editRequest.current;
      void imageRecord(galleryId).then(
        (image) => {
          if (claimed !== editRequest.current) return;
          pickVersion(image);
          setStageView("paint");
          then?.(image);
        },
        () => undefined,
      );
    },
    [pickVersion],
  );
  const applyEditSource = useCallback(
    (dataUrl: string, galleryId?: string, tool?: ImageEditTool, instruction = "", references?: string[]) => {
      if (tool && !isWorkflowEnabled(tool, supported)) {
        toast.info(blockedToolHint(tool, otherEngineTools));
        return false;
      }
      const target = tool ?? PICTURE_TOOLS.find((id) => isWorkflowEnabled(id, supported));
      if (target) setWorkflow(target);
      const next = target ?? "edit";
      const before = latestPrompts.current[next];
      const hasText = instruction.trim() !== "";
      const replaceText = hasText && before !== instruction;
      const previous = latestReferences.current;
      const takePictures = references && (hasText || references.length > 0) && (!tool || tool === "reference");
      const replacePictures = takePictures &&
        (previous.length !== references.length || references.some((url, i) => url !== previous[i]));
      if (takePictures) {
        for (const slot of arriving.slots) {
          if (slot !== "control") dropArriving(slot);
        }
      }
      if (replaceText) setPromptFor(next, instruction);
      if (replacePictures) setReferenceImages(references);
      if ((replaceText && before.trim()) || (replacePictures && previous.some(Boolean))) {
        toast(replacePictures ? "Your image edit was replaced" : "Your text was replaced", {
          action: {
            label: "Undo",
            onClick: () => {
              if (replaceText) setPromptFor(next, (now) => now === instruction ? before : now);
              if (replacePictures) setReferenceImages((now) => now === references ? previous : now);
            },
          },
        });
      }
      handleInitChange(dataUrl, galleryId);
      showSource(galleryId, tool === "upscale" ? (image) => setPromptFor("upscale", image.prompt) : undefined);
      if (!tool && target === "transform") {
        toast.success("Image added to Transform", {
          description: "The loaded model cannot follow edit instructions, so it redraws the image from your prompt.",
        });
      } else if (!target) {
        toast.info("Image set as the source", {
          description: "The loaded model cannot edit images. Load an edit model, then pick Edit.",
        });
      }
      return true;
    },
    [supported, otherEngineTools, setWorkflow, setPromptFor, handleInitChange, showSource, arriving.slots, dropArriving],
  );
  const pendingLibraryEdit = useImageEditHandoffStore((s) => s.pending);
  // Held until workflows are known, or a later snap to Create drops the source.
  const capabilitiesKnown = external
    ? supported !== null
    : status !== null && (!status.loaded || supported !== null);
  useEffect(() => {
    if (!pendingLibraryEdit || !capabilitiesKnown) return;
    const source = useImageEditHandoffStore.getState().take();
    if (!source) return;
    editRequest.current += 1;
    if (applyEditSource(source.dataUrl, source.galleryId, source.tool, source.prompt, source.references)) setViewing(null);
  }, [pendingLibraryEdit, capabilitiesKnown, applyEditSource, setViewing]);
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
  const settingUp = status !== null && !status.loaded && !external && busy === null;
  const { openCrop: openInpaintCrop, cropDialog: inpaintCropDialog } = useImageCrop(
    initImage,
    handleInitChange,
    "Source image",
  );

  const pendingStagedLoad = useRef<{
    repoId: string;
    opts: ImageLoadOptions;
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
  const runStagedLoad = useCallback(
    (pending: NonNullable<typeof pendingStagedLoad.current>) => {
      if (pendingStagedLoad.current === pending) pendingStagedLoad.current = null;
      if (!pickGuard.isLatest(pending.token)) {
        pickToast.dismiss(pending.toastId);
        return;
      }
      const owned = stagedQuantRevert.current;
      const deploy = pendingDeploy.current;
      void handleLoadRef.current(pending.repoId, pending.opts, pending.advanced, pending.toastId).then((started) => {
        if (started) return;
        if (pendingDeploy.current === deploy) dropDeploy();
        if (quantRevert.current && quantRevert.current === owned) {
          revertPick(quantRevert.current);
          quantRevert.current = null;
          setPickInFlight(quantRevert.current !== null);
        }
        if (stagedQuantRevert.current === owned) stagedQuantRevert.current = null;
      });
    },
    [pickGuard, revertPick, pickToast, dropDeploy],
  );
  const downloadOnlyPlans = useRef<StagedDownloadEntry[][]>([]);
  const pendingLoadEntries = useRef<StagedDownloadEntry[] | null>(null);
  const stagedPlan = useRef<"download" | { token: number } | null>(null);

  const { stage } = useStagedDownload({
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
      dropDeploy();
      stagedLoadDeferred.current = false;
      setPlannedPrecisionOptions(null);
      // Staging starts no load, so revert the optimistic label, only for this job's pick.
      if (quantRevert.current && quantRevert.current === stagedQuantRevert.current) {
        revertPick(quantRevert.current);
        quantRevert.current = null;
        setPickInFlight(quantRevert.current !== null);
      }
      stagedQuantRevert.current = null;
      startQueuedDownload();
    },
  });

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
      stage(entries);
      pickToast.setPhase(pending.toastId, "downloading");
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

  const downloadPlanBody = useCallback(
    (
      repoId: string,
      opts: ImageLoadOptions,
      picked: LoadAdvanced,
      displayRepoId?: string,
      pinnedPath?: string,
    ) => {
      // Normalised as handleLoad does, so the plan matches the load.
      const advanced = nativeLoadAdvanced(
        picked,
        engineFor(repoId, opts, picked),
        engineSelection.current.forced,
        sendsEngine(opts.kind, opts.filename),
      );
      return {
        model_path: repoId,
        // The display id lets the plan redirect a retired copy's snapshot like the load.
        ...(displayRepoId ? { display_repo_id: displayRepoId } : {}),
        ...(pinnedPath ? { pinned_path: pinnedPath } : {}),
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
        // A Load anyway retry must send it on the plan too, or the plan refuses the pick.
        allow_oversized_load: advanced.allow_oversized_load,
        ...componentFileFields(opts.kind, advanced.text_encoder_file, advanced.vae_file),
      };
    },
    [engineFor],
  );
  const requestDownloadPlan = useCallback(
    (...picked: Parameters<typeof downloadPlanBody>) => getDiffusionDownloadPlan(downloadPlanBody(...picked)),
    [downloadPlanBody],
  );

  const loadOrStage = useCallback(
    async (
      repoId: string,
      opts: ImageLoadOptions,
      source: ModelSelectorChangeMeta["source"] = "hub",
      token?: number,
      familyOverrideRequired = false,
      downloadSnapshot?: LoadAdvanced,
      forceLoad = false,
      reloadSnapshot?: LoadAdvanced,
    ): Promise<boolean> => {
      const downloadOnly =
        downloadSnapshot !== undefined || (!forceLoad && modelSelectionAction === "download");
      // Read before the first await: a Load anyway retry sets it only around this call.
      const oversizedRetry = oversizedLoadOnce.current && !downloadOnly;
      // Not bumped for download-only picks, or the interrupted load silently fails as stale.
      const pick = downloadOnly ? pickSeq.current : ++pickSeq.current;
      if (!downloadOnly) dismissLoadAnyway();
      // A pick that stages nothing must still drop the previous staged load.
      const owns = () => token === undefined || downloadOnly || pickGuard.holds(token);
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
        dropDeploy();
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
      let advanced = reloadSnapshot ?? downloadSnapshot ?? withPicked(currentLoadAdvanced(repoId, familyOverrideRequired, false, opts));
      // Plan retired FLUX.3 copies: only the backend knows if one is complete.
      const retiredSnapshot = isRetiredCopySnapshot({ repoId, displayRepoId: opts.displayRepoId });
      if (retiredSnapshot) source = "hub";
      const localPipeline = source === "local" && opts.kind === "pipeline" && !downloadOnly;
      if (oversizedRetry) advanced = { ...advanced, allow_oversized_load: true };
      // Resolve the engine into the snapshot so plan and load cannot differ.
      if (!advanced.engine && sendsEngine(opts.kind, opts.filename)) {
        advanced = { ...advanced, engine: engineFor(repoId, opts, advanced) ?? "auto" };
      }
      if (source !== "hub" && !downloadOnly) {
        // Even a self-contained local pipeline can have a new Hub adapter.
        if (source !== "local" || (localPipeline && !advanced.loras?.length)) {
          return handleLoadRef.current(repoId, opts, reloadSnapshot ? { ...advanced, local_files_only: true } : advanced);
        }
      }
      const showPickToast = () => pickToast.show(downloadRepoIdFor(askedModelName(repoId, opts, source), currentMediaCatalog().image));
      let pickToastId = downloadOnly ? undefined : showPickToast();
      // Read before the await: a later pick replaces quantRevert.
      const ownRevert = downloadSnapshot || downloadOnly ? null : quantRevert.current;
      // Acted on outside the try, or a throwing refusal would fall through to the load.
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
            : localPipeline
              ? requestDownloadPlan(repoId, opts, advanced)
              : requestDownloadPlan(opts.displayRepoId ?? repoId, opts, advanced, undefined, pinnedPipelinePath(repoId, opts)),
        );
        // A retired snapshot needs every returned file; a pinned one only its companions.
        const entries = retiredSnapshot
          ? diffusionStagingEntries(plan.entries, repoId, { filename: opts.filename })
          : diffusionStagingEntries(plan.entries, repoId, opts);
        return { plan, entries };
      };
      const planDownload = async () => {
        const auto = await planFor(advanced);
        return !downloadSnapshot && weighsEngines(repoId, opts, advanced)
          ? leadingEnginePlan(auto, (engine) => planFor({ ...advanced, engine }))
          : auto;
      };
      const planOffer = async (offer: DownloadOffer, engine?: PickedEngine) => {
        const target = { kind: offer.loadKind, filename: offer.filename };
        const own = currentLoadAdvanced(offer.repoId, familyOverrideRequired, false, target);
        const { precision } = offer;
        const plan = await withSettledVramBudget(() =>
          requestDownloadPlan(offer.repoId, target, {
            ...own,
            ...(offer.kind !== "gguf" && { transformer_quant: precision, text_encoder_quant: precision }),
            engine: engine ?? engineFor(offer.repoId, target, own),
          }),
        );
        return { plan, entries: diffusionStagingEntries(plan.entries, offer.repoId, target) };
      };
      const pinnedPipeline = localPipeline || (opts.kind === "pipeline" && opts.displayRepoId && !retiredSnapshot);
      const ownFiles = Boolean(advanced.text_encoder_file?.length || advanced.vae_file);
      // Another build would load without the LoRAs.
      const listed = !ownFiles && !advanced.loras?.length && !pinnedPipeline && source === "hub";
      const buildsOf = () =>
        offersOf(
          { repoId: opts.displayRepoId ?? repoId, kind: opts.kind, filename: opts.filename, precision: advanced.transformer_quant },
          planOffer,
        );
      const keepEngine = (offer: DownloadOffer, engine: PickedEngine) => {
        const key = engineModelKey(offer.repoId, offer.filename);
        // Written now: the load of a taken offer reads it before the next render.
        withEngineChoice(readEngineChoices(), key, engine);
        setEngineChoices((all) => ({ ...all, [key]: engine }));
      };
      const take = ({ offer, engine, entries }: OfferPlan & { offer: DownloadOffer; engine?: PickedEngine }) => {
        if (engine) keepEngine(offer, engine);
        agreedOffer.current = planKey(entries);
        takeOfferRef.current(offer);
        return true;
      };
      let planned = false;
      try {
        let thrown: unknown;
        let { plan, entries } = await (downloadOnly ? planDownload() : planFor(advanced)).catch((error: unknown) => {
          const refusal = refusalOf(error);
          if (!refusal) throw error;
          thrown = error;
          return refusal;
        });
        // A reload keeps the message: it is about the setting that was changed, not about the build.
        if (plan.incompatible_reason && listed && controller && !forceLoad && !superseded()) {
          const instead = await offersInstead({ plan, entries }, await buildsOf());
          if (instead && !superseded()) {
            pickToast.dismiss(pickToastId);
            const choice = await requestConsent({
              model: askedModelName(repoId, opts, source),
              plan: instead.known.plan,
              entries: instead.known.entries,
              offers: instead.offers,
              signal: controller.signal,
            });
            if (!superseded()) {
              if (choice?.offer) return take({ ...choice, offer: choice.offer });
              setPlannedPrecisionOptions(null);
              return false;
            }
          }
        }
        if (thrown) throw thrown;
        planned = true;
        if (controller && !superseded() && !plan.incompatible_reason) {
          if (plan.plan_failed && entries.length > 0) {
            pickToast.dismiss(pickToastId);
            setPlannedPrecisionOptions(null);
            toast.error("Some required files could not be checked. Try selecting the model again.");
            return false;
          }
          const canUpgrade = !pinnedPipeline && canChooseImageEncoder(plan)
            && (!advanced.text_encoder_quant || advanced.text_encoder_quant === "auto")
            && !advanced.text_encoder_file?.length && advanced.engine !== "sd_cpp";
          if (plan.planned_te_bf16_auto && !plan.plan_failed && !pinnedPipeline) {
            advanced = { ...advanced, planned_te_bf16_auto: true, local_files_only: true };
          }
          if (canUpgrade || entries.length > 0) {
            pickToast.dismiss(pickToastId);
            pickToastId = undefined;
            const agreed = agreedOffer.current;
            agreedOffer.current = null;
            const companionsOnly = needsOnlyAssets(plan.entries) && !entries.some((e) => e.hostedDenoiser);
            const offers = canUpgrade || !listed || companionsOnly ? null : await buildsOf();
            const choice = agreed === planKey(entries) ? { plan, entries, upgrade: false } : await requestConsent({
              model: askedModelName(repoId, opts, source),
              plan,
              entries,
              offers,
              signal: controller.signal,
              getUpgrade: canUpgrade ? () => planFor({ ...advanced, text_encoder_quant: "int8" }) : undefined,
            });
            if (!choice && !superseded()) {
              setPlannedPrecisionOptions(null);
              return false;
            }
            if (choice?.offer && offers && !superseded()) {
              const { offer, engine } = choice;
              if (offer.kind !== offers.picked) return take({ ...choice, offer });
              if (engine) {
                advanced = { ...advanced, engine };
                keepEngine(offer, engine);
              }
            }
            if (choice) {
              ({ plan, entries } = choice);
              // Once approved files are staged, the load must fetch nothing else.
              advanced = { ...advanced, local_files_only: true };
              if (canUpgrade) {
                advanced = choice.upgrade
                  ? { ...advanced, text_encoder_quant: "int8", require_cached_text_encoder: "int8" }
                  : { ...advanced, require_cached_text_encoder: "fp8" };
              }
            }
          }
        }
        if (superseded()) {
          pickToast.dismiss(pickToastId);
          dropReleasedPick(ownRevert);
          return true;
        }
        advanced = { ...advanced, download_dir: plan.download_dir ?? "" };
        if (!downloadOnly) {
          setPlannedPrecisionOptions({
            gpu: gpuSelectionKey(advanced.gpu_ids),
            options: plan.precision_options ?? null,
            encoderOptions: plan.text_encoder_options ?? null,
            repos: [repoId, opts.displayRepoId],
          });
        }
        if (downloadOnly && plan.plan_failed) {
          throw new Error("Required asset metadata is incomplete. Retry when it is available.");
        }
        incompatible = downloadOnly && plan.incompatible_code === HOST_RAM_REFUSAL ? null : (plan.incompatible_reason ?? null);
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
            // Queuing the same files twice can make the second start return "busy".
            if (queuedDownloadKeys().has(planKey(entries))) return true;
            downloadOnlyPlans.current.push(entries);
            if (stagedPlan.current === null) {
              stagedPlan.current = "download";
              stage(entries);
            }
          } else {
            pendingLoadEntries.current = entries;
            const pending = pendingStagedLoad.current;
            const downloadName = stagedDownloadLabel(entries, opts.displayRepoId ?? repoId);
            if (downloadOnlyPlans.current.length === 0 && pending) {
              stagedPlan.current = { token: pending.token };
              stage(entries);
              pickToast.setPhase(pickToastId, "downloading", downloadName);
            } else {
              pickToast.setPhase(pickToastId, "queued", downloadName);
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
        // A VRAM budget save error must not reach the fallback load.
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
          const refusal = planRefusal(error);
          const title = isPrecisionRefusal(failureMessage(error))
            ? PRECISION_REFUSAL_TITLE
            : refusal ? refusalTitle(refusal, opts.filename !== undefined) : "Could not plan the download";
          toast.error(title, {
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
          reportLoadFailure(new Error(incompatible), incompatible);
        }
        return downloadOnly;
      }
      if (downloadOnly) {
        toast.info("No downloads were planned for this selection");
        return true;
      }
      advanced = { ...advanced, local_files_only: true };
      return handleLoadRef.current(repoId, opts, advanced, pickToastId);
    },
    [stage, currentLoadAdvanced, pickComponentFiles, requestDownloadPlan, requestConsent, modelSelectionAction, pickGuard, revertPick, pickToast, engineFor, weighsEngines, offerLoadAnyway, dismissLoadAnyway, dropRefusedLoras, dropDeploy],
  );
  const loadOrStageRef = useRef(loadOrStage);
  useEffect(() => {
    loadOrStageRef.current = loadOrStage;
    replanReloadRef.current = (repoId, opts, snapshot) =>
      loadOrStage(repoId, opts, reloadSource(repoId), undefined, true, undefined, true, snapshot);
  }, [loadOrStage]);

  const resolveDownloadFootprint = useCallback(
    async (repoId: string, meta: ModelSelectorChangeMeta) => {
      const opts = listedLoadOptions(repoId, meta, currentMediaCatalog().image);
      if (!opts) return null;
      const advanced = currentLoadAdvanced(repoId, false, false, opts);
      const { files } = componentFilesForModel(
        { textEncoderFiles: splitComponentFileList(textEncoderFiles), vaeFile: vaeFile.trim() },
        componentFieldsOwner.current,
        { repoId, ...opts },
      );
      const planWith = (engine?: PickedEngine) =>
        keptMediaDownloadPlan(
          "images",
          {
            ...downloadPlanBody(
              repoId,
              opts,
              modelSelectionAction === "download"
                ? advanced
                : {
                    ...advanced,
                    text_encoder_file: files.textEncoderFiles?.length ? files.textEncoderFiles : undefined,
                    vae_file: files.vaeFile || undefined,
                  },
            ),
            ...(engine && { engine }),
          },
          getInventoryVersion(),
        );
      const ask = async (engine?: PickedEngine) => ({ plan: await planWith(engine) });
      const auto = await ask();
      const { plan } = weighsEngines(repoId, opts, advanced) ? await leadingEnginePlan(auto, ask) : auto;
      const requiredBytes = plan.required_bytes ?? 0;
      if (requiredBytes <= 0 || plan.plan_failed) return null;
      return {
        requiredBytes,
        downloadBytes: plan.total_bytes,
        checkpointBytes:
          plan.checkpoint_bytes ?? meta.expectedBytes ?? 0,
      };
    },
    [currentLoadAdvanced, downloadPlanBody, weighsEngines, modelSelectionAction, textEncoderFiles, vaeFile],
  );

  const beginPick = useCallback(() => {
    pendingRecalledGeneration.current = null;
    pickSeq.current += 1;
    dropDeploy();
    pendingStagedLoad.current = null;
    pendingLoadEntries.current = null;
    stagedLoadDeferred.current = false;
    stagedQuantRevert.current = null;
    pickToast.dismissAll();
    dismissLoadAnyway();
  }, [pickToast, dismissLoadAnyway, dropDeploy]);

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
      const isCurrent = () => isMounted.current &&
        (downloadOnly || pickGuard.holds(token));
      const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
      const started = await runGgufRepoPick({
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
          loadOrStage(
            repoId,
            { kind: "gguf", filename },
            source,
            token,
            false,
            downloadOnly ? currentLoadAdvanced(repoId, false, false, { filename }) : undefined,
          ),
      });
      if (!started && !downloadOnly && pickGuard.isLatest(token) && quantRevert.current === null) returnToCloud();
      return started;
    },
    [applyImageModelDefaults, currentLoadAdvanced, loadOrStage, modelSelectionAction, pickGuard, quant, returnToCloud, revertPick],
  );

  // Both pages stay mounted, so a hidden page must not load.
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
    // Opened from the Hub, a run may not be found yet.
    if (!imagePresets.hydrated || !generateProbed) return;
    const wanted = routeSearch?.model;
    // Reset once the query is gone, or re-picking the same file does nothing.
    if (!wanted) {
      handledRouteModel.current = null;
      return;
    }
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
    const downloadOnlyPick = modelSelectionAction === "download";
    if (busy !== null && !downloadOnlyPick) {
      void navigateSelf({ to: "/images", search: {}, replace: true });
      toast.info("Images is busy", { description: "Wait until it is done, then choose Run again." });
      return;
    }
    const token = downloadOnlyPick ? undefined : pickGuard.claim();
    if (!downloadOnlyPick) {
      setFamilyOverride("auto");
      leaveCloud();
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
    busy,
    generateProbed,
    leaveCloud,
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

  // A counter, not effect cleanup: clearing the query must not cancel its own lookup.
  const routedItem = active ? routeSearch?.item : undefined;
  useEffect(() => {
    if (!routedItem) return;
    void navigateSelf({ to: "/images", search: {}, replace: true });
    setViewing(`image:${routedItem}`);
  }, [routedItem, navigateSelf, setViewing]);

  const reapplyLoad = useCallback((keepLoras: boolean): boolean => {
    // Another client may have replaced the model this page last loaded.
    const l = reapplyTarget(lastLoad.current, status);
    if (!l) return false;
    const opts = { kind: l.kind, filename: l.filename, displayRepoId: l.displayRepoId, baseRepo: l.baseRepo };
    if (reapplyChangesEngine(engineChoice, status)) {
      void loadOrStage(l.repoId, opts, reloadSource(l.repoId), undefined, true, undefined, true).then((started) => {
        // A stage that never loads must not leave a Generate waiting.
        if (!started && pendingRecalledGeneration.current?.load === "next") pendingRecalledGeneration.current = null;
      });
      return true;
    }
    const files = pickComponentFiles({ repoId: l.repoId, kind: l.kind, filename: l.filename });
    void handleLoad(l.repoId, opts, {
      ...currentLoadAdvanced(l.repoId, true, keepLoras, l),
      text_encoder_file: files.textEncoderFiles?.length ? files.textEncoderFiles : undefined,
      vae_file: files.vaeFile || undefined,
    }, undefined, true);
    return true;
  }, [currentLoadAdvanced, engineChoice, handleLoad, loadOrStage, pickComponentFiles, status]);
  const handleReapply = useCallback(() => {
    reapplyLoad(false);
  }, [reapplyLoad]);

  // Another model's restored precision is not a pending change.
  const reloadPending = usePendingReload({
    loaded: status?.loaded === true,
    loading: busy === "loading",
    // A load that did not start puts the loaded model's settings back into the controls too.
    build: `${status?.resident_load_id ?? ""}|${status?.repo_id}|${status?.gguf_filename ?? ""}|${resolvedKey}|${failedLoadReseed}`,
    settings: {
      cpuOffload,
      speedMode,
      ...residentPrecision,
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

  const generateForm = useMemo<GenerateForm>(
    () => ({
      workflow, prompt, negativeChoice, width, height, steps, guidance, seed, pickedBatchSize, count, loras,
      input, maskImage, referenceImages, strength, inpaintStrength,
      extendPct, extendSides, upscaleFactor, upscaleStrength, editSizing,
      upscaleModel, matchResolution, referenceResolution, pickedLocalizedMode, localizedLayer,
      maskBlur, inpaintOnlyMasked, inpaintPadding, hires, detailerOn, detailerOptions, sdChoice,
      controlnetId, controlImage, controlType, controlStrength, draftFirst,
    }),
    [
      workflow, prompt, negativeChoice, width, height, steps, guidance, seed, pickedBatchSize, count, loras,
      input, maskImage, referenceImages, strength, inpaintStrength,
      extendPct, extendSides, upscaleFactor, upscaleStrength, editSizing,
      upscaleModel, matchResolution, referenceResolution, pickedLocalizedMode, localizedLayer,
      maskBlur, inpaintOnlyMasked, inpaintPadding, hires, detailerOn, detailerOptions, sdChoice,
      controlnetId, controlImage, controlType, controlStrength, draftFirst,
    ],
  );

  // INT8 / FP8 builds take LoRAs only at load.
  const reloadWithLoras = useCallback(
    (thenGenerate: boolean, submitted?: GenerateForm) => {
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
          form: { atPress: submitted ?? generateForm, meanwhile: generateForm },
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
    [busy, status, generateForm, reapplyLoad],
  );

  const offerLoraReload = useCallback(
    (description: string) => {
      toast.error(LORA_RELOAD_TITLE, {
        description,
        duration: 20_000,
        action: { label: LORA_RELOAD_ACTION, onClick: () => reloadWithLoras(false) },
      });
    },
    [reloadWithLoras],
  );

  const handleNativeReload = useCallback(() => {
    const l = nativeReloadTarget(lastLoad.current, status);
    if (!l) return;
    setEngineChoice("sd_cpp");
    // Now, not on the next render: the plan and the staged snapshot read the select through this ref.
    engineSelection.current = { ...engineSelection.current, choice: "sd_cpp" };
    // Plan first to stage native companions the diffusers load never fetched.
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

  const abandonPick = useCallback(() => {
    if (quantRevert.current) {
      revertPick(quantRevert.current);
      quantRevert.current = null;
      setPickInFlight(quantRevert.current !== null);
    } else returnToCloud();
  }, [returnToCloud, revertPick]);

  const handleModelSelect = useCallback(
    (id: string, meta: ModelSelectorChangeMeta) => {
      const downloadOnlyPick = modelSelectionAction === "download";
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
      if (!downloadOnlyPick) leaveCloud();
      if (!downloadOnlyPick) beginPick();
      const token = downloadOnlyPick ? undefined : pickGuard.claim();
      const stillOwnsPick = (): boolean => token !== undefined && pickGuard.holds(token);
      const pipelineTarget = diffusionPipelineLoadTarget(id, meta);
      const { displayRepoId } = pipelineTarget;
      const familyOverrideRequired = meta.familyOverrideRequired === true;
      const nextFamilyOverride = familyOverrideRequired ? familyOverride : "auto";
      if (!downloadOnlyPick && !familyOverrideRequired) setFamilyOverride("auto");
      const spec = loadSpecFor(id, currentMediaCatalog().image);
      if (spec && spec.kind !== "gguf") {
        // quantRevert is one slot a staged load may own; download-only must not claim it.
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
      // The pipeline route rejects a bare file only after evicting the resident model.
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
      leaveCloud,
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

  const handedPick = useHandedMediaPick("images");
  useEffect(() => {
    if (!(active && imagePresets.hydrated && handedPick)) return;
    if (busy === null && modelSelectionAction === "download") {
      setModelSelectionAction("load");
      return;
    }
    if (!takeMediaPick(handedPick)) return;
    if (busy !== null) {
      toast.info("Images is busy", { description: "Wait until it is done, then choose Run again." });
      return;
    }
    handleModelSelect(handedPick.id, handedPick.meta);
  }, [active, busy, handedPick, handleModelSelect, imagePresets.hydrated, modelSelectionAction]);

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
      leaveCloud();
      if (args.trigger.trim()) replacePrompt("create", args.trigger.trim());
      setWorkflow("create");
      const revert: PickRevert = quantRevert.current ?? { prev: quant, steps, guidance };
      quantRevert.current = revert;
      setPickInFlight(quantRevert.current !== null);
      setQuant(null);
      restoredRecipe.current = null;
      applyImageModelDefaults(args.baseRepo, "auto", true);
      // int8 / fp8 builds take adapters only at load time.
      const deployLoras: LoraSpecInput[] = [{ id: stem, weight: 1 }];
      const replaced = pendingDeploy.current;
      const before = replaced?.loras === loras ? replaced.before : loras;
      setLoras(deployLoras);
      const deploy = {
        loraId: stem,
        family: args.family,
        families: args.families?.length ? args.families : [args.family],
        loras: deployLoras,
        before,
      };
      const loading = loadOrStage(args.baseRepo, { kind: "pipeline" }, "hub", undefined, false, undefined, true, {
        ...currentLoadAdvanced(args.baseRepo),
        loras: deployLoras,
      });
      // After the call, which drops the deploy it replaces.
      pendingDeploy.current = deploy;
      void loading.then((started) => {
        if (!started) {
          if (pendingDeploy.current === deploy) dropDeploy();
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
      dropDeploy,
      leaveCloud,
      loadOrStage,
      loras,
      pickGuard,
      pickToast,
      quant,
      replacePrompt,
      revertPick,
      setWorkflow,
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

  const handleUnload = useCallback((expectedLoadId?: string | null): Promise<boolean> => {
    if (pendingUnload.current) return pendingUnload.current;

    pendingRecalledGeneration.current = null;
    dropResidentState();
    loadTrackingRestored.current = false;
    setBusy("unloading");

    async function unload(): Promise<boolean> {
      try {
        setStatusIfNewest(++statusTicket.current, await unloadDiffusionModel(expectedLoadId));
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
      // Not an unconditional clear: a restore may have set "loading".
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
    if (await handleUnload()) {
      toast.info("Stopped loading the model", {
        description: "Anything already downloaded stays cached, so loading it again resumes.",
      });
      return;
    }
    // handleUnload may have restored already; twice would duplicate the toast and poll.
    if (!wasLoading || loadTrackingRestored.current) return;
    restoreLoadTracking();
  }, [busy, handleUnload, restoreLoadTracking]);

  useEffect(() => {
    loadToast.setCancel(() => void handleCancelLoad());
  }, [loadToast, handleCancelLoad]);

  const buildKey = buildKeyOf(status);
  const [seededBuild, setSeededBuild] = useState<string | null>(null);
  if (buildKey !== seededBuild) {
    setSeededBuild(buildKey);
    if (status?.loaded) {
      const tier = resolutionFor(status.base_repo ?? status.repo_id ?? "", {
        modelKind: status.model_kind,
        transformerQuant: status.transformer_quant,
        transformerQuantSource: status.resolved?.transformer_quant?.source,
      }).width;
      const allowed = status.conditioning?.reference_resolutions ?? [];
      if (!keepReferenceDetail || referenceResolution === null || !allowed.includes(referenceResolution)) {
        setReferenceResolution(
          chosenDetail !== null && allowed.includes(chosenDetail) ? chosenDetail : seedReferenceResolution(allowed, tier),
        );
      }
      const { maxSide } = sizeLimitsFrom(status.conditioning ?? null);
      setMatchResolution(
        chosenMatch !== null && chosenMatch <= maxSide
          ? chosenMatch
          : seedMatchResolution(smallEditStart(status) ?? tier, status.conditioning?.edit_output_resolution, maxSide),
      );
    }
  }

  if (keepReferenceDetail) setKeepReferenceDetail(false);

  const limitsKey =
    external || status?.loaded ? `${sizeLimits.multiple}|${sizeLimits.maxSide}|${sizeLimits.maxPixels}` : null;
  const refit = limitsKey !== null && limitsKey !== fittedLimits;
  if (refit) setFittedLimits(limitsKey);
  const openModel = openModelKey(external && externalModelId, status);
  const resized = sizeForModel({ width, height, aspect, portrait }, sizeChange, {
    key: workflow === "reference" ? (openModel ?? sizeChange?.key ?? null) : null,
    refit,
    editOutputResolution: conditioning?.edit_output_resolution,
    limits: sizeLimits,
  });
  if (resized) {
    const { size, change } = resized;
    setSizeChange(change);
    if (size.width !== width || size.height !== height) {
      const shape = "aspect" in size ? { key: size.aspect, portrait: size.portrait } : matchAspect(size.width, size.height);
      setWidth(size.width);
      setHeight(size.height);
      setAspect(shape.key);
      setPortrait(shape.portrait);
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
  const editOutput = editOutputSize(editSizing, sourceDims, editSize, loadedFamily);
  const processorNote =
    !external && busy === null && (workflow === "edit" || workflow === "reference") && sourceDims
      ? processorEditNote(status, workflow === "reference" ? { width, height } : unifiedEdit ? editSize : sourceDims)
      : null;
  const processorNotesSaid = useRef(new Set<string>());
  useEffect(() => {
    const note = `${buildKey}|${processorNote?.description}`;
    if (!active || !processorNote || processorNotesSaid.current.has(note)) return;
    processorNotesSaid.current.add(note);
    toast.info(processorNote.title, { id: "images-edit-on-processor", description: processorNote.description, duration: 12_000 });
  }, [active, buildKey, processorNote]);
  const officialPresets = useMemo(
    () => familyPresetsWithin(loadedFamily, sizeLimits),
    [loadedFamily, sizeLimits],
  );
  const presetsCopy = familyPresetsCopy(loadedFamily);
  const showOfficialPresets = !external && sizeLimits.maxSide > MAX_OUTPUT_DEFAULT && officialPresets.length > 0;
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
  const onLocalizedLayer = useCallback((layer: PaintedLayer | null) => setLocalizedLayer(layer), []);
  const onLocalizedColors = useCallback((names: string[]) => setLocalizedColors(names), []);

  // A picture still being read keeps its place in the panel, also when one before it is removed.
  const readReference = (place: number, read: () => Promise<string>) => {
    const places = referencePlaces.current;
    const slot = [...places].find(([, at]) => at === place)?.[0] ?? `reference ${places.size}`;
    places.set(slot, place);
    void arriving.pick(slot, read, (dataUrl) => {
      const at = places.get(slot);
      sources.keep(useImageWorkflowStore.getState().workflow);
      flushSync(() =>
        setReferenceImages((prev) =>
          at !== undefined && prev[at] === "" ? prev.map((p, j) => (j === at ? dataUrl : p)) : [...prev, dataUrl],
        ),
      );
    });
  };
  const controlOn = (read: () => Promise<string>) => void arriving.pick("control", read, setControlImage);
  const keepReferences = (stays: (img: string, place: number) => boolean, added: string[] = []) => {
    const kept = referenceImages.flatMap((img, j) => (stays(img, j) ? [j] : []));
    for (const [slot, at] of referencePlaces.current) {
      if (at >= 0 && !kept.includes(at)) arriving.drop(slot);
      referencePlaces.current.set(slot, kept.indexOf(at));
    }
    setReferenceImages((prev) => [...prev.filter((_, j) => kept.includes(j)), ...added]);
  };
  const filledOrRead = (img: string, place: number) =>
    img !== "" || arriving.slots.some((slot) => referencePlaces.current.get(slot) === place);
  const removeReference = (place: number) => keepReferences((_, j) => j !== place);

  const renderAdditionalImages = (numberOf: (i: number) => number, hint: string) => (
    <>
      {referenceImages.map((img, i) => (
        <PanelField key={i} label={`${imageWord} ${numberOf(i)}`} hint={hint}>
          <div className="space-y-1.5">
            <ImageDropzone
              value={img}
              onChange={(v) =>
                setReferenceImages((prev) => prev.map((p, j) => (j === i ? (v ?? "") : p)))
              }
              onRead={(read) => readReference(i, read)}
              removeLabel={`Remove ${imageWord.toLowerCase()} ${numberOf(i)}`}
              cropSubject={`${imageWord} ${numberOf(i)}`}
            />
            <Button
              type="button"
              variant="secondary"
              size="sm"
              className="w-full"
              onClick={() => removeReference(i)}
            >
              <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
              Remove {imageWord.toLowerCase()} {numberOf(i)}
            </Button>
          </div>
        </PanelField>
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
      <PanelField
        label="Reference detail"
        hint="The resolution every input image is resized to (by area) before the model reads it. Separate from the output size: higher keeps more detail from the inputs and costs more memory and time for every image. High (2048) with many images needs a large GPU."
      >
        <Select
          value={String(referenceResolution)}
          onValueChange={(v) => {
            setReferenceResolution(Number(v));
            setChosenDetail(Number(v));
          }}
        >
          <SelectTrigger aria-label="Reference detail">
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="create-menu">
            {referenceResolutions.map((r) => (
              <SelectItem key={r} value={String(r)}>
                {REFERENCE_DETAIL_LABELS[r] ?? String(r)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </PanelField>
    ) : null;

  const sizeFromSource =
    workflow === "inpaint" ||
    workflow === "extend" ||
    workflow === "upscale" ||
    (workflow === "edit" && !unifiedEdit);
  const sizeHint =
    workflow === "transform"
      ? "The largest the result can be. The source is scaled down to fit inside this box and keeps its shape."
      : `Sizes run from ${MIN_DIM} to ${sizeLimits.maxSide} pixels in steps of ${sizeLimits.multiple}${sizeLimits.maxPixels < sizeLimits.maxSide * sizeLimits.maxSide ? `, up to ${(sizeLimits.maxPixels / 1e6).toFixed(1)} megapixels` : ""}. Most models are trained around 1 megapixel, so much larger sizes can look worse.`;
  const sizeControls = (
    <>
      <RatioTiles
        value={aspect}
        portrait={portrait}
        onPick={(key, turned) => {
          const [a, b] = ASPECT_RATIOS[key];
          const next = matchSourceSize(turned ? b : a, turned ? a : b, Math.sqrt(width * height), sizeLimits);
          chooseSize();
          setWidth(next.width);
          setHeight(next.height);
          setAspect(key);
          setPortrait(turned);
        }}
      />
      {(!hosted || hosted.size_limits) && (
        <SizeBoxes
          width={
            <DimensionSelect
              label="Width"
              value={width}
              active={active}
              onChange={(v) => applyDimensions(v, height)}
              options={dimOptions(sizeLimits)}
              snap={(n) => snapDim(n, sizeLimits)}
            />
          }
          height={
            <DimensionSelect
              label="Height"
              value={height}
              active={active}
              onChange={(v) => applyDimensions(width, v)}
              options={dimOptions(sizeLimits)}
              snap={(n) => snapDim(n, sizeLimits)}
            />
          }
          onFlip={flipDimensions}
        />
      )}
      {showOfficialPresets && (
        <PanelSelect
          label={presetsCopy.label}
          hint={presetsCopy.hint}
          value=""
          placeholder="Choose"
          onChange={(v) => {
            const preset = officialPresets.find((p) => `${p.width}x${p.height}` === v);
            if (!preset) return;
            chooseSize();
            setWidth(preset.width);
            setHeight(preset.height);
            const m = matchAspect(preset.width, preset.height);
            setAspect(m.key);
            setPortrait(m.portrait);
          }}
          options={officialPresets.map((p) => [
            `${p.width}x${p.height}`,
            `${p.label} (${p.width} × ${p.height})`,
          ])}
        />
      )}
    </>
  );

  const tierNow = { width, height, steps: effectiveSteps, guidance: effectiveGuidance };
  const recommended = shownSettings?.recommended;
  const tiers = qualityTiers(
    recommended
      ? { ...recommended, width: recommended.width ?? 1024, height: recommended.height ?? 1024 }
      : imageDefaultRecipe,
    maxSteps ?? STEPS_REQUEST_MAX,
  );
  const settingsChanged =
    effectiveSteps !== imageDefaultRecipe.steps ||
    effectiveGuidance !== imageDefaultRecipe.guidance ||
    sizeChanged({ width, height }, imageDefaultRecipe, ownStartSize && !remote);
  const applyModelSettings = (recipe: Recipe) => {
    const size =
      recipe.width && recipe.height
        ? { width: recipe.width, height: recipe.height }
        : { width: DEFAULT_RESOLUTION.width, height: DEFAULT_RESOLUTION.height };
    const show = (next: Omit<Recipe, "source"> & { width: number; height: number }) => {
      if (!sameSize(next, tierNow)) {
        sizeChosen.current = false;
        pageSize.current = { width: next.width, height: next.height, fromLoad: false };
      }
      applyRecipe(next);
    };
    if (recipe.source === "saved") {
      show({ ...recipe, ...size });
      return;
    }
    const next = tierSettings(
      { id: "recommended", label: "", steps: recipe.steps, guidance: recipe.guidance, area: size.width * size.height },
      tierNow,
      sizeLimits,
    );
    show(next);
  };
  const draftCapable = !external && Boolean(status?.loaded) && isWorkflowEnabled("upscale", supported);
  const canDraft = draftCapable && workflow === "create";
  const drafting = draftFirst && canDraft;
  const shownTiers = tiers.filter((tier) => tier.id !== "draft");
  const applyTier = (id: string) => {
    const tier = tiers.find((t) => t.id === id);
    if (!tier) return;
    const next = tierSettings(tier, tierNow, sizeLimits);
    setSteps(next.steps);
    setGuidance(next.guidance);
    if (!sameSize(next, tierNow)) chooseSize();
    setWidth(next.width);
    setHeight(next.height);
  };

  const computerProblem = loadsPick
    ? `${computerLoads.load?.label} is still loading on the other computer.`
    : lost
    ? `${lost.provider_name} cannot make images right now. Pick another model under Run on, or wait for it.`
    : checkingPick || (externalModelId !== null && !external && !loadKnown)
      ? "Checking the connected model…"
      : null;
  const runsHere = externalModelId === null;
  const modelShown = status?.loaded ? status.model_ref : null;
  const handleGenerate = useCallback(async (toQueue = false, submitted?: GenerateForm) => {
    const form = submitted ?? generateForm;
    const {
      workflow, prompt, negativeChoice, width, height, guidance, seed, pickedBatchSize, count, loras,
      input, maskImage, referenceImages, strength, inpaintStrength,
      extendPct, extendSides, upscaleFactor, upscaleStrength, editSizing,
      upscaleModel, matchResolution, referenceResolution, pickedLocalizedMode, localizedLayer,
      maskBlur, inpaintOnlyMasked, inpaintPadding, hires, detailerOn, detailerOptions, sdChoice,
      controlnetId, controlImage, controlType, controlStrength, draftFirst,
    } = form;
    const effectiveSteps = maxSteps === null ? form.steps : Math.min(form.steps, maxSteps);
    const viewerEdit = explainedEdit(input?.viewerEdit, prompt, workflow);
    const initImage = viewerEdit?.marked ?? input?.image ?? null;
    const localizedMode = viewerEdit ? null : localizedModeFor(pickedLocalizedMode);
    const cfg = guidanceFixed ? effectiveGuidance : guidance;
    const negativeEngaged = negativeEngagedFor(cfg, form);
    const controlnetEngaged = controlnetRuns(form);
    const maxExtras = maxAdditionalImages(conditioning, workflow === "edit" && unifiedEdit ? localizedMode : null);
    const drafting = draftFirst && draftCapable && workflow === "create";
    const fastCfgShown = fastCfgAvailable(status, cfg, Boolean(external));
    const loraReload = loraReloadFor(loras);
    // Before any refusal, or they reach the next run.
    const exact = exactCaption.current;
    exactCaption.current = null;
    const vary = sdCaps?.variation_seed ? varyOnce.current : null;
    varyOnce.current = null;
    const batchSize = Math.min(vary?.batchSize ?? pickedBatchSize, maxBatch);
    // Vary, Compare and Queue land here too: none may run here for a computer that went away.
    if (computerProblem) {
      toast.error(computerProblem);
      return;
    }
    if (!external && quantRevert.current) {
      toast.info("Finish switching models first", { description: "Generate turns back on once the new model has loaded." });
      return;
    }
    if (!external && loraReload) {
      toast.error(LORA_RELOAD_TITLE, {
        description: loraReload,
        action: { label: LORA_RELOAD_ACTION, onClick: () => reloadWithLoras(false) },
      });
      return;
    }
    const allowOversizedSent = allowOversizedField(allowOversized, oversizedOnce.current) === true;
    oversizedOnce.current = false;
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
    let editFit = editSize;
    try {
      if (submitted && unifiedEditRun) {
        const source = await loadImage(initImage!);
        editFit = resolveEditSize(
          editSizing,
          { width: source.naturalWidth, height: source.naturalHeight },
          matchResolution,
          { width, height },
          sizeLimits,
          loadedFamily,
        );
      }
      if (isTransform) {
        condInit = initImage ?? undefined;
        condStrength = strength;
      } else if (isInpaint) {
        condInit = initImage ?? undefined;
        condMask = maskImage?.png();
        condStrength = inpaintStrength;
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
              ? { mode: localizedMode, image: localizedLayer.png() }
              : null,
        });
      } else if (isEdit) {
        condFields = { workflow: "edit", init_image: initImage ?? undefined };
      }
    } catch {
      toast.error(
        isInpaint || (unifiedEditRun && localizedMode)
          ? "Could not prepare the painted area"
          : "Could not prepare the source image",
      );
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
    // A compare Var. strength axis can engage variation while the form's strength is 0.
    const checkVariation = varying || (compareOnce.current !== null && Boolean(sdCaps?.variation_seed));
    if (checkVariation && runChoice.variationSeed.trim() && parseVariationSeed(runChoice.variationSeed) === null) {
      toast.error("Variation seed must be an integer from 0 to 4294967295");
      return;
    }
    const baseVariationSeed = varying
      ? (parseVariationSeed(runChoice.variationSeed) ?? randomVariationSeed())
      : null;

    const sent = unifiedEditRun ? editFit : fitSize(width, height, sizeLimits);
    const w = sent.width;
    const h = sent.height;
    const omitSize = unifiedEditRun && editSizing === "source" && matchSizeOmitted(loadedFamily);
    if (!submitted && (!unifiedEditRun || editSizing === "custom")) {
      if (w !== width) setWidth(w);
      if (h !== height) setHeight(h);
    }

    const formRuns = Number.isFinite(count) && count >= 1 ? Math.floor(count) : 1;
    if (!submitted && formRuns !== count) setCount(formRuns);
    // Vary repeats the image's own recipe once, whatever the form asks for.
    const runs = vary ? 1 : formRuns;
    const compare = compareOnce.current;
    const runTotal = compare ? compare.cellCount : runs;

    // An explicit seed near 2**53-1 can overflow with run offsets and 422 a later run.
    if (!compare && baseSeed > Number.MAX_SAFE_INTEGER - (runs * batchSize - 1)) {
      toast.error("Seed too large for this run count and batch size; use a smaller seed");
      return;
    }

    const draft =
      drafting && !compare && !vary
        ? draftSettings({ width: w, height: h, steps: effectiveSteps, guidance: cfg }, sizeLimits)
        : null;

    const requestFor = (i: number): DiffusionGenerateRequest => {
      const runBaseSeed = varying ? baseSeed : baseSeed + i * batchSize;
      return compareRequest(compare, i, baseSeed, {
        prompt: prompt.trim(),
        negative_prompt: negativeEngaged ? requestedNegative(negativeChoice) : undefined,
        width: omitSize ? undefined : (draft?.width ?? w),
        height: omitSize ? undefined : (draft?.height ?? h),
        steps: draft?.steps ?? effectiveSteps,
        draft: draft ? { width: w, height: h, steps: effectiveSteps } : undefined,
        guidance: cfg,
        seed: runBaseSeed,
        seed_is_random: seedPicked || compare ? undefined : true,
        batch_size: batchSize,
        source_image_id: usesInit ? (input?.galleryId ?? undefined) : undefined,
        ...(viewerEdit && {
          init_has_marks: true,
          source_image: input?.galleryId ? undefined : input?.image,
          saved_prompt: prompt.trim() === viewerEdit.instruction.trim() ? viewerEdit.title : undefined,
        }),
        snapback: isEdit ? snapbackRequest(snapback, snapbackDefault, modelSnapback) : undefined,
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
          // Compare cells share the form's variation seed so only the swept setting differs.
          baseVariationSeed !== null ? (baseVariationSeed + (compare ? 0 : i * batchSize)) % 2 ** 32 : null,
          varying,
          !controlnetEngaged,
        ),
        ...shiftRequestFields(shiftControl, shiftValue),
        ...fastCfgRequestFields(fastCfgShown, fastCfgOn, fastCfgEnd),
        ...enhancePromptRequestField(upsamplerCapability, enhanceOn && exact === null),
        ...(exact !== null && exact !== prompt.trim() ? { prompt: exact, saved_prompt: prompt.trim() } : {}),
        ...condFields,
        extend_canvas: isExtend ? { percent: extendPct, ...extendSides } : undefined,
        ...detailerRequestField(detailerOn, detailerReady, detailerOptions),
        // Gated on loraCapable: a restore can leave adapters in state.
        loras: (() => {
          if (!loraCapable) return undefined;
          const active = loras
            .map((l) => ({ id: l.id.trim(), weight: l.weight }))
            .filter((l) => l.id && l.weight > 0);
          // [] (not omitted): the server reads an omitted list as the load's adapters.
          return active;
        })(),
        controlnet:
          controlnetCapable && controlnetOffered(controlnetId) && controlImage && workflow === "create"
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

    saveLastPrompt(`images:${workflow}`, prompt);
    usedPrompts.current = { ...usedPrompts.current, [workflow]: prompt };
    if (toQueue && !compare && !external) {
      let taken = 0;
      try {
        for (; taken < runs; taken++) queuedHere.current.add((await enqueueDiffusionImage(requestFor(taken), modelShown)).id);
      } catch (err) {
        if (taken > 0 && !vary) {
          const left = runs - taken;
          setCount(left);
          setSeed((now) => remainingSeed(now, seed, varying ? baseSeed : baseSeed + taken * batchSize));
          if (baseVariationSeed !== null) {
            const next = (baseVariationSeed + taken * batchSize) % 2 ** 32;
            setSdChoice((now) => ({ ...now, variationSeed: remainingSeed(now.variationSeed, sdChoice.variationSeed, next) }));
          }
          toast.info(
            `${taken * batchSize} of ${runs * batchSize} images were queued. The number of images is now set to the ${left * batchSize} that ${left * batchSize === 1 ? "is" : "are"} left.`,
          );
        }
        toast.error(err instanceof Error ? err.message : "Could not queue the generation");
        void refreshStatus();
      }
      return;
    }
    followingJob.current = null;
    localRun.current = true;
    setPickedDuringRun(false);
    setStageView("result");
    startedAt.current = performance.now();
    setBusy("generating");
    setGenDone(0);
    setGenTotal(runTotal);
    setGenStep(null);
    cancelRequested.current = false;
    setStopping(false);
    cancelAcked.current = false;
    cancelInFlight.current = null;
    cancelAbort.current?.abort();
    cancelAbort.current = null;
    runToken.current += 1;
    let pollInFlight = false;
    const watchFinished = createFinishedImageWatch(showFinished);
    const pollGenerateOnce = async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        const pending = pendingGallery.current;
        const p = await getGenerateProgress(connectionRun.current?.sequence);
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
    // Captured before the first POST: settleLostGeneration takes a record outside this set as proof.
    const knownIds = new Set(galleryCache.images.map((image) => image.id));
    // Not crypto.randomUUID: a LAN Studio over plain http is not a secure context.
    const sequenceId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    connectionRun.current = external ? { sequence: sequenceId } : null;
    ownRun.current = external ? null : sequenceId;
    if (external) storeConnectionRun(sequenceId);
    const endSequence = !external && runTotal > 1 ? endSequenceWithPage(sequenceId) : null;
    let runsLeft = runTotal;
    const showOnWall = () => {
      if (runsLeft > 0) void useLibraryStore.getState().refresh();
    };
    try {
      for (let i = 0; i < runTotal; i++) {
        // Backend cancel reaches only the denoise in flight, so stop issuing runs here.
        if (
          !shouldContinueGenerating({
            mounted: isMounted.current,
            stopRequested: cancelRequested.current,
          })
        )
          break;
        // Include pages loaded by earlier runs before freezing the baseline.
        galleryCache.images.forEach((image) => knownIds.add(image.id));
        const probeBaseline = newRecordProbeBaseline(
          galleryCache.images,
          galleryCache.hasMore,
          knownIds,
        );
        // Offset by batch size: the native engine seeds image j at seed+j.
        const runBaseSeed = varying ? baseSeed : baseSeed + i * batchSize;
        let res: DiffusionGenerateResponse;
        const pending = createGalleryIdleRefresh<GalleryImage>(refreshLoadedGallery);
        pendingGallery.current = pending;
        try {
          const sent = generateDiffusionImage(requestFor(i), { id: sequenceId, more: i < runTotal - 1 }, external ? null : modelShown);
          const order = external
            ? followOrder(sent, (reason) =>
                // Same id: it replaces the notice that promised the image.
                modelErrorToast(translate("imageStop.failed", { reason }), { id: ORDERED_NOTICE.id }),
              )
            : null;
          leaveOrder.current = order?.leave ?? null;
          res = await (order?.result ?? sent);
        } catch (err) {
          // The tunnel caps responses near 100s; retrying would duplicate the work.
          if (!(err instanceof GenerateResponseLostError)) throw err;
          runsLeft -= 1;
          await settleLostGeneration(() => isMounted.current, probeBaseline, pending.sawActive);
          if (!isMounted.current) break;
          await loadGallery();
          showOnWall();
          const gained = recoveredGalleryItems(probeBaseline, [...galleryCache.images, ...pending.archived()]);
          compare?.onImages(i, gained);
          gained.forEach((image) => knownIds.add(image.id));
          const gainedAt = Math.max(0, ...gained.map((image) => image.created_at));
          if (!cloud && gainedAt >= sessionSeedAt.current) {
            sessionSeedAt.current = gainedAt;
            setSessionSeed(compare?.sentSeed(i) ?? runBaseSeed);
          }
          setGenDone(i + 1);
          continue;
        } finally {
          pendingGallery.current = null;
          leaveOrder.current = null;
        }
        runsLeft -= 1;
        if (!isMounted.current) break;
        // Not prepended: new images are unpinned and sort after the pinned group.
        stripEpoch.current += 1;
        const visibleImages = pending.remaining(res.images);
        setImages((prev) => mergeGenerated(prev, visibleImages));
        showOnWall();
        res.images.forEach((image) => knownIds.add(image.id));
        if (visibleImages[0] && !pickedDuringRunRef.current) {
          setSelectedId(visibleImages[0].id);
          setUploadOnStage(false);
          uploadAside.current = false;
          sources.finished(visibleImages[0].id, recipeWorkflowTab(visibleImages[0].workflow), useImageWorkflowStore.getState().workflow);
        }
        const runSeed = lastSeedOf(res.images);
        const runAt = Math.max(0, ...res.images.map((image) => image.created_at));
        // A late reply never replaces the seed of a queued run that finished after it.
        if (runSeed !== null && runAt >= sessionSeedAt.current) {
          sessionSeedAt.current = runAt;
          setSessionSeed(runSeed);
        }
        if (enhanceOn && exact === null && upsamplerCapability.supported) {
          const outcome = res.images[0]?.prompt_enhancement;
          setUnenhancedRuns((n) => (outcome === "unavailable" ? n + 1 : 0));
          const tell = (notice: ReturnType<typeof enhancementNotice>) => {
            if (notice) toast.info(notice.title, { id: "prompt-enhancement-notice", description: notice.description });
          };
          if (outcome === "unavailable") {
            void getPromptUpsamplerStatus(undefined, status?.family)
              .then((upsampler) => tell(enhancementNotice(outcome, upsampler, usesInit)))
              .catch(() => {});
          } else tell(enhancementNotice(outcome));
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
        if (hosted && res.images.length < batchSize && !cancelRequested.current) {
          toast.warning(`${hosted.label} made ${res.images.length} of ${batchSize} images`, {
            description: "The others were refused or failed.",
          });
        }
        compare?.onImages(i, pending.available(res.images));
        setGenDone(i + 1);
      }
    } catch (err) {
      setStageView("paint");
      if (batchSize > 1 && isMounted.current) refreshLoadedGallery();
      const msg = err instanceof Error ? err.message : "Image generation failed";
      const report = shouldReportGenerateError({
        message: msg,
        stopRequested: cancelRequested.current && cancelAcked.current,
        onComputer: Boolean(hosted?.remote),
      });
      const offerAnyway = report && shouldOfferGenerateAnyway({ error: err, allowOversizedSent });
      // A queued compare retry would run after the grid ended, as a plain generation.
      if (offerAnyway && compare) {
        toast.error(MEMORY_REFUSAL_TITLE, {
          description: `${msg} To run the grid anyway, turn on "${ALLOW_OVERSIZED_LABEL}" and generate it again.`,
          duration: 20_000,
        });
      } else if (report && err instanceof LoraReloadRefusalError && !compare && !vary) {
        setLoraRefusal({ message: msg, form });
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
              setOversizedRetryQueued(form);
            },
          },
        });
      } else if (report)
        modelErrorToast(msg, { action: generationFailureLogsAction(msg) });
    } finally {
      endSequence?.(runsLeft === 0);
      if (ownRun.current === sequenceId) ownRun.current = null;
      forgetConnectionRun(sequenceId);
      if (genPollTimer.current) clearInterval(genPollTimer.current);
      genPollTimer.current = null;
      if (genVisibilityListener.current) {
        document.removeEventListener("visibilitychange", genVisibilityListener.current);
        genVisibilityListener.current = null;
      }
      cancelRequested.current = false;
      // Await on every exit: a run can change status, so Generate could 409.
      if (isMounted.current) await refreshStatus();
      setBusy((prev) => (prev === "generating" ? null : prev));
      setGenDone(null);
      setGenStep(null);
      setStopping(false);
    }
  }, [sources, setGenStep, computerProblem, modelShown, external, cloud, hosted, connectionChoices, snapback, snapbackDefault, modelSnapback, loraReloadFor, reloadWithLoras, allowOversized, livePreview, enhanceOn, upsamplerCapability, restoredSampler, samplerModelKey, samplerOptions, samplerChoice, sdCaps, shiftControl, shiftValue, fastCfgOn, fastCfgEnd, effectiveGuidance, onlyMaskedSupported, upscaleModels, hiresCapability, loraCapable, controlnetCapable, controlnetOffered, ensureSrc, loadGallery, refreshLoadedGallery, refreshStatus, unifiedEdit, multiImageEdit, conditioning, editSize, sizeLimits, detailerReady, loadedFamily, generateForm, guidanceFixed, negativeEngagedFor, draftCapable, status, controlnetRuns, localizedModeFor, maxBatch, maxSteps]);

  // Latch before the POST, so a multi-run stops even if it loses the race.
  const handleCancelGenerate = useCallback(async () => {
    if (isSecondClick(startedAt.current, performance.now())) return;
    cancelRequested.current = true;
    setStopping(true);
    // One Stop at a time: a second POST would hit whatever is active on arrival.
    const token = runToken.current;
    if (cancelInFlight.current === token) return;
    cancelInFlight.current = token;
    const abort = new AbortController();
    cancelAbort.current = abort;
    try {
      const followed = followingJob.current;
      const { cancelled, ordered = 0 } = followed
        ? { cancelled: (await cancelDiffusionQueueJob(followed)).status !== "done", ordered: 0 }
        : connectionRun.current
          ? await cancelConnectionImageGeneration(abort.signal, connectionRun.current.sequence)
          : { ...(await cancelDiffusionGeneration(abort.signal, ownRun.current)), ordered: 0 };
      if (runToken.current !== token) return;
      cancelAcked.current = Boolean(cancelled);
      if (!cancelled) setStopping(false);
      if (ordered > 0) {
        leaveOrder.current?.();
        toast.info(stillOrderedNotice(ordered), ORDERED_NOTICE);
        watchArriving();
      }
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
  }, [watchArriving]);

  const handleQueue = useCallback(async (submitted?: GenerateForm) => {
    if (isSecondClick(startedAt.current, performance.now())) return;
    if (!imagePresets.hydrated) return;
    if (tryLoras) {
      offerLoraReload(loraReloadReason(status, loras) ?? "");
      return;
    }
    await handleGenerate(true, submitted);
    await imageQueue.refresh();
  }, [handleGenerate, imagePresets.hydrated, imageQueue.refresh, tryLoras, offerLoraReload, status, loras]);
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

  const [compareRun, setCompareRun] = useState<CompareRun | null>(null);
  const runCompare = useCallback(
    async (run: CompareRun) => {
      // Wait for presets: stored values must replace default steps / size first.
      if (busy !== null || !imagePresets.hydrated) return;
      compareOnce.current = run;
      setCompareRun(run);
      startRun("image");
      try {
        await handleGenerate();
      } finally {
        compareOnce.current = null;
        setCompareRun(null);
      }
    },
    [busy, handleGenerate, imagePresets.hydrated, startRun],
  );
  const compareAvailable = runsHere && Boolean(status?.loaded) && workflow === "create";
  const canQueue = runsHere && Boolean(status?.loaded);
  const noModel = status !== null && !status.loaded && !external && !rememberedModel && busy === null;
  const upscaled = workflow === "upscale" && sourceDims ? upscaledSize(sourceDims, upscaleFactor) : null;
  const needsPaint = workflow === "inpaint" && Boolean(initImage) && !maskImage;
  const toolOnOtherEngine = otherEngineTools.includes(workflow);
  const toolProblem = missingToolNotice(workflow, supported, toolOnOtherEngine);
  const engineSetting = useRef<HTMLDivElement>(null);
  const openEngineSetting = () => {
    const view = useCreateView.getState();
    view.setPanelOpen(true);
    view.setAdvancedOpen(true);
    requestAnimationFrame(() => engineSetting.current?.scrollIntoView({ block: "center" }));
  };
  const gateInput = {
    busy,
    presetsHydrated: imagePresets.hydrated,
    loaded: Boolean(status?.loaded),
    canRecallModel: Boolean(rememberedModel),
    external: Boolean(external),
    switching: pickInFlight,
    loraReload,
    loraNote: tryLoras ? LORA_MAY_FIT_NOTE : null,
    queueWaiting,
    canQueue,
    computerProblem,
    toolProblem,
    missing:
      workflow !== "create" && !initImage
        ? // The prompt bar shows where it goes.
          ""
        : needsPaint
          ? // The empty prompt bar says so, and the arrow does once there is text.
            ""
        : workflow === "upscale" && sourceDims && !upscaled
          ? "This picture is already as large as it can get."
          : prompt.trim()
            ? null
            : "",
  };
  const generateButton = generateGate(gateInput);
  const pressGate = generateGate({ ...gateInput, missing: prompt.trim() ? null : "" });
  const canPress = pictureComing && pressed === null && !pressGate.disabled && pressGate.action !== "reload";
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
    const full = { ...size, steps: effectiveSteps, guidance: 0 };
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
  }, [cloud, batchSize, controlnetEngaged, count, detailerOn, drafting, editSize, external, height, hires, hiresCapability, images, effectiveSteps, sizeLimits, sourceDims, status, unifiedEdit, width, workflow]);
  const compareSdControls = sdCaps;
  const compareContext = useMemo<CompareContext>(
    () => ({
      prompt,
      negativePrompt: shownNegative(negativeChoice, toolNegative),
      negativeCleared: toolNegative !== "" && negativeChoice === "",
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
      controlnetEngaged,
    }),
    // samplerChoice is rebuilt every render; only its two fields matter.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [prompt, negativeChoice, toolNegative, negativeCapable, negativeMinGuidance, guidanceFixed, effectiveGuidance, samplerOptions, samplerChoice.sampler, samplerChoice.scheduleType, shiftControl, cfgIntervalSupported, loraCapable, loras, availableLoras, compareSdControls, controlnetEngaged, hires, hiresCapability, workflow, detailerOn, detailerReady, detailerOptions],
  );

  const handleGenerateWithRecall = useCallback(async (submitted?: GenerateForm) => {
    if (busy !== null || !imagePresets.hydrated) return;
    if (external) {
      await handleGenerate(false, submitted);
      return;
    }
    // The reload applies the current LoRAs: only a picture made with them can follow it.
    if (status?.loaded && (!submitted || submitted.loras === loras) && loraReload) {
      reloadWithLoras(true, submitted);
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
      await handleGenerate(false, submitted);
      return;
    }
    if (!rememberedModel || !(submitted ?? generateForm).prompt.trim()) {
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
      form: { atPress: submitted ?? generateForm, meanwhile: generateForm },
      allowOversized: oversizedOnce.current,
    };
    const recalled = recalledComponentFiles(rememberedModel);
    const started = await handleLoad(
      rememberedModel.repoId,
      { kind: rememberedModel.kind, filename: rememberedModel.filename, displayRepoId: rememberedModel.displayRepoId },
      {
        ...currentLoadAdvanced(rememberedModel.repoId, false, true, rememberedModel),
        family_override: rememberedModel.familyOverride,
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
    generateForm,
    handleGenerate,
    handleLoad,
    imagePresets.hydrated,
    loraReload,
    loras,
    reloadWithLoras,
    rememberedModel,
    status,
  ]);
  useEffect(() => {
    if (!shouldRunQueuedOversizedRetry({ queued: oversizedRetryQueued !== null, busy })) return;
    setOversizedRetryQueued(null);
    oversizedOnce.current = true;
    void handleGenerateWithRecall(oversizedRetryQueued ?? undefined).finally(() => {
      oversizedOnce.current = false;
    });
  }, [oversizedRetryQueued, busy, handleGenerateWithRecall]);
  useEffect(() => {
    if (loraRefusal === null || busy !== null) return;
    setLoraRefusal(null);
    if (tryLoras) reloadWithLoras(true, loraRefusal.form.loras === loras ? loraRefusal.form : undefined);
    else offerLoraReload(loraRefusal.message);
  }, [loraRefusal, busy, tryLoras, loras, reloadWithLoras, offerLoraReload]);

  const offersVary = runsHere && Boolean(status?.loaded && sdCaps?.variation_seed);
  // Vary runs the image's own recipe, not the form: restore it, then generate once the form has rendered.
  const [varyQueued, setVaryQueued] = useState(false);
  const handleVary = useCallback(
    (image: GalleryImage) => {
      if (busy !== null || !sdCaps?.variation_seed) return;
      const blocked = canVaryImage(image, status?.display_repo_id ?? status?.repo_id ?? null)
        ? varyBlockedReason(image, loraCapable, sdCaps, status ?? {})
        : "Only an image this model made from a prompt can be varied.";
      if (blocked) {
        toast.info(blocked);
        return;
      }
      varyOnce.current = {
        seed: image.seed,
        batchSize: image.batch_size ?? 1,
        variationSeed: randomVariationSeed(),
        strength: sdCaps.vary_strength ?? FALLBACK_VARY_STRENGTH,
      };
      restoreSettings(image, true, "vary");
      setViewing(null);
      startRun("image");
      setVaryQueued(true);
    },
    [busy, loraCapable, restoreSettings, sdCaps, setViewing, startRun, status],
  );
  useEffect(() => {
    if (!varyQueued || busy !== null) return;
    setVaryQueued(false);
    void handleGenerate();
  }, [varyQueued, busy, handleGenerate]);

  useEffect(() => {
    const pending = pendingRecalledGeneration.current;
    if (!pending) return;
    if (pending.load !== "next" && pending.load !== loadSeq.current) {
      pendingRecalledGeneration.current = null;
      return;
    }
    if (pending.load === "next" || busy !== null || !status?.loaded) {
      pending.form.meanwhile = generateForm;
      return;
    }
    pendingRecalledGeneration.current = null;
    if (externalModelId !== null) return;
    const asked = submittedForm(pending.form, generateForm);
    const offered = offeredWorkflows(null, status.workflows ?? []) ?? [];
    const tool = asked.input ? toolForPicture(asked.workflow, offered) : offered.find((id) => id === asked.workflow);
    const submitted = tool && { ...asked, workflow: tool };
    if (!submitted) {
      toast.info(
        "Choose a workflow supported by the loaded model before generating.",
      );
      return;
    }
    if (!matchesRememberedModel(pending.model, status)) return;
    oversizedOnce.current = pending.allowOversized === true;
    void handleGenerate(false, submitted).finally(() => {
      oversizedOnce.current = false;
    });
  }, [busy, externalModelId, generateForm, handleGenerate, status]);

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
    if (supported.includes(workflow)) return;
    // A deploy opened Create: the tools of the model it replaces, in use or just gone, do not count.
    const replaced = (pickInFlight && pendingDeploy.current) || supported !== useImageWorkflowStore.getState().supported;
    if (workflow === "create" && replaced) return;
    const tool = toolForModel(workflow, supported, { hasPicture: Boolean(initImage), autoPicked });
    if (!tool) return;
    if (initImage && toolForPicture(workflow, supported)) {
      sources.move(tool);
      setPrompts((now) => (now[workflow].trim() ? { ...now, [workflow]: "", [tool]: now[workflow] } : now));
    }
    autoPickWorkflow(tool);
  }, [supported, workflow, autoPicked, autoPickWorkflow, pageMode, initImage, sources, pickInFlight]);

  const activeWorkflowTab =
    WORKFLOW_TABS.find((t) => t.id === workflow) ?? WORKFLOW_TABS[0];

  const loadControls = (
    <>
      <PanelSelect
        label="Speed"
        hint="Auto picks per model: GGUF compiles at load; a dense model keeps the first two images exact and eager, then compiles from the 3rd (~2x from there). eager = fused kernels, no compile. default/max add torch.compile (max also TF32 + fused QKV, plus the step cache on 20+ step models)."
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
      {!status?.loaded
      || (sendsTransformerQuant(status.model_kind, status.repo_id ?? "")
          && !isNativeEngineStatus(status)) ? (
        <PanelSelect
          label="Precision"
          hint="How the model computes. Auto picks per model and GPU: usually Fast FP8 (INT8, or FP8 where the card has it), quantising the transformer onto low-precision tensor cores, but it keeps BF16 for models where quantising was measured as no faster or visibly different, so Auto is not always the fastest choice. The loaded build reports what Auto picked. A GGUF pick reaches it by loading the FULL base model instead of the GGUF: Auto does that only with files that are already here and otherwise runs the GGUF as-is. An official pipeline is already dense and is quantised in place, or stays in plain BF16 on Auto. A precision you choose yourself is not swapped for another one: when the device or VRAM can't take it, Studio says so before the download, and Auto or Off runs the model. Off runs the checkpoint as-is."
          badge={<ResolvedBadge status={status} controlKey="transformer_quant" />}
          value={transformerQuant}
          onChange={(v) => setTransformerQuant(v as typeof transformerQuant)}
          options={[
            ["auto", "Auto (per model and GPU)"],
            ["none", "Off (run the checkpoint as-is)"],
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
          <span className="text-right text-ui-12 text-muted-foreground">The checkpoint&apos;s own</span>
        </PanelRow>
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
      <PanelSelect
        label="Text encoder precision"
        hint={`Shrinks the text encoder to save memory, at some cost to image quality. Default selects an encoder based on the model and available hardware. This may require additional files. Choose Dense (bf16) to use the original encoder.${encoderChoiceHints(encoderDenials, nvfp4Diffusion)} The loaded build below reports what was applied.`}
        badge={<ResolvedBadge status={status} controlKey="text_encoder_quant" />}
        value={textEncoderQuant}
        onChange={(v) => setTextEncoderQuant(v as typeof textEncoderQuant)}
        options={withPrecisionDenials(
          withNvfp4Option(
            [
              ["auto", "Default"],
              // Omitting the field doesn't mean dense: a family default can pick a scheme.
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
        hint="Static skip extrapolates middle steps on a fixed schedule (12+ steps) and keeps the compile and CUDA graph. Auto uses it for text-to-image, at or above the step count it was measured at, on the models where it stayed close to the full render: Qwen-Image, Qwen-Image-2.1, FLUX.1 Krea dev, FLUX.2 klein base 4B on every speed tier but Off/Eager, and FLUX.1 dev and HunyuanImage 2.1 on Max only. First-Block-Cache reuses the transformer tail across steps (~1.4x, larger quality cost); Auto turns it on for other many-step models on Max only. UNSLOTH_DIFFUSION_AUTO_STEP_SKIP=0 stops Auto from picking Static skip."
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
      <PanelSwitch
        label="CPU offload"
        hint="Offload to CPU to fit low-VRAM cards (slower). Overridden by Memory mode when that is not Auto."
        badge={<ResolvedBadge status={status} controlKey="cpu_offload" />}
        checked={cpuOffload}
        onChange={setCpuOffload}
      />
      {!external && imageGpuDevices.some(takesVramBudget) && (
        <VramBudgetControl image modelLoading={busy === "loading"} />
      )}
      {gpuChoices.length > 0 && (
        <PanelSelect
          label="GPU"
          hint={gpuChoices.some((d) => d.nativeOnly) ? NATIVE_IMAGE_GPU_HINT : `Which card this model loads on. Auto takes the card with the most free memory, or a clearly faster one that holds the model, and on a computer with several GPUs may put the text encoder, or a copy of the model for the guidance pass, on a second card. Picking a card keeps the whole model on that card. Multi-GPU means the cards inside this one computer: using two machines (for example two DGX Sparks) for one image is not part of this release. ${MULTI_GPU_BATCH_NOTE}`}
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
    <>
      <PanelSelect
      {...familySelect}
      onChange={familySelect.onValueChange}
      badge={<ResolvedBadge status={status} controlKey="family_override" />}
    />
      {!external && engineSelectVisible(status) && (
        <div ref={engineSetting} className="min-w-0">
          <PanelSelect
            label="Engine"
            hint={
              status?.gguf_diffusers_allowed === false
                ? needsPyTorch
                  ? ENGINE_HINT_NO_PYTORCH
                  : ENGINE_HINT_CPU_ONLY
                : status?.engine_forced
                  ? `${ENGINE_HINT} The server pins UNSLOTH_DIFFUSION_ENGINE=${status.engine_forced}, which wins over this choice.`
                  : ENGINE_HINT
            }
            badge={<ResolvedBadge status={status} controlKey="engine" />}
            value={hostEngineChoice(engineChoice, status) ?? "auto"}
            onChange={(v) => setEngineChoice(v as EngineChoice)}
            options={engineOptionsFor(status)}
          />
        </div>
      )}
      <PanelSelect
        label="When you pick a model"
        hint="Choose Download only to prepare the selected model and its required assets without loading it. Applies to the next model you select; progress and cancellation appear in Downloads."
        value={modelSelectionAction}
        onChange={(v) => setModelSelectionAction(v as typeof modelSelectionAction)}
        options={[
          ["load", "Load it"],
          ["download", "Only download it"],
        ]}
      />
      <PanelField label="Text encoder files" hint={COMPONENT_FILES_HINT}>
        <Textarea
          aria-label="Text encoder files"
          rows={1}
          spellCheck={false}
          placeholder="../text_encoders/clip_l.safetensors"
          value={textEncoderFiles}
          onChange={(e) => setTextEncoderFiles(e.target.value)}
          className="min-h-9 overflow-hidden rounded-[18px] py-[calc((var(--spacing)*9-2px-1lh)/2)] font-mono text-xs leading-5"
        />
      </PanelField>
      <PanelField label="VAE file" hint={COMPONENT_FILES_HINT}>
        <Input
          aria-label="VAE file"
          spellCheck={false}
          placeholder="../vae/ae.safetensors"
          value={vaeFile}
          onChange={(e) => setVaeFile(e.target.value)}
          className="h-9 font-mono text-xs"
        />
      </PanelField>
    </>
  );
  const runControls = (
    <>
      <PanelSwitch
        label="Live preview"
        hint={
          livePreviewUnavailable
            ? "The loaded model shows no preview while it denoises on this engine."
            : "Show a rough preview of the image while it denoises. Costs no measurable speed and never changes the final image."
        }
        checked={livePreview && !livePreviewUnavailable}
        disabled={livePreviewUnavailable}
        onChange={(on) => setLivePreviewOff(!on)}
      />
      <PanelSwitch
        label={ALLOW_OVERSIZED_LABEL}
        hint={ALLOW_OVERSIZED_HINT}
        checked={allowOversized}
        onChange={setAllowOversized}
      />
      {isOwner && swapSetting && (
        <PanelSwitch
          label="Swap models for chat images"
          hint={
            swapSetting.managed_by_env
              ? "Configured by UNSLOTH_CHAT_IMAGE_SWAP."
              : "Let chat load an image generator when you ask for an image, then resume with the same chat model."
          }
          checked={swapSetting.enabled}
          disabled={savingSwap || swapSetting.managed_by_env}
          onChange={toggleChatImageSwap}
        />
      )}
    </>
  );
  const sdControls = sdCaps && (
        <>
          {sdCaps.prompt_weighting && (
            <PanelSwitch
              label="Prompt weighting"
              hint={String.raw`AUTOMATIC1111 syntax: (word:1.2) weights a word, (word) is 1.1x, [word] is 1/1.1x, \( and \) type a literal bracket, BREAK starts a new 75-token chunk. Prompts past 75 tokens are encoded in chunks instead of cut off. A prompt without this syntax that fits in 75 tokens renders exactly as before. Off reads brackets as plain text.`}
              checked={sdChoice.promptWeighting}
              onChange={(on) => setSdChoice((c) => ({ ...c, promptWeighting: on }))}
            />
          )}
          {sdCaps.clip_skip && (
            <PanelSlider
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
            <PanelSlider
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
              <PanelSlider
                label="Variation strength"
                hint="Blends the seed's starting noise toward the variation seed's (AUTOMATIC1111 Variation seed): 0 = off, small values keep the composition, 1 = the variation seed alone. Text to image only. A batch keeps one seed and steps the variation seed."
                value={sdChoice.variationStrength}
                min={0}
                max={1}
                step={0.01}
                onChange={(v) => setSdChoice((c) => ({ ...c, variationStrength: v }))}
              />
              {sdChoice.variationStrength > 0 && (
                <PanelField label="Variation seed" hint="Leave empty for a random variation seed each run.">
                  <Input
                    placeholder="Random if empty"
                    value={sdChoice.variationSeed}
                    onChange={(e) => setSdChoice((c) => ({ ...c, variationSeed: e.target.value }))}
                    aria-label="Variation seed"
                  />
                </PanelField>
              )}
            </>
          )}
        </>
      );
  const runTitle =
    genDone === null
      ? undefined
      : (compareRun?.title(genDone) ?? (genTotal > 1 ? `Run ${Math.min(genDone + 1, genTotal)}/${genTotal}` : undefined));
  const stageShown = workflow !== "create";
  const wallShown = !stageShown || (!initImage && !selected && busy !== "generating");
  const showWall = () => setWorkflow("create");
  // It also comes back when the picture shown in its place is archived or deleted.
  const stageUpload = uploadOnStage || (initSourceId === null && selected?.id !== selectedId) || (viewerEdit && initSourceId === selected?.id) ? initImage : null;
  const sourceOnStage =
    !stagePreviewShown && (stageUpload !== null || (initSourceId !== null && initSourceId === selected?.id));
  const withImage = (item: LibraryItem, use: (image: GalleryImage) => unknown) =>
    void imageRecord(item.id.slice("image:".length)).then(use).catch((error) =>
      toast.error("Could not open the image", { description: error instanceof Error ? error.message : undefined }),
    );
  // Claimed at the click: a picture chosen while this one is looked up is the newer choice.
  const runFrom = (item: LibraryItem, use: (image: GalleryImage) => unknown) => {
    const claimed = ++editRequest.current;
    withImage(item, (image) => claimed === editRequest.current && use(image));
  };
  const saveAs = (item: LibraryItem, format: ImageExportFormat) =>
    withImage(item, (image) => downloadImage(image, format, srcById[image.id]));
  const outputRatio =
    workflow === "create" || workflow === "reference"
      ? width / height
      : sourceDims
        ? sourceDims.width / sourceDims.height
        : 1;
  const loadingThere = loadsPick ? computerLoads.load : null;
  const choosing = noModel && !pickInFlight && !loadingThere;
  const loadedName = useMemo(() => loadedMediaName(status), [status]);
  const loadedVariant = loadedMediaVariant(status);
  const listedModels = useMemo(
    () => [...externalModels, ...computerRows(unreachableComputers, downloadedThere)],
    [downloadedThere, externalModels, unreachableComputers],
  );
  const loadThere = (providerId: string, model: { id: string; label: string }) => {
    handleModelSelect(buildExternalModelId(providerId, model.id), { source: "external", isLora: false });
    computerLoads.start(providerId, model);
  };
  const pickListed = (id: string, meta: ModelSelectorChangeMeta) => {
    const toLoad = parseLoadChoice(id);
    if (!toLoad) return handleModelSelect(id, meta);
    if (busy !== null) return;
    if (computerLoads.load) {
      toast.error(`${computerLoads.load.label} is still loading. Cancel that first, or wait for it.`);
      return;
    }
    const model = findOffer(downloadedThere, toLoad);
    if (model) loadThere(toLoad.providerId, model);
  };
  const modelTools = useModelTools(imageCatalog, active && selectorOpen && workflow !== "create");
  const modelPicker = (
    <ComposerModel
      choosing={choosing}
      loading={busy === "loading" || loadingThere !== null}
      className={busy === "generating" ? NARROW_HIDDEN : undefined}
    >
      {busy === "loading" && closedLoad && (
        <LoadInlineStatus p={closedLoad} />
      )}
      {loadingThere && (
        <ModelLoadCompactStatus
          label={`Loading on ${computerName(loadingThere)}…`}
          title={loadingLine(loadingThere, computerName(loadingThere))}
          progressPercent={loadingThere.fraction === null ? null : loadingThere.fraction * 100}
        />
      )}
      <ModelSelector
        triggerDataTour="images-model"
        models={imageModels}
        externalModels={listedModels}
        value={
          loadingThere
            ? loadChoice(loadingThere.provider_id, loadingThere.model)
            : (external && externalModelId) || selectorModelId
        }
        loadedModelIdOverride={selectorModelId}
        loadedName={!external && busy !== "unloading" ? loadedName : null}
        loadedGgufVariantOverride={loadedVariant}
        activeGgufVariant={quant}
        onValueChange={pickListed}
        resolveDownloadFootprint={resolveDownloadFootprint}
        loaded={busy === "unloading" || loadingThere ? false : undefined}
        onEject={status?.loaded && busy !== "unloading" ? handleEject : undefined}
        variant="ghost"
        className={cn(choosing ? COMPOSER_MODEL_CHOOSE : COMPOSER_MODEL, (busy === "loading" || loadingThere) && NARROW_HIDDEN)}
        triggerLabel={choosing ? "Select model" : undefined}
        align="end"
        task={IMAGE_GEN_TASKS}
        catalog={imageCatalog}
        mediaCards={mediaCards}
        rowNote={(id) => {
          const lacks = missingTool(modelTools?.[id], workflow);
          if (lacks) return <span className="text-ui-11 text-muted-foreground">{lacks}</span>;
          const note = imageModelNote(id, imageCatalog, recommendedSettingsFor(id, "image"));
          return typeof note === "object" ? <ModelAbilities {...note} /> : note;
        }}
        opaqueKind={opaqueKind}
        hubCapability="image-gen"
        placeholder="Select model"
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
              className={COMPOSER_STOP}
              onClick={() => void handleCancelLoad()}
            >
              <span>Cancel<span className={PHONE_HIDDEN}> load</span></span>
            </Button>
          </TooltipTrigger>
          <TooltipContent>Stop loading this model</TooltipContent>
        </Tooltip>
      )}
      {loadingThere && (
        <Button type="button" variant="outline" size="sm" aria-label="Cancel load" className={COMPOSER_STOP} onClick={computerLoads.cancel}>
          <span>Cancel<span className={PHONE_HIDDEN}> load</span></span>
        </Button>
      )}
    </ComposerModel>
  );
  const toolList: CreateTool[] = [
    ...WORKFLOW_TABS.map(({ id, label, icon, hint }) => ({
    id,
    label,
    icon,
    hint,
    blocked: isWorkflowEnabled(id, supported) ? undefined : blockedToolHint(id, otherEngineTools),
    fix: otherEngineTools.includes(id) ? { label: "Open settings", onClick: openEngineSetting } : undefined,
  })),
  ];
  const [stageExample, setStageExample] = useState<{ id: string; key: string; dataUrl: string } | null>(null);
  const onExample = Boolean(initImage) && stageExample?.dataUrl === initImage;
  const holdsUpload = Boolean(initImage) && initSourceId === null && !onExample;
  const latestHoldsUpload = useRef(holdsUpload);
  latestHoldsUpload.current = holdsUpload;
  const pickShowsOnly = stripPickShowsOnly(workflow, holdsUpload);
  // The strip rests while the page redraws: a new element would redraw every tile.
  const runTile = useMemo(
    () =>
      livePreviewShown && (
        <RunStripTile
          progress={genProgress}
          current={stagePreviewShown}
          onPick={() => {
            if (pickShowsOnly) previewRequest.current += 1;
            else editRequest.current += 1;
            setPickedDuringRun(false);
            setStageView("result");
          }}
        />
      ),
    [genProgress, livePreviewShown, stagePreviewShown, pickShowsOnly],
  );
  const takePicture = (picture: StagePicture) =>
    void readSource(picture.read, (dataUrl) => handleInitChange(dataUrl, picture.id));
  const startOnStage = (picture: StagePicture, tool: WorkflowId) =>
    void readSource(picture.read, (dataUrl) => {
      if (useImageWorkflowStore.getState().workflow === tool) changeInit(dataUrl, picture.id, false);
    });
  const stageButton = stagePicture &&
    offersStagePicture({ pickShowsOnly, hasSource: Boolean(initImage), sourceOnStage, generating: busy === "generating" }) && (
      <Button
        size="sm"
        variant="ghost"
        title={
          workflow === "reference"
            ? "Make this picture the reference for the next run"
            : "Make this result the picture the next run starts from"
        }
        onClick={() => takePicture(stagePicture)}
      >
        {workflow === "reference" ? "Use as reference" : "Continue from this"}
      </Button>
    );
  const pictureAwaited = useRef(false);
  const { marks: exampleMarks, loaded: examplesReady } = useLoadedExampleMarks(active);
  const noPictures =
    useLibraryStore(
      (s) =>
        s.status === "ready" &&
        !s.items.some(({ id, source, archived }) => source === "generated" && !archived && id.startsWith("image:")),
    ) && examplesReady;
  useEffect(() => {
    if (!pictureAwaited.current || !(stagePicture || noPictures)) return;
    pictureAwaited.current = false;
    if (workflow === "create" || initImage) return;
    if (stagePicture) startOnStage(stagePicture, workflow);
    else workOnExample(keptExamples(IMAGE_EXAMPLES)[0], (dataUrl) => changeInit(dataUrl, undefined, false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stagePicture, noPictures, workflow]);
  const shelved = useLibraryStore((s) => {
    const ids = [initSourceId, olderVersion?.id].filter(Boolean).map((id) => `image:${id}`);
    return ids.length > 0 && s.items.some((item) => item.archived && ids.includes(item.id));
  });
  const putBack = useCallback(
    (own: ToolSource, tool: WorkflowId) => {
      if (own !== input) showInit(own);
      // Reference goes on showing its results. The other tools show the picture that they are about to change.
      if (tool === "reference" || busy === "generating") return;
      if (own.galleryId) showSource(own.galleryId);
      else setUploadOnStage(true);
    },
    [busy, input, showInit, showSource],
  );
  const watched = `${initSourceId} ${olderVersion?.id}`;
  const lastWatched = useRef({ watched, shelved });
  useEffect(() => {
    const before = lastWatched.current;
    lastWatched.current = { watched, shelved };
    if (!shelved || before.shelved || before.watched !== watched) return;
    const archived = (id: string) =>
      useLibraryStore.getState().items.some((item) => item.archived && item.id === `image:${id}`);
    if (olderVersion && archived(olderVersion.id)) setOlderVersion(null);
    if (initSourceId === null || !archived(initSourceId)) return;
    const previous = sources.back(workflow);
    if (previous) return putBack(previous, workflow);
    pictureAwaited.current = !pickShowsOnly;
    handleInitChange(null);
  }, [watched, shelved, initSourceId, olderVersion, pickShowsOnly, handleInitChange, putBack, sources, workflow]);
  useLayoutEffect(() => {
    const own = sources.open(workflow);
    if (own) putBack(own, workflow);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [workflow]);
  const pickTool = (id: string) => {
    const next = id as WorkflowId;
    dropPress();
    const own = sources.own(next);
    setWorkflow(next);
    pictureAwaited.current = next !== "create" && !stagePicture && !own;
    const source = initImage ? { id: initSourceId, onStage: stageUpload !== null, aside: uploadAside.current } : null;
    if (stagePicture && !own && toolTakesStage({ next, open: workflow, stageId: stagePicture.id, source })) startOnStage(stagePicture, next);
  };
  const tools = {
    label: "Tools",
    page: "/images" as const,
    tools: toolList,
    value: workflow,
    making: busy === "generating" || compareRun !== null,
    onPick: pickTool,
    fix: { label: "Select model", onClick: () => setSelectorOpen(true) },
    apart: { ...TRAIN_TOOL, blocked: trainBlocked, needsPyTorch, unchecked: trainUnchecked, onOpen: () => setPageMode("train") },
  };
  const workOn = (dataUrl: string, galleryId?: string) => {
    handleInitChange(dataUrl, galleryId);
    showSource(galleryId);
  };
  const usesExtras = workflow === "reference" || (workflow === "edit" && (unifiedEdit || multiImageEdit));
  const takesMoreImages = usesExtras && !onExample && referenceImages.filter(Boolean).length < maxExtras;
  const withTypedWords = (openTool: () => void) => {
    const { workflow: from } = useImageWorkflowStore.getState();
    openTool();
    const { workflow: next } = useImageWorkflowStore.getState();
    if (from !== "create" || next === "create") return;
    const { written } = latestIdeas.current;
    const typed = written?.writing ? written.before : latestPrompts.current.create;
    const unused = (tool: WorkflowId, words: string) => {
      const text = words.trim();
      return text !== "" && text !== usedPrompts.current[tool].trim();
    };
    if (!unused("create", typed)) return;
    const before = latestPrompts.current[next];
    if (written?.writing) latestIdeas.current.undo();
    setPrompts((now) => ({ ...now, create: "", [next]: typed }));
    if (before === typed || !unused(next, before)) return;
    toast("Your text was replaced", {
      action: {
        label: "Undo",
        onClick: () => setPrompts((now) =>
          now[next] === typed ? { ...now, create: now.create || typed, [next]: before } : now,
        ),
      },
    });
  };
  const addedLast = useRef(0);
  const addSource = (
    dataUrl: string,
    galleryId: string | undefined,
    { claimed, from, tool }: { claimed: number; from: WorkflowId; tool?: WorkflowId },
  ) => {
    const leftTool = workflow === "create" && from !== "create";
    if (initImage && (takesMoreImages || leftTool) && (!tool || tool === workflow)) {
      sources.keep(leftTool ? from : workflow);
      return keepReferences(filledOrRead, [dataUrl]);
    }
    if (![claimed, addedLast.current].includes(editRequest.current)) return;
    addedLast.current = ++editRequest.current;
    if (tool)
      withTypedWords(() => {
        setWorkflow(tool);
        workOn(dataUrl, galleryId);
      });
    else if (workflow === "create" && !leftTool) withTypedWords(() => applyEditSource(dataUrl, galleryId));
    else workOn(dataUrl, galleryId);
  };
  const latestAddSource = useRef(addSource);
  latestAddSource.current = addSource;
  const pictureIdOf = (source: PictureSource) => (source instanceof File ? undefined : galleryIdOf(source));
  const sourceLanded = async () => {
    let seen;
    do await (seen = sourceLanding.current);
    while (seen !== sourceLanding.current);
  };
  const addPicture = (source: PictureSource, tool?: WorkflowId) => {
    const claimed = editRequest.current;
    const before = addedLanding.current;
    const landed = arriving.pick(
      null,
      source,
      // Drawn at once, so the next one sees this one in place.
      (dataUrl) => flushSync(() => latestAddSource.current(dataUrl, pictureIdOf(source), { claimed, from: workflow, tool })),
      () => before.then(sourceLanded),
    );
    addedLanding.current = before.then(() => landed);
  };
  const readSource = (source: PictureSource | (() => Promise<string>), onRead: (dataUrl: string, galleryId?: string) => void) => {
    const claimed = ++editRequest.current;
    let arrived = false;
    const read = arriving
      .pick("source", source, (dataUrl) => {
        arrived = true;
        if (claimed === editRequest.current)
          flushSync(() => onRead(dataUrl, typeof source === "function" ? undefined : pictureIdOf(source)));
      })
      .then(() => {
        if (!arrived && claimed === editRequest.current) addedLast.current = claimed;
      });
    sourceLanding.current = read;
    return read;
  };
  const readExample = async ({ src, name }: WallExample, onRead: (dataUrl: string) => void) => {
    const claimed = ++editRequest.current;
    try {
      const answer = await fetch(src);
      if (!answer.ok) throw new Error(answer.statusText);
      const file = new File([await answer.blob()], name, { type: "image/webp" });
      if (claimed === editRequest.current) await readSource(file, onRead);
    } catch {
      toast.error("Could not open the example");
    }
  };
  const workOnExample = (example?: WallExample, onRead: (dataUrl: string) => void = workOn) =>
    void (
      example &&
      readExample(example, (dataUrl) => {
        setStageExample({ id: example.id, key: exampleKeyOf(example), dataUrl });
        onRead(dataUrl);
      })
    );
  const previewRequest = useRef(0);
  // Only the newest one is shown: an older record can arrive later.
  const previewRecord = (galleryId: string, show: (image: GalleryImage) => void) => {
    const edit = editRequest.current;
    const claimed = ++previewRequest.current;
    void imageRecord(galleryId).then(
      (image) => {
        if (edit === editRequest.current && claimed === previewRequest.current) show(image);
      },
      () => toast.error("Could not open the image"),
    );
  };
  const showItem = (item: LibraryItem) => {
    const galleryId = galleryIdOf(item);
    if (!galleryId) return void readSource(item, workOn);
    pictureAwaited.current = false;
    previewRecord(galleryId, (image) => {
      const upload = latestHoldsUpload.current;
      if (!stripPickShowsOnly(useImageWorkflowStore.getState().workflow, upload)) return;
      uploadAside.current = upload;
      pickVersion(image);
    });
  };
  const showSourceAgain = () => {
    if (initSourceId !== null)
      return previewRecord(initSourceId, (image) => {
        pickVersion(image);
        setStageView("paint");
      });
    previewRequest.current += 1;
    setUploadOnStage(true);
    setPickedDuringRun(true);
    setStageView("paint");
  };
  const pickStripItem = (item: LibraryItem) => (pickShowsOnly ? showItem(item) : void readSource(item, workOn));
  useEffect(() => {
    takeDrop.current = (file, onComposer) => {
      if (onComposer) addPicture(file);
      else if (stageShown) void readSource(file, workOn);
      return onComposer || stageShown;
    };
  });
  const removePicture = (index: number) => {
    if (index > 0) return removeReference(index - 1);
    const first = usesExtras ? referenceImages.findIndex(Boolean) : -1;
    handleInitChange(referenceImages[first] ?? null);
    if (first >= 0) keepReferences((img, j) => j !== first && filledOrRead(img, j));
  };
  const composerImages =
    workflow === "create" || !initImage
      ? []
      : [initImage, ...(usesExtras ? referenceImages : [])].flatMap((src, at) => (src ? [{ src, at }] : []));
  const shownSources = composerImages.length > 1 || !sourceOnStage ? composerImages : [];
  useOverPictures(active);
  const ideas = usePromptIdeas({
    kind: workflow === "edit" ? "edit" : "image",
    active,
    generating: busy === "generating",
    tool: workflow,
    subject: workflow === "create",
    prompt,
    setPrompt: (next) => setPromptFor(workflow, next),
  });
  useKeptPrompts("images:draft:", prompts, ideas.writing);
  const latestIdeas = useRef(ideas);
  latestIdeas.current = ideas;
  const describe = (picture: string) => void ideas.write({ picture });
  const [adding, setAdding] = useState<string | null>(null);
  const missingPicture = workflow !== "create" && !initImage && !pictureComing;
  const addChoices: AddChoice[] = [
    {
      id: "upload",
      label: composerImages.length > 0 && !takesMoreImages ? "Upload another picture" : "Upload a picture",
      icon: ImageAdd01Icon,
      file: { accept: "image/*", onFile: (file) => addPicture(file) },
    },
    {
      id: "picture",
      label: "Choose from your pictures",
      icon: ImagesIcon,
      blocked: noPictures || undefined,
      grid: {
        title: workflow === "create" ? "Start from a picture" : "Add a picture",
        onFile: (file) => addPicture(file),
        onItem: (item) => addPicture(item),
      },
    },
    {
      id: "settings",
      label: "Copy a picture's settings",
      icon: Copy01Icon,
      apart: true,
      file: { accept: "image/png,image/jpeg,image/webp", onFile: (file) => void importSettingsFromFile(file) },
    },
  ];
  const recallPrompt = usePromptHistory("image", setPrompt);
  const takeExample = (example: WallExample, use: ExampleUse) => {
    if (use === "edit") return workOnExample(example, applyEditSource);
    if (use === "video")
      return void readExample(example, (dataUrl) => {
        useVideoStartHandoffStore.getState().offer({ dataUrl });
        void navigateSelf({ to: "/video" });
      });
    const { prompt: words, style, size: [w, h] } = example;
    showComposer();
    if (stageShown) flushSync(showWall);
    const typed = prompts.create.trim().replace(/[\s,.;]+$/, "");
    const subject = typed || "Your subject";
    latestIdeas.current.reuse(use === "prompt" ? words : `${subject}, ${style}`, false, use === "prompt" ? "Example prompt added" : "Style added");
    if (use === "prompt") applyDimensions(w, h);
    setTimeout(() => {
      const box = document.querySelector<HTMLTextAreaElement>('[data-testid="images-composer"] textarea');
      box?.focus();
      if (use === "style" && !typed) box?.setSelectionRange(0, subject.length);
    }, 250);
  };
  const pendingExample = useExampleHandoff((s) => s.pending);
  useEffect(() => {
    if (!active || !pendingExample || !imagePresets.hydrated) return;
    useExampleHandoff.setState({ pending: null });
    setViewing(null);
    takeExample(pendingExample.example, pendingExample.use);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, pendingExample, imagePresets.hydrated]);
  const canUse = (id: WorkflowId) => isWorkflowEnabled(id, supported);
  const dropTargets: DropTarget[] =
    workflow !== "create"
      ? [{ id: "add", label: takesMoreImages && initImage ? "Add this picture" : "Work on this picture", icon: ImageAdd01Icon }]
      : [
          ...(canUse("edit") ? [{ id: "edit", label: "Edit it", icon: Edit03Icon }] : []),
          ...(canUse("reference") ? [{ id: "reference", label: "Use as reference", icon: ImagesIcon }] : []),
          { id: "video", label: "Make a video", icon: FlimSlateIcon },
          { id: "describe", label: "Write its prompt", icon: ScanImageIcon },
        ];
  const dropPicture = (target: string, { galleryId, file }: DroppedPicture) => {
    const item = galleryId && useLibraryStore.getState().items.find(({ id }) => id === `image:${galleryId}`);
    const source = item || file;
    if (!source) return;
    if (target === "add") addPicture(source);
    else if (target === "video")
      void openPicture(source, (dataUrl) => {
        useVideoStartHandoffStore.getState().offer({ dataUrl });
        void navigateSelf({ to: "/video" });
      });
    else if (target === "describe") void openPicture(source, (dataUrl) => void ideas.offer(dataUrl));
    else addPicture(source, target as WorkflowId);
  };
  const stageExamples = keptExamples(IMAGE_EXAMPLES, exampleMarks);
  const openStagePicture = () => {
    if (!stageUpload) return selected && setViewing(`image:${selected.id}`);
    if (onExample && stageExample && stageExamples.some(({ id }) => id === stageExample.id))
      return setViewing(stageExample.key);
    openImageViewer([
      {
        // The viewer lists a picture's edits by its key, so each one needs its own.
        key: `images-stage:${paintRound}`,
        title: "",
        fileName: (type) => `picture.${type.split("/")[1] ?? "png"}`,
        load: () => urlToBlob(input?.image ?? stageUpload),
      },
    ]);
  };
  const opensPicture = {
    role: "button",
    tabIndex: 0,
    "aria-label": openImageLabel(t, stageUpload || !selected ? "" : selected.prompt),
    onClick: openStagePicture,
    onKeyDown: (event: ReactKeyboardEvent) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      openStagePicture();
    },
  };
  const toolStart = stageShown
    ? { label: activeWorkflowTab.label, icon: activeWorkflowTab.icon, onPick: (example: WallExample) => workOnExample(example) }
    : undefined;
  const extending =
    workflow === "extend" && initImage && sourceDims && sourceOnStage && busy !== "generating" ? sourceDims : null;
  const runLabel =
    drafting && generateButton.action !== "queue" && generateButton.label === "Generate"
      ? batchSize * count > 1 ? "Generate drafts" : "Generate draft"
      : generateButton.label;
  const shownEstimate = busy === null && !generateButton.disabled && !ideas.writing ? estimate : null;
  const starting = useRef(false);
  const canQueueNow = imagePresets.hydrated && Boolean(prompt.trim()) && !(pictureComing && pressed);
  const queueAnother = () => {
    if (isSecondClick(startedAt.current, performance.now()) || !canQueueNow) return;
    if (pictureComing) press({ form: generateForm, toQueue: true });
    else void handleQueue();
  };
  const startGenerate = (submitted?: GenerateForm) => {
    if (starting.current) return;
    starting.current = true;
    startedAt.current = performance.now();
    startRun("image");
    void handleGenerateWithRecall(submitted).finally(() => {
      starting.current = false;
    });
  };
  const generateNow = () => {
    if (ideas.writing) return;
    if (noModel && !pickInFlight && prompt.trim()) {
      setSelectorOpen(true);
      return;
    }
    if (useCreateView.getState().dictating) return;
    if (busy === "generating") {
      if (canQueue && compareRun === null) queueAnother();
      else if (!isSecondClick(startedAt.current, performance.now()))
        toast.info("One run at a time with this model. Start the next when this one is ready.", { id: "one-run" });
      return;
    }
    if (canPress) return press({ form: generateForm, toQueue: pressGate.action === "queue" });
    if (generateButton.disabled || pictureComing) return;
    if (generateButton.action === "queue") return void handleQueue();
    startGenerate();
  };
  const inputCount = [initImage, controlImage, ...referenceImages].filter(Boolean).length;
  const inputsBefore = useRef(0);
  useEffect(() => {
    const removed = inputCount < inputsBefore.current;
    inputsBefore.current = inputCount;
    if (pressed && (removed || pageMode !== "create")) return dropPress();
    if (!pressed || pictureComing) return;
    const queues = pressed.toQueue && canQueue && (busy === "generating" ? compareRun === null : queueWaiting);
    if (busy !== null && !(queues && busy === "generating")) return;
    dropPress();
    const form = { ...pressed.form, workflow, input, maskImage, localizedLayer, referenceImages, controlImage };
    if (queues) void handleQueue(form);
    else startGenerate(form);
  });
  const canEnhance = !external && busy === null && Boolean(status?.loaded) && isWorkflowEnabled("upscale", supported);
  const [enhanceQueued, setEnhanceQueued] = useState<Partial<GenerateForm> | null>(null);
  const enhanceDraft = async (image: GalleryImage) => {
    const full = image.draft;
    if (!full || busy !== null) return;
    const { factor, resize } = draftEnhancement(image, full, sizeLimits);
    const claimed = ++editRequest.current;
    let source: string;
    try {
      source = await fitImageDataUrl(await blobToDataUrl(await fetchGalleryBlob(image.url)), MAX_UPLOAD_IMAGE_SIDE, resize);
    } catch {
      toast.error("Could not read the draft");
      return;
    }
    if (claimed !== editRequest.current) return;
    setViewing(null);
    startRun("image");
    setWorkflow("create");
    const ownLoras = lorasFromRecipe(image.loras);
    const sameModel = image.model_kind !== "connection" && recipeModelToReload(image, status, ggufQuantLabel) === null;
    setEnhanceQueued({
      workflow: "upscale",
      prompt: image.prompt,
      input: { image: source, galleryId: image.id },
      upscaleFactor: factor,
      upscaleStrength: DRAFT_DETAIL,
      upscaleModel: null,
      count: 1,
      pickedBatchSize: 1,
      ...(sameModel && { steps: full.steps, guidance: image.guidance }),
      ...(sameModel && image.loras && !loraReloadFor(ownLoras) && { loras: ownLoras }),
    });
    exactCaption.current = image.enhanced_prompt?.trim() || image.prompt;
  };
  useEffect(() => {
    if (!enhanceQueued || busy !== null) return;
    setEnhanceQueued(null);
    void handleGenerate(false, { ...generateForm, ...enhanceQueued });
  }, [enhanceQueued, busy, generateForm, handleGenerate]);
  // Enter flushes the typed prompt first; the run starts from the render that has it.
  const [submitAsk, setSubmitAsk] = useState(0);
  const submitDone = useRef(0);
  useEffect(() => {
    if (submitAsk === submitDone.current) return;
    submitDone.current = submitAsk;
    generateNow();
  });

  const strengthControls = (
    <PanelSlider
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
      <PanelSlider
        label="Expand by"
        hint="How far to grow each selected side, as a percent of the image's size."
        value={extendPct}
        min={10}
        max={100}
        step={5}
        onChange={setExtendPct}
      />
      <PanelField label="Sides" hint="Which edges to extend.">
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
      </PanelField>
    </>
  );
  const upscaleControls = (
    <>
      <PanelSlider
        label="Scale"
        hint="How much larger to make the image. The output size is the source size times this factor (capped and rounded to a multiple of 16)."
        value={upscaleFactor}
        min={1.5}
        max={4}
        step={0.5}
        onChange={setUpscaleFactor}
      />
      <PanelSlider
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
  const hasConnections = externalModelId !== null || externalModels.length + unreachableComputers.length > 0;
  const runOnRow = (
    <RunTarget
      models={externalModels}
      unreachable={unreachableComputers}
      value={external || lost || checkingPick ? externalModelId : null}
      checking={checkingPick}
      hosted={hosted}
      disabled={busy !== null}
      downloaded={downloadedThere}
      loads={computerLoads}
      loadPicked={loadsPick}
      onOpen={() => {
        computerLoads.dismiss();
        lookForDownloaded();
      }}
      onPick={(id) => handleModelSelect(id, { source: "external", isLora: false })}
      onLoad={loadThere}
      onLocal={() => pickExternal(null)}
    />
  );
  const showTiers =
    !external && workflow === "create" && Boolean(status?.loaded || pendingModelDefaults) && shownTiers.length > 1;
  const loraFoldersButton = (
    <Button
      type="button"
      variant="ghost"
      size="sm"
      className="h-6 gap-1 rounded-full px-2 text-ui-12 text-muted-foreground pointer-coarse:h-8"
      title="Add a custom models folder. Image LoRA .safetensors files in it show up here."
      onClick={() => setLoraFoldersOpen(true)}
    >
      <HugeiconsIcon icon={FolderAddIcon} className="size-3.5" />
      Folders
    </Button>
  );
  const howMany = batchSize * count;
  const pickHowMany = (next: number) => {
    let batch = cloud ? Math.min(next, maxBatch) : batchSize;
    while (next % batch !== 0) batch = cloud ? batch - 1 : 1;
    setBatchSize(batch);
    setCount(next / batch);
  };
  const howManyField = (
    <div className="grid gap-3">
      <PanelCount
        label="How many images"
        value={howMany}
        max={RUNS_SLIDER_MAX * (cloud ? maxBatch : 1)}
        onChange={pickHowMany}
      />
      <PillTabs
        ariaLabel="How many images"
        className="w-full"
        value={String(howMany)}
        onValueChange={(next) => pickHowMany(Number(next))}
        tabs={COUNTS.map((n) => ({ value: String(n), label: String(n) }))}
      />
    </div>
  );
  const batchControls = (
    <>
      <PanelSlider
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
      <PanelSlider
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

  const content = (
    <div
      {...{ [MEDIA_RAIL_ROOT_ATTR]: "" }}
      style={railRootStyle}
      className="diffusion-surface media-header-layout @container/page relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden pt-[var(--studio-content-top-inset,0px)]"
    >
      {active && <GuidedTour {...tour.tourProps} />}
      <CreateNews kind="images" active={active} />
      {pageMode === "train" && (
        <MediaRailResizeHandle kind="images" placement="page" className="hidden @[50rem]:block" />
      )}
      <CreateHeader
        kind="images"
        tools={pageMode === "train" ? { ...tools, value: "train" } : tools}
        subject={
          pageMode === "train" && (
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
          )
        }
        onHome={
          pageMode === "train"
            ? () => (useCreateView.getState().favorites ? showWall() : setPageMode("create"))
            : stageShown
              ? showWall
              : undefined
        }
        back={pageMode === "train"}
      >
        {pageMode !== "train" && <WallControls kind="images" wall={!stageShown} />}
      </CreateHeader>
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
            modelPicked={trainModelPicked}
            savedPresets={true}
          />
        </div>
      )}
      {pageMode !== "train" && (
        <div className="relative flex min-h-0 w-full min-w-0 flex-1">
          <div
            ref={previewDropRef}
            data-tour="images-preview"
            className={cn("relative flex min-w-0 flex-1 flex-col overflow-hidden", railPane, !wallShown && TOOL_STRIP_PANE)}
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
            <ToolRail {...tools} floating={fullWidth} dataTour="images-tools" />
            {!wallShown && (
              <PictureStrip
                active={active}
                current={
                  onExample && !stagePreviewShown && (stageUpload || !pickShowsOnly)
                    ? stageExample?.id
                    : stagePreviewShown || stageUpload || !selected
                      ? null
                      : `image:${selected.id}`
                }
                lead={runTile}
                examples={IMAGE_EXAMPLES}
                onExample={(example) => workOnExample(example)}
                onFile={(file) => void readSource(file, workOn)}
                onPick={pickStripItem}
                onReorder={() => {
                  // The stage shows the first picture until one is picked: keep it there, not the moved one.
                  if (!stageUpload && selected && selected.id !== selectedId) {
                    galleryCache.selectedId = selected.id;
                    setSelectedId(selected.id);
                  }
                }}
              />
            )}
            <WallViewer
              active={active && pageMode === "create"}
              kind="image"
              extra={(item) => (
                <>
                  {item.media?.draft && canEnhance && (
                    <ViewerPill
                      icon={SparklesIcon}
                      label="Enhance"
                      title="Finish this draft at full size. Small details may change."
                      onClick={() => runFrom(item, enhanceDraft)}
                    />
                  )}
                  <ViewerRecipe
                    id={item.id.slice("image:".length)}
                    onRestore={(image, exact) => {
                      setViewing(null);
                      restoreSettings(image, exact);
                    }}
                  />
                </>
              )}
              tools={(item) => (
                <>
                  {offersVary && !item.media?.edited && (
                    <DropdownMenuItem
                      disabled={busy !== null}
                      title={`Re-runs this image's own settings and seed with a new variation seed at strength ${sdCaps?.vary_strength ?? FALLBACK_VARY_STRENGTH}: same composition, small changes`}
                      onClick={() => runFrom(item, handleVary)}
                    >
                      <HugeiconsIcon icon={SparklesIcon} strokeWidth={1.75} className="size-icon" />
                      Vary
                    </DropdownMenuItem>
                  )}
                </>
              )}
              more={(item) => (
                <>
                  <DropdownMenuItem onClick={() => saveAs(item, "png")}>Save as PNG</DropdownMenuItem>
                  <DropdownMenuItem onClick={() => saveAs(item, "jpeg")}>Save as JPEG (smaller)</DropdownMenuItem>
                  <DropdownMenuItem onClick={() => saveAs(item, "webp")}>Save as WebP</DropdownMenuItem>
                  <DropdownMenuItem
                    onClick={() => useSettingsDialogStore.getState().openDialog("library")}
                    className="justify-between gap-4 text-muted-foreground"
                  >
                    Info stamp
                    <span className="text-xs">{imageInfoStamp ? "On" : "Off"}</span>
                  </DropdownMenuItem>
                </>
              )}
            />
            {!wallShown && active && pageMode === "create" && (
              <ViewerPlace>
                <ExampleViewer examples={stageExamples} onUse={takeExample} toolStart={toolStart} />
              </ViewerPlace>
            )}
            <div className={cn("flex min-h-0 flex-1 flex-col", !wallShown && "hidden")} inert={!wallShown || undefined}>
              <RunWall
                active={active && wallShown}
                kind="image"
                progress={genProgress}
                waiting={busy === "generating" ? batchSize : 0}
                ratio={outputRatio}
                run={runTitle}
                preview={livePreview}
                onEnhance={canEnhance ? (item) => runFrom(item, enhanceDraft) : undefined}
                examples={IMAGE_EXAMPLES}
                onExample={takeExample}
                toolStart={toolStart}
                empty={
                  busy === "generating" || !settingUp ? null : (
                    <div className="flex justify-center pt-12 text-center sm:px-[calc(76px*var(--ui-space-scale,1))]">
                      <StarterGallery scope="image" host={hostClass} onStart={handleStarter} />
                    </div>
                  )
                }
              />
            </div>
            <div
              className={cn(
                "flex min-h-0 flex-1 pt-(--create-top) pb-[calc(var(--create-dock-height,180px)+0.25rem)] px-[var(--tool-strip,0px)]",
                wallShown && "hidden",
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
                    "hover-scrollbar relative flex flex-1 items-center justify-center overflow-auto px-6 py-4 [container-type:size]",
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
                  {stagePreviewShown ? (
                    <LivePreviewImage
                      progress={genProgress}
                      alt="Live preview of the image being generated"
                      data-testid="images-live-preview"
                      style={{ maxWidth: width, maxHeight: height }}
                      className="media-stage-shadow size-full object-contain shadow-sm"
                    />
                  ) : extending && initImage ? (
                    <ExtendPreview
                      src={initImage}
                      width={extending.width}
                      height={extending.height}
                      sides={extendSides}
                      percent={extendPct}
                      onToggle={(side) => setExtendSides((now) => ({ ...now, [side]: !now[side] }))}
                      open={opensPicture}
                    />
                  ) : stageUpload ? (
                    <img
                      {...opensPicture}
                      src={stageUpload}
                      alt="The picture to work on"
                      className="max-h-full max-w-full cursor-zoom-in object-contain"
                    />
                  ) : selected && selectedSrc ? (
                    <>
                      {comparing && before ? (
                        <CompareSlider before={before} after={selectedSrc} width={selected.width} height={selected.height} />
                      ) : (
                        <img
                          {...opensPicture}
                          src={selectedSrc}
                          alt={selected.prompt}
                          style={TRANSPARENCY_CHECKER}
                          className="media-stage-shadow max-h-full max-w-full cursor-zoom-in object-contain shadow-sm"
                        />
                      )}
                      {/* Actions grouped in one glass toolbar so they stay legible over any image. Size and seed
                          live in the Recipe popover. */}
                      {/* No button borders: focus returning from a menu would draw one. Keyboard focus tints instead. */}
                      <div style={pictureFoot(selected)} className={cn(STAGE_BAR, "empty:hidden", busy === "generating" && "hidden")}>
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
                        {busy !== "generating" && stageButton}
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
                      <div style={pictureFoot(selected)} className={STAGE_BAR}>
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
                  ) : null}

                  {busy === "generating" && (
                    <div
                      className={cn(
                        "pointer-events-none absolute flex flex-col items-center gap-2 px-4",
                        selectedSrc || livePreviewShown ? "inset-x-0 bottom-4" : "inset-0 justify-center",
                      )}
                    >
                      {selectedSrc && !stagePreviewShown && stageButton && (
                        <div className={cn(STAGE_PILL, "pointer-events-auto")}>{stageButton}</div>
                      )}
                      <div className="w-72 max-w-full rounded-xl bg-background/85 p-3 shadow-lg ring-1 ring-border backdrop-blur">
                        <GenerateProgressStatus
                          progress={genProgress}
                          title={runTitle ?? null}
                        />
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
            <CreateDock>
              <GenerationQueuePanel
                jobs={imageQueue.jobs}
                onCancel={handleCancelQueued}
                onMove={handleMoveQueued}
                onClear={handleClearQueue}
              />
              <ToolBar {...tools} dataTour="images-tools" />
              <form
                data-tour="images-settings"
                data-testid="images-composer"
                className={cn(COMPOSER_CARD, "relative")}
                onSubmit={(event) => {
                  event.preventDefault();
                  generateNow();
                }}
              >
                <ComposerDrop active={active} targets={dropTargets} onDrop={dropPicture} />
                <ComposerPrompt
                  hint={(external ? remote : status)?.prompt_hint || undefined}
                  text={prompt}
                  pictures={
                    <>
                    <IdeasLine ideas={ideas} />
                    <ComposerPictures
                      pictures={shownSources.map(({ src, at }) => ({
                        src,
                        label: `${imageWord} ${at + 1}`,
                        badge: composerImages.length > 1 ? String(at + 1) : undefined,
                        onShow: at === 0 && !sourceOnStage ? showSourceAgain : undefined,
                      }))}
                      onRemove={(index) => removePicture(shownSources[index].at)}
                    />
                    </>
                  }
                >
                  <DeferredTextarea
                    data-type-to-activate="prompt"
                    dir="auto"
                    rows={1}
                    aria-label={workflow === "edit" ? "Instruction" : "Prompt"}
                    className={COMPOSER_INPUT}
                    placeholder={missingPicture || (workflow !== "create" && onExample) ? " " : WORKFLOW_PLACEHOLDERS[workflow]}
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
                      if (picture?.type.startsWith("image/")) {
                        e.preventDefault();
                        addPicture(picture);
                        return;
                      }
                      const text = e.clipboardData.getData("text/plain");
                      if (isGenerationParametersPaste(text)) {
                        e.preventDefault();
                        void importSettingsFromText(text);
                      }
                    }}
                  />
                  {workflow !== "create" && (missingPicture || onExample) && (
                    <ComposerSlot {...(onExample ? EXAMPLE_SLOTS : WORKFLOW_SLOTS)[workflow]} onClick={() => setAdding("picture")} />
                  )}
                </ComposerPrompt>
                <div className={COMPOSER_ROW}>
                  <div className={COMPOSER_CHIPS}>
                    <AddMenu
                      active={active}
                      choices={addChoices}
                      picking={adding}
                      onPicking={setAdding}
                      needs={missingPicture && prompt.trim() ? { id: "picture", label: "Add picture" } : undefined}
                    />
                    {workflow === "transform" ? (
                      <ComposerChip icon={<HugeiconsIcon icon={MagicWand01Icon} strokeWidth={1.75} className="size-4" />} label="Strength" short="text-narrow" popover={strengthControls}>
                        <span data-chip-unit={true}>Strength </span>{Math.round(strength * 100)}%
                      </ComposerChip>
                    ) : workflow === "extend" ? (
                      <ComposerChip icon={<HugeiconsIcon icon={ExpandArrowsIcon} strokeWidth={1.75} className="size-4" />} label="Expand by" short="text-narrow" popover={extendControls}>
                        <span data-chip-unit={true}>Grow by </span>{extendPct}%
                      </ComposerChip>
                    ) : workflow === "upscale" ? (
                      <ComposerChip icon={<HugeiconsIcon icon={ZoomInAreaIcon} strokeWidth={1.75} className="size-4" />} label="Scale" short="text-narrow" popover={upscaleControls}>
                        {upscaleFactor}×
                        {upscaled && (
                          <span data-chip-unit={true} className="ml-1.5 font-normal text-muted-foreground">
                            {upscaled.width} × {upscaled.height}
                          </span>
                        )}
                      </ComposerChip>
                    ) : workflow === "inpaint" || (cloud && workflow === "edit") || unifiedEditActive || (workflow === "edit" && !unifiedEdit) ? null : (
                      <ComposerChip icon={<RatioGlyph ratio={width / height} />} label="Size" short={aspect === "custom" ? "icon" : "icon-narrow"} popover={sizeControls}>
                        {aspect === "custom" ? `${width} × ${height}` : portrait ? aspect.split(":").reverse().join(":") : aspect}
                      </ComposerChip>
                    )}
                    <ComposerChip
                      icon={<HugeiconsIcon icon={Layers01Icon} strokeWidth={1.75} className="size-4" />}
                      label="How many"
                      popover={howManyField}
                    >
                      {howMany}
                      <span data-chip-unit={true}>{howMany === 1 ? " image" : " images"}</span>
                    </ComposerChip>
                    <IdeasButton
                      ideas={ideas}
                      onFile={workflow === "edit" ? undefined : (file) => void openPicture(file, describe)}
                      onItem={(item) => void openPicture(item, describe)}
                      onChange={
                        workflow === "create" && canUse("edit")
                          ? (words) => {
                              setPromptFor("edit", words);
                              pickTool("edit");
                            }
                          : undefined
                      }
                    />
                  </div>
                  <ArrivingNote
                    note={arriving.note}
                    onCancel={() => {
                      arriving.drop();
                      sourceLanding.current = Promise.resolve();
                    }}
                  />
                  {generateButton.notice && !loadingThere ? (
                    <p role="status" data-testid="images-generate-notice" title={generateButton.notice} className={COMPOSER_NOTE}>
                      {generateButton.notice === toolProblem ? (
                        <button type="button" className="cursor-pointer text-right underline underline-offset-2" onClick={toolOnOtherEngine ? openEngineSetting : () => setSelectorOpen(true)}>
                          {toolProblem}
                        </button>
                      ) : (
                        generateButton.notice
                      )}
                    </p>
                  ) : null}
                  {(shownEstimate !== null || (drafting && busy === null)) && !generateButton.notice && (
                    <span
                      data-testid="images-time-estimate"
                      title={shownEstimate === null ? undefined : `Takes ${estimateLabel(shownEstimate).toLowerCase()}, going by your earlier images with this model`}
                      className={COMPOSER_ESTIMATE}
                    >
                      {[drafting && "Draft", shownEstimate !== null && estimateLabel(shownEstimate).replace("About ", "~")].filter(Boolean).join(", ")}
                    </span>
                  )}
                  {modelPicker}
                  <div className={cn(COMPOSER_RUN, busy === "loading" ? NARROW_HIDDEN : choosing && busy !== "generating" && RUN_AWAY)}>
                    <DictateButton active={active} className={PHONE_HIDDEN} />
                    {busy === "generating" ? (
                      /* Replaces Generate while a run is in flight. Every workflow funnels through the same
                         handler, so one control stops all of them. */
                      <>
                        <Button
                          type="button"
                          className={COMPOSER_STOP}
                          variant="outline"
                          onClick={(event) => {
                            if (isSecondClick(startedAt.current, performance.now())) return;
                            keepPlace(event);
                            void handleCancelGenerate();
                          }}
                        >
                          <RunStopRing progress={genProgress} />
                          {stopButtonLabel({ stopping, done: genDone, count: genTotal })}
                        </Button>
                        {canQueue && compareRun === null && (
                          <RunArrow label="Queue" onClick={queueAnother} disabled={!canQueueNow} />
                        )}
                      </>
                    ) : choosing ? null : (
                      <>
                        {reloadPending && !external && status?.loaded && (canReapply || residentReloadTarget(status) !== null) && (
                          <Tooltip>
                            <TooltipTrigger asChild={true}>
                              <Button
                                type="button"
                                aria-label="Reapply"
                                className={COMPOSER_STOP}
                                variant="secondary"
                                disabled={busy !== null}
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
                          disabled={(pictureComing ? !canPress : generateButton.disabled) || ideas.writing}
                          label={runLabel}
                          hint={needsPaint ? "Paint an area first" : undefined}
                        />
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
            onApi={() =>
              useSettingsDialogStore.getState().openMediaApi({
                kind: "images",
                model: status?.loaded && status.repo_id ? publicModelId(status.repo_id) : null,
              })
            }
          >
            <div className={CREATE_PANEL_BODY}>
              {workflow === "create" && (
                <PanelGroup title="Preset">
                  <MediaGenerationPresetControl
                    wide={true}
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
                </PanelGroup>
              )}
              <PasteParametersDialog
                open={pasteOpen}
                onOpenChange={setPasteOpen}
                text={pasteText}
                onTextChange={setPasteText}
                onApply={importSettingsFromText}
              />
              {workflow !== "create" && (
                <PanelGroup>
              <p className="text-xs leading-snug text-muted-foreground">{activeWorkflowTab.hint}</p>
              {workflow === "transform" && (
                <>
                  <SourceDropzone
                    label="Source image"
                    hint="The image to transform. Generation redraws it guided by your prompt; the Strength below controls how far."
                    stage={stagePicture}
                    value={initImage}
                    onChange={handleInitChange}
                    cropSubject="Source image"
                  />
                  {strengthControls}
                </>
              )}

              {workflow === "inpaint" && (
                <>
                  {!initImage ? (
                    <SourceDropzone
                      label="Source image"
                      hint="The image to edit. After uploading, paint over the area you want to regenerate; the rest is kept."
                      stage={stagePicture}
                      value={null}
                      onChange={handleInitChange}
                    />
                  ) : (
                    <>
                      <PanelField
                        label="Mask"
                        hint="Paint over the area to regenerate on the large image. It is repainted from your prompt; everything else is preserved."
                      >
                        <PaintPreview
                          image={initImage}
                          layer={maskImage?.preview ?? null}
                          mode="mask"
                          painting={paintShown}
                          onOpen={openPainter}
                        />
                      </PanelField>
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
                          <HugeiconsIcon icon={ImageAdd01Icon} className="size-3.5" />
                          Replace image
                        </Button>
                      </div>
                      <PanelSlider
                        label="Strength"
                        hint="How much to redraw the masked region. Low blends with the source; high fully reimagines it from the prompt."
                        value={inpaintStrength}
                        min={0.1}
                        max={1}
                        step={0.05}
                        onChange={setInpaintStrength}
                      />
                      <PanelSlider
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
                          <PanelSwitch
                            label="Only masked"
                            hint="Repaint just the masked area plus padding at full resolution, then paste it back. Sharper small edits on big images; the model sees less of the surroundings."
                            checked={inpaintOnlyMasked}
                            onChange={setInpaintOnlyMasked}
                          />
                          {inpaintOnlyMasked && (
                            <PanelSlider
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
                  <SourceDropzone
                    label="Source image"
                    hint="The image to outpaint. The canvas grows on the selected sides and the new area is filled from your prompt; the original is kept."
                    stage={stagePicture}
                    value={initImage}
                    onChange={handleInitChange}
                    cropSubject="Source image"
                  />
                  {extendControls}
                </>
              )}

              {workflow === "upscale" && (
                <>
                  <SourceDropzone
                    label="Source image"
                    hint="The image to upscale. It is enlarged by the factor below, then re-detailed at higher resolution guided by your prompt; keep the prompt describing the same content."
                    stage={stagePicture}
                    value={initImage}
                    onChange={handleInitChange}
                    cropSubject="Source image"
                  />
                  {upscaleControls}
                </>
              )}

              {workflow === "reference" && (
                <>
                  <SourceDropzone
                    label={unifiedEdit ? `${imageWord} 1` : "Reference image"}
                    hint="A reference the model draws on (subject, style, or composition) while generating a NEW image from your prompt at the size below. Unlike Transform, it is not a redraw of this image, so there is no strength."
                    stage={stagePicture}
                    value={initImage}
                    onChange={handleInitChange}
                    cropSubject={viewerEdit ? undefined : unifiedEdit ? `${imageWord} 1` : "Reference image"}
                  />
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
                  <SourceDropzone
                    label={multiImageEdit ? "Image 1 (source)" : "Source image"}
                    hint="The image to edit. Describe the change in the prompt below (e.g. 'make it night', 'add a red hat', 'change the background to a beach')."
                    stage={stagePicture}
                    value={initImage}
                    onChange={handleInitChange}
                    cropSubject={viewerEdit ? undefined : multiImageEdit ? "Image 1" : "Source image"}
                  />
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
                    <PanelField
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
                          layer={localizedLayer?.preview ?? null}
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
                    </PanelField>
                  ) : (
                    <SourceDropzone
                      label={`${imageWord} 1 (source)`}
                      hint={
                        imageWord === "Picture"
                          ? "The image to edit. Describe the change in the instruction below; add up to 15 more pictures and refer to them as <Picture 1>, <Picture 2> and so on, saying what to keep and what to change."
                          : "The image to edit. Describe the change in the instruction below; add more images to combine them, and refer to them as Image 2, Image 3 and so on."
                      }
                      stage={stagePicture}
                      value={initImage}
                      onChange={handleInitChange}
                      cropSubject={viewerEdit ? undefined : `${imageWord} 1`}
                    />
                  )}
                  {conditioning?.localized_edit_modes?.length ? (
                    <PanelField
                      label="Localize"
                      hint={viewerEdit
                        ? "The restored notes already mark where to edit. Replace the text to use this instead."
                        : "Point the edit at a region. It guides a generative edit: the model redraws the whole image and is asked to change the marked area, so pixels outside it are not guaranteed to stay identical."}
                    >
                      <Select
                        value={localizedMode ?? "off"}
                        disabled={!!viewerEdit}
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
                        <SelectContent className="create-menu">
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
                    </PanelField>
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
                  <PanelField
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
                        <SelectContent className="create-menu">
                          <SelectItem value="source">Match Image 1</SelectItem>
                          <SelectItem value="custom">Custom</SelectItem>
                        </SelectContent>
                      </Select>
                      {editSizing === "source" && matchSizeChoosable(loadedFamily) && (
                        <Select
                          value={String(matchResolution)}
                          onValueChange={(v) => {
                            setMatchResolution(Number(v));
                            setChosenMatch(Number(v));
                          }}
                        >
                          <SelectTrigger aria-label="Match size" className="w-[calc(120px*var(--ui-space-scale,1))]">
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent className="create-menu">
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
                        : `${editOutput.width} × ${editOutput.height}`}
                    </p>
                  </PanelField>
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
                <PanelSwitch
                  label="Keep unchanged areas"
                  hint="Edit models redraw the whole picture, so colours and small details drift even where you asked for nothing. This puts the source's own pixels back wherever the edit left the picture alone. Turn it off for edits that change everything, such as a new style or other light."
                  checked={snapback}
                  onChange={setSnapback}
                />
              )}
                </PanelGroup>
              )}
              {hasConnections && <PanelGroup>{runOnRow}</PanelGroup>}
              {hosted && (
                <PanelGroup title="Model options">
<ConnectedModelSettings
                  model={hosted}
                  values={connectionChoices}
                  onChange={(field, value) => setConnectionChoices((prev) => ({ ...prev, [field]: value }))}
                />
                </PanelGroup>
              )}
              {!sizeFromSource && !unifiedEditActive && !(cloud && workflow === "edit") && (
                <PanelGroup title={workflow === "transform" ? "Largest size" : "Size"} hint={sizeHint}>
                  {sizeControls}
                </PanelGroup>
              )}
              {!cloud && (
                <PanelGroup
                  title="Quality"
                  hint={
                    showTiers ? (
                      <>
                        Ready-made settings from the model&apos;s own recipe. They set size, steps and guidance and keep
                        your aspect ratio.
                        {shownTiers.map((tier) => (
                          <span key={tier.id} className="mt-1 block">
                            {tier.label}: {tier.steps} steps, about {(tier.area / 1e6).toFixed(1)} megapixels
                          </span>
                        ))}
                      </>
                    ) : undefined
                  }
                  action={!cloud && !external && shownModel && shownSettings && (status?.loaded || pendingModelDefaults) && (
                <ModelSettingsBar
                  kind="image"
                  model={shownModel}
                  settings={shownSettings}
                  current={{ steps: effectiveSteps, guidance, width, height }}
                  changed={settingsChanged}
                  newSize={sizeChanged({ width, height }, imageDefaultRecipe, true)}
                  onApply={applyModelSettings}
                />
              )}
                >
                  {showTiers && (
                    <PillTabs
                      compact
                      ariaLabel="Quality"
                      className="w-full"
                      value={activeTier(tiers, tierNow) ?? ""}
                      onValueChange={applyTier}
                      tabs={shownTiers.map((tier) => ({ value: tier.id, label: tier.label }))}
                    />
                  )}
                    <PanelSlider
                      label="Steps"
                      hint={
                        maxSteps !== null
                          ? `The loaded model is distilled to ${maxSteps} steps, one output head per step: it runs 1 to ${maxSteps}, and the reference workflows use ${maxSteps}.`
                          : "Number of denoising steps. Start with the selected model's default; more steps take longer and may not improve quality."
                      }
                      value={effectiveSteps}
                      min={1}
                      max={maxSteps ?? stepsSliderMax(startSteps, steps)}
                      step={1}
                      onChange={setSteps}
                      initial={shownSettings?.start.steps}
                    />
                  <PanelSlider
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
                  {canDraft && (
                    <PanelSwitch
                      label="Draft first"
                      hint="Makes small, quick versions. Pick the one you like and press Enhance to redraw it at full size. Small details may change."
                      checked={draftFirst}
                      onChange={setDraftFirst}
                    />
                  )}
                </PanelGroup>
              )}
              <PanelGroup title="Output">
                <PanelCount
                  label="Images"
                  value={howMany}
                  max={RUNS_SLIDER_MAX * (cloud ? maxBatch : 1)}
                  onChange={pickHowMany}
                />
                {!cloud && <PanelSeed value={seed} last={lastSeed} onChange={setSeed} />}
              </PanelGroup>
              <PanelGroup title="Prompt">
                {upsamplerCapability.supported && (
                  <EnhancePromptControls
                    enabled={enhanceOn}
                    withImage={workflow !== "create"}
                    onEnabledChange={changeEnhancePrompt}
                    modelKey={`${status?.repo_id ?? ""}|${status?.gguf_filename ?? ""}|${loadEpoch}`}
                    unenhancedRuns={unenhancedRuns}
                    family={status?.family ?? null}
                    prompt={prompt}
                    previewRequest={() => {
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
                      replacePrompt(workflow, caption, () => setEnhanceOverride(enhanceOn));
                      setEnhanceOverride(false);
                    }}
                  />
                )}
                {negativeCapable && (
                  <NegativePromptField
                    value={shownNegative(negativeChoice, modelNegative)}
                    onChange={(value) => setNegativeChoice(editedNegative(value, modelNegative, familyNegative))}
                    open={negativeOpen}
                    onOpenChange={setNegativeOpen}
                    hint={
                      negativeMinGuidance === null
                        ? "What to steer the image away from."
                        : `What to steer the image away from. Only used when guidance is above ${negativeMinGuidance}.`
                    }
                  />
                )}
              </PanelGroup>
              {!external && !loraCapable && offersNativeLoraReload(status) && (
                <div className="flex items-center justify-between gap-2 rounded-lg border border-dashed px-3 py-2 text-xs text-muted-foreground">
                  <span>LoRAs are off on this load; the native engine applies them to this GGUF.</span>
                  <Button size="sm" variant="secondary" className="shrink-0 text-xs" disabled={busy !== null} onClick={handleNativeReload}>
                    Reload with native engine
                  </Button>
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
                {loraCapable && (
                  <PanelGroup
                    title="LoRAs"
                    hint="Style or character adapters applied on top of the model. Pick one from Add LoRA, enter a Hugging Face repo id, or add a folder of LoRA files, then set the strength (1.0 = full effect, 0 disables). Stack several."
                    action={loraFoldersButton}
                  >
                    <div className="space-y-2">
                      {availableLoras.length > 0 && (
                        <datalist id="diffusion-lora-suggestions">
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
                              onFocus={() => {
                                typedLoraId.current = sel.id;
                                if (i === focusLoraRow) setFocusLoraRow(null);
                              }}
                              onBlur={() => {
                                if (typedLoraId.current !== sel.id) applyLoraRecipe(sel);
                              }}
                              list={availableLoras.length > 0 ? "diffusion-lora-suggestions" : undefined}
                              aria-label={`LoRA ${i + 1}`}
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
                          <PanelSlider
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
                              applyLoraRecipe(spec);
                            }}
                          />
                        )}
                      </div>
                    </div>
                    <OnDeviceFoldersDialog
                      open={loraFoldersOpen}
                      onOpenChange={setLoraFoldersOpen}
                      onInventoryChange={() => setLoraRefreshKey((k) => k + 1)}
                    />
                  </PanelGroup>
                )}
                {controlnetCapable && availableControlNets.length > 0 && workflow === "create" && (
                  <PanelGroup
                    title="ControlNet"
                    hint="Condition the image on a control map (edges / depth / pose). Union models cover many types. Use 'Canny' to trace edges from your image, or 'Passthrough' if it is already a control map."
                  >
                    <>
                      <Select value={controlnetId || undefined} onValueChange={setControlnetId}>
                        <SelectTrigger className="h-8 w-full text-xs">
                          <SelectValue placeholder="Select a ControlNet" />
                        </SelectTrigger>
                        <SelectContent className="create-menu">
                          {availableControlNets.map((c) => (
                            <SelectItem key={c.id} value={c.id}>
                              {c.display_name}
                              {c.downloaded === false && c.size_bytes ? ` (${formatBytes(c.size_bytes)} download)` : ""}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                      {controlnetNote && <p className="text-xs text-muted-foreground">{controlnetNote}</p>}
                      {controlnetOffered(controlnetId) && (
                        <>
                          <ImageDropzone
                            value={controlImage}
                            onChange={setControlImage}
                            onRead={controlOn}
                            cropSubject="Control image"
                          />
                          <div className="flex items-center gap-2">
                            <span className="shrink-0 text-xs text-muted-foreground">Control type</span>
                            <Select value={controlType} onValueChange={setControlType}>
                              <SelectTrigger className="h-8 flex-1 text-xs">
                                <SelectValue />
                              </SelectTrigger>
                              <SelectContent className="create-menu">
                                {controlTypeOptions.map((t) => (
                                  <SelectItem key={t} value={t}>
                                    {CONTROL_TYPE_LABELS[t] ??
                                      `${t.charAt(0).toUpperCase()}${t.slice(1)} (map)`}
                                  </SelectItem>
                                ))}
                              </SelectContent>
                            </Select>
                          </div>
                          <PanelSlider
                            label="Strength"
                            value={controlStrength}
                            min={0}
                            max={2}
                            step={0.05}
                            onChange={setControlStrength}
                          />
                        </>
                      )}
                    </>
                  </PanelGroup>
                )}
              {(!external || samplerOptions.length > 1 || detailerReady || fastCfgShown || hiresVisible(hiresCapability, workflow)) && (
              <AdvancedSettings
                changed={detailerOn || samplerChoice.sampler !== (samplerOptions[0]?.id ?? samplerChoice.sampler)}
              >
                <PanelGroup title="Sampling">
                {samplerOptions.length > 1 && (
                  <PanelField
                    label="Sampler"
                    hint="How each denoising step is taken. Model default keeps the scheduler the model ships with. Community checkpoints often name one, such as DPM++ 2M with Karras."
                  >
                    <div className="flex items-center gap-2">
                      <Select
                        value={samplerChoice.sampler}
                        onValueChange={(v) => changeSamplerChoice({ sampler: v })}
                      >
                        <SelectTrigger className="h-8 flex-1 text-xs" aria-label="Sampler">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent className="create-menu">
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
                        <SelectContent className="create-menu">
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
                  </PanelField>
                )}
                  <ShiftField control={shiftControl} value={shiftValue} onChange={setShiftValue} />
                  <FastCfgField available={fastCfgShown} enabled={fastCfgOn} onChange={changeFastCfg} />
                  {!external && sdControls}
                </PanelGroup>
                <PanelGroup title="Finishing">
                {hiresVisible(hiresCapability, workflow) ? (
                  <HiresControls capability={hiresCapability} choice={hires} onChange={setHires} width={width} height={height} />
                ) : !external && workflow === "create" && status?.hires_unavailable_reason ? (
                  <p className="pt-2 text-xs text-muted-foreground">{status.hires_unavailable_reason}</p>
                ) : null}
                <DetailerField
                  available={detailerReady}
                  enabled={detailerOn}
                  onEnabledChange={setDetailerOn}
                  options={detailerOptions}
                  onOptionsChange={setDetailerOptions}
                />
                </PanelGroup>
                <PanelGroup title="Batches">
                  {batchControls}
                {!cloud && compareAvailable && (
                  <ComparePanel
                    context={compareContext}
                    busy={busy !== null || compareRun !== null || !imagePresets.hydrated}
                    seedFieldEmpty={!seed.trim()}
                    variationSeed={sdCaps?.variation_seed ? parseVariationSeed(sdChoice.variationSeed) : null}
                    modelName={status?.repo_id ?? null}
                    width={width}
                    height={height}
                    steps={effectiveSteps}
                    guidance={effectiveGuidance}
                    onRun={runCompare}
                  />
                )}
                </PanelGroup>
                {!cloud && !external && (
                  <>
                    <PanelGroup title="Speed and memory" hint="Used while the model loads. Reapply reloads it with what you changed.">
                      {loadControls}
                      {loraCapable && (
                        <PanelSelect
                        label={LORA_FUSE_CONTROL_LABEL}
                        hint={LORA_FUSE_CONTROL_HINT}
                        badge={<ResolvedBadge status={status} controlKey="lora_fuse" />}
                        value={loraFuse}
                        onChange={(v) => setLoraFuse(v as LoraFuseChoice)}
                        options={withPrecisionDenials(LORA_FUSE_OPTIONS, unusedSettings?.lora_fuse)}
                      />
                      )}
                    </PanelGroup>
                    <PanelGroup title="Model">
                      {!hasConnections && runOnRow}
                      {modelControls}
                <EmbeddingsField
                  family={status?.family}
                  enabled={embeddingsEnabled}
                  onInsert={insertEmbedding}
                />
                    </PanelGroup>
                    <PanelGroup title="While making images">{runControls}</PanelGroup>
                    <LoadedBuildSummary status={status} />
                    {status?.loaded && (canReapply || residentReloadTarget(status) !== null) && (
                      <Button type="button" variant="secondary" size="sm" className="w-full" disabled={busy !== null} onClick={handleReapply}>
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
      <CompareGridDialog />
      {active && consentDialog}
      {loadAnywayDialog}
    </div>
  );
  return (
    <WallDownload.Provider value={imageInfoStamp ? downloadStamped : undefined}>
      {content}
    </WallDownload.Provider>
  );
}
