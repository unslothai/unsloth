// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AdvancedGpuSlider } from "./advanced-gpu-slider";
// eslint-disable-next-line no-restricted-imports -- leaf import; the UI barrels would cycle.
import { VramBudgetControl } from "@/features/settings/components/vram-budget-control";
import { ArrowTurnBackwardIcon, Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { InferenceEnginePicker } from "./inference-engines";
import { engineForModel, ggufOnManagedEngine } from "@/lib/managed-engine";
import { looksLikeLocalPath } from "@/lib/local-path";
import { modelDisplayName } from "../model-config/model-identity";
import {
  cachedStagedDims,
  rememberStagedDims,
  stagedDimsLastInconclusive,
  type StagedDims,
} from "../model-config/staged-dims-cache";
import { type RunSettingsNaming, RunSettingsPicker } from "./saved-run-settings-row";
import {
  adoptRememberedRunSettings,
  deleteSavedRunSettings,
  findSavedRunSettings,
  getPinnedRunSettings,
  getRunSettingsLoadedOnce,
  isRunSettingsLimitReached,
  newRunSettingsName,
  normalizeSavedRunSettingsName,
  noteRunSettingsLoadedOnce,
  quantsSelectingRunSettings,
  renameSavedRunSettings,
  SAVED_RUN_SETTINGS_PER_MODEL_MAX,
  saveRunSettings,
  setPinnedRunSettings,
  setSelectedRunSettings,
  usePinnedRunSettings,
  useSavedRunSettings,
  useSelectedRunSettings,
} from "../model-config/saved-run-settings";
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
import { useLlamaCppBackend } from "@/hooks/use-llama-backend";
import { useSliderDraft } from "@/hooks/use-slider-draft";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { InfoHint } from "@/components/ui/info-hint";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { usePlatformStore } from "@/config/env";
import {
  GPU_LAYERS_AUTO,
  fetchGgufStagedMetadata,
  getCachedModelPath,
  gpuLayersPatch,
  moeCpuOffloadApplies,
  normalizeSpeculativeType,
  readPersistedGpuMemoryMode,
  readPersistedSpeculativeType,
  resolveStagedDiffusionClassification,
  useChatRuntimeStore,
} from "@/features/chat";
import {
  distributeByWeight,
  rebalanceSplit,
} from "@/features/chat/stores/chat-runtime-store";
import { useIsAccountOwner } from "@/features/auth";
import { prepareHfTokenForUse } from "@/features/hf-auth";
import {
  dropVramBudgetRetry,
  loadVramBudgetSettings,
  setVramBudgetLocked,
  settleVramBudgetSave,
  subscribeVramBudgetSettings,
} from "@/features/settings/api/vram-budget";
import {
  type GpuIndexKind,
  type SystemGpuDevice,
  cachedPinnableGpuContext,
  pinnableGpuContext,
  reconcileGpuSelection,
  useGpuDevices,
  useInferenceGpuInfo,
} from "@/hooks/use-gpu-info";
import {
  DEFAULT_VRAM_FRACTION,
  resolveFreeGpuCapacityGb,
  resolveMemoryCapacityGb,
} from "@/hooks/gpu-vram";
import { ChevronDownStandardIcon, ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import {
  DRAFTER_MODEL_SPEC_TYPES,
  MLX_SPECULATIVE_TYPES,
  type MlxDrafter,
  mlxDrafterChoices,
  mlxSpeculativeMode,
  resolveSpeculativeType,
  SPECULATIVE_TYPE_LABELS,
} from "@/lib/speculative-modes";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  type ReactNode,
  type Ref,
  type SetStateAction,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { useShallow } from "zustand/react/shallow";
import {
  type ModelMemorySettings,
  loadModelMemorySettings,
  subscribeModelMemorySettings,
} from "@/features/settings/api/model-memory";
import {
  type LlamaFlagCatalog,
  loadLlamaFlagCatalog,
  loadManagedLlamaFlags,
  subscribeLlamaFlagCatalog,
} from "../api/llama-flags";
import { type MemoryEstimate, type MlxOffloadablePart } from "../api/memory-estimate";
import { fetchMlxDrafters } from "../api/mlx-drafters";
import {
  autoContextQuote,
  fixedLayerContextPin,
  resolveEstimateContext,
  resolveMlxServedWindow,
  shouldRequestMemoryEstimate,
} from "../model-config/estimate-context";
import {
  MLX_OFFLOAD_SLIDER_AUTO,
  mlxOffloadDecided,
  mlxOffloadFromSlider,
  mlxOffloadModePatch,
  mlxOffloadSliderValue,
  resolveReclaimableMemoryCredit,
  residentPlacementGpuIds,
} from "../model-config/memory-fit";
import {
  resolveResidentEstimateRequest,
  selectResidentEstimateSettings,
} from "../model-config/resident-memory-request";
import { useMemoryEstimate } from "../hooks/use-memory-estimate";
import { usePrefillOptionAvailable } from "../hooks/use-int8-prefill-available";
import {
  fetchLoadModelOverride,
  fromApiOverride,
  modelOverrideKey,
  panelOverrideRow,
  syncModelOverride,
} from "../api/model-overrides";
import {
  diagnoseExtraArgs,
  extraArgsAreLoadable,
  formatExtraArgs,
  parseExtraArgs,
  sanitizeStoredExtraArgs,
} from "../model-config/llama-extra-args";
import {
  attachedLoraAdapters,
  loraAdapterChoices,
  loraAdapterLabel,
  loraAdapterPathPlaceholder,
  withLoraAdapter,
  withoutLoraAdapter,
} from "../model-config/lora-adapter-args";
import {
  useDefaultChatTemplate,
  useModelMaxPositionEmbeddings,
} from "../hooks/use-model-defaults";
import { perModelConfigsEqual } from "../model-config/apply-per-model-config";
import {
  clearExtraArgsEditForDraft,
  clearModelConfigDraftEdited,
  isExtraArgsHydratedForDraft,
  isModelConfigDraftEdited,
  markModelConfigDraftEdited,
  markExtraArgsHydratedForDraft,
  modelConfigDraftKey,
  patchModelConfigDraft,
  primeModelConfigDraft,
  readExtraArgsEditForDraft,
  readModelConfigDraft,
  replaceModelConfigDraft,
  retainModelConfigDraft,
  setExtraArgsEditForDraft,
  setExtraArgsEditLoadableForDraft,
  setModelConfigDraftPickedSet,
  setModelConfigDraftRemember,
  setModelConfigDraftSavedRemember,
  subscribeModelConfigDraft,
} from "../model-config/model-config-draft";
import { loadedConfigSignature } from "../model-config/config-signature";
import { ggufQuantLabel } from "../model-config/model-identity";
import { resolveModelLocation, shortModelLocation } from "../model-config/model-location";
import {
  CACHE_RAM_LLAMA_DEFAULT,
  CACHE_RAM_MAX,
  CACHE_RAM_MIN,
  CONTEXT_LENGTH_MIN,
  CTX_CHECKPOINTS_LLAMA_DEFAULT,
  CTX_CHECKPOINTS_MAX,
  CTX_CHECKPOINTS_MIN,
  DEFAULT_MAX_SEQ_LENGTH,
  DEFAULT_PER_MODEL_CONFIG,
  DRAFT_N_MAX_SPEC_TYPES,
  kvCacheDtypeOptions,
  LOAD_MODES,
  LOAD_MODE_DEFAULT,
  MAX_SEQ_LENGTH_MAX,
  MAX_SEQ_LENGTH_MIN,
  MAX_SEQ_LENGTH_STEP,
  MLX_KV_QUANTS,
  mlxKvQuantLabel,
  type MlxKvQuant,
  type MlxOffload,
  N_BATCH_LLAMA_DEFAULT,
  N_BATCH_MAX,
  N_BATCH_MIN,
  N_PARALLEL_MAX,
  N_PARALLEL_MIN,
  type PerModelConfig,
  SEPARATE_DRAFT_MODEL_SPEC_TYPES,
  SPECULATIVE_TYPES,
  deletePerModelConfig,
  floorMaxSeqLength,
  isDefaultConfig,
  isReasoningBudgetMessageValid,
  contextPinPatch,
  isServedByMlx,
  NPU_POWER_MODES,
  type NpuPowerMode,
  savedContextPin,
  normalizeMaxSeqLength,
  normalizePerModelConfig,
  PER_MODEL_CONFIG_UPDATED_EVENT,
  perModelConfigStorageChanged,
  pinSpeculativeMode,
  readAdvancedSettingsOpen,
  resolveInitialConfig,
  saveAdvancedSettingsOpen,
  savePerModelConfig,
  storedSpeculativeAuto,
  subscribeAdvancedSettingsOpen,
  sameEngramPrecision,
} from "../model-config/per-model-config";
import { type EngramTableDetail, formatBytes, listGgufVariants } from "@/features/hub";
import { isAudioRuntimeGguf } from "../../audio/audio-cpp-catalog";
import {
  isNpuModelId,
  isNpuOnnxModel,
  refreshNpuModels,
  useNpuCatalogStore,
  useNpuDisplayName,
  useNpuStatus,
} from "../../npu";
import {
  type RunConfigImport,
  SharedRunConfigControls,
  SharedRunConfigReview,
  cancelRunConfigImportForEdit,
  isRunConfigEditorChange,
  isRunConfigVariantUnresolved,
} from "../sharing";
import { ChatTemplateEditorDialog } from "./chat-template-editor-dialog";
import { MemoryEstimateRow } from "./memory-estimate-row";
import type { ModelPickTarget } from "./model-selector/types";
import type { ModelConfigFocus } from "../model-config/model-config-handoff";
import { reconcileTensorSplit } from "@/hooks/gpu-tensor-split";
import {
  NumericValueInput,
  type NumericValueInputHandle,
} from "./numeric-value-input";
import { Copy01Icon } from "@hugeicons/core-free-icons";

const ROW_CLASS = "config-row flex min-h-8 items-center justify-between gap-3";
const LABEL_CLASS =
  "min-w-0 truncate text-ui-13 font-medium leading-[1.25] tracking-nav text-foreground";
const LABEL_CLASS_WRAP =
  "min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-foreground";
const CONTROL_SURFACE =
  "rounded-full border-transparent bg-[var(--panel-input-surface)] hover:bg-[var(--panel-input-surface-hover)] dark:bg-[var(--panel-input-surface)] dark:hover:bg-[var(--panel-input-surface-hover)]";
// Fixed width so the box does not jump under the caret; narrow for a ~240px panel.
const INPUT_WIDTH_CLASS = "w-[calc(84px*var(--ui-space-scale,1))] shrink-0";
const SELECT_WIDTH_CLASS = "w-auto max-w-full shrink-0";
const SELECT_TRIGGER_CLASS = `panel-select-trigger grid h-8! min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-2 ${SELECT_WIDTH_CLASS} [&_[data-slot=select-value]]:min-w-0 [&_[data-slot=select-value]]:truncate [&>svg]:shrink-0`;
const NUMBER_INPUT_CLASS = `panel-field h-8 ${INPUT_WIDTH_CLASS}`;
const TEXT_INPUT_CLASS = `panel-field h-8 ${INPUT_WIDTH_CLASS} min-w-0`;

// Bare number: "auto (2048)" overflows the 84px field.
function autoFieldProps(served: number | null | undefined) {
  return served != null
    ? { placeholder: String(served), title: `Auto: ${served} in use` }
    : { placeholder: "auto" };
}

const KV_CACHE_DTYPE_AUTO = "auto";

function kvCacheAutoLabel(inUse: string | null | undefined): string {
  return inUse ? `Auto (${inUse})` : "Auto";
}

const MLX_SPECULATIVE_TYPE_LABELS: Record<
  (typeof MLX_SPECULATIVE_TYPES)[number],
  string
> = {
  auto: "Auto",
  mtp: "MTP",
  dflash: "DFlash",
  dspark: "DSpark",
  eagle3: "EAGLE-3",
  ngram: "Ngram",
  off: "Off",
};

const LOAD_MODE_LABELS: Record<(typeof LOAD_MODES)[number], string> = {
  auto: "Auto",
  none: "None",
  mmap: "mmap",
  mlock: "mlock",
  "mmap+mlock": "mmap+mlock",
  dio: "DirectIO",
};

// Mirrors _LOAD_MODE_MLOCK_VALUES | _LOAD_MODE_RESERVING_VALUES in llama_server_args.py.
const RAM_RESERVING_LOAD_MODES = new Set(["none", "mlock", "mmap+mlock"]);

/** null when the pick reaches the command line untouched; Keep resident wins outright. */
function loadModeOverrideNotice(
  mode: string | null,
  settings: ModelMemorySettings | null,
): string | null {
  if (mode == null || settings == null) {
    return null;
  }
  if (settings.keepResident && !settings.noRamReserve) {
    return mode === "mmap+mlock"
      ? null
      : "This will be replaced by mmap+mlock: Keep model in GPU memory, in Settings, owns how the weights are held.";
  }
  if (settings.noRamReserve && RAM_RESERVING_LOAD_MODES.has(mode)) {
    return "This will be removed: Don't reserve system RAM, in Settings, chooses the loading policy. Supported Windows builds skip the mapping for a full GPU offload; other placements use the default mmap path.";
  }
  return null;
}

/** Hard floor 2, else served slots; a build without --kv-unified serves one slot. */
function effectiveBatchFloor(
  requestedSlots: number | null | undefined,
  limits:
    | { defaultParallelSlots?: number; parallelSlotsClamped?: boolean }
    | null
    | undefined,
): number {
  if (limits?.parallelSlotsClamped) {
    return 2;
  }
  return Math.max(2, requestedSlots ?? limits?.defaultParallelSlots ?? 2);
}

function hasNonDefaultAdvanced(config: PerModelConfig): boolean {
  return (
    config.kvCacheDtype != null ||
    (config.speculativeType ?? "auto") !== "auto" ||
    config.specDraftNMax != null ||
    config.specDraftCacheDtype != null ||
    config.specDraftModel != null ||
    config.nParallel != null ||
    config.reasoningBudget !== -1 ||
    config.reasoningBudgetMessage !== "" ||
    config.nBatch != null ||
    config.nUbatch != null ||
    config.loadMode != null ||
    config.ctxCheckpoints != null ||
    config.cacheRam != null ||
    config.tensorParallel ||
    config.disableVision ||
    config.engramPrecision != null ||
    config.chatTemplateOverride != null ||
    // Hidden flags change behaviour, so do not open collapsed claiming defaults.
    (config.llamaExtraArgs != null && config.llamaExtraArgs.length > 0) ||
    (config.gpuMemoryMode ?? "auto") !== "auto" ||
    (config.gpuLayers != null && config.gpuLayers >= 0) ||
    (config.nCpuMoe ?? 0) > 0 ||
    config.selectedGpuIds != null
  );
}

function withoutUnsupportedDiffusionSettings(
  config: PerModelConfig,
  currentGpuIndexKind: GpuIndexKind | null = null,
): PerModelConfig {
  const hasUnsupportedGpuPick =
    config.selectedGpuIds != null &&
    (config.selectedGpuIndexKind === "vulkan" ||
      currentGpuIndexKind === "vulkan");
  if (
    (config.gpuMemoryMode ?? "auto") === "auto" &&
    config.gpuLayers == null &&
    config.nCpuMoe == null &&
    config.tensorSplit == null &&
    config.reasoningBudget === -1 &&
    config.reasoningBudgetMessage === "" &&
    !config.tensorParallel &&
    !config.disableVision &&
    config.engramPrecision == null &&
    config.nBatch == null &&
    config.nUbatch == null &&
    (config.llamaExtraArgs == null || config.llamaExtraArgs.length === 0) &&
    !hasUnsupportedGpuPick
  ) {
    return config;
  }
  return {
    ...config,
    gpuMemoryMode: "auto",
    gpuLayers: undefined,
    nCpuMoe: undefined,
    tensorSplit: null,
    reasoningBudget: -1,
    reasoningBudgetMessage: "",
    tensorParallel: false,
    disableVision: false,
    engramPrecision: null,
    nBatch: null,
    nUbatch: null,
    // The diffusion shim never passes llama-server flags but the load would record them.
    llamaExtraArgs: null,
    ...(hasUnsupportedGpuPick
      ? {
          selectedGpuIds: undefined,
          selectedGpuIndexKind: undefined,
        }
      : {}),
  };
}

function reconcileConfigGpuSelection(
  config: PerModelConfig,
  isDiffusion: boolean,
  gpuDevices?: SystemGpuDevice[],
): PerModelConfig {
  const context = cachedPinnableGpuContext(isDiffusion, gpuDevices);
  const supported = isDiffusion
    ? withoutUnsupportedDiffusionSettings(config, context.indexKind ?? null)
    : config;
  if (supported.selectedGpuIds == null) {
    return supported;
  }
  const reconciled = reconcileGpuSelection(
    supported.selectedGpuIds,
    supported.selectedGpuIndexKind,
    context.indexKind,
    context.ids,
  );
  const next = {
    ...supported,
    selectedGpuIds: reconciled.ids ?? undefined,
    tensorSplit: reconcileTensorSplit(supported.tensorSplit, supported.selectedGpuIds, reconciled.ids),
    selectedGpuIndexKind:
      reconciled.ids === null ? undefined : reconciled.indexKind,
  };
  return perModelConfigsEqual(next, supported) ? supported : next;
}

function ChatTemplateSetting({
  config,
  onEditTemplate,
  readOnly = false,
}: {
  config: PerModelConfig;
  onEditTemplate: () => void;
  readOnly?: boolean;
}) {
  return (
    <div className={ROW_CLASS}>
      <div className="flex min-w-0 items-center gap-1.5">
        <span className={LABEL_CLASS}>Chat Template</span>
        <InfoHint>
          {readOnly
            ? "Preview the model's chat template. This backend cannot take a custom one."
            : "Replace the model's chat template with custom Jinja. Applies on load."}
        </InfoHint>
      </div>
      <div className="flex shrink-0 items-center gap-2">
        {readOnly ? null : (
          <span className="text-ui-12 text-muted-foreground">
            {config.chatTemplateOverride ? "Custom" : "Default"}
          </span>
        )}
        <Button
          type="button"
          size="sm"
          variant="ghost"
          className={`h-8 px-3.5 text-ui-13 ${CONTROL_SURFACE}`}
          onClick={onEditTemplate}
        >
          {readOnly ? "View" : "Edit"}
        </Button>
      </div>
    </div>
  );
}

function MaxSeqLengthSetting({
  value,
  max,
  inputMax,
  onChange,
  inputRef,
  isMlx,
  pinned,
  fittedToMemory,
  windowUnknown,
  unknownLabel = "—",
  hint,
}: {
  value: number;
  max: number;
  inputMax: number;
  onChange: (value: number) => void;
  inputRef?: Ref<NumericValueInputHandle>;
  isMlx?: boolean;
  pinned?: boolean;
  fittedToMemory?: boolean;
  windowUnknown?: boolean;
  unknownLabel?: string;
  hint?: string;
}) {
  const label = isMlx ? "Context" : "Max Seq Length";
  const { draft, sliderProps } = useSliderDraft(
    // Clamped, or the first nudge would jump from the shown number to the bound.
    Math.min(Math.max(value, MAX_SEQ_LENGTH_MIN), max),
    onChange,
  );
  const dragging = draft !== null;
  return (
    <div className="space-y-2">
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>{label}</span>
          <InfoHint>
            {hint ?? (isMlx
              ? "Tokens of context the model is sized for." +
                (fittedToMemory
                  ? " Fitted to this machine's memory, which is less than the model's own " +
                    "window. Set a length to ask for a different one."
                  : "")
              : "Maximum context window in tokens. Applies on load.")}
          </InfoHint>
        </div>
        <NumericValueInput
          ref={inputRef}
          value={draft ?? value}
          min={MAX_SEQ_LENGTH_MIN}
          max={inputMax}
          step={MAX_SEQ_LENGTH_STEP}
          onChange={onChange}
          displayValue={isMlx && windowUnknown && !dragging ? unknownLabel : undefined}
          derived={isMlx && !pinned && !dragging}
          ariaLabel={label}
          className={NUMBER_INPUT_CLASS}
          fixedWidth={true}
          size={8}
        />
      </div>
      <Slider
        min={MAX_SEQ_LENGTH_MIN}
        max={max}
        step={MAX_SEQ_LENGTH_STEP}
        {...sliderProps}
        aria-label={label}
      />
    </div>
  );
}

const CONTEXT_SLIDER_STEP = 128;

function GgufContextLengthSetting({
  value,
  autoValue,
  min,
  max,
  nativeContextLength,
  activeLoadedContext,
  refitsLoadedContext = null,
  inputRef,
  onChange,
  renderWarning,
  stacked = false,
}: {
  value: number;
  autoValue: number | null;
  min: number;
  max: number;
  nativeContextLength: number | null;
  activeLoadedContext: number | null;
  refitsLoadedContext?: number | null;
  inputRef?: Ref<NumericValueInputHandle>;
  onChange: (value: number) => void;
  renderWarning: (value: number) => ReactNode;
  // The narrow Run settings sidebar has no room for the slider beside the label and value.
  stacked?: boolean;
}) {
  // Auto (0) shows as a full bar; once a number is set, the far right is the real max.
  // Within a step of max counts: Radix rounds from min and may never land on max.
  const isMaxPosition = (v: number) => v > max - CONTEXT_SLIDER_STEP;
  // A keyed move down stays a decrement, or an off-grid max would snap the keyboard back.
  const keyed = useRef(false);
  const toSlider = (v: number) => (v === 0 ? max : v);
  const fromSlider = (v: number) =>
    isMaxPosition(v) && !(keyed.current && v < max)
      ? value === 0
        ? 0
        : max
      : v;
  const { draft, sliderProps } = useSliderDraft(toSlider(value), (v) =>
    onChange(fromSlider(v)),
  );
  const shown = draft == null ? value : fromSlider(draft);
  const isAuto = shown === 0;
  const reset = isAuto ? null : (
    <button
      type="button"
      onClick={() => onChange(0)}
      className="inline-flex size-[calc(18px*var(--ui-space-scale,1))] shrink-0 items-center justify-center rounded-full text-muted-foreground/70 transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      aria-label="Reset context to Auto"
      title="Reset to Auto"
    >
      <HugeiconsIcon icon={ArrowTurnBackwardIcon} className="size-4" strokeWidth={2} />
    </button>
  );
  const label = (
    // The hint and reset float after the label, so the slider's left gap counts from its text.
    <div className="relative flex shrink-0 items-center">
      <span className={LABEL_CLASS}>Context</span>
      <span className="absolute left-full ml-1.5 flex items-center gap-1">
        <InfoHint>
          The model&apos;s context window. Auto (a full bar) picks one that
          fits while keeping GPU speed; the reset button returns to it. A
          number requests an exact context window, up to{" "}
          {max.toLocaleString()} tokens; larger ones use more memory.
          {isAuto && activeLoadedContext != null
            ? ` Auto currently selected ${activeLoadedContext.toLocaleString()} tokens.`
            : ""}
          {isAuto && refitsLoadedContext != null
            ? ` The loaded ${refitsLoadedContext.toLocaleString()} tokens were fitted to other settings; Auto fits again on load.`
            : ""}
          {nativeContextLength != null
            ? ` This model's native context is ${nativeContextLength.toLocaleString()} tokens.`
            : ""}
        </InfoHint>
        {stacked ? null : reset}
      </span>
    </div>
  );
  const slider =
    nativeContextLength != null ? (
      <Slider
        min={min}
        max={max}
        step={CONTEXT_SLIDER_STEP}
        {...sliderProps}
        onKeyDownCapture={() => {
          keyed.current = true;
        }}
        onPointerDownCapture={() => {
          keyed.current = false;
        }}
        className={stacked ? undefined : "ml-12 mr-7 min-w-0 flex-1"}
        aria-label="Context"
        thumbValueText={(v) =>
          !(isMaxPosition(v) && value === 0)
            ? `${(isMaxPosition(v) ? max : v).toLocaleString()} tokens`
            : activeLoadedContext != null && autoValue != null
              ? `Auto, currently ${autoValue.toLocaleString()} tokens`
              : "Auto"
        }
      />
    ) : null;
  const input = (
    <div className="ml-auto flex shrink-0 items-center gap-1.5">
      {stacked ? reset : null}
      <NumericValueInput
        ref={inputRef}
        value={isAuto ? (autoValue ?? 0) : shown}
        min={min}
        max={max}
        step={1}
        onChange={onChange}
        displayValue={isAuto ? "Auto" : undefined}
        emptyOnFocus={isAuto && autoValue == null}
        placeholder={isAuto ? "Auto" : undefined}
        ariaLabel="Context"
        className={NUMBER_INPUT_CLASS}
        fixedWidth={true}
        size={8}
      />
    </div>
  );
  return (
    <div className="space-y-1">
      {stacked ? (
        <div className="space-y-2">
          <div className="config-row flex min-h-8 items-center">
            {label}
            {input}
          </div>
          {slider}
        </div>
      ) : (
        <div className="config-row flex min-h-8 items-center">
          {label}
          {slider}
          {input}
        </div>
      )}
      {renderWarning(shown)}
    </div>
  );
}

function DiffusionContextNote({
  value,
  requested,
  loadedContext,
}: {
  value: number;
  requested: number | null;
  loadedContext: number | null;
}) {
  if (loadedContext == null || value !== requested || value === loadedContext) {
    return null;
  }
  return (
    <p className="text-ui-11 text-amber-500">
      DiffusionGemma did not apply this value. It sized the context to fit
      memory and is running with {loadedContext.toLocaleString()} tokens.
    </p>
  );
}

function clampMaxSeqLength(value: number, max: number): number {
  const normalized = normalizeMaxSeqLength(value) ?? MAX_SEQ_LENGTH_MIN;
  return Math.max(MAX_SEQ_LENGTH_MIN, Math.min(max, normalized));
}

function VramBudgetRow() {
  const modelLoading = useChatRuntimeStore((s) => s.modelLoading);
  return <VramBudgetControl modelLoading={modelLoading} />;
}

function GpuMemorySettings({
  config,
  update,
  layerCount,
  moeLayerCount,
  isDiffusion,
  gpuDevices,
  gpuLayersInputRef,
  moeLayersInputRef,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  layerCount: number | null;
  moeLayerCount: number | null;
  isDiffusion: boolean;
  gpuDevices: SystemGpuDevice[];
  gpuLayersInputRef?: Ref<NumericValueInputHandle>;
  moeLayersInputRef?: Ref<NumericValueInputHandle>;
}) {
  const mode = config.gpuMemoryMode ?? "auto";
  const isManual = mode === "manual";
  const gpuLayers = config.gpuLayers ?? GPU_LAYERS_AUTO;
  // At Auto, llama.cpp --fit owns the layout, so MoE-offload does not apply.
  const autoLayers = isManual && gpuLayers < 0;
  // llama.cpp counts the output layer as offloadable, hence +1.
  const gpuLayersMax = layerCount != null ? layerCount + 1 : 256;
  const nCpuMoe = config.nCpuMoe ?? 0;
  const moeLayersMax = moeLayerCount ?? 0;
  const showMoeSlider =
    isManual && moeCpuOffloadApplies(gpuLayers) && moeLayersMax > 0;
  const selectedGpuIds = config.selectedGpuIds ?? null;
  // Hidden only for Studio's llama.cpp; the load drops a saved pick of it once the runtime is known.
  const gpuContext = pinnableGpuContext(
    gpuDevices,
    isDiffusion,
    !ggufOnManagedEngine(true, config.engine),
  );
  const pinnableDevices = gpuContext.devices ?? [];
  const gpuIndexKind = gpuContext.indexKind ?? null;
  const singleGpuInUse = (selectedGpuIds ?? gpuContext.ids ?? []).length <= 1;
  const showGpuPicker = (gpuContext.ids?.length ?? 0) > 1;
  const isGpuChecked = (index: number) =>
    selectedGpuIds === null || selectedGpuIds.includes(index);
  // List order is the device order the backend pins, so a re-checked GPU goes to the end.
  const orderedGpuIds = selectedGpuIds ?? gpuContext.ids ?? [];
  // Mirrors the backend's --tensor-split gate.
  const splitTotal = Math.max(0, Math.min(gpuLayers, gpuLayersMax));
  const showSplit =
    !isDiffusion &&
    isManual &&
    !autoLayers &&
    splitTotal > 0 &&
    showGpuPicker &&
    orderedGpuIds.length > 1;
  const splitIsPercent = Boolean(config.tensorParallel);
  const splitScale = splitIsPercent ? 100 : splitTotal;
  const tensorSplit = config.tensorSplit ?? null;
  const splitIsCustom =
    tensorSplit != null && tensorSplit.length === orderedGpuIds.length;
  const splitShares = showSplit
    ? distributeByWeight(
        splitScale,
        splitIsCustom
          ? tensorSplit
          : orderedGpuIds.map(
              (id) =>
                pinnableDevices.find((d) => d.index === id)?.memoryTotalGb ?? 1,
            ),
      )
    : [];
  const setSplitShare = (id: number, value: number) => {
    const k = orderedGpuIds.indexOf(id);
    if (k < 0) return;
    update({
      // Bind even an all-GPU split to the exact ordered set before it can be saved.
      selectedGpuIds: [...orderedGpuIds],
      selectedGpuIndexKind: gpuIndexKind,
      tensorSplit: rebalanceSplit(splitScale, splitShares, k, value),
    });
  };
  const commitGpuIds = (next: number[], nextSplit: number[] | null = null) => {
    if (next.length === 0) return;
    update({
      selectedGpuIds: next,
      selectedGpuIndexKind: gpuIndexKind,
      // Positional, so a different GPU set invalidates it.
      tensorSplit: nextSplit,
    });
  };
  const toggleGpu = (index: number) => {
    commitGpuIds(
      orderedGpuIds.includes(index)
        ? orderedGpuIds.filter((i) => i !== index)
        : [...orderedGpuIds, index],
    );
  };
  const orderedPinnableDevices = [
    ...orderedGpuIds
      .map((id) => pinnableDevices.find((d) => d.index === id))
      .filter((d): d is SystemGpuDevice => d !== undefined),
    ...pinnableDevices.filter((d) => !orderedGpuIds.includes(d.index)),
  ];
  const moveGpu = (index: number, delta: -1 | 1) => {
    const from = orderedGpuIds.indexOf(index);
    const to = from + delta;
    if (from < 0 || to < 0 || to >= orderedGpuIds.length) return;
    const next = [...orderedGpuIds];
    [next[from], next[to]] = [next[to], next[from]];
    let nextSplit: number[] | null = null;
    if (splitIsCustom) {
      nextSplit = [...tensorSplit];
      [nextSplit[from], nextSplit[to]] = [nextSplit[to], nextSplit[from]];
    }
    commitGpuIds(next, nextSplit);
  };
  return (
    <>
      <div className={isDiffusion ? "hidden" : ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>GPU Memory</span>
          <InfoHint>
            <div className="flex flex-col gap-1.5">
              <div>
                <span className="font-medium">Default:</span> Unsloth fits the
                model and context to your GPUs.
              </div>
              <div>
                <span className="font-medium">Manual:</span> set GPU Layers
                yourself.
              </div>
            </div>
          </InfoHint>
        </div>
        <Select
          value={mode}
          onValueChange={(v) =>
            update(
              v === "manual"
                ? { gpuMemoryMode: "manual" }
                : {
                    gpuMemoryMode: "auto",
                    gpuLayers: undefined,
                    nCpuMoe: undefined,
                    selectedGpuIds: undefined,
                    selectedGpuIndexKind: undefined,
                    tensorSplit: null,
                  },
            )
          }
        >
          <SelectTrigger
            animateRadius={false}
            icon={ChevronDownStandardIcon}
            iconClassName="size-3.5"
            className={SELECT_TRIGGER_CLASS}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
            <SelectItem value="auto">Default</SelectItem>
            <SelectItem value="manual">Manual</SelectItem>
          </SelectContent>
        </Select>
      </div>
      {!isDiffusion && (!isManual || autoLayers) && gpuDevices.length > 0 && (
        <VramBudgetRow />
      )}
      {!isDiffusion && isManual && (
        <>
          <AdvancedGpuSlider
            label="GPU Layers"
            inputRef={gpuLayersInputRef}
            value={Math.max(GPU_LAYERS_AUTO, Math.min(gpuLayers, gpuLayersMax))}
            min={GPU_LAYERS_AUTO}
            max={gpuLayersMax}
            onChange={(v) => update(gpuLayersPatch(v))}
            format={(v) => (v < 0 ? "Auto" : undefined)}
            info={
              <>
                Layers to keep on the GPU (--gpu-layers); the rest run on CPU.
                Auto sizes the split to fit VRAM.
              </>
            }
          />
          {showMoeSlider && (
            <AdvancedGpuSlider
              label="MoE Layers on CPU"
              inputRef={moeLayersInputRef}
              value={Math.min(nCpuMoe, moeLayersMax)}
              min={0}
              max={moeLayersMax}
              onChange={(v) => update({ nCpuMoe: v })}
              info={
                <>
                  Keep the experts of this many MoE layers on the CPU
                  (--n-cpu-moe) to save VRAM. 0 keeps every expert on the GPU.
                </>
              }
            />
          )}
        </>
      )}
      {showGpuPicker && (
        <div className="space-y-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS}>GPUs</span>
            <InfoHint>
              Unsloth picks GPUs automatically. Checking them here limits it to
              those.
              {!isDiffusion &&
                " Their order here is the order the model gets them."}{" "}
              Keep at least one selected.
              {showSplit &&
                (splitIsPercent
                  ? " The number beside each is its share of every layer, in percent (--tensor-split)."
                  : " The numbers set the relative layer split (--tensor-split). Max Memory Usage shows the resulting placement when available.")}
            </InfoHint>
            {showSplit && splitIsCustom && (
              <button
                type="button"
                className="ml-auto shrink-0 rounded px-1 text-ui-12 text-muted-foreground hover:text-foreground"
                onClick={() => update({ tensorSplit: null })}
              >
                Reset split
              </button>
            )}
          </div>
          <div className="flex flex-col gap-2">
            {orderedPinnableDevices.map((d, position) => (
              <div
                key={d.index}
                className="flex items-center justify-between gap-3"
              >
                <span className="min-w-0 break-words text-ui-12 text-muted-foreground">
                  GPU {d.index}: {d.name}
                  {d.memoryTotalGb
                    ? ` · ${Math.round(d.memoryTotalGb)} GiB`
                    : ""}
                  {(d.pcieLinkWidth || d.pcieLinkGen) ? (
                    <span className="whitespace-nowrap">
                      {" · PCIe"}{d.pcieLinkGen ? ` Gen${d.pcieLinkGen}` : ""}
                      {d.pcieLinkWidth ? ` ×${d.pcieLinkWidth}` : ""}
                    </span>
                  ) : null}
                </span>
                {showSplit && isGpuChecked(d.index) && (
                  <div className="ml-auto flex shrink-0 items-center gap-1">
                    <NumericValueInput
                      value={splitShares[orderedGpuIds.indexOf(d.index)] ?? 0}
                      min={0}
                      max={splitScale}
                      step={1}
                      onChange={(v) => setSplitShare(d.index, v)}
                      derived={!splitIsCustom}
                      ariaLabel={
                        splitIsPercent
                          ? `Share of each layer on GPU ${d.index}, percent`
                          : `Layer split weight for GPU ${d.index}`
                      }
                      className="panel-field h-7 w-[calc(52px*var(--ui-space-scale,1))] shrink-0"
                      fixedWidth={true}
                      size={4}
                    />
                    <span className="w-[3.25em] text-ui-12 text-muted-foreground">
                      {splitIsPercent ? "%" : "share"}
                    </span>
                  </div>
                )}
                {/* Not for diffusion: that runner uses the lowest id, or splits in id
                    order, so the arrows would move a row without moving the model, under
                    help text promising the opposite. */}
                {isGpuChecked(d.index) && !singleGpuInUse && !isDiffusion && (
                  <div className="flex shrink-0 items-center gap-0.5">
                    <button
                      type="button"
                      className="rounded px-1 text-ui-12 text-muted-foreground hover:text-foreground disabled:opacity-30"
                      aria-label={`Move GPU ${d.index} earlier`}
                      disabled={position === 0}
                      onClick={() => moveGpu(d.index, -1)}
                    >
                      ↑
                    </button>
                    <button
                      type="button"
                      className="rounded px-1 text-ui-12 text-muted-foreground hover:text-foreground disabled:opacity-30"
                      aria-label={`Move GPU ${d.index} later`}
                      disabled={position >= orderedGpuIds.length - 1}
                      onClick={() => moveGpu(d.index, 1)}
                    >
                      ↓
                    </button>
                  </div>
                )}
                <Switch
                  className="shrink-0"
                  checked={isGpuChecked(d.index)}
                  onCheckedChange={() => toggleGpu(d.index)}
                  disabled={isGpuChecked(d.index) && singleGpuInUse}
                />
              </div>
            ))}
          </div>
        </div>
      )}
    </>
  );
}

const MLX_KV_QUANT_AUTO = "auto";

const MLX_OFFLOAD_SLIDERS = [
  {
    part: "experts",
    key: "mlxExpertOffload",
    label: "Experts on Disk",
    hint: "Share of the MoE experts read from disk as they are needed instead of held in memory. Saves memory but slows generation a lot. 0% keeps every expert in memory; Auto leaves it to Unsloth.",
  },
  {
    part: "ple",
    key: "mlxPleOffload",
    label: "PLE on Disk",
    hint: "Share of the per-layer embedding tables read from disk instead of held in memory. Saves memory at a small cost to generation speed. 0% keeps them all in memory; Auto leaves it to Unsloth.",
  },
] as const satisfies readonly {
  part: MlxOffloadablePart;
  key: "mlxPleOffload" | "mlxExpertOffload";
  label: string;
  hint: string;
}[];

function MlxOffloadSettings({
  config,
  update,
  offloadable,
  decided,
  notes,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  offloadable: readonly MlxOffloadablePart[];
  decided: Record<MlxOffloadablePart, number | null> | null;
  notes: Record<MlxOffloadablePart, string | null>;
}) {
  const sliders = MLX_OFFLOAD_SLIDERS.filter(
    ({ part, key }) => offloadable.includes(part) || config[key] != null,
  );
  if (sliders.length === 0) return null;
  const isManual = sliders.some(({ key }) => config[key] != null);
  const shownNotes = sliders.map(({ part }) => notes[part]).filter(Boolean);
  return (
    <>
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>Disk Offload</span>
          <InfoHint>
            <div className="flex flex-col gap-1.5">
              <div>
                <span className="font-medium">Default:</span> Unsloth reads
                parts of the model from disk only when it would not otherwise
                fit in memory.
              </div>
              <div>
                <span className="font-medium">Manual:</span> set how much of
                each part stays on disk.
              </div>
            </div>
          </InfoHint>
        </div>
        <Select
          value={isManual ? "manual" : "auto"}
          onValueChange={(v) => {
            if (v === "manual" && !decided) return;
            update(
              mlxOffloadModePatch(
                v === "manual",
                sliders.map(({ part, key }) => ({ key, decided: decided?.[part] ?? null })),
              ),
            );
          }}
        >
          <SelectTrigger
            animateRadius={false}
            icon={ChevronDownStandardIcon}
            iconClassName="size-3.5"
            className={SELECT_TRIGGER_CLASS}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
            <SelectItem value="auto">Default</SelectItem>
            <SelectItem value="manual" disabled={!isManual && !decided}>
              Manual
            </SelectItem>
          </SelectContent>
        </Select>
      </div>
      {isManual &&
        sliders.map(({ part, key, label, hint }) => (
          <AdvancedGpuSlider
            key={part}
            label={label}
            value={mlxOffloadSliderValue(config[key])}
            min={MLX_OFFLOAD_SLIDER_AUTO}
            max={100}
            step={5}
            onChange={(v) => update({ [key]: mlxOffloadFromSlider(v) })}
            format={(v) => (v < 0 ? "Auto" : `${v}%`)}
            info={hint}
          />
        ))}
      {shownNotes.map((note) => (
        <p key={note} className="text-ui-11 text-muted-foreground">
          {note}
        </p>
      ))}
    </>
  );
}

function AdvancedSettingsToggle({
  checked,
  onCheckedChange,
}: {
  checked: boolean;
  onCheckedChange: (next: boolean) => void;
}) {
  return (
    <div className={ROW_CLASS}>
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-muted-foreground">
          Advanced settings
        </span>
        <InfoHint>
          Extra options for how the model loads. Unsloth already picks the best
          settings for your device, so most setups don't need these.
        </InfoHint>
      </div>
      <Switch
        className="shrink-0"
        checked={checked}
        onCheckedChange={onCheckedChange}
        aria-label="Show advanced settings"
      />
    </div>
  );
}

function useStoredPerModelConfig(
  configId: string,
  ggufVariant: string | null | undefined,
) {
  const [version, setVersion] = useState(0);
  useEffect(() => {
    const bump = () => setVersion((v) => v + 1);
    window.addEventListener(PER_MODEL_CONFIG_UPDATED_EVENT, bump);
    window.addEventListener("storage", bump);
    return () => {
      window.removeEventListener(PER_MODEL_CONFIG_UPDATED_EVENT, bump);
      window.removeEventListener("storage", bump);
    };
  }, []);
  // biome-ignore lint/correctness/useExhaustiveDependencies: version is the storage write signal
  return useMemo(
    () => resolveInitialConfig(configId, ggufVariant),
    [configId, ggufVariant, version],
  );
}

function AdvancedGroup({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  return (
    <section aria-label={title} className="space-y-3 pt-2">
      <h3 className="text-ui-10 font-semibold uppercase leading-none tracking-wider text-muted-foreground">
        {title}
      </h3>
      <div className="space-y-5">{children}</div>
    </section>
  );
}

const GGUF_VISION_HINT =
  "Loads the vision projector so the model can read images. Turning it off " +
  "frees that VRAM for more layers on the GPU. Text generation is unaffected " +
  "either way.";

const MLX_VISION_HINT =
  "Lets the model read images. Turning it off stops image input and frees the " +
  "memory the vision weights hold. Text generation works either way. Adapters " +
  "and models that take audio keep it on.";

function VisionRow({
  config,
  update,
  hint,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  hint: string;
}) {
  return (
    <div className={ROW_CLASS}>
      <div className="flex min-w-0 items-center gap-1.5">
        <span className={LABEL_CLASS}>Vision</span>
        <InfoHint>{hint}</InfoHint>
      </div>
      <Switch
        className="shrink-0"
        aria-label="Vision"
        checked={!config.disableVision}
        onCheckedChange={(checked) => update({ disableVision: !checked })}
      />
    </div>
  );
}

const GGUF_REASONING_BUDGET_HINT =
  "Maximum thinking tokens. Leave blank for unlimited; 0 turns reasoning off.";

const MLX_REASONING_BUDGET_HINT =
  "Maximum thinking tokens per reply. Leave blank for unlimited; 0 closes the " +
  "thinking block as soon as it opens. While a budget is set, replies decode " +
  "without a speculative drafter.";

function ReasoningBudgetRows({
  config,
  update,
  hint,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  hint: string;
}) {
  return (
    <>
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>Reasoning Budget</span>
          <InfoHint>{hint}</InfoHint>
        </div>
        {/* Blank, not -1: a literal -1 made the next digit typed read -15 and clamp back. */}
        <input
          type="number"
          min={-1}
          max={2_147_483_647}
          step={1}
          value={config.reasoningBudget === -1 ? "" : config.reasoningBudget}
          placeholder="unlimited"
          onChange={(event) => {
            const raw = event.target.value;
            if (raw === "") {
              update({ reasoningBudget: -1 });
              return;
            }
            const parsed = Number.parseInt(raw, 10);
            if (Number.isFinite(parsed)) {
              update({
                reasoningBudget: Math.max(-1, Math.min(2_147_483_647, parsed)),
              });
            }
          }}
          aria-label="Reasoning Budget"
          className={NUMBER_INPUT_CLASS}
        />
      </div>

      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS_WRAP}>Reasoning Budget Message</span>
          <InfoHint>
            Optional text added before the end-of-thinking tag when the budget
            runs out.
          </InfoHint>
        </div>
        <input
          type="text"
          value={config.reasoningBudgetMessage}
          placeholder="None"
          onChange={(event) => {
            if (isReasoningBudgetMessageValid(event.target.value)) {
              update({ reasoningBudgetMessage: event.target.value });
            }
          }}
          aria-label="Reasoning Budget Message"
          className={TEXT_INPUT_CLASS}
        />
      </div>
    </>
  );
}

const MLX_BATCH_HINT =
  "Most prompt tokens one prefill step reads across replies started together. " +
  "Leave blank to read every waiting reply at once. Lower values hold less " +
  "memory at once; below the micro-batch size, replies are read one at a time.";

const MLX_CACHE_RAM_HINT =
  "Memory in MiB kept for reusing earlier prompts, so a returning conversation " +
  "is not read again. Leave blank for the default (15% of the memory the GPU may " +
  "use); 0 turns it off. It comes out of the memory the model and its context can use.";

const MLX_MICRO_BATCH_HINT =
  "Prompt tokens each prefill step reads. Leave blank for the default (2048). " +
  "Larger values read long prompts faster but use more memory; when experts " +
  "are read from disk, Unsloth's own step is the most it uses.";

/** A blank-means-default count, clamped to the batch bounds llama.cpp and MLX share. */
function BatchCountRow({
  label,
  hint,
  ariaLabel,
  value,
  onChange,
  min = N_BATCH_MIN,
  max = N_BATCH_MAX,
}: {
  label: string;
  hint: string;
  ariaLabel: string;
  value: number | null | undefined;
  onChange: (value: number | null) => void;
  min?: number;
  max?: number;
}) {
  return (
    <div className={ROW_CLASS}>
      <div className="flex min-w-0 items-center gap-1.5">
        <span className={LABEL_CLASS}>{label}</span>
        <InfoHint>{hint}</InfoHint>
      </div>
      <input
        type="number"
        min={min}
        max={max}
        step={1}
        value={value ?? ""}
        placeholder="auto"
        onChange={(event) => {
          const raw = event.target.value;
          if (raw === "") {
            onChange(null);
            return;
          }
          const parsed = Number.parseInt(raw, 10);
          if (Number.isFinite(parsed)) {
            onChange(Math.max(min, Math.min(max, parsed)));
          }
        }}
        aria-label={ariaLabel}
        className={NUMBER_INPUT_CLASS}
      />
    </div>
  );
}

const GGUF_PARALLEL_HINT =
  "Decode slots (--parallel) for concurrent requests. Leave blank for the server " +
  "default. More slots share the context pool and use more VRAM.";

const MLX_PARALLEL_HINT =
  "Chat replies this model decodes at once (--parallel). Leave blank for the " +
  "default. Replies sharing a decode finish sooner together, but each one holds " +
  "its own context in memory for as long as it runs, and nothing reduces the " +
  "number to fit — raise it only if the memory is there.";

function ParallelSlotsRow({
  config,
  update,
  hint,
  focusOnMount = false,
  served = null,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  hint: string;
  focusOnMount?: boolean;
  served?: number | null;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (!focusOnMount) {
      return;
    }
    // Next frame: the popover moves focus to itself after its children mount.
    const frame = window.requestAnimationFrame(() => {
      inputRef.current?.scrollIntoView({ block: "center" });
      inputRef.current?.focus({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [focusOnMount]);
  return (
    <div className={ROW_CLASS}>
      <div className="flex min-w-0 items-center gap-1.5">
        <span className={LABEL_CLASS}>Parallel Slots</span>
        <InfoHint>{hint}</InfoHint>
      </div>
      <input
        ref={inputRef}
        type="number"
        min={N_PARALLEL_MIN}
        max={N_PARALLEL_MAX}
        step={1}
        value={config.nParallel ?? ""}
        {...autoFieldProps(served)}
        onChange={(event) => {
          const raw = event.target.value;
          if (raw === "") {
            update({ nParallel: null });
            return;
          }
          const parsed = Number.parseInt(raw, 10);
          if (Number.isFinite(parsed)) {
            update({
              nParallel: Math.max(
                N_PARALLEL_MIN,
                Math.min(N_PARALLEL_MAX, parsed),
              ),
            });
          }
        }}
        aria-label="Parallel decode slots"
        className={NUMBER_INPUT_CLASS}
      />
    </div>
  );
}

/** Unset shows the mode the load would send. */
function MlxSpeculativeRows({
  config,
  update,
  speculativeFallback,
  modelPath,
  fastVerifyAvailable,
  onFastVerifyChange,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  speculativeFallback: string;
  modelPath: string;
  fastVerifyAvailable: boolean;
  onFastVerifyChange: (checked: boolean) => void;
}) {
  const [drafters, setDrafters] = useState<MlxDrafter[]>([]);
  useEffect(() => {
    const controller = new AbortController();
    setDrafters([]);
    fetchMlxDrafters(modelPath, controller.signal)
      .then((found) => !controller.signal.aborted && setDrafters(found))
      .catch(() => {});
    return () => controller.abort();
  }, [modelPath]);
  const mode = mlxSpeculativeMode(
    config.speculativeType ??
      resolveSpeculativeType(null, speculativeFallback, true),
  );
  return (
    <>
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS_WRAP}>Speculative Decoding</span>
          <InfoHint>
            Faster generation. Auto uses the first cached drafter (an MTP head
            or assistant, then DFlash2, DFlash, DSpark, EAGLE-3), tunes the
            draft length to this machine and drafts only while that is faster.
            Choose a kind to force it. Every drafter also copies repeated text;
            Ngram copies without one. Drafters are read from the local Hugging
            Face cache, never downloaded.
          </InfoHint>
        </div>
        <Select
          value={mode}
          onValueChange={(v) =>
            update({
              speculativeType: v,
              specDraftNMax: DRAFT_N_MAX_SPEC_TYPES.has(v)
                ? config.specDraftNMax
                : null,
              specDraftModel: DRAFTER_MODEL_SPEC_TYPES.has(v)
                ? config.specDraftModel
                : null,
            })
          }
        >
          <SelectTrigger
            animateRadius={false}
            icon={ChevronDownStandardIcon}
            iconClassName="size-3.5"
            className={SELECT_TRIGGER_CLASS}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
            {MLX_SPECULATIVE_TYPES.map((type) => (
              <SelectItem key={type} value={type}>
                {MLX_SPECULATIVE_TYPE_LABELS[type]}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      {DRAFT_N_MAX_SPEC_TYPES.has(mode) && (
        <div className={ROW_CLASS}>
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS}>Draft Tokens</span>
            <InfoHint>
              Tokens per draft: up to the drafter's depth (3 for MTP heads),
              every step drafts exactly this many, even when plain decoding would
              be faster (a copy of repeated text replaces a draft when it should
              yield more). Above that depth, or for Ngram, it is a
              ceiling and Unsloth decodes plainly when drafting would be slower.
              Leave blank to let Unsloth tune it for this machine.
            </InfoHint>
          </div>
          <input
            type="number"
            min={1}
            max={16}
            step={1}
            value={config.specDraftNMax ?? ""}
            placeholder="auto"
            onChange={(event) => {
              const parsed = Number.parseInt(event.target.value, 10);
              update(
                pinSpeculativeMode(config, mode, {
                  specDraftNMax: Number.isFinite(parsed)
                    ? Math.max(1, Math.min(16, parsed))
                    : null,
                }),
              );
            }}
            aria-label="Speculative decoding draft tokens"
            className={NUMBER_INPUT_CLASS}
          />
        </div>
      )}
      {DRAFTER_MODEL_SPEC_TYPES.has(mode) && (
        <div className={ROW_CLASS}>
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS}>Drafter</span>
            <InfoHint>
              A drafter from the local Hugging Face cache that fits this
              model. Auto uses the model's own head or the first cached drafter
              named for it.
            </InfoHint>
          </div>
          <Select
            value={config.specDraftModel ?? "auto"}
            onValueChange={(v) =>
              update(
                pinSpeculativeMode(config, mode, {
                  specDraftModel: v === "auto" ? null : v,
                }),
              )
            }
          >
            <SelectTrigger
              animateRadius={false}
              icon={ChevronDownStandardIcon}
              iconClassName="size-3.5"
              aria-label="Speculative decoding drafter"
              className={SELECT_TRIGGER_CLASS}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
              <SelectItem value="auto">Auto</SelectItem>
              {mlxDrafterChoices(drafters, mode, config.specDraftModel ?? null).map(
                ([repo, label]) => (
                  <SelectItem key={repo} value={repo}>
                    {label}
                  </SelectItem>
                ),
              )}
            </SelectContent>
          </Select>
        </div>
      )}
      {/* Only a drafter runs it; stays visible while on so it can be turned off. */}
      {((fastVerifyAvailable && DRAFTER_MODEL_SPEC_TYPES.has(mode)) || config.mlxFastVerify) && (
        <div className={ROW_CLASS}>
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS}>Fast Verify</span>
            <span className="shrink-0 rounded-md bg-[rgb(0_0_0_/_calc(0.04*var(--contrast-wash-gain,1)))] px-1.5 py-0.5 text-ui-10 font-medium uppercase tracking-wide text-muted-foreground dark:bg-muted">
              Exp
            </span>
            <InfoHint>
              Speeds up speculative decoding with faster checks of the drafter's
              tokens. Answers can change slightly from plain decoding, the same way
              on every run. Applies only when a drafter loads; changing it reloads.
            </InfoHint>
          </div>
          <Switch
            className="panel-switch shrink-0"
            checked={config.mlxFastVerify ?? false}
            onCheckedChange={onFastVerifyChange}
          />
        </div>
      )}
    </>
  );
}

const NPU_DEFAULT_CHOICE = "default";
const NPU_DEFAULT_LABEL = "Default";
const NPU_POWER_MODE_LABELS: Record<NpuPowerMode, string> = {
  powersaver: "Power saver",
  balanced: "Balanced",
  performance: "Performance",
  turbo: "Turbo",
};
// FastFlowLM's pre-resize levels 0 to NPU_IMG_PRE_RESIZE_MAX, by the height an image is scaled to.
const NPU_IMG_PRE_RESIZE_LABELS = ["Original size", "480p", "720p", "1080p", "1440p"];

function NpuAdvancedSettings({
  config,
  update,
  contextLength,
  showImagePreResize,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  contextLength: number;
  showImagePreResize: boolean;
}) {
  return (
    <div className="flex flex-col gap-5">
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>Power Mode</span>
          <InfoHint>
            How hard FastFlowLM drives the NPU. Turbo answers fastest and draws
            the most power, Power saver the least. Default keeps FastFlowLM&apos;s
            own. Changing it reloads the model.
          </InfoHint>
        </div>
        <Select
          value={config.npuPowerMode ?? NPU_DEFAULT_CHOICE}
          onValueChange={(v) =>
            update({ npuPowerMode: v === NPU_DEFAULT_CHOICE ? null : (v as NpuPowerMode) })
          }
        >
          <SelectTrigger
            animateRadius={false}
            icon={ChevronDownStandardIcon}
            iconClassName="size-3.5"
            aria-label="NPU power mode"
            className={SELECT_TRIGGER_CLASS}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
            <SelectItem value={NPU_DEFAULT_CHOICE}>{NPU_DEFAULT_LABEL}</SelectItem>
            {NPU_POWER_MODES.map((mode) => (
              <SelectItem key={mode} value={mode}>
                {NPU_POWER_MODE_LABELS[mode]}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>Prefill Chunk Length</span>
          <InfoHint>
            Prompt tokens FastFlowLM reads per step. Leave blank for its
            default. Never more than the context window.
          </InfoHint>
        </div>
        <input
          type="number"
          min={1}
          max={contextLength}
          step={1}
          value={config.npuPrefillChunkLen ?? ""}
          placeholder={NPU_DEFAULT_LABEL}
          onChange={(event) => {
            const raw = event.target.value;
            if (raw === "") {
              update({ npuPrefillChunkLen: null });
              return;
            }
            const parsed = Number.parseInt(raw, 10);
            if (Number.isFinite(parsed)) {
              update({ npuPrefillChunkLen: Math.max(1, Math.min(contextLength, parsed)) });
            }
          }}
          aria-label="NPU prefill chunk length"
          className={NUMBER_INPUT_CLASS}
        />
      </div>
      {/* Stays visible while set so it can be cleared. */}
      {(showImagePreResize || config.npuImgPreResize != null) && (
        <div className={ROW_CLASS}>
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS}>Image Pre-resize</span>
            <InfoHint>
              The height FastFlowLM scales an image to before reading it.
              Smaller answers sooner; Original size keeps every detail. Default
              keeps FastFlowLM&apos;s own.
            </InfoHint>
          </div>
          <Select
            value={
              config.npuImgPreResize == null
                ? NPU_DEFAULT_CHOICE
                : String(config.npuImgPreResize)
            }
            onValueChange={(v) =>
              update({ npuImgPreResize: v === NPU_DEFAULT_CHOICE ? null : Number(v) })
            }
          >
            <SelectTrigger
              animateRadius={false}
              icon={ChevronDownStandardIcon}
              iconClassName="size-3.5"
              aria-label="NPU image pre-resize"
              className={SELECT_TRIGGER_CLASS}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
              <SelectItem value={NPU_DEFAULT_CHOICE}>{NPU_DEFAULT_LABEL}</SelectItem>
              {NPU_IMG_PRE_RESIZE_LABELS.map((label, level) => (
                <SelectItem key={label} value={String(level)}>
                  {label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      )}
    </div>
  );
}

function MlxAdvancedSettings({
  config,
  update,
  outcome,
  servedByMlx,
  int8PrefillAvailable,
  onInt8PrefillChange,
  anePrefillAvailable,
  onAnePrefillChange,
  fastVerifyAvailable,
  onFastVerifyChange,
  offloadable,
  offloadDecided,
  offloadNotes,
  speculativeFallback,
  modelPath,
  onEditTemplate,
  templateOutcome,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  outcome: string | null;
  servedByMlx: boolean;
  int8PrefillAvailable: boolean;
  onInt8PrefillChange: (checked: boolean) => void;
  anePrefillAvailable: boolean;
  onAnePrefillChange: (checked: boolean) => void;
  fastVerifyAvailable: boolean;
  onFastVerifyChange: (checked: boolean) => void;
  offloadable: readonly MlxOffloadablePart[];
  offloadDecided: Record<MlxOffloadablePart, number | null> | null;
  offloadNotes: Record<MlxOffloadablePart, string | null>;
  speculativeFallback: string;
  modelPath: string;
  onEditTemplate: () => void;
  templateOutcome: string | null;
}) {
  return (
    <div className="flex flex-col gap-5">
      {servedByMlx && (
        <div className="space-y-1">
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>KV Cache Dtype</span>
          <InfoHint>
            Lower KV cache precision to save memory, at some cost to quality.
            Auto keeps full precision; 8-bit is the safest step down.
            TurboQuant holds quality better at the low widths and adds 3.5-bit,
            which uses 3-bit keys beside 4-bit values; sliding-window and
            recurrent layers keep their native cache under it.
          </InfoHint>
        </div>
        <Select
          value={config.mlxKvQuant ?? MLX_KV_QUANT_AUTO}
          onValueChange={(v) =>
            update({ mlxKvQuant: v === MLX_KV_QUANT_AUTO ? null : (v as MlxKvQuant) })
          }
        >
          <SelectTrigger
            animateRadius={false}
            icon={ChevronDownStandardIcon}
            iconClassName="size-3.5"
            className={SELECT_TRIGGER_CLASS}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
            <SelectItem value={MLX_KV_QUANT_AUTO}>Auto</SelectItem>
            {MLX_KV_QUANTS.map((quant) => (
              <SelectItem key={quant} value={quant}>
                {mlxKvQuantLabel(quant)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      {outcome ? (
        <p className="text-ui-11 text-muted-foreground">{outcome}</p>
      ) : null}
        </div>
      )}
      {servedByMlx && (
        <VisionRow config={config} update={update} hint={MLX_VISION_HINT} />
      )}
      {servedByMlx && (int8PrefillAvailable || config.mlxInt8Prefill) && (
        <div className={ROW_CLASS}>
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS}>Int8 Prefill</span>
            <span className="shrink-0 rounded-md bg-[rgb(0_0_0_/_calc(0.04*var(--contrast-wash-gain,1)))] px-1.5 py-0.5 text-ui-10 font-medium uppercase tracking-wide text-muted-foreground dark:bg-muted">
              Exp
            </span>
            <InfoHint>
              Reads long prompts faster by doing part of the math at lower
              precision. Answers can change and may be less accurate.
            </InfoHint>
          </div>
          <Switch
            className="shrink-0"
            checked={config.mlxInt8Prefill ?? false}
            onCheckedChange={onInt8PrefillChange}
          />
        </div>
      )}
      {servedByMlx && (anePrefillAvailable || config.mlxAnePrefill) && (
        <div className={ROW_CLASS}>
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS}>Neural Engine Prefill</span>
            <span className="shrink-0 rounded-md bg-[rgb(0_0_0_/_calc(0.04*var(--contrast-wash-gain,1)))] px-1.5 py-0.5 text-ui-10 font-medium uppercase tracking-wide text-muted-foreground dark:bg-muted">
              Exp
            </span>
            <InfoHint>
              Reads long prompts faster by running part of each layer on the
              Neural Engine beside the GPU. Answers can change slightly. Loading
              takes longer the first time while it measures this Mac.
            </InfoHint>
          </div>
          <Switch
            className="panel-switch shrink-0"
            checked={config.mlxAnePrefill ?? false}
            onCheckedChange={onAnePrefillChange}
          />
        </div>
      )}
      {servedByMlx && (
        <MlxSpeculativeRows
          config={config}
          update={update}
          speculativeFallback={speculativeFallback}
          modelPath={modelPath}
          fastVerifyAvailable={fastVerifyAvailable}
          onFastVerifyChange={onFastVerifyChange}
        />
      )}
      {servedByMlx && (
        <ParallelSlotsRow config={config} update={update} hint={MLX_PARALLEL_HINT} />
      )}
      {servedByMlx && (
        <BatchCountRow
          label="Batch Size"
          hint={MLX_BATCH_HINT}
          ariaLabel="Prompt batch size"
          value={config.nBatch}
          onChange={(nBatch) => update({ nBatch })}
        />
      )}
      {servedByMlx && (
        <BatchCountRow
          label="Micro-batch Size"
          hint={MLX_MICRO_BATCH_HINT}
          ariaLabel="Prompt micro-batch size"
          value={config.nUbatch}
          onChange={(nUbatch) => update({ nUbatch })}
        />
      )}
      {servedByMlx && (
        <BatchCountRow
          label="Cache RAM"
          hint={MLX_CACHE_RAM_HINT}
          ariaLabel="Prompt cache size in MiB"
          value={config.cacheRam}
          onChange={(cacheRam) => update({ cacheRam })}
          min={0}
          max={CACHE_RAM_MAX}
        />
      )}
      {servedByMlx && (
        <ReasoningBudgetRows
          config={config}
          update={update}
          hint={MLX_REASONING_BUDGET_HINT}
        />
      )}
      {servedByMlx && (
        <MlxOffloadSettings
          config={config}
          update={update}
          offloadable={offloadable}
          decided={offloadDecided}
          notes={offloadNotes}
        />
      )}
      <div className="space-y-1">
        <ChatTemplateSetting
          config={config}
          onEditTemplate={onEditTemplate}
          readOnly={!servedByMlx}
        />
        {templateOutcome ? (
          <p className="text-ui-11 text-muted-foreground">{templateOutcome}</p>
        ) : null}
      </div>
    </div>
  );
}

/** Its own component because it must keep following the Model Memory settings. */
function LoadModeRow({
  config,
  update,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
}) {
  const adviceId = useId();
  const [modelMemory, setModelMemory] = useState<ModelMemorySettings | null>(
    null,
  );
  useEffect(() => {
    let cancelled = false;
    loadModelMemorySettings()
      .then((loaded) => {
        if (!cancelled) {
          setModelMemory(loaded);
        }
      })
      .catch(() => {});
    const unsubscribe = subscribeModelMemorySettings(setModelMemory);
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, []);
  const notice = loadModeOverrideNotice(config.loadMode ?? null, modelMemory);
  return (
    <div className="space-y-1">
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>Mmap/Mlock</span>
          <InfoHint>
            How the weights are read off disk (--load-mode). Auto is the
            default and lets Unsloth pick. mmap maps the file, mlock keeps the
            model in RAM, DirectIO streams it, and None asks for no special
            mode.
            Model Memory, in Settings, overrides this when it is on.
          </InfoHint>
        </div>
        <Select
          value={config.loadMode ?? LOAD_MODE_DEFAULT}
          onValueChange={(v) =>
            update({ loadMode: v === LOAD_MODE_DEFAULT ? null : v })
          }
        >
          <SelectTrigger
            animateRadius={false}
            icon={ChevronDownStandardIcon}
            iconClassName="size-3.5"
            className={SELECT_TRIGGER_CLASS}
            aria-describedby={notice ? adviceId : undefined}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
            {LOAD_MODES.map((mode) => (
              <SelectItem key={mode} value={mode}>
                {LOAD_MODE_LABELS[mode]}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      {notice && (
        <p id={adviceId} className="text-ui-11 text-amber-500">
          {notice}
        </p>
      )}
    </div>
  );
}

/** The repo, quant and token the Engram row lists tables for. */
type EngramTableSource = {
  repoId: string;
  ggufVariant: string;
  hfToken: string | null;
};

type EngramTableListing = {
  tables: EngramTableDetail[];
  own: string;
  ready: string[];
  quantDownloaded: boolean;
  supported: boolean | null;
};

/** Tables the repo publishes for this quant, or null when it publishes none (the row then hides). */
function useEngramTables(source: EngramTableSource | null): EngramTableListing | null {
  const [listing, setListing] = useState<EngramTableListing | null>(null);
  const repoId = source?.repoId ?? null;
  const ggufVariant = source?.ggufVariant ?? null;
  const hfToken = source?.hfToken ?? null;
  useEffect(() => {
    setListing(null);
    if (!repoId || !ggufVariant) return;
    const controller = new AbortController();
    // Not preferLocalCache: a cache-only answer has no Hub listing, so it cannot name the tables.
    listGgufVariants(repoId, hfToken || undefined, { signal: controller.signal })
      .then((response) => {
        if (controller.signal.aborted) return;
        const tables = response.engram_tables ?? [];
        const variant = response.variants.find(
          (v) => v.quant.toLowerCase() === ggufVariant.toLowerCase(),
        );
        const own = variant?.engram_precision ?? null;
        if (tables.length === 0 || !variant || !own) return;
        setListing({
          tables,
          own,
          ready: variant.engram_ready ?? [],
          quantDownloaded: variant.downloaded === true,
          supported: response.engram_supported ?? null,
        });
      })
      .catch(() => {});
    return () => controller.abort();
  }, [repoId, ggufVariant, hfToken]);
  return listing;
}

function EngramTableRow({
  config,
  update,
  source,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  source: EngramTableSource | null;
}) {
  const noteId = useId();
  const listing = useEngramTables(source);
  if (!listing) return null;
  const { tables, own, ready, quantDownloaded, supported } = listing;
  const chosen = config.engramPrecision ?? null;
  // The quant's own precision is the default, stored as null.
  const selected =
    chosen && !sameEngramPrecision(chosen, own)
      ? (tables.find((t) => sameEngramPrecision(t.precision, chosen))?.precision ?? chosen)
      : own;
  const swapped = !sameEngramPrecision(selected, own);
  const table = tables.find((t) => sameEngramPrecision(t.precision, selected));
  const ownTable = tables.find((t) => sameEngramPrecision(t.precision, own));
  const ownReady = ready.some((p) => sameEngramPrecision(p, own));
  let note: string | null = null;
  if (supported === false) {
    note = swapped
      ? "This llama.cpp build cannot load a separate table, so the next load fails. Update llama.cpp, or pick the built-in table."
      : "Swapping the table needs a newer llama.cpp. Update it to choose another precision.";
  } else if (swapped && table && !table.downloaded) {
    note = `The next load downloads the ${table.precision} table (${formatBytes(table.size_bytes)}).`;
    if (!ownReady && ownTable) {
      note += ` The built-in ${own} table (${formatBytes(ownTable.size_bytes)}) is not needed.`;
    }
  } else if (!swapped && quantDownloaded && !ownReady && ownTable) {
    // On disk with another table in place of its own.
    note = `The next load downloads the built-in ${own} table (${formatBytes(ownTable.size_bytes)}).`;
  }
  return (
    <div className="space-y-1">
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>Engram Table</span>
          <InfoHint>
            Precision of the model's n-gram lookup table. A higher precision
            stays closer to the original model and takes more disk; a lower
            one saves disk. The table is read from disk as needed, so it uses
            little RAM or VRAM. Built-in is the table this quant ships with.
            Another choice is downloaded once, and the built-in table is then
            not needed.
          </InfoHint>
        </div>
        <Select
          value={selected}
          disabled={supported === false && !swapped}
          onValueChange={(v) =>
            update({ engramPrecision: sameEngramPrecision(v, own) ? null : v })
          }
        >
          <SelectTrigger
            animateRadius={false}
            icon={ChevronDownStandardIcon}
            iconClassName="size-3.5"
            className={SELECT_TRIGGER_CLASS}
            aria-describedby={note ? noteId : undefined}
          >
            <SelectValue>{selected}</SelectValue>
          </SelectTrigger>
          <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
            {tables.map((t) => {
              const builtIn = sameEngramPrecision(t.precision, own);
              const downloaded = !builtIn && t.downloaded;
              return (
                <SelectItem key={t.precision} value={t.precision}>
                  <span className="flex min-w-0 flex-1 items-baseline gap-2">
                    <span>{t.precision}</span>
                    <span className="text-ui-12 tabular-nums text-muted-foreground">
                      {formatBytes(t.size_bytes)}
                      {builtIn ? " · built-in" : downloaded ? " · downloaded" : ""}
                    </span>
                  </span>
                </SelectItem>
              );
            })}
          </SelectContent>
        </Select>
      </div>
      {note && (
        <p id={noteId} className="text-ui-11 text-muted-foreground">
          {note}
        </p>
      )}
    </div>
  );
}

function GgufAdvancedSettings({
  config,
  update,
  showDraftTokens,
  showSpecDraftCacheDtype,
  speculativeFallback,
  onEditTemplate,
  layerCount,
  moeLayerCount,
  isDiffusion,
  gpuDevices,
  gpuLayersInputRef,
  moeLayersInputRef,
  onExtraArgsLoadableChange,
  draftKey,
  focusParallelSlots,
  engramSource,
  served,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  engramSource: EngramTableSource | null;
  showDraftTokens: boolean;
  showSpecDraftCacheDtype: boolean;
  speculativeFallback: string;
  onEditTemplate: () => void;
  layerCount: number | null;
  moeLayerCount: number | null;
  isDiffusion: boolean;
  gpuDevices: SystemGpuDevice[];
  gpuLayersInputRef?: Ref<NumericValueInputHandle>;
  moeLayersInputRef?: Ref<NumericValueInputHandle>;
  onExtraArgsLoadableChange: (loadable: boolean) => void;
  draftKey: string;
  focusParallelSlots: boolean;
  /** Null unless this page is the loaded model. */
  served: {
    kvCacheDtype: string | null;
    parallelSlots: number | null;
    nBatch: number | null;
    nUbatch: number | null;
  } | null;
}) {
  const batchAdviceId = useId();
  const ubatchAdviceId = useId();
  const llamaBackend = useLlamaCppBackend();
  // llama-server asserts batch >= 2 and >= slot count, so the loader raises it to max(slots, 2).
  const batchFloor = Math.max(2, config.nParallel ?? 2);
  const batchBelowFloor = config.nBatch != null && config.nBatch < batchFloor;
  // llama.cpp runs at min(batch, ubatch) while /status echoes the request; judged on the emitted batch.
  const effectiveBatch =
    config.nBatch != null
      ? Math.max(config.nBatch, batchFloor)
      : N_BATCH_LLAMA_DEFAULT;
  const ubatchExceedsBatch =
    config.nUbatch != null && config.nUbatch > effectiveBatch;
  const showGpuPicker =
    (pinnableGpuContext(
      gpuDevices,
      isDiffusion,
      !ggufOnManagedEngine(true, config.engine),
    ).ids?.length ?? 0) > 1;
  return (
    <>
      {(!isDiffusion || showGpuPicker) && (
      <AdvancedGroup title="Memory">
      {!isDiffusion && (
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>KV Cache Dtype</span>
          <InfoHint>
            Lower KV cache precision to save VRAM, at some cost to quality.
            Auto normally uses f16 and may choose q8_0 to save VRAM. Pick f16
            to always keep it; q8_0 through iq4_nl are quantized.
          </InfoHint>
        </div>
        <Select
          value={config.kvCacheDtype ?? KV_CACHE_DTYPE_AUTO}
          onValueChange={(v) =>
            update({ kvCacheDtype: v === KV_CACHE_DTYPE_AUTO ? null : v })
          }
        >
          <SelectTrigger
            animateRadius={false}
            icon={ChevronDownStandardIcon}
            iconClassName="size-3.5"
            className={SELECT_TRIGGER_CLASS}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
            <SelectItem value={KV_CACHE_DTYPE_AUTO}>
              {kvCacheAutoLabel(served?.kvCacheDtype)}
            </SelectItem>
            <SelectItem value="f16">f16</SelectItem>
            {kvCacheDtypeOptions(llamaBackend, config.kvCacheDtype).map((dtype) => (
              <SelectItem key={dtype} value={dtype}>
                {dtype}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      )}

      <GpuMemorySettings
        config={config}
        update={update}
        layerCount={layerCount}
        moeLayerCount={moeLayerCount}
        isDiffusion={isDiffusion}
        gpuDevices={gpuDevices}
        gpuLayersInputRef={gpuLayersInputRef}
        moeLayersInputRef={moeLayersInputRef}
      />

      {!isDiffusion && (
        <VisionRow config={config} update={update} hint={GGUF_VISION_HINT} />
      )}
      {!isDiffusion && (
        <EngramTableRow config={config} update={update} source={engramSource} />
      )}
      </AdvancedGroup>
      )}

      {!isDiffusion && (
      <AdvancedGroup title="Speed">
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS_WRAP}>Speculative Decoding</span>
          <InfoHint>
            Faster generation. Auto picks the best strategy for the model and
            platform, or choose one to force it. DSpark and DFlash download a
            drafter sidecar (about 11 GB and 1.5 GB) and trade VRAM for speed;
            MTP and ngram do not change output.
          </InfoHint>
        </div>
        <Select
          value={config.speculativeType ?? speculativeFallback}
          onValueChange={(v) =>
            update({
              speculativeType: v,
              specDraftNMax: DRAFT_N_MAX_SPEC_TYPES.has(v)
                ? config.specDraftNMax
                : null,
              // The draft context exists only while a separate model is loaded.
              specDraftCacheDtype: SEPARATE_DRAFT_MODEL_SPEC_TYPES.has(v)
                ? config.specDraftCacheDtype
                : null,
            })
          }
        >
          <SelectTrigger
            animateRadius={false}
            icon={ChevronDownStandardIcon}
            iconClassName="size-3.5"
            className={SELECT_TRIGGER_CLASS}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
            {SPECULATIVE_TYPES.map((type) => (
              <SelectItem key={type} value={type}>
                {SPECULATIVE_TYPE_LABELS[type]}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      {showDraftTokens && (
        <div className={ROW_CLASS}>
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS}>Draft Tokens</span>
            <InfoHint>
              Max draft tokens per step. Leave blank for the default (2 or 3,
              depending on the strategy and device).
            </InfoHint>
          </div>
          <input
            type="number"
            min={1}
            max={16}
            step={1}
            value={config.specDraftNMax ?? ""}
            placeholder="auto"
            onChange={(event) => {
              const raw = event.target.value;
              if (raw === "") {
                update({ specDraftNMax: null });
                return;
              }
              const parsed = Number.parseInt(raw, 10);
              if (Number.isFinite(parsed)) {
                update({ specDraftNMax: Math.max(1, Math.min(16, parsed)) });
              }
            }}
            aria-label="Speculative decoding draft tokens"
            className={NUMBER_INPUT_CLASS}
          />
        </div>
      )}

      {showSpecDraftCacheDtype && (
        <div className={ROW_CLASS}>
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS_WRAP}>Spec Decoding KV Cache Dtype</span>
            <InfoHint>
              KV cache precision for the draft model's own context, separate
              from the KV Cache Dtype above. Auto uses f16 (on Vulkan, the main
              KV type); quantizing it saves VRAM on a drafter the target
              verifies anyway.
            </InfoHint>
          </div>
          <Select
            value={config.specDraftCacheDtype ?? KV_CACHE_DTYPE_AUTO}
            onValueChange={(v) =>
              update({
                specDraftCacheDtype: v === KV_CACHE_DTYPE_AUTO ? null : v,
              })
            }
          >
            <SelectTrigger
              animateRadius={false}
              icon={ChevronDownStandardIcon}
              iconClassName="size-3.5"
              className={SELECT_TRIGGER_CLASS}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
              <SelectItem value={KV_CACHE_DTYPE_AUTO}>Auto</SelectItem>
              <SelectItem value="f16">f16</SelectItem>
              {kvCacheDtypeOptions(
                llamaBackend,
                config.specDraftCacheDtype,
              ).map((dtype) => (
                <SelectItem key={dtype} value={dtype}>
                  {dtype}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      )}

      <ParallelSlotsRow
        config={config}
        update={update}
        hint={GGUF_PARALLEL_HINT}
        focusOnMount={focusParallelSlots}
        served={served?.parallelSlots}
      />

      {!isDiffusion && (
        <div className="space-y-1">
          <div className={ROW_CLASS}>
            <div className="flex min-w-0 items-center gap-1.5">
              <span className={LABEL_CLASS}>Batch Size</span>
              <InfoHint>
                Logical prompt batch size (--batch-size). Leave blank for the
                default (2048). The micro-batch below usually matters more.
              </InfoHint>
            </div>
            <input
              type="number"
              min={N_BATCH_MIN}
              max={N_BATCH_MAX}
              step={1}
              value={config.nBatch ?? ""}
              {...autoFieldProps(served?.nBatch)}
              onChange={(event) => {
                const raw = event.target.value;
                if (raw === "") {
                  update({ nBatch: null });
                  return;
                }
                const parsed = Number.parseInt(raw, 10);
                if (Number.isFinite(parsed)) {
                  update({
                    nBatch: Math.max(N_BATCH_MIN, Math.min(N_BATCH_MAX, parsed)),
                  });
                }
              }}
              aria-label="Prompt batch size"
              aria-describedby={batchBelowFloor ? batchAdviceId : undefined}
              className={NUMBER_INPUT_CLASS}
            />
          </div>
          {batchBelowFloor && (
            <p id={batchAdviceId} className="text-ui-11 text-muted-foreground">
              Too small for llama-server, so the load will raise it to {batchFloor}.
              {config.nParallel != null && config.nParallel > 2
                ? " It needs one output slot per parallel slot."
                : " It cannot run a batch below 2."}
            </p>
          )}
        </div>
      )}

      {!isDiffusion && (
        <div className="space-y-1">
          <div className={ROW_CLASS}>
            <div className="flex min-w-0 items-center gap-1.5">
              <span className={LABEL_CLASS}>Micro-batch Size</span>
              <InfoHint>
                Physical prompt micro-batch size (--ubatch-size). Leave blank
                for the default (512, or 1120 on Gemma 4 vision models). Larger
                values speed up prompt processing but use more VRAM; capped at
                the batch size.
              </InfoHint>
            </div>
            <input
              type="number"
              min={N_BATCH_MIN}
              max={N_BATCH_MAX}
              step={1}
              value={config.nUbatch ?? ""}
              {...autoFieldProps(served?.nUbatch)}
              onChange={(event) => {
                const raw = event.target.value;
                if (raw === "") {
                  update({ nUbatch: null });
                  return;
                }
                const parsed = Number.parseInt(raw, 10);
                if (Number.isFinite(parsed)) {
                  update({
                    nUbatch: Math.max(N_BATCH_MIN, Math.min(N_BATCH_MAX, parsed)),
                  });
                }
              }}
              aria-label="Prompt micro-batch size"
              aria-describedby={ubatchExceedsBatch ? ubatchAdviceId : undefined}
              className={NUMBER_INPUT_CLASS}
            />
          </div>
          {ubatchExceedsBatch && (
            <p id={ubatchAdviceId} className="text-ui-11 text-muted-foreground">
              Micro-batch is larger than the batch size, so llama.cpp will run at{" "}
              {effectiveBatch}. Raise the batch size to use {config.nUbatch}.
            </p>
          )}
        </div>
      )}

      {!isDiffusion && (
        <div className={ROW_CLASS}>
          <div className="flex min-w-0 items-center gap-1.5">
            <span className={LABEL_CLASS}>Tensor Parallelism</span>
            <InfoHint>
              Speeds up dense models across multiple GPUs. No effect on a single
              GPU, and MoE models don't benefit.
            </InfoHint>
          </div>
          <Switch
            className="shrink-0"
            aria-label="Tensor Parallelism"
            checked={config.tensorParallel}
            onCheckedChange={(checked) => update({ tensorParallel: checked })}
          />
        </div>
      )}
      </AdvancedGroup>
      )}

      <AdvancedGroup title="Output">
      {!isDiffusion && (
        <ReasoningBudgetRows
          config={config}
          update={update}
          hint={GGUF_REASONING_BUDGET_HINT}
        />
      )}

      <ChatTemplateSetting config={config} onEditTemplate={onEditTemplate} />
      </AdvancedGroup>

      {/* llama-server-only knobs; the diffusion runner launches no llama-server. */}
      {!isDiffusion && (
        <AdvancedGroup title="Server">
          <LoadModeRow config={config} update={update} />

          <div className={ROW_CLASS}>
            <div className="flex min-w-0 items-center gap-1.5">
              <span className={LABEL_CLASS}>Checkpoints</span>
              <InfoHint>
                Checkpoints kept per slot (--ctx-checkpoints), which let a
                sliding-window model rewind instead of re-processing the prompt.
                Leave blank for the default ({CTX_CHECKPOINTS_LLAMA_DEFAULT}); 0
                disables them. Each one costs host memory.
              </InfoHint>
            </div>
            <input
              type="number"
              min={CTX_CHECKPOINTS_MIN}
              max={CTX_CHECKPOINTS_MAX}
              step={1}
              value={config.ctxCheckpoints ?? ""}
              placeholder="auto"
              onChange={(event) => {
                const raw = event.target.value;
                if (raw === "") {
                  update({ ctxCheckpoints: null });
                  return;
                }
                const parsed = Number.parseInt(raw, 10);
                if (Number.isFinite(parsed)) {
                  update({
                    ctxCheckpoints: Math.max(
                      CTX_CHECKPOINTS_MIN,
                      Math.min(CTX_CHECKPOINTS_MAX, parsed),
                    ),
                  });
                }
              }}
              aria-label="Context checkpoints per slot"
              className={NUMBER_INPUT_CLASS}
            />
          </div>

          <div className={ROW_CLASS}>
            <div className="flex min-w-0 items-center gap-1.5">
              <span className={LABEL_CLASS}>Cache RAM</span>
              <InfoHint>
                Host memory in MiB for caching prompt state evicted from a slot
                (--cache-ram), so a returning conversation is not re-processed.
                Leave blank for the default ({CACHE_RAM_LLAMA_DEFAULT}); 0
                disables it and -1 lifts the limit.
              </InfoHint>
            </div>
            <input
              type="number"
              min={CACHE_RAM_MIN}
              max={CACHE_RAM_MAX}
              step={1}
              value={config.cacheRam ?? ""}
              placeholder="auto"
              onChange={(event) => {
                const raw = event.target.value;
                if (raw === "") {
                  update({ cacheRam: null });
                  return;
                }
                const parsed = Number.parseInt(raw, 10);
                if (Number.isFinite(parsed)) {
                  update({
                    cacheRam: Math.max(
                      CACHE_RAM_MIN,
                      Math.min(CACHE_RAM_MAX, parsed),
                    ),
                  });
                }
              }}
              aria-label="Host prompt cache size in MiB"
              className={NUMBER_INPUT_CLASS}
            />
          </div>

          {/* Last: llama.cpp parsing is last-wins, and these are appended after the rows above. */}
          <ExtraArgsRow
            config={config}
            update={update}
            onLoadableChange={onExtraArgsLoadableChange}
            draftKey={draftKey}
          />
        </AdvancedGroup>
      )}
    </>
  );
}

// A Select value no adapter path can equal.
const OTHER_LORA_PATH = "__other_lora_path__";

const LORA_ADAPTER_HINT = "A LoRA adapter GGUF from this base model, applied with --lora.";

/** Edits the same extra args the load sends, so reload and saved settings follow. */
function LoraAdapterRow({
  config,
  update,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
}) {
  const loras = useChatRuntimeStore((s) => s.loras);
  const deviceType = usePlatformStore((s) => s.deviceType);
  const choices = useMemo(() => loraAdapterChoices(loras), [loras]);
  const attached = attachedLoraAdapters(config.llamaExtraArgs);
  const attachedPaths = new Set(attached.map((a) => a.path));
  const available = choices.filter((c) => !attachedPaths.has(c.path));
  const [pathDraft, setPathDraft] = useState("");
  const [pickEpoch, setPickEpoch] = useState(0);
  // The dropdown's "Other path to LoRA" swaps it for the path field.
  const [otherOpen, setOtherOpen] = useState(false);
  const hasChoices = choices.length > 0;
  // Nothing left to pick from: the field stands in for the dropdown, whose only entry would be this one.
  const pathMode = available.length === 0 || otherOpen;
  const pathPlaceholder = hasChoices ? "Other path to LoRA" : "Path to LoRA";
  const attach = (path: string) => {
    const trimmed = path.trim();
    if (!trimmed) {
      return;
    }
    update({ llamaExtraArgs: withLoraAdapter(config.llamaExtraArgs, trimmed) });
  };
  const attachDraft = () => {
    attach(pathDraft);
    setPathDraft("");
    setOtherOpen(false);
  };
  return (
    <div className="space-y-2" data-lora-adapter-row="">
      <div className={`${ROW_CLASS} gap-2`}>
        <div className="flex shrink-0 items-center gap-1.5">
          <span className={LABEL_CLASS_WRAP}>LoRA Adapter</span>
          <InfoHint>{LORA_ADAPTER_HINT}</InfoHint>
        </div>
        <div className="flex min-w-0 flex-1 items-center justify-end gap-2">
          {pathMode ? (
            <>
              <input
                type="text"
                value={pathDraft}
                spellCheck={false}
                // The dropdown's last entry opens this field, so a focus here is always a request to type.
                autoFocus={otherOpen}
                placeholder={pathPlaceholder}
                title={loraAdapterPathPlaceholder(deviceType)}
                aria-label="LoRA adapter GGUF path"
                onChange={(event) => setPathDraft(event.target.value)}
                onBlur={() => {
                  if (!pathDraft.trim()) {
                    setOtherOpen(false);
                  }
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter") {
                    event.preventDefault();
                    attachDraft();
                  } else if (event.key === "Escape" && hasChoices) {
                    event.preventDefault();
                    setPathDraft("");
                    setOtherOpen(false);
                  }
                }}
                className="panel-field h-8 min-w-0 flex-1 truncate font-mono text-ui-12"
              />
              {pathDraft.trim() ? (
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={attachDraft}
                >
                  Attach
                </Button>
              ) : null}
            </>
          ) : (
            <Select
              key={pickEpoch}
              onValueChange={(value) => {
                if (value === OTHER_LORA_PATH) {
                  setOtherOpen(true);
                } else {
                  attach(value);
                }
                setPickEpoch((epoch) => epoch + 1);
              }}
            >
              <SelectTrigger
                animateRadius={false}
                icon={ChevronDownStandardIcon}
                iconClassName="size-3.5"
                className={SELECT_TRIGGER_CLASS}
                aria-label="Add a LoRA adapter GGUF"
              >
                <SelectValue placeholder="Add adapter" />
              </SelectTrigger>
              <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
                {available.map((choice) => (
                  <SelectItem key={choice.path} value={choice.path} title={choice.path}>
                    {choice.label}
                  </SelectItem>
                ))}
                <SelectItem value={OTHER_LORA_PATH}>Other path to LoRA</SelectItem>
              </SelectContent>
            </Select>
          )}
        </div>
      </div>
      {attached.length > 0 && (
        <ul className="flex flex-wrap gap-1.5" aria-label="Attached LoRA adapters">
          {attached.map((adapter) => (
            <li
              key={`${adapter.start}:${adapter.path}`}
              title={adapter.path}
              data-attached-lora=""
              className="inline-flex max-w-full min-w-0 items-center gap-1 rounded-full bg-primary/10 py-0.5 pl-2.5 pr-1 text-ui-12 text-primary"
            >
              <span className="min-w-0 truncate">
                {loraAdapterLabel(adapter.path)}
                {adapter.scale != null ? ` x${adapter.scale}` : ""}
              </span>
              <button
                type="button"
                aria-label={`Detach ${loraAdapterLabel(adapter.path)}`}
                className="grid size-5 shrink-0 place-items-center rounded-full hover:bg-primary/15"
                onClick={() =>
                  update({
                    llamaExtraArgs: withoutLoraAdapter(config.llamaExtraArgs, adapter.path),
                  })
                }
              >
                <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3" />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** The long tail of llama-server flags; validate_extra_args is the real boundary. */
function ExtraArgsRow({
  config,
  update,
  onLoadableChange,
  draftKey,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  onLoadableChange: (loadable: boolean) => void;
  draftKey: string;
}) {
  const [catalog, setCatalog] = useState<LlamaFlagCatalog | null>(null);
  const adviceId = useId();
  // The typed draft, not stored tokens, or the other editor re-quotes half-typed input.
  const edit = useSyncExternalStore(
    subscribeModelConfigDraft,
    () => readExtraArgsEditForDraft(draftKey),
  );
  const external = formatExtraArgs(config.llamaExtraArgs);
  // Comparing against the edit's own source stops a re-quote per keystroke.
  const text = edit && edit.source === external ? edit.text : external;

  // Re-read on invalidation: a llama.cpp update replaces the binary while the panel stays open.
  const [catalogEpoch, setCatalogEpoch] = useState(0);
  useEffect(
    () => subscribeLlamaFlagCatalog(() => setCatalogEpoch((epoch) => epoch + 1)),
    [],
  );
  useEffect(() => {
    let cancelled = false;
    loadLlamaFlagCatalog().then((loaded) => {
      if (!cancelled) {
        // Adopt null (cannot verify) too, or the row checks against the previous binary.
        setCatalog(loaded);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [catalogEpoch]);

  // apply_model_memory_policy strips load-mode flags, so a typed --mlock would never be passed.
  const [modelMemory, setModelMemory] = useState<ModelMemorySettings | null>(
    null,
  );
  useEffect(() => {
    let cancelled = false;
    loadModelMemorySettings()
      .then((loaded) => {
        if (!cancelled) {
          setModelMemory(loaded);
        }
      })
      .catch(() => {});
    const unsubscribe = subscribeModelMemorySettings(setModelMemory);
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, []);

  const diagnostics = diagnoseExtraArgs(text, catalog, {
    gpuSelectionActive: config.selectedGpuIds != null,
    manualGpuMemory: config.gpuMemoryMode === "manual",
    // Only manual mode with layers >= 0 rewrites --tensor-split; at Auto the launcher drops it.
    gpuLayers: config.gpuLayers,
    // A clamping build serves one slot, so an explicit Slots value must not raise the floor.
    batchFloor: effectiveBatchFloor(config.nParallel, catalog),
    keepResident: modelMemory?.keepResident ?? false,
    noRamReserve: modelMemory?.noRamReserve ?? false,
  });
  const tokenCount = parseExtraArgs(text).tokens.length;

  // Reported up so the load is not started just to fail.
  const loadable = extraArgsAreLoadable(diagnostics);
  useEffect(() => {
    onLoadableChange(loadable);
    // An unprobed row may only lower the verdict.
    if (catalog !== null || !loadable) {
      setExtraArgsEditLoadableForDraft(draftKey, loadable);
    }
    // No cleanup: the row unmounts on collapse but its tokens still load; cleared on model change.
  }, [loadable, onLoadableChange, draftKey, catalog]);

  const commit = (next: string) => {
    const { tokens } = parseExtraArgs(next);
    // Before the update, so the resulting config change matches this edit's source.
    setExtraArgsEditForDraft(draftKey, {
      text: next,
      source: formatExtraArgs(tokens.length > 0 ? tokens : null),
    });
    // null, not []; toApiOverride turns it into the explicit [] that clears the server copy.
    update({ llamaExtraArgs: tokens.length > 0 ? tokens : null });
  };

  return (
    <div className="space-y-2">
      <div className="flex min-w-0 items-center gap-1.5">
        <span className={LABEL_CLASS}>Extra Arguments</span>
        <InfoHint>
          <div className="flex flex-col gap-1.5">
            <div>
              Passed straight to llama-server after the settings above, so
              anything set in both is taken from here.
            </div>
            <div>
              Quote values with spaces or backslashes. Nothing runs a shell, so
              $HOME, ; and | are ordinary characters. Flags Unsloth owns, like
              the model and the port, are refused.
            </div>
          </div>
        </InfoHint>
      </div>
      <div className="space-y-1">
        <div className="panel-text-surface h-20 w-full overflow-hidden corner-squircle">
          <textarea
            value={text}
            onChange={(event) => commit(event.target.value)}
            spellCheck={false}
            placeholder="--rope-scaling yarn --yarn-orig-ctx 32768"
            aria-label="Extra llama-server arguments"
            aria-describedby={diagnostics.length > 0 ? adviceId : undefined}
            className="block size-full resize-none bg-transparent px-3.5 py-2.5 text-left font-mono text-ui-12 leading-relaxed text-foreground outline-none placeholder:text-muted-foreground"
          />
        </div>
        {(tokenCount > 0 || diagnostics.length > 0) && (
          <div id={adviceId} className="space-y-1">
            {tokenCount > 0 && (
              <p className="text-ui-11 text-muted-foreground">
                {tokenCount === 1 ? "1 argument" : `${tokenCount} arguments`}
              </p>
            )}
            {diagnostics.map((diagnostic) => (
              <p
                key={diagnostic.message}
                className={
                  diagnostic.level === "error"
                    ? "text-ui-11 text-red-500"
                    : diagnostic.level === "warning"
                      ? "text-ui-11 text-amber-500"
                      : "text-ui-11 text-muted-foreground"
                }
              >
                {diagnostic.message}
              </p>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

/** Read-only on-disk location: short name by default, click for the full selectable path. */
function ModelLocationRow({ path }: { path: string }) {
  const [expanded, setExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const resetTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(
    () => () => {
      if (resetTimer.current) clearTimeout(resetTimer.current);
    },
    [],
  );
  const handleCopy = () => {
    void copyToClipboard(path).then((ok) => {
      if (!ok) return;
      setCopied(true);
      if (resetTimer.current) clearTimeout(resetTimer.current);
      resetTimer.current = setTimeout(() => setCopied(false), 1800);
    });
  };

  return (
    <div className="space-y-1.5">
      <div className={ROW_CLASS}>
        <span className={`${LABEL_CLASS} shrink-0`}>Location</span>
        <div className="flex min-w-0 items-center gap-0.5">
          <button
            type="button"
            onClick={() => setExpanded((open) => !open)}
            aria-expanded={expanded}
            aria-label={expanded ? "Hide full model location" : "Show full model location"}
            title={path}
            className="flex min-w-0 items-center gap-1 rounded-md px-1.5 py-0.5 font-mono text-ui-11 text-muted-foreground transition-colors hover:text-foreground"
          >
            {/* Clipped from the left so the file's quant suffix stays in view. */}
            <span dir="rtl" className="min-w-0 truncate text-left">
              <bdi dir="ltr">{shortModelLocation(path)}</bdi>
            </span>
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              strokeWidth={1.75}
              className={`size-3 shrink-0 transition-transform ${expanded ? "rotate-180" : ""}`}
            />
          </button>
          <Tooltip delayDuration={0}>
            <TooltipTrigger asChild={true}>
              <button
                type="button"
                onClick={handleCopy}
                aria-label="Copy model location"
                className="flex size-6 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] hover:text-foreground dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]"
              >
                <HugeiconsIcon
                  icon={copied ? Tick02Icon : Copy01Icon}
                  strokeWidth={1.75}
                  className="size-3.5"
                />
              </button>
            </TooltipTrigger>
            <TooltipContent side="top" className="tooltip-compact">
              {copied ? "Copied" : "Copy path"}
            </TooltipContent>
          </Tooltip>
        </div>
      </div>
      {expanded && (
        <p className="select-all break-all rounded-md bg-[var(--panel-input-surface)] px-2 py-1.5 font-mono text-ui-11 leading-snug text-muted-foreground">
          {path}
        </p>
      )}
    </div>
  );
}

interface ModelConfigPageProps {
  target: ModelPickTarget;
  onBack?: () => void;
  onRun: (config: PerModelConfig, isDiffusion?: boolean) => void;
  loadedConfig?: PerModelConfig | null;
  loadedContextLength?: number | null;
  initialConfig?: PerModelConfig | null;
  isDiffusion?: boolean;
  variant?: "page" | "sidebar";
  showHeader?: boolean;
  focusField?: ModelConfigFocus;
}

export function ModelConfigPage({
  target,
  onBack,
  onRun,
  loadedConfig = null,
  loadedContextLength = null,
  initialConfig = null,
  isDiffusion = false,
  variant = "page",
  showHeader = true,
  focusField,
}: ModelConfigPageProps) {
  const saveStatusId = useId();
  const alwaysLoadId = useId();
  const platformDeviceType = usePlatformStore((s) => s.deviceType);
  // Wording only ("Unified" vs "Shared"); not the capacity signal, see hasUnifiedMemory.
  const isAppleUnifiedMemory = usePlatformStore((s) => s.appleSilicon);
  const platformChatOnlyReason = usePlatformStore((s) => s.chatOnlyReason);
  const platformMlxInference = usePlatformStore((s) => s.mlxInference);
  const mlxKvQuantReason = useChatRuntimeStore((s) => s.mlxKvQuantReason);
  const chatTemplateOverrideReason = useChatRuntimeStore(
    (s) => s.chatTemplateOverrideReason,
  );
  const loadedChatTemplateOverride = useChatRuntimeStore(
    (s) => s.loadedChatTemplateOverride,
  );
  const loadedLlamaExtraArgs = useChatRuntimeStore((s) => s.loadedLlamaExtraArgs);
  const loadedGpuIds = useChatRuntimeStore((s) => s.loadedGpuIds);
  const loadedGpuIndexKind = useChatRuntimeStore((s) => s.loadedGpuIndexKind);
  const loadedCpuFallback = useChatRuntimeStore((s) => s.loadedCpuFallback);
  const loadedGpuLayers = useChatRuntimeStore((s) => s.loadedGpuLayers);
  const effectiveKv = useChatRuntimeStore((s) => s.loadedEffectiveKvCacheDtype);
  const specFallbackReason = useChatRuntimeStore((s) => s.specFallbackReason);
  const loadedParallelSlots = useChatRuntimeStore((s) => s.loadedParallelSlots);
  const loadedIsDiffusion = useChatRuntimeStore((s) => s.loadedIsDiffusion);
  const loadedEffectiveNBatch = useChatRuntimeStore((s) => s.loadedEffectiveNBatch);
  const loadedEffectiveNUbatch = useChatRuntimeStore(
    (s) => s.loadedEffectiveNUbatch,
  );
  const loadedSplitRatio = useChatRuntimeStore((s) => s.loadedSplitRatio);
  const residentModelLoading = useChatRuntimeStore((s) => s.modelLoading);
  const residentEstimateSettings = useChatRuntimeStore(
    useShallow(selectResidentEstimateSettings),
  );
  const mlxKvQuantNote = useChatRuntimeStore((s) => s.mlxKvQuantNote);
  const loadedMlxPleOffloadRequested = useChatRuntimeStore(
    (s) => s.loadedMlxPleOffloadRequested,
  );
  const loadedMlxExpertOffloadRequested = useChatRuntimeStore(
    (s) => s.loadedMlxExpertOffloadRequested,
  );
  const loadedMlxPleOffload = useChatRuntimeStore((s) => s.loadedMlxPleOffload);
  const loadedMlxExpertOffload = useChatRuntimeStore((s) => s.loadedMlxExpertOffload);
  const mlxPleOffloadReason = useChatRuntimeStore((s) => s.mlxPleOffloadReason);
  const mlxExpertOffloadReason = useChatRuntimeStore((s) => s.mlxExpertOffloadReason);
  const loadedMlxKvQuantRequested = useChatRuntimeStore(
    (s) => s.loadedMlxKvQuantRequested,
  );
  const isActiveModel = loadedConfig != null;
  const pleTable = target.meta.isStrataPle;
  const sharedVariantUnresolved = isRunConfigVariantUnresolved(target);
  const hfToken = useChatRuntimeStore((s) => s.hfToken);
  const activeNativePathToken = useChatRuntimeStore(
    (s) => s.activeNativePathToken,
  );
  const loadedDefaultChatTemplate = useChatRuntimeStore(
    (s) => s.defaultChatTemplate,
  );
  const npuContextFit = useChatRuntimeStore((s) => s.loadedNpuContextFit);
  const loadedMaxContextLength = useChatRuntimeStore(
    (s) => s.maxContextLength,
  );
  const configId = target.configId ?? target.id;
  const targetIsNpu = isNpuModelId(target.id);
  const npuName = useNpuDisplayName(targetIsNpu ? target.id : null);
  const npuCatalogVision = useNpuCatalogStore(
    (s) => s.models?.some((m) => m.model_path === target.id && m.supports_vision) ?? false,
  );
  // ONNX Runtime GenAI serves it, so FastFlowLM's settings would do nothing.
  const npuCatalogOnnx = useNpuCatalogStore(
    (s) => s.models?.some((m) => m.model_path === target.id && isNpuOnnxModel(m)) ?? false,
  );
  // List the catalog here too: a chat opened straight onto an NPU model needs its vision flag.
  const npuCatalogListed = useNpuCatalogStore((s) => s.models != null);
  const [npuStatus] = useNpuStatus(targetIsNpu && !npuCatalogListed);
  useEffect(() => {
    // Listing starts lemond, so only on a validated runtime.
    if (targetIsNpu && !npuCatalogListed && npuStatus?.ready === true) {
      void refreshNpuModels();
    }
  }, [targetIsNpu, npuCatalogListed, npuStatus?.ready]);
  const gpuDevices = useGpuDevices();
  const resolveInitial = () => {
    const resolved = resolveInitialConfig(configId, target.ggufVariant);
    if (loadedConfig) {
      return { config: loadedConfig, remembered: resolved.remembered };
    }
    if (initialConfig) {
      return {
        config: initialConfig,
        remembered:
          resolved.remembered &&
          perModelConfigsEqual(initialConfig, resolved.config),
      };
    }
    return resolved;
  };
  const draftKey = modelConfigDraftKey(configId, target.ggufVariant);
  const liveSignature = loadedConfigSignature(loadedConfig);
  // Layout effect: only layout cleanups run before a same-key remount re-primes.
  useLayoutEffect(() => retainModelConfigDraft(draftKey), [draftKey]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: liveSignature summarizes loadedConfig
  useLayoutEffect(() => {
    const resolved = resolveInitial();
    primeModelConfigDraft(
      draftKey,
      {
        config: reconcileConfigGpuSelection(
          resolved.config,
          isDiffusion,
          gpuDevices,
        ),
        remembered: resolved.remembered,
      },
      liveSignature,
    );
  }, [draftKey, liveSignature]);
  const draftSnapshot = useSyncExternalStore(
    subscribeModelConfigDraft,
    () => readModelConfigDraft(draftKey),
  );
  const initialFallback = useMemo(
    () => resolveInitial(),
    [configId, target.ggufVariant, loadedConfig, initialConfig],
  );
  const configState =
    draftSnapshot?.config ??
    reconcileConfigGpuSelection(initialFallback.config, isDiffusion, gpuDevices);
  const remember = draftSnapshot?.remember ?? initialFallback.remembered;
  const savedRemember =
    draftSnapshot?.savedRemember ?? initialFallback.remembered;
  // The peer's row may refuse text this editor has none of while Advanced is collapsed.
  const sharedExtraArgsEdit = useSyncExternalStore(
    subscribeModelConfigDraft,
    () => readExtraArgsEditForDraft(draftKey),
  );
  const sharedExtraArgsCurrent =
    sharedExtraArgsEdit != null &&
    sharedExtraArgsEdit.source === formatExtraArgs(configState.llamaExtraArgs);
  const sharedExtraArgsRefused =
    sharedExtraArgsCurrent && sharedExtraArgsEdit.loadable === false;
  const sharedExtraArgsCleared =
    sharedExtraArgsCurrent && sharedExtraArgsEdit.loadable === true;
  // Live config for async reads; a closure would hold the value from request start.
  const configRef = useRef(configState);
  configRef.current = configState;
  const rememberRef = useRef(remember);
  rememberRef.current = remember;
  const setConfig = useCallback(
    (action: SetStateAction<PerModelConfig>) => {
      // A plain value replaces, like useState; merging could not clear a GPU pick on Reset.
      patchModelConfigDraft(draftKey, (current) =>
        typeof action === "function" ? action(current) : action,
      );
    },
    [draftKey],
  );
  const setRemember = useCallback(
    (value: boolean) => {
      setModelConfigDraftRemember(draftKey, value);
    },
    [draftKey],
  );
  const setSavedRemember = useCallback(
    (value: boolean) => {
      setModelConfigDraftSavedRemember(draftKey, value);
    },
    [draftKey],
  );
  const [speculativeFallback] = useState(readPersistedSpeculativeType);
  // Only "manual" is persisted, so absent means the standing preference, not Auto.
  const [gpuMemoryModeFallback] = useState(readPersistedGpuMemoryMode);
  const [templateOpen, setTemplateOpen] = useState(false);
  // Held by the panel because the row unmounts when Advanced collapses.
  const [extraArgsLoadable, setExtraArgsLoadable] = useState(true);
  // A load before the server-row read lands would send none of its settings.
  const [extraArgsHydrating, setExtraArgsHydrating] = useState(
    () => !isDiffusion,
  );
  // Only a different model retires the row's objection, not its unmount.
  // biome-ignore lint/correctness/useExhaustiveDependencies: keyed on the model, not on the setter
  useEffect(() => {
    setExtraArgsLoadable(true);
    setExtraArgsHydrating(!isDiffusion);
  }, [configId, target.ggufVariant, target.isGguf, isDiffusion]);

  // Compare to what was requested, so a staged value retires a verdict for a different request.
  const chatTemplateOutcome =
    isActiveModel &&
    (configState.chatTemplateOverride ?? null) ===
      (loadedChatTemplateOverride ?? null)
      ? chatTemplateOverrideReason
      : null;
  const mlxKvQuantOutcome =
    isActiveModel &&
    (configState.mlxKvQuant ?? null) === (loadedMlxKvQuantRequested ?? null)
      ? // Both: dropping the note promises savings before quantization starts.
        [mlxKvQuantReason, mlxKvQuantNote].filter(Boolean).join(". ") || null
      : null;
  const servedByMlx = isServedByMlx(
    target.isGguf,
    platformDeviceType,
    platformChatOnlyReason,
    platformMlxInference,
  );
  const prefillOptionPath =
    servedByMlx &&
    !(target.meta.nativePathToken ?? (isActiveModel ? activeNativePathToken : null))
      ? target.id
      : null;
  const int8PrefillAvailable = usePrefillOptionAvailable(
    "int8",
    prefillOptionPath,
    hfToken || null,
  );
  const anePrefillAvailable = usePrefillOptionAvailable(
    "ane",
    prefillOptionPath,
    hfToken || null,
  );
  const [int8PrefillConfirmOpen, setInt8PrefillConfirmOpen] = useState(false);
  const [anePrefillConfirmOpen, setAnePrefillConfirmOpen] = useState(false);
  const fastVerifyAvailable = usePrefillOptionAvailable(
    "fast-verify",
    prefillOptionPath,
    hfToken || null,
  );
  const [fastVerifyConfirmOpen, setFastVerifyConfirmOpen] = useState(false);
  // Read live: the sidebar copy stays mounted while collapsed.
  const advancedPreference = useSyncExternalStore(
    subscribeAdvancedSettingsOpen,
    readAdvancedSettingsOpen,
    () => null,
  );
  // Frozen at mount so editing a field back to default cannot close the section.
  const [autoOpenAdvanced, setAutoOpenAdvanced] = useState(() =>
    hasNonDefaultAdvanced(configState),
  );
  const [importedConfig, setImportedConfig] = useState<RunConfigImport | null>(
    null,
  );
  const handleSharedConfigImport = useCallback((imported: RunConfigImport) => {
    setImportedConfig(imported);
    if (Object.keys(imported.changes).length > 0) {
      setAutoOpenAdvanced(true);
    }
  }, []);
  const [initialMlxKvQuant] = useState(() => configState.mlxKvQuant ?? null);
  const [initialMlxInt8Prefill] = useState(
    () => configState.mlxInt8Prefill ?? false,
  );
  const [initialMlxAnePrefill] = useState(
    () => configState.mlxAnePrefill ?? false,
  );
  const [initialMlxFastVerify] = useState(() => configState.mlxFastVerify ?? false);
  const [initialMlxOffload] = useState(
    () => configState.mlxPleOffload != null || configState.mlxExpertOffload != null,
  );
  const [initialNpuFlm] = useState(
    () =>
      configState.npuPowerMode != null ||
      configState.npuPrefillChunkLen != null ||
      configState.npuImgPreResize != null,
  );
  // Applicability stays live, unlike the snapshot above: MLX can become available after mount,
  // and a width that starts applying then has to surface.
  const autoOpenForMlxKvQuant = servedByMlx && initialMlxKvQuant != null;
  const autoOpenForMlxInt8Prefill = servedByMlx && initialMlxInt8Prefill;
  const autoOpenForMlxAnePrefill = servedByMlx && initialMlxAnePrefill;
  const autoOpenForMlxFastVerify = servedByMlx && initialMlxFastVerify;
  const autoOpenForMlxOffload = servedByMlx && initialMlxOffload;
  const autoOpenForNpuFlm = targetIsNpu && initialNpuFlm;
  // Opened to change one field: show its section for this visit, leaving the saved switch alone.
  const [revealForFocus, setRevealForFocus] = useState(focusField != null);
  const onManagedEngine = ggufOnManagedEngine(
    target.isGguf,
    configState.engine,
  );
  const isAccountOwner = useIsAccountOwner();
  const advancedExpanded =
    revealForFocus ||
    (advancedPreference ??
      (autoOpenAdvanced ||
        autoOpenForMlxKvQuant ||
        autoOpenForMlxInt8Prefill ||
        autoOpenForMlxAnePrefill ||
        autoOpenForMlxFastVerify ||
        autoOpenForMlxOffload ||
        autoOpenForNpuFlm));
  const showAdvanced = advancedExpanded && !onManagedEngine;
  const toggleAdvanced = (open: boolean) => {
    setRevealForFocus(false);
    saveAdvancedSettingsOpen(open);
  };
  const contextInputRef = useRef<NumericValueInputHandle>(null);
  const maxSeqLengthInputRef = useRef<NumericValueInputHandle>(null);
  const gpuLayersInputRef = useRef<NumericValueInputHandle>(null);
  const moeLayersInputRef = useRef<NumericValueInputHandle>(null);
  const nativePathToken =
    target.meta.nativePathToken ??
    (isActiveModel ? activeNativePathToken : null);
  const modelLocation = useMemo(() => resolveModelLocation(target), [target]);
  const locationRepoId =
    modelLocation?.kind === "cachedRepo" ? modelLocation.repoId : null;
  const locationVariant =
    modelLocation?.kind === "cachedRepo" ? modelLocation.variant : undefined;
  const locationKey =
    locationRepoId != null
      ? `${locationRepoId}\n${locationVariant ?? ""}`
      : null;
  // Key-matched: a target switch must not show the previous model's path while its lookup runs.
  const [resolvedLocation, setResolvedLocation] = useState<{
    key: string;
    path: string;
  } | null>(null);
  useEffect(() => {
    // The row lives under Advanced settings: no lookup until it can show.
    if (locationRepoId == null || !showAdvanced) {
      return;
    }
    let cancelled = false;
    void getCachedModelPath(locationRepoId, locationVariant)
      .then((resolved) => {
        if (!cancelled) {
          setResolvedLocation({
            key: `${locationRepoId}\n${locationVariant ?? ""}`,
            path: resolved.path,
          });
        }
      })
      // Not in the cache (a pick still to download, an external provider id): stay hidden.
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [locationRepoId, locationVariant, showAdvanced]);
  const cachedLocationPath =
    resolvedLocation?.key === locationKey ? resolvedLocation.path : null;
  const modelLocationPath =
    modelLocation?.kind === "path" ? modelLocation.path : cachedLocationPath;
  const templateDefaults = useDefaultChatTemplate(
    target.id,
    target.ggufVariant,
    templateOpen,
    nativePathToken,
  );
  const modelMaxPosition = useModelMaxPositionEmbeddings(
    target.id,
    !target.isGguf && !targetIsNpu,
  );
  const hasLoadedDefaultTemplate =
    isActiveModel && loadedDefaultChatTemplate != null;
  const resolvedDefaultTemplate = hasLoadedDefaultTemplate
    ? loadedDefaultChatTemplate
    : templateDefaults.template;
  const resolvedDefaultLoading = hasLoadedDefaultTemplate
    ? false
    : templateDefaults.loading;

  const contextFetchKey = target.isGguf && !sharedVariantUnresolved
    ? `${target.id}\n${target.ggufVariant ?? ""}\n${hfToken || ""}\n${nativePathToken ?? ""}`
    : null;
  const [fetchedStagedDims, setFetchedStagedDims] = useState<StagedDims | null>(null);
  useEffect(() => {
    if (contextFetchKey == null) {
      return;
    }
    if (cachedStagedDims(contextFetchKey)) {
      return;
    }
    let cancelled = false;
    const settleWithoutMetadata = () => {
      if (!cancelled) {
        setFetchedStagedDims({
          key: contextFetchKey,
          contextLength: null,
          layerCount: null,
          moeLayerCount: null,
          isDiffusion: undefined,
        });
      }
    };
    void (async () => {
      const preparedToken = await prepareHfTokenForUse(hfToken || null);
      if (cancelled) {
        return;
      }
      if (!preparedToken.proceed) {
        settleWithoutMetadata();
        return;
      }
      const dims = await fetchGgufStagedMetadata({
        model_path: target.id,
        gguf_variant: target.ggufVariant ?? null,
        hf_token: preparedToken.token,
        nativePathToken,
      });
      if (!cancelled) {
        rememberStagedDims({ key: contextFetchKey, ...dims });
        setFetchedStagedDims({ key: contextFetchKey, ...dims });
      }
    })().catch(() => {
      settleWithoutMetadata();
    });
    return () => {
      cancelled = true;
    };
  }, [
    contextFetchKey,
    target.id,
    target.ggufVariant,
    hfToken,
    nativePathToken,
  ]);
  const stagedDims =
    fetchedStagedDims?.key === contextFetchKey
      ? fetchedStagedDims
      : cachedStagedDims(contextFetchKey);
  // Tri-state on purpose: collapsing unknown to false lets a compare pane inherit another split.
  const classifiedIsDiffusion = resolveStagedDiffusionClassification(
    isDiffusion,
    stagedDims,
  );
  const resolvedIsDiffusion = classifiedIsDiffusion === true;
  // Audio-runtime GGUFs launch no llama-server, so none of its knobs apply.
  const audioRuntimeGguf =
    target.isGguf && isAudioRuntimeGguf(target.id, target.meta.audioType);

  // llama_extra_args can be set via the API with no UI, so fetch rather than assume none.
  const [hiddenCatalogEpoch, setHiddenCatalogEpoch] = useState(0);
  useEffect(
    () =>
      subscribeLlamaFlagCatalog(() =>
        setHiddenCatalogEpoch((epoch) => epoch + 1),
      ),
    [],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: the arguments, the section and the binary are the inputs
  useEffect(() => {
    if (showAdvanced || !target.isGguf || resolvedIsDiffusion) {
      return;
    }
    const args = configState.llamaExtraArgs;
    if (args == null || args.length === 0) {
      // Reset with Advanced collapsed must re-enable Load.
      setExtraArgsLoadable(true);
      return;
    }
    let cancelled = false;
    loadLlamaFlagCatalog().then((catalog) => {
      if (cancelled || !catalog) {
        return;
      }
      const loadable = extraArgsAreLoadable(
        diagnoseExtraArgs(formatExtraArgs(args), catalog, {
          gpuSelectionActive: configState.selectedGpuIds != null,
          manualGpuMemory: configState.gpuMemoryMode === "manual",
          batchFloor: effectiveBatchFloor(configState.nParallel, catalog),
        }),
      );
      // Only ever tightens: formatExtraArgs rebalances quotes, so this cannot see unfinished input.
      if (!loadable) {
        setExtraArgsLoadable(false);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [
    showAdvanced,
    configState.llamaExtraArgs,
    configState.selectedGpuIds,
    configState.gpuMemoryMode,
    configState.nParallel,
    target.isGguf,
    resolvedIsDiffusion,
    hiddenCatalogEpoch,
  ]);

  // The server copy is shared across Desktop, LAN and tunnel origins; localStorage is only a seed.
  // biome-ignore lint/correctness/useExhaustiveDependencies: the model is the identity
  useEffect(() => {
    if (resolvedIsDiffusion) {
      setExtraArgsHydrating(false);
      return;
    }
    // Same order as the auto-switch loader: load path first, then the derived configId alias.
    const loadId = target.id;
    const fileVariant =
      !target.ggufVariant && loadId.toLowerCase().endsWith(".gguf")
        ? ggufQuantLabel(loadId.replace(/\\/g, "/").split("/").pop() ?? loadId)
        : null;
    const keys = [
      modelOverrideKey(loadId, target.ggufVariant),
      modelOverrideKey(configId, target.ggufVariant),
      loadId,
      ...(fileVariant ? [`${loadId}:${fileVariant}`] : []),
      configId,
    ].filter((key, index, all) => all.indexOf(key) === index);
    // The draft alone: hosts derive different candidate key lists.
    if (isExtraArgsHydratedForDraft(draftKey)) {
      setExtraArgsHydrating(false);
      return;
    }
    let cancelled = false;
    // Anything changed after this was typed in flight; sanitizing it would rewrite live input.
    const configAtStart = configRef.current;
    const storedAtStart = resolveInitialConfig(configId, target.ggufVariant);
    const rememberAtStart = rememberRef.current;
    const localAtStart = configAtStart.llamaExtraArgs;
    // Last-resort release so a request that never settles cannot disable Load forever.
    const release = setTimeout(() => setExtraArgsHydrating(false), 15000);
    Promise.all([
      fetchLoadModelOverride(loadId, configId, target.ggufVariant, keys).then(
        (row) => panelOverrideRow(row, target.isGguf),
      ),
      target.isGguf ? loadManagedLlamaFlags() : null,
    ])
      .then(([resolvedOverride, managed]) => {
        // Marked here, not before the request: StrictMode replays the effect.
        if (cancelled) {
          return;
        }
        markExtraArgsHydratedForDraft(draftKey);
        const resolvedArgs = {
          tokens: resolvedOverride?.llama_extra_args ?? [],
          explicit: Array.isArray(resolvedOverride?.llama_extra_args),
        };
        // Sanitised because hydration makes the list explicit, which /load validates strictly.
        const stored = sanitizeStoredExtraArgs(
          resolvedArgs.tokens,
          managed?.managed ?? new Set<string>(),
          // The host's bounds: Windows takes 24 KiB plus a quoted-command budget.
          {
            maxBytes: managed?.maxBytes,
            windowsCommandBudget: managed?.windowsCommandBudget,
          },
        );
        // A list saved by an older, more permissive build can come from local storage too.
        const local = target.isGguf
          ? configRef.current.llamaExtraArgs
          : undefined;
        // Handing back a refused list would re-enable Load.
        let sanitizedLocal = localAtStart;
        if (local != null && local.length > 0 && local === localAtStart) {
          const cleaned = sanitizeStoredExtraArgs(
            local,
            managed?.managed ?? new Set<string>(),
            {
              maxBytes: managed?.maxBytes,
              windowsCommandBudget: managed?.windowsCommandBudget,
            },
          );
          if (cleaned.length !== local.length) {
            sanitizedLocal = cleaned.length > 0 ? cleaned : null;
            setConfig((current) =>
              current.llamaExtraArgs === local
                ? { ...current, llamaExtraArgs: sanitizedLocal }
                : current,
            );
          }
        }
        const resolvedRow = resolvedOverride
          ? {
              ...resolvedOverride,
              ...(resolvedArgs.explicit ? { llama_extra_args: stored } : {}),
            }
          : null;
        const serverConfig = resolvedRow
          ? fromApiOverride(resolvedRow, {
              ...configAtStart,
              llamaExtraArgs: sanitizedLocal,
            })
          : null;
        // Judged as a whole, or an empty server list would clear a locally refused flag.
        const hydratedArgs = serverConfig?.llamaExtraArgs ?? stored;
        const hydratedIsLoadable =
          !target.isGguf || hydratedArgs.length === 0
            ? true
            : extraArgsAreLoadable(
                diagnoseExtraArgs(
                  formatExtraArgs(hydratedArgs),
                  {
                    flags: {},
                    managed: managed?.managed ?? new Set<string>(),
                    switches: new Set<string>(),
                    maxBytes: managed?.maxBytes ?? 0,
                    windowsCommandBudget: managed?.windowsCommandBudget ?? 0,
                    defaultParallelSlots: managed?.defaultParallelSlots ?? 0,
                    parallelSlotsClamped:
                      managed?.parallelSlotsClamped ?? false,
                    probeOk: false,
                  },
                  {
                    batchFloor: effectiveBatchFloor(
                      serverConfig?.nParallel ?? configRef.current.nParallel,
                      managed,
                    ),
                  },
                ),
              );

        // The shared row outranks the local seed for every field it carries, so LAN and Desktop cannot
        // show different remembered values; fromApiOverride keeps the rest of this browser's config,
        // since an absent field is as much a gap in the mirror as a chosen default. Never over an
        // edit made while the request was in flight.
        // The edited check is load-bearing: an edit the OTHER editor made before this read
        // started is already in configAtStart, so the comparison below reads as untouched.
        // By value: the primed draft is a new object, so identity refused every row on a fresh editor.
        if (
          resolvedRow &&
          serverConfig &&
          !isModelConfigDraftEdited(draftKey) &&
          perModelConfigsEqual(configRef.current, configAtStart) &&
          rememberRef.current === rememberAtStart
        ) {
          const storedConfig = resolveInitialConfig(
            configId,
            target.ggufVariant,
          );
          if (perModelConfigStorageChanged(storedAtStart, storedConfig)) {
            return;
          }
          // Pinned, the row is the pinned set; a model loaded once with another must keep showing it.
          if (!(loadedConfig && getPinnedRunSettings(configId, target.ggufVariant) !== null)) {
            setExtraArgsLoadable(hydratedIsLoadable);
            replaceModelConfigDraft(draftKey, serverConfig, {
              remember: true,
              savedRemember: true,
            });
            if (hasNonDefaultAdvanced(serverConfig)) {
              setAutoOpenAdvanced(true);
            }
          }
          // Unconditionally: savePerModelConfig clears by deleting, so a default merge must still travel.
          const rememberedConfig = fromApiOverride(
            resolvedRow,
            storedConfig.config,
          );
          // Eviction is silent, so drop evicted models' mirrored server fields (not a Forget).
          const hydrationEvicted: {
            modelId: string;
            ggufVariant: string | null;
          }[] = [];
          // The write can fail via its return value; do not claim settings are remembered then.
          const hydrationSaved = savePerModelConfig(
            configId,
            target.ggufVariant,
            storedSpeculativeAuto(rememberedConfig, !target.isGguf),
            hydrationEvicted,
          );
          setSavedRemember(hydrationSaved);
          for (const dropped of hydrationEvicted) {
            syncModelOverride(dropped.modelId, dropped.ggufVariant, null, {
              keepLaunchFlags: true,
            });
          }
          return;
        }
        if (stored.length === 0) {
          // An explicit empty row is a decision; left undefined /load carries the resident args over.
          const local = configRef.current.llamaExtraArgs;
          if (resolvedArgs.explicit && local === undefined) {
            setExtraArgsLoadable(true);
            setConfig((current) =>
              current.llamaExtraArgs === undefined
                ? { ...current, llamaExtraArgs: [] }
                : current,
            );
          }
          return;
        }
        // Decided outside the updater, which must be side-effect free (StrictMode calls it twice).
        if (configRef.current.llamaExtraArgs !== undefined) {
          return;
        }
        setExtraArgsLoadable(hydratedIsLoadable);
        setConfig((current) =>
          // Guarded again, because the ref is only as fresh as the last render.
          current.llamaExtraArgs === undefined
            ? { ...current, llamaExtraArgs: stored }
            : current,
        );
        // Server-only arguments arrive after the auto-open snapshot, so open Advanced now.
        setAutoOpenAdvanced(true);
      })
      .catch(() => {
        // Nothing to say: the panel is still usable, and the load would report a real problem with the
        // overrides service far more clearly.
      })
      .finally(() => {
        // Including failure: a down overrides service must not leave Load disabled.
        if (!cancelled) {
          setExtraArgsHydrating(false);
        }
      });
    return () => {
      cancelled = true;
      clearTimeout(release);
    };
  }, [
    configId,
    target.id,
    target.ggufVariant,
    target.isGguf,
    resolvedIsDiffusion,
    draftKey,
  ]);
  const config = reconcileConfigGpuSelection(
    configState,
    resolvedIsDiffusion,
    gpuDevices,
  );
  const [budgetSettling, setBudgetSettling] = useState(false);
  // The budget is not a per-model field, so track its reload requirement separately.
  const [budgetReloadRequired, setBudgetReloadRequired] = useState(false);
  useEffect(
    () =>
      subscribeVramBudgetSettings((next) => {
        setBudgetReloadRequired(next.reloadRequired);
      }),
    [],
  );
  const stagedMetadataPending =
    contextFetchKey != null &&
    stagedDims == null &&
    (config.gpuMemoryMode === "manual" ||
      config.selectedGpuIds != null ||
      config.nBatch != null ||
      config.nUbatch != null);
  const gpuSelectionContext = pinnableGpuContext(gpuDevices, resolvedIsDiffusion);
  const gpuIndexKind = gpuSelectionContext.indexKind ?? null;
  const handleSharedConfigEdit = () => {
    cancelRunConfigImportForEdit(draftKey);
    setImportedConfig(null);
  };
  const update = (patch: Partial<PerModelConfig>) => {
    handleSharedConfigEdit();
    // Hydration writes go through setConfig; marking those would make the read refuse its result.
    markModelConfigDraftEdited(draftKey);
    setConfig((current) => ({
      ...reconcileConfigGpuSelection(current, resolvedIsDiffusion, gpuDevices),
      ...patch,
    }));
  };

  const showDraftTokens =
    config.speculativeType != null &&
    DRAFT_N_MAX_SPEC_TYPES.has(config.speculativeType);
  // Only sidecar modes always load a second context; MTP may use heads in the target GGUF.
  const showSpecDraftCacheDtype =
    config.speculativeType != null &&
    SEPARATE_DRAFT_MODEL_SPEC_TYPES.has(config.speculativeType);
  const nativeContextLength =
    target.meta.contextLength ?? stagedDims?.contextLength ?? null;
  const activeLoadedContext =
    isActiveModel && target.isGguf ? loadedContextLength : null;
  const minContext = CONTEXT_LENGTH_MIN;
  const maxContext = Math.max(
    minContext,
    Math.max(
      nativeContextLength ?? 0,
      activeLoadedContext ?? 0,
      config.customContextLength ?? 0,
    ) || 32768,
  );
  const contextValue = Math.min(
    Math.max(
      config.customContextLength ??
        activeLoadedContext ??
        nativeContextLength ??
        maxContext,
      minContext,
    ),
    maxContext,
  );
  const contextIsAuto = config.customContextLength == null;
  const rawBaseline = loadedConfig ?? DEFAULT_PER_MODEL_CONFIG;
  const baseline = resolvedIsDiffusion
    ? withoutUnsupportedDiffusionSettings(rawBaseline, gpuIndexKind)
    : rawBaseline;
  const targetIsMlx = servedByMlx;
  const localMlxCheckpoint =
    targetIsMlx && !target.meta.isLora && looksLikeLocalPath(target.meta.loadId || target.id);
  const weightPrecisionLabel = localMlxCheckpoint ? "Use saved precision" : "Load in 4-bit";
  const pinsContextLength = targetIsMlx || targetIsNpu;
  const atBaseline = perModelConfigsEqual(config, baseline, {
    followGlobal: true,
  });
  // The fitted value is an outcome, not an override.
  const contextAtDefault = !target.isGguf
    ? savedContextPin(config) == null
    : config.customContextLength == null;
  // Normalized as the set store compares: a loaded config spells its defaults out
  // (`speculativeType: "auto"`, `gpuLayers: -1`), which read raw made Default look edited.
  const atDefault =
    contextAtDefault &&
    perModelConfigsEqual(
      normalizePerModelConfig(
        storedSpeculativeAuto({ ...config, customContextLength: null }, targetIsMlx),
      ),
      normalizePerModelConfig(
        storedSpeculativeAuto(DEFAULT_PER_MODEL_CONFIG, targetIsMlx),
      ),
    );
  const nativeMaxSeqLength =
    floorMaxSeqLength(
      targetIsNpu
        ? target.meta.contextLength
        : modelMaxPosition.maxPositionEmbeddings,
    ) ?? MAX_SEQ_LENGTH_MAX;
  // Reported as is, not snapped to the request step.
  const servedWindow = (value: unknown) =>
    typeof value === "number" && Number.isFinite(value) && value > 0
      ? Math.floor(value)
      : null;
  const mlxNativeWindow = targetIsMlx
    ? servedWindow(modelMaxPosition.maxPositionEmbeddings)
    : null;
  // The backend clamps auto-sized windows to the request ceiling.
  const mlxProspectiveWindow =
    mlxNativeWindow == null
      ? null
      : Math.min(mlxNativeWindow, MAX_SEQ_LENGTH_MAX);
  // Pin the shown fitted context when layers are fixed, or a fresh load recreates the OOM.
  const loadableConfig = resolvedIsDiffusion
    ? withoutUnsupportedDiffusionSettings(config, gpuIndexKind)
    : config;
  // Reclassification as diffusion strips the args, so retire the row's objection here.
  // biome-ignore lint/correctness/useExhaustiveDependencies: keyed on the classification, not on the setter
  useEffect(() => {
    if (resolvedIsDiffusion) {
      setExtraArgsLoadable(true);
    }
  }, [resolvedIsDiffusion]);
  const fixedLayerPin = fixedLayerContextPin({
    isGguf: target.isGguf === true,
    gpuMemoryMode: loadableConfig.gpuMemoryMode ?? gpuMemoryModeFallback,
    gpuLayers: loadableConfig.gpuLayers,
    customContextLength: loadableConfig.customContextLength,
    activeLoadedContext,
  });
  const autoQuote = autoContextQuote({ atBaseline, activeLoadedContext, fixedLayerPin });
  const runtimeConfig =
    fixedLayerPin != null
      ? { ...loadableConfig, customContextLength: fixedLayerPin }
      : loadableConfig;
  const runtimeGpuMemoryMode =
    runtimeConfig.gpuMemoryMode ?? gpuMemoryModeFallback;
  // Read the classification as a tri-state: an unclassified GGUF may be DiffusionGemma.
  const pricingResident = isActiveModel && atBaseline && !budgetReloadRequired && !targetIsMlx;
  const memoryEstimateRequest =
    shouldRequestMemoryEstimate({
      isGguf: Boolean(target.isGguf),
      isAppleUnifiedMemory,
      classifiedIsDiffusion:
        classifiedIsDiffusion ?? (isActiveModel && loadedIsDiffusion === false ? false : undefined),
    })
      ? {
          modelPath: target.id,
          loadIn4bit: localMlxCheckpoint
            ? !runtimeConfig.mlxPreserveDtype && runtimeConfig.loadIn4bit !== false
            : undefined,
          ggufVariant: target.ggufVariant ?? null,
          hfToken: hfToken || null,
          nativePathToken,
          // The context Load sends, not the displayed one (which shows 32,768 before the header).
          nCtx: resolveEstimateContext(runtimeConfig.customContextLength ?? activeLoadedContext),
          engramPrecision: runtimeConfig.engramPrecision ?? null,
          cacheTypeKv: (pricingResident ? effectiveKv : null) ?? runtimeConfig.kvCacheDtype,
          maxSeqLength: target.isGguf
            ? null
            : resolveEstimateContext(savedContextPin(config)),
          mlxKvQuant: runtimeConfig.mlxKvQuant ?? null,
          mlxPleOffload: targetIsMlx ? (runtimeConfig.mlxPleOffload ?? null) : null,
          mlxExpertOffload: targetIsMlx ? (runtimeConfig.mlxExpertOffload ?? null) : null,
          nParallel:
            runtimeConfig.nParallel ?? (activeLoadedContext != null ? loadedParallelSlots : null),
          nBatch: runtimeConfig.nBatch,
          nUbatch: runtimeConfig.nUbatch,
          ctxCheckpoints: runtimeConfig.ctxCheckpoints ?? null,
          cacheRam: targetIsMlx ? (runtimeConfig.cacheRam ?? null) : null,
          // Same substitution as applyPerModelConfigToRuntime: no per-model override sends null
          // (read as Auto) while the selector shows the global fallback, so a global Off row
          // charged an 11 GB DSpark sidecar.
          speculativeType:
            pricingResident && specFallbackReason
              ? "off"
              : resolveSpeculativeType(runtimeConfig.speculativeType, speculativeFallback, targetIsMlx),
          specDraftNMax: runtimeConfig.specDraftNMax,
          specDraftModel: targetIsMlx ? (runtimeConfig.specDraftModel ?? null) : null,
          specDraftCacheType: runtimeConfig.specDraftCacheDtype ?? null,
          tensorParallel: runtimeConfig.tensorParallel,
          disableVision: runtimeConfig.disableVision,
          gpuMemoryMode: runtimeGpuMemoryMode,
          gpuLayers:
            runtimeConfig.gpuLayers != null &&
            runtimeConfig.gpuLayers !== GPU_LAYERS_AUTO
              ? runtimeConfig.gpuLayers
              : null,
          nCpuMoe: runtimeConfig.nCpuMoe ?? null,
          selectedGpuIds: runtimeConfig.selectedGpuIds ?? null,
          tensorSplit: target.isGguf ? (runtimeConfig.tensorSplit ?? null) : null,
          llamaExtraArgs: runtimeConfig.llamaExtraArgs ?? null,
        }
      : null;
  const estimateGpuDevices = gpuSelectionContext.indexKind
    ? gpuSelectionContext.devices ?? []
    : [];
  const memoryEstimate = useMemoryEstimate(memoryEstimateRequest, {
    gpuDevices: target.isGguf ? estimateGpuDevices : undefined,
  });
  // The header probe gates the request; hold the row's place while it runs.
  const estimateAwaitingProbe =
    memoryEstimateRequest == null &&
    contextFetchKey != null &&
    stagedDims == null &&
    !isDiffusion &&
    !stagedDimsLastInconclusive(contextFetchKey);
  // The loaded model's reason answers only the request it was given.
  const mlxOffloadNote = (
    value: MlxOffload | undefined,
    loadedRequested: MlxOffload,
    reason: string | null,
  ): string | null =>
    isActiveModel && reason && (value ?? null) === (loadedRequested ?? null)
      ? reason
      : null;
  const mlxOffloadNotes = {
    ple: mlxOffloadNote(config.mlxPleOffload, loadedMlxPleOffloadRequested, mlxPleOffloadReason),
    experts: mlxOffloadNote(
      config.mlxExpertOffload,
      loadedMlxExpertOffloadRequested,
      mlxExpertOffloadReason,
    ),
  };
  const mlxOffloadDecidedNow = mlxOffloadDecided(memoryEstimate);
  const mlxFittedWindow = targetIsMlx
    ? servedWindow(memoryEstimate.estimate?.contextFitted)
    : null;
  const mlxServedWindow = resolveMlxServedWindow(
    targetIsMlx && isActiveModel ? servedWindow(loadedContextLength) : null,
    mlxFittedWindow,
    mlxProspectiveWindow,
  );
  // Auto is sized to free RAM at load time, so only a resident model knows its window.
  const npuServedWindow =
    targetIsNpu && isActiveModel ? servedWindow(loadedContextLength) : null;
  const maxSeqLengthValue =
    servedWindow(savedContextPin(config)) ??
    mlxServedWindow ??
    npuServedWindow ??
    clampMaxSeqLength(DEFAULT_MAX_SEQ_LENGTH, nativeMaxSeqLength);
  const maxSeqLengthMax = Math.min(
    MAX_SEQ_LENGTH_MAX,
    Math.max(nativeMaxSeqLength, maxSeqLengthValue),
  );
  // activeLoadedContext is GGUF-only; an MLX resident reports its served window here.
  const residentContext = servedWindow(
    targetIsMlx && isActiveModel ? loadedContextLength : activeLoadedContext,
  );
  const residentEstimateRequest = resolveResidentEstimateRequest(
    isActiveModel ? memoryEstimateRequest : null,
    residentEstimateSettings,
    residentContext,
    targetIsMlx && !residentModelLoading
      ? {
          loadIn4bit: localMlxCheckpoint
            ? loadedConfig?.mlxPreserveDtype ? false : loadedConfig?.loadIn4bit
            : undefined,
          kvQuant: loadedMlxKvQuantRequested ?? null,
          pleOffload: loadedMlxPleOffload,
          expertOffload: loadedMlxExpertOffload,
        }
      : undefined,
  );
  const residentEstimate = useMemoryEstimate(residentEstimateRequest, {
    refreshMemory: true,
  });
  const reclaimableEstimate =
    residentEstimateRequest &&
    residentEstimate.estimate?.available &&
    !residentEstimate.loading &&
    !residentEstimate.stale
      ? residentEstimate.estimate
      : null;
  const reclaimableCredit = resolveReclaimableMemoryCredit(
    reclaimableEstimate,
    { ids: loadedGpuIds, indexKind: loadedGpuIndexKind },
    {
      ids: runtimeConfig.selectedGpuIds ?? null,
      indexKind: runtimeConfig.selectedGpuIndexKind ?? null,
    },
    {
      cpuFallback: loadedCpuFallback,
      devices: gpuDevices,
      gpuPlacementKnown:
        residentEstimateRequest?.gpuMemoryMode === "manual" &&
        residentEstimateRequest.gpuLayers != null &&
        residentEstimateRequest.gpuLayers >= 0 &&
        !loadedLlamaExtraArgs?.length,
      appleUnifiedMemory: isAppleUnifiedMemory,
    },
  );
  const [memoryBreakdownOpen, setMemoryBreakdownOpen] = useState(false);
  const inferenceGpu = useInferenceGpuInfo();
  // A pin can only use the cards it names, so judge the fit against those.
  const pinnedGpuIds = runtimeConfig.selectedGpuIds;
  // Per-device unified_memory, `.every()`: one discrete device means real VRAM beside RAM.
  // `[].every()` is true, so the empty set is excluded; use-gpu-info.ts uses `.some()` on purpose.
  const hasUnifiedMemory = useMemo(() => {
    if (isAppleUnifiedMemory) return true;
    const governing =
      pinnedGpuIds && pinnedGpuIds.length > 0
        ? gpuDevices.filter((device) => pinnedGpuIds.includes(device.index))
        : gpuDevices;
    if (governing.length === 0) return false;
    return governing.every((device) => device.unifiedMemory === true);
  }, [gpuDevices, pinnedGpuIds, isAppleUnifiedMemory]);
  // The budget slider caps per-GPU use; seeded with VRAM_FRACTION_DEFAULT, which loads apply
  // until the async read lands (or on an older backend).
  const [memoryVramBudgetFraction, setMemoryVramBudgetFraction] =
    useState(DEFAULT_VRAM_FRACTION);
  useEffect(() => {
    let cancelled = false;
    loadVramBudgetSettings().then((loaded) => {
      if (!cancelled && loaded) {
        setMemoryVramBudgetFraction(loaded.fraction);
      }
    });
    const unsubscribe = subscribeVramBudgetSettings((next) => {
      setMemoryVramBudgetFraction(next.fraction);
    });
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, []);
  // Fixed Manual placement launches verbatim (--fit off), so the VRAM budget does not apply.
  const memoryBudgetGovernsLaunch =
    runtimeGpuMemoryMode !== "manual" ||
    (runtimeConfig.gpuLayers ?? GPU_LAYERS_AUTO) < 0;
  const memoryEffectiveBudgetFraction = memoryBudgetGovernsLaunch
    ? memoryVramBudgetFraction
    : 1;
  // _HOST_RAM_HEADROOM_MIB: the 2 GiB the loader keeps for the rest of the system.
  const memoryUsableSystemRamGb = Math.max(
    0,
    (inferenceGpu.systemRamAvailableHostGb || 0) - 2,
  );
  const memorySystemRamReserveDeficitGb = Math.max(
    0,
    2 - (inferenceGpu.systemRamAvailableHostGb || 0),
  );
  // The rule lives in gpu-vram.ts so tests exercise it directly.
  const {
    gb: memoryFreeGpuCapacityGb,
    known: memoryFreeGpuCapacityKnown,
    reserveDeficitGb: memoryFreeGpuReserveDeficitGb,
  } = useMemo(
    () =>
      resolveFreeGpuCapacityGb({
        devices: gpuDevices,
        pinnedGpuIds,
        budgetFraction: memoryEffectiveBudgetFraction,
        unifiedMemory: hasUnifiedMemory,
        unifiedPoolReportedAsGpuMemory: isAppleUnifiedMemory,
        usableSystemRamGb: memoryUsableSystemRamGb,
        systemRamReserveDeficitGb: memorySystemRamReserveDeficitGb,
        systemRamAvailableKnown: inferenceGpu.systemRamAvailableKnown,
        loadedGpuIds,
        loadedGpuIndexKind,
      }),
    [
      gpuDevices,
      pinnedGpuIds,
      memoryEffectiveBudgetFraction,
      hasUnifiedMemory,
      isAppleUnifiedMemory,
      memoryUsableSystemRamGb,
      memorySystemRamReserveDeficitGb,
      inferenceGpu.systemRamAvailableKnown,
      loadedGpuIds,
      loadedGpuIndexKind,
    ],
  );
  const {
    gpuCapacityGb: memoryGpuCapacityGb,
    totalCapacityGb: memoryTotalCapacityGb,
    singleMemoryPool,
  } = resolveMemoryCapacityGb({
      gpuBudgetFraction: memoryEffectiveBudgetFraction,
      pinnedDevices:
        pinnedGpuIds && pinnedGpuIds.length > 0
          ? gpuDevices.filter((device) => pinnedGpuIds.includes(device.index))
          : [],
      hostDevices: gpuDevices,
      hostGpuTotalGb: inferenceGpu.memoryTotalGb,
      hostDedicatedGpuTotalGb: inferenceGpu.dedicatedMemoryTotalGb,
      hostSharesSystemRam: inferenceGpu.sharedMemory,
      systemRamTotalGb: inferenceGpu.systemRamTotalGb,
      // General signal: ROCm APUs share one pool like Apple, so appleSilicon would double count.
      unifiedMemory: hasUnifiedMemory,
      // A ROCm APU's memory_total_gb is a BIOS window onto RAM, not the pool size.
      unifiedPoolReportedAsGpuMemory: isAppleUnifiedMemory,
    });

  const storedRecord = useStoredPerModelConfig(configId, target.ggufVariant);
  const matchesStored =
    storedRecord.remembered &&
    perModelConfigsEqual(
      normalizePerModelConfig(storedSpeculativeAuto(runtimeConfig, targetIsMlx)),
      storedRecord.config,
    );
  // Name NPU sets after the picker's name; before the NPU list arrives, the bare id it falls back to.
  const modelName =
    npuName ?? (targetIsNpu ? configId.replace(/^lemonade:/, "") : modelDisplayName(configId));
  const savedSets = useSavedRunSettings(configId);
  const persistedSet = useSelectedRunSettings(configId, target.ggufVariant);
  // undefined: follow what is stored. Shared, or the other editor saves this set's values elsewhere.
  const pickedSet = draftSnapshot?.pickedSet;
  const setPickedSet = useCallback(
    (next: string | null | undefined) => setModelConfigDraftPickedSet(draftKey, next),
    [draftKey],
  );
  const [naming, setNaming] = useState<RunSettingsNaming | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);
  // Until the NPU list arrives an NPU model has no name but its id, and an adopted set keeps its first name.
  const npuNamePending = targetIsNpu && !npuCatalogListed;
  useEffect(() => {
    if (storedRecord.remembered && persistedSet === undefined && !npuNamePending) {
      adoptRememberedRunSettings(configId, target.ggufVariant, storedRecord.config, modelName);
    }
  }, [storedRecord, persistedSet, configId, target.ggufVariant, modelName, npuNamePending]);
  const forSetStore = (next: PerModelConfig) =>
    normalizePerModelConfig(storedSpeculativeAuto(next, targetIsMlx));
  const persistedEntry =
    typeof persistedSet === "string" ? findSavedRunSettings(savedSets, persistedSet) : null;
  // Its record is gone, so the set no longer loads and Save would write defaults over it.
  const selectionStale =
    persistedEntry !== null &&
    !extraArgsHydrating &&
    !storedRecord.remembered &&
    !savedRemember &&
    !isDefaultConfig(forSetStore(persistedEntry.config));
  useEffect(() => {
    if (selectionStale) {
      setSelectedRunSettings(configId, target.ggufVariant, null);
      setPinnedRunSettings(configId, target.ggufVariant, null);
    }
  }, [selectionStale, configId, target.ggufVariant]);
  const pinnedName = usePinnedRunSettings(configId, target.ggufVariant);
  const pinnedEntry =
    pinnedName === null ? null : findSavedRunSettings(savedSets, pinnedName);
  const pinnedSet = pinnedEntry?.name ?? null;
  // The runtime resolves auto fields, so match what the one-time load sent, not only saved sets.
  const loadedOnceNamed = (loaded: PerModelConfig): string | null | undefined => {
    const noted = getRunSettingsLoadedOnce(configId, target.ggufVariant);
    if (!noted || !perModelConfigsEqual(forSetStore(loaded), forSetStore(noted.sent))) {
      return undefined;
    }
    return noted.name === null || findSavedRunSettings(savedSets, noted.name)
      ? noted.name
      : undefined;
  };
  const inferOnce =
    pinnedEntry !== null && pickedSet === undefined && loadedConfig != null && atBaseline;
  // Record first, null (Default) included: a set holding the pin's values still names itself.
  const notedOnce = inferOnce ? loadedOnceNamed(loadedConfig) : undefined;
  const loadedOnce =
    notedOnce !== undefined
      ? notedOnce
      : inferOnce &&
          !perModelConfigsEqual(forSetStore(loadedConfig), forSetStore(pinnedEntry.config))
        ? (savedSets.find((entry) =>
            perModelConfigsEqual(forSetStore(loadedConfig), forSetStore(entry.config)),
          )?.name ?? (isDefaultConfig(forSetStore(loadedConfig)) ? null : undefined))
        : undefined;
  // Held past the first edit, else Save writes into the pinned set. A new load drops it.
  useEffect(() => {
    if (loadedOnce !== undefined) setPickedSet(loadedOnce);
  }, [loadedOnce, setPickedSet]);
  const wantedSet =
    pickedSet !== undefined
      ? pickedSet
      : loadedOnce !== undefined
        ? loadedOnce
        : selectionStale
          ? null
          : (persistedSet ?? null);
  const selectedEntry =
    wantedSet === null ? null : findSavedRunSettings(savedSets, wantedSet);
  const selectedSet = selectedEntry?.name ?? null;
  const loadsOnce = pinnedSet !== null && selectedSet !== pinnedSet;
  const setUnsaved =
    selectedEntry !== null &&
    (!perModelConfigsEqual(forSetStore(runtimeConfig), forSetStore(selectedEntry.config)) ||
      (!loadsOnce &&
        ((persistedSet ?? null) !== selectedSet || (!matchesStored && !atDefault))));
  // Arguments a load would refuse, or not read yet: saving them would store what cannot load.
  const extraArgsBlocked =
    (!extraArgsLoadable && !sharedExtraArgsCleared) ||
    sharedExtraArgsRefused ||
    extraArgsHydrating;
  // Editing Default turns it into a new set, saved under this name on Save or Load.
  const customName =
    selectedSet === null && !atDefault ? newRunSettingsName(savedSets, modelName) : null;
  const canSave = naming
    ? normalizeSavedRunSettingsName(naming.name) !== ""
    : selectedSet === null
      ? !atDefault || (savedRemember && !loadsOnce)
      : setUnsaved;
  const pickEdited = selectedSet === null ? !atDefault : setUnsaved;
  // Always mounted: a status appearing on save would move Load.
  const saveStatus = naming
    ? ""
    : loadsOnce && !pickEdited
      ? `Loads once. Next loads use ${pinnedSet}.`
      : selectedSet === null
        ? !atDefault
          ? "Unsaved changes"
          : savedRemember
            ? "Saved settings will be forgotten"
            : "Using the default settings"
        : setUnsaved
          ? "Unsaved changes"
          : pinnedSet !== null
            ? "Loads every time"
            : "Saved for this model";
  const primaryActionLabel = isActiveModel ? "Reload model" : "Load model";

  const [engineReady, setEngineReady] = useState(true);
  const commitDraft = () => {
    // Numeric drafts flush on blur after this closure captured them, so commit imperatively.
    const committedContext = target.isGguf
      ? contextInputRef.current?.commit()
      : undefined;
    const committedMaxSeqLength = target.isGguf
      ? undefined
      : maxSeqLengthInputRef.current?.commit();
    const committedGpuLayers = target.isGguf
      ? gpuLayersInputRef.current?.commit()
      : undefined;
    const committedMoeLayers = target.isGguf
      ? moeLayersInputRef.current?.commit()
      : undefined;

    const pendingPatch: Partial<PerModelConfig> = {};
    if (committedContext != null) {
      pendingPatch.customContextLength = committedContext;
    }
    if (committedMaxSeqLength != null) {
      Object.assign(
        pendingPatch,
        contextPinPatch(committedMaxSeqLength, pinsContextLength, config.npuPrefillChunkLen),
      );
    }
    if (committedGpuLayers != null) {
      pendingPatch.gpuLayers = committedGpuLayers;
    }
    if (committedMoeLayers != null) {
      pendingPatch.nCpuMoe = committedMoeLayers;
    }
    if (committedGpuLayers === 0) {
      // Typed after the MoE input in the same click: 0 layers still zeroes the hidden count.
      pendingPatch.nCpuMoe = 0;
    }
    const hasPending =
      committedContext != null ||
      committedMaxSeqLength != null ||
      committedGpuLayers != null ||
      committedMoeLayers != null;

    // The peer's focused input commits into the shared draft during this click.
    const liveDraftConfig = readModelConfigDraft(draftKey)?.config;
    const baseConfig = liveDraftConfig
      ? reconcileConfigGpuSelection(liveDraftConfig, resolvedIsDiffusion, gpuDevices)
      : config;
    const peerChanged = !perModelConfigsEqual(baseConfig, config);
    const committedConfig =
      hasPending || peerChanged ? { ...baseConfig, ...pendingPatch } : baseConfig;
    const effectiveConfig = resolvedIsDiffusion
      ? withoutUnsupportedDiffusionSettings(committedConfig, gpuIndexKind)
      : target.isGguf
        ? committedConfig
        : {
            ...committedConfig,
            reasoningBudget: -1,
            reasoningBudgetMessage: "",
          };
    // Recompute from effectiveConfig: the same-click GPU Layers draft was not yet committed.
    const effectiveFixedLayerPin = fixedLayerContextPin({
      isGguf: target.isGguf === true,
      gpuMemoryMode: effectiveConfig.gpuMemoryMode ?? gpuMemoryModeFallback,
      gpuLayers: effectiveConfig.gpuLayers,
      customContextLength: effectiveConfig.customContextLength,
      activeLoadedContext,
    });
    const effectiveRuntimeConfig = (hasPending || peerChanged)
      ? effectiveFixedLayerPin != null
        ? { ...effectiveConfig, customContextLength: effectiveFixedLayerPin }
        : effectiveConfig
      : runtimeConfig;
    const effectiveMaxSeqLengthValue =
      committedMaxSeqLength == null && !peerChanged
        ? maxSeqLengthValue
        : (normalizeMaxSeqLength(effectiveConfig.maxSeqLength) ??
          clampMaxSeqLength(DEFAULT_MAX_SEQ_LENGTH, nativeMaxSeqLength));
    return { effectiveConfig, effectiveRuntimeConfig, effectiveMaxSeqLengthValue };
  };

  const persistConfig = (next: PerModelConfig, keep = selectedSet !== null) => {
    // Judge what storage keeps: savePerModelConfig normalizes first, so the raw object over-reports.
    const normalized = normalizePerModelConfig(storedSpeculativeAuto(next, targetIsMlx));
    const evicted: { modelId: string; ggufVariant: string | null }[] = [];
    // Only remembered settings can be forgotten: a seeded or failed read must not delete unseen rows.
    const forgets = !keep && savedRemember;
    const saved = keep
      ? savePerModelConfig(configId, target.ggufVariant, normalized, evicted)
      : forgets
        ? deletePerModelConfig(configId, target.ggufVariant)
        : true;
    // Best-effort mirror for API loads, skipped if the localStorage write failed (they would
    // disagree); gated on auto-switch reach, not GGUF-ness, since the resolver skips materialized
    // Ollama links and native-path leases; a forget also clears local records for every other
    // spelling the server reports.
    if (
      saved &&
      (keep || forgets) &&
      (target.apiLoadable ?? target.isGguf) &&
      !nativePathToken
    ) {
      syncModelOverride(
        configId,
        target.ggufVariant,
        keep ? normalized : null,
        keep
          ? {
              resetReasoningBudget:
                baseline.reasoningBudget !== -1 &&
                normalized.reasoningBudget === -1,
              resetReasoningBudgetMessage:
                baseline.reasoningBudgetMessage !== "" &&
                normalized.reasoningBudgetMessage === "",
            }
          : undefined,
      );
    }
    // Only once the write landed, or the next read replaces on-screen values with the old row.
    if (saved) {
      clearModelConfigDraftEdited(draftKey);
    }
    // Evicted models' server entries would keep applying; clear their mirrored fields.
    for (const dropped of evicted) {
      syncModelOverride(dropped.modelId, dropped.ggufVariant, null, {
        keepLaunchFlags: true,
      });
    }
    return { saved, defaultConfig: isDefaultConfig(normalized) };
  };

  const finishPersist = (
    defaultConfig: boolean,
    keep = selectedSet !== null,
    message?: string,
  ) => {
    const nextRemember = keep && !defaultConfig;
    setSavedRemember(nextRemember);
    setRemember(nextRemember);
    toast.success(
      message ??
        (nextRemember
          ? "Settings saved."
          : keep
            ? "Default settings kept."
            : "Settings forgotten."),
    );
  };

  const keepSelection = (into: string | null) => {
    setSelectedRunSettings(configId, target.ggufVariant, into);
    setPickedSet(undefined);
  };

  // Each quant loads from its own record and override, so the others sharing a set follow its saves
  // and deletes, or a Load there writes their stale values back over it.
  const syncOtherQuants = (quants: readonly string[], stored: PerModelConfig | null) => {
    const own = (target.ggufVariant ?? "").trim().toLowerCase();
    const mirrors = (target.apiLoadable ?? target.isGguf) && !nativePathToken;
    const evicted: { modelId: string; ggufVariant: string | null }[] = [];
    for (const quant of quants) {
      if (quant.toLowerCase() === own) {
        continue;
      }
      const variant = quant || null;
      const saved = stored
        ? savePerModelConfig(configId, variant, stored, evicted)
        : deletePerModelConfig(configId, variant);
      if (saved && mirrors) {
        syncModelOverride(configId, variant, stored);
      }
    }
    // As persistConfig: a model dropped to fit the budget must not keep applying from the server.
    for (const dropped of evicted) {
      syncModelOverride(dropped.modelId, dropped.ggufVariant, null, {
        keepLaunchFlags: true,
      });
    }
  };
  const saveSharedSet = (name: string, committed: PerModelConfig): boolean => {
    const stored = forSetStore(committed);
    if (!saveRunSettings(configId, name, stored)) {
      return false;
    }
    syncOtherQuants(quantsSelectingRunSettings(configId, name), stored);
    return true;
  };
  const saveSetError = (name: string) =>
    isRunSettingsLimitReached(configId, name)
      ? `This model already has ${SAVED_RUN_SETTINGS_PER_MODEL_MAX} saved settings. Delete one to save these.`
      : "Couldn't save these settings.";

  // From the committed config: a number blurred by this very click is not in customName yet.
  const committedCustomName = (committed: PerModelConfig) =>
    isDefaultConfig(forSetStore(committed)) ? null : newRunSettingsName(savedSets, modelName);

  /** Saves without loading; ``into`` null saves an edited Default as its custom set, else forgets. */
  const handleSave = (
    into: string | null = selectedSet,
    message?: string,
    pinned = pinnedSet,
  ): boolean => {
    if (sharedVariantUnresolved) {
      return false;
    }
    // As the Save button: the name box's Save and Enter must not persist before these settle.
    if (stagedMetadataPending || budgetSettling) {
      return false;
    }
    const { effectiveRuntimeConfig } = commitDraft();
    const target = into ?? committedCustomName(effectiveRuntimeConfig);
    const keep = target !== null;
    // Never a forget while pinned: the pinned set is what loads.
    if (!keep && pinned !== null) {
      return false;
    }
    if (keep && extraArgsBlocked) {
      toast.error("Fix the extra arguments before saving.");
      return false;
    }
    if (keep && !saveSharedSet(target, effectiveRuntimeConfig)) {
      toast.error(saveSetError(target));
      return false;
    }
    if (pinned !== null && target !== pinned) {
      setPickedSet(target);
      toast.success(message ?? `Saved "${target}".`);
      return true;
    }
    const { saved, defaultConfig } = persistConfig(effectiveRuntimeConfig, keep);
    if (!saved) {
      toast.error("Couldn't save settings for this model.");
      return false;
    }
    keepSelection(target);
    // The page stays mounted, so show the fixed-layer pin just saved (else it reads "Auto").
    // Not on a forget: that stored nothing, and pinning here would change the next load.
    // setConfig, not update: this mirrors what was just saved, so the draft must stay unedited.
    if (
      keep &&
      effectiveRuntimeConfig.customContextLength !== config.customContextLength
    ) {
      setConfig((current) => ({
        ...current,
        customContextLength: effectiveRuntimeConfig.customContextLength,
      }));
    }
    finishPersist(defaultConfig, keep, message ?? (keep ? `Saved "${target}".` : undefined));
    return true;
  };

  const applyToPanel = (next: PerModelConfig) => {
    // As Reset: an edit that drops the raw arguments text.
    handleSharedConfigEdit();
    markModelConfigDraftEdited(draftKey);
    clearExtraArgsEditForDraft(draftKey);
    const applied: PerModelConfig = {
      ...DEFAULT_PER_MODEL_CONFIG,
      ...next,
      // null, not absent: absent makes a reload inherit the running process's arguments.
      llamaExtraArgs: next.llamaExtraArgs ?? null,
    };
    setConfig(applied);
    // Stored tokens replace the text an objection was about; the collapsed check only ever tightens.
    setExtraArgsLoadable(true);
    return applied;
  };

  // The model loads with whatever was picked last: picking takes effect without a Save.
  const pickSet = (name: string | null, pinned = pinnedSet) => {
    // A load settling its budget already captured its config; a pick now would disagree with it.
    if (budgetSettling) {
      return;
    }
    setNaming(null);
    const entry = name === null ? null : findSavedRunSettings(savedSets, name);
    const next = entry?.config ?? DEFAULT_PER_MODEL_CONFIG;
    if (pinned !== null && entry?.name !== pinned) {
      applyToPanel(next);
      setPickedSet(entry?.name ?? null);
      return;
    }
    // What the panel shows, explicit argument clear included: an omitted field keeps the server's old flags.
    const { saved, defaultConfig } = persistConfig(applyToPanel(next), entry !== null);
    if (!saved) {
      setPickedSet(entry?.name ?? null);
      toast.error("Couldn't save settings for this model.");
      return;
    }
    keepSelection(entry?.name ?? null);
    setSavedRemember(entry !== null && !defaultConfig);
    setRemember(entry !== null && !defaultConfig);
  };

  const deleteSet = (name: string) => {
    const wasSelected = name === selectedSet;
    const otherQuants = quantsSelectingRunSettings(configId, name);
    if (!deleteSavedRunSettings(configId, name)) {
      toast.error("Couldn't delete these settings.");
      return;
    }
    syncOtherQuants(otherQuants, null);
    if (name === pinnedSet) {
      pickSet(wasSelected ? null : selectedSet, null);
    } else if (wasSelected) {
      pickSet(pinnedSet);
    }
    toast.success(`Deleted "${name}".`);
  };

  const setAlwaysLoad = (on: boolean) => {
    if (!on) {
      setPinnedRunSettings(configId, target.ggufVariant, null);
      return;
    }
    const name = selectedSet ?? customName;
    if (name === null || !setPinnedRunSettings(configId, target.ggufVariant, name)) {
      return;
    }
    const message = `"${name}" now loads every time.`;
    if (selectedSet === null || setUnsaved) {
      if (!handleSave(name, message, name)) {
        setPinnedRunSettings(configId, target.ggufVariant, pinnedSet);
      }
      return;
    }
    pickSet(selectedSet, selectedSet);
    toast.success(message);
  };

  // Renames the selected set; an edited Default not saved yet gets named before it is created.
  const editName =
    selectedSet !== null
      ? () => setNaming({ mode: "rename", name: selectedSet, target: selectedSet })
      : customName !== null
        ? () => setNaming({ mode: "new", name: customName })
        : null;

  const submitNaming = () => {
    if (!naming) {
      return;
    }
    const name = normalizeSavedRunSettingsName(naming.name);
    if (!name) {
      return;
    }
    if (naming.mode === "rename") {
      if (name !== naming.target && !renameSavedRunSettings(configId, naming.target, name)) {
        toast.error("Another saved setting already has that name.");
        return;
      }
      if (pickedSet === naming.target) {
        setPickedSet(name);
      }
      setNaming(null);
      return;
    }
    if (findSavedRunSettings(savedSets, name)) {
      toast.error("Another saved setting already has that name.");
      return;
    }
    if (handleSave(name)) {
      setNaming(null);
    }
  };

  const onSaveClick = () => {
    if (naming) {
      submitNaming();
    } else if (selectedSet !== null) {
      handleSave(selectedSet);
    } else {
      handleSave(customName);
    }
  };

  const handleRun = () => {
    if (sharedVariantUnresolved) {
      return;
    }
    if (pleTable) {
      return;
    }
    if (budgetSettling) {
      return;
    }
    const { effectiveRuntimeConfig, effectiveMaxSeqLengthValue } = commitDraft();
    // Load saves into the set too (an edited Default becomes one), so the two never drift apart.
    let loadSet = selectedSet ?? committedCustomName(effectiveRuntimeConfig);
    if (loadSet !== null && !saveSharedSet(loadSet, effectiveRuntimeConfig)) {
      toast.error(`${saveSetError(loadSet)} Loading with them anyway.`);
      // Never select a set that was not created.
      if (loadSet !== selectedSet) {
        loadSet = null;
      }
    }
    const onceOnly = pinnedSet !== null && loadSet !== pinnedSet;
    const { saved } = onceOnly
      ? { saved: true }
      : persistConfig(effectiveRuntimeConfig, loadSet !== null);
    if (onceOnly) {
      setPickedSet(loadSet);
    } else if (saved) {
      keepSelection(loadSet);
    }
    if (!saved) {
      toast.error("Couldn't save these settings, loading with them anyway.");
    }
    const effectiveLoadConfig =
      target.isGguf || pinsContextLength
        ? effectiveRuntimeConfig
        : { ...effectiveRuntimeConfig, maxSeqLength: effectiveMaxSeqLengthValue };
    // The budget row flushes on unmount, after onRun staged the load, so save it first. Locked
    // before the settle so no drag lands in between.
    // Recorded as the runtime resolves it: inherited speculative decoding takes the standing mode.
    const onceSent = {
      ...effectiveLoadConfig,
      speculativeType:
        normalizeSpeculativeType(effectiveLoadConfig.speculativeType) ??
        readPersistedSpeculativeType(),
    };
    noteRunSettingsLoadedOnce(
      configId,
      target.ggufVariant,
      onceOnly ? { name: loadSet, sent: onceSent } : null,
    );
    // The load strips arguments managed since they were saved, so record what it submits.
    const onceArgs = onceSent.llamaExtraArgs;
    if (onceOnly && target.isGguf && classifiedIsDiffusion !== true && onceArgs?.length) {
      void loadManagedLlamaFlags()
        .then((managed) => {
          const cleaned = sanitizeStoredExtraArgs(
            onceArgs,
            managed?.managed ?? new Set<string>(),
            {
              maxBytes: managed?.maxBytes,
              windowsCommandBudget: managed?.windowsCommandBudget,
            },
          );
          if (cleaned.length === onceArgs.length) return;
          noteRunSettingsLoadedOnce(configId, target.ggufVariant, {
            name: loadSet,
            sent: { ...onceSent, llamaExtraArgs: cleaned },
          });
        })
        .catch(() => undefined);
    }
    setVramBudgetLocked(true);
    const stagedBudget = settleVramBudgetSave();
    if (stagedBudget) {
      // Stays busy during the round trip, or a second click runs onRun twice.
      setBudgetSettling(true);
      // Caught, not voided: finally alone re-rejects as an unhandled rejection.
      void stagedBudget
        .catch((error: unknown) => {
            // Drop the retry, or the teardown flush would race this load's request.
          dropVramBudgetRetry();
          toast.error(
            error instanceof Error ? error.message : "Failed to save VRAM budget",
          );
        })
        .finally(() => {
          setVramBudgetLocked(false);
          setBudgetSettling(false);
          onRun(effectiveLoadConfig, classifiedIsDiffusion);
        });
      return;
    }
    setVramBudgetLocked(false);
    onRun(effectiveLoadConfig, classifiedIsDiffusion);
  };

  return (
    <div
      className="hint-on-hover flex flex-col"
      onChange={(event) => {
        if (isRunConfigEditorChange(event)) {
          handleSharedConfigEdit();
        }
      }}
    >
      {variant === "page" && showHeader && (
        // -ml-2.75: the button's 6px inset plus the glyph's ~5px, so the stroke aligns with the rows.
        // Siblings, not wrapped: a sticky row only sticks within its parent.
        <>
          <div
            data-config-eyebrow=""
            className={cn(
              "text-ui-10 font-semibold uppercase leading-none tracking-wider text-muted-foreground",
              // Over the title: the 28px button, less its -ml-2.75, plus the gap.
              onBack && "pl-6.75",
            )}
          >
            Run settings
          </div>
          <div
            data-config-header=""
            data-config-header-row=""
            className="mt-1.5 flex items-center gap-2.5 pb-5"
          >
            {onBack && (
              <button
                type="button"
                onClick={onBack}
                className="nav-icon-btn -my-1.5 -ml-2.75 shrink-0 text-nav-icon-idle hover:bg-panel-surface-hover hover:text-black dark:hover:text-white"
                aria-label="Back to model list"
              >
                <HugeiconsIcon
                  icon={ChevronLeftStandardIcon}
                  className="size-4"
                  strokeWidth={1.75}
                />
              </button>
            )}
            {!npuName && target.nameTag ? (
              <div data-config-title="" className="flex min-w-0 flex-1 items-baseline gap-1.5 text-ui-14 font-semibold leading-tight text-foreground">
                <span className="truncate">{target.nameTag.name}</span>
                <span className="max-w-[45%] shrink-0 truncate font-normal text-muted-foreground">
                  {target.nameTag.tag}
                </span>
              </div>
            ) : (
              <div data-config-title="" className="min-w-0 flex-1 truncate text-ui-14 font-semibold leading-tight text-foreground">
                {npuName ?? target.displayName}
              </div>
            )}
          </div>
        </>
      )}

      <SharedRunConfigReview
        target={target}
        imported={importedConfig}
        draftConfig={configState}
        currentConfig={config}
        remember={remember}
        hasSavedSettings={savedRemember}
      />
      <div data-pinned-footer-above={variant === "page" || undefined} className="space-y-5">
        {/* LoRA adapters keep the precision they were trained in, so they get no switch. */}
        {!target.isGguf &&
          (!targetIsMlx || localMlxCheckpoint) &&
          !targetIsNpu &&
          !classifiedIsDiffusion &&
          !target.meta.isLora &&
          !target.meta.audioType &&
          (config.engine ?? "auto") === "auto" && (
          <div className={ROW_CLASS}>
            <div className="flex min-w-0 items-center gap-1.5">
              <span className={LABEL_CLASS}>{weightPrecisionLabel}</span>
              <InfoHint>
                {localMlxCheckpoint
                  ? "Load dense FP16 or BF16 weights at their saved precision. This can use more memory than the default 4-bit load."
                  : "Quantizes the model to 4 bits as it loads, using about a quarter of the memory. Turn it off to run the model in 16-bit, the same precision as a 16-bit LoRA or full fine-tune."}
              </InfoHint>
            </div>
            <Switch
              className="shrink-0"
              aria-label={weightPrecisionLabel}
              checked={localMlxCheckpoint ? config.mlxPreserveDtype === true : config.loadIn4bit !== false}
              onCheckedChange={(checked) =>
                update(localMlxCheckpoint ? { mlxPreserveDtype: checked } : { loadIn4bit: checked })
              }
            />
          </div>
        )}
        {audioRuntimeGguf ? (
          <p className="text-ui-12 leading-snug text-muted-foreground">
            This model runs on the audio runtime, so llama.cpp settings do not
            apply. Its generation options are under Advanced on the Audio page
            once it is loaded.
          </p>
        ) : null}
        {!onManagedEngine && (memoryEstimateRequest != null || estimateAwaitingProbe) && !audioRuntimeGguf && (
          <MemoryEstimateRow
            estimate={memoryEstimate.estimate}
            loading={memoryEstimate.loading || estimateAwaitingProbe}
            stale={memoryEstimate.stale}
            gpuDevices={estimateGpuDevices}
            residentGpuIds={residentPlacementGpuIds({
              isActiveModel,
              loadedCpuFallback,
              loadedGpuLayers,
              loadedGpuIds,
              loadedGpuIndexKind,
              loadedSplitRatio,
              gpuIndexKind,
            })}
            placementMode={
              target.isGguf && (pinnedGpuIds ?? gpuSelectionContext.ids ?? []).length > 1
                ? memoryBudgetGovernsLaunch ? "auto" : "manual"
                : undefined
            }
            gpuCapacityGb={memoryGpuCapacityGb}
            totalCapacityGb={memoryTotalCapacityGb}
            systemRamCapacityGb={inferenceGpu.systemRamTotalGb}
            freeGpuCapacityGb={memoryFreeGpuCapacityGb}
            freeGpuCapacityKnown={memoryFreeGpuCapacityKnown}
            freeGpuReserveDeficitGb={memoryFreeGpuReserveDeficitGb}
            usableSystemRamGb={memoryUsableSystemRamGb}
            usableSystemRamKnown={inferenceGpu.systemRamAvailableKnown}
            systemRamReserveDeficitGb={memorySystemRamReserveDeficitGb}
            isUnifiedMemory={isAppleUnifiedMemory}
            singleMemoryPool={singleMemoryPool}
            reclaimableTotalBytes={reclaimableCredit.totalBytes}
            reclaimableGpuBytes={reclaimableCredit.gpuBytes}
            expanded={memoryBreakdownOpen}
            onExpandedChange={setMemoryBreakdownOpen}
            loaded={isActiveModel && target.isGguf === true}
          />
        )}
        {target.isGguf && !audioRuntimeGguf && (
          <>
            <GgufContextLengthSetting
              value={contextIsAuto ? 0 : contextValue}
              // Only a loaded model's fitted context is known; before a load Auto has no number yet
              // (the backend fits it at load time), so the editor stays "Auto" instead of a guess.
              autoValue={
                activeLoadedContext != null
                  ? Math.min(Math.max(activeLoadedContext, minContext), maxContext)
                  : null
              }
              min={minContext}
              max={maxContext}
              nativeContextLength={nativeContextLength}
              activeLoadedContext={autoQuote.loaded}
              refitsLoadedContext={autoQuote.refits}
              inputRef={contextInputRef}
              onChange={(v) => update({ customContextLength: v === 0 ? null : v })}
              stacked={variant === "sidebar"}
              renderWarning={(v) =>
                resolvedIsDiffusion ? (
                  <DiffusionContextNote
                    value={v}
                    requested={loadedConfig?.customContextLength ?? null}
                    loadedContext={activeLoadedContext}
                  />
                ) : isActiveModel &&
                loadedMaxContextLength != null &&
                v > loadedMaxContextLength && (
                  <p className="text-ui-11 text-amber-500">
                    {isAppleUnifiedMemory ? (
                      <>
                        Above Unsloth&apos;s free-memory estimate (
                        {loadedMaxContextLength.toLocaleString()} tokens). It
                        may still load, but macOS may have to compress or swap
                        other apps and generation may slow down.
                      </>
                    ) : (
                      <>
                        Exceeds estimated VRAM capacity (
                        {loadedMaxContextLength.toLocaleString()} tokens). The
                        model may use system RAM.
                      </>
                    )}
                  </p>
                )
              }
            />

            {/* --lora is owner-only; a LoRA run already gets its own adapter from Studio, so a second copy would apply twice. */}
            {isAccountOwner && !target.meta.isLora && !resolvedIsDiffusion && !onManagedEngine && (
              <LoraAdapterRow config={config} update={update} />
            )}

            <AdvancedSettingsToggle
              checked={advancedExpanded}
              onCheckedChange={toggleAdvanced}
            />

            {showAdvanced && modelLocationPath && (
              <ModelLocationRow path={modelLocationPath} />
            )}
            {showAdvanced && (
              <GgufAdvancedSettings
                config={config}
                update={update}
                showDraftTokens={showDraftTokens}
                showSpecDraftCacheDtype={showSpecDraftCacheDtype}
                speculativeFallback={speculativeFallback}
                onEditTemplate={() => setTemplateOpen(true)}
                layerCount={stagedDims?.layerCount ?? null}
                moeLayerCount={stagedDims?.moeLayerCount ?? null}
                isDiffusion={resolvedIsDiffusion}
                gpuDevices={gpuDevices}
                gpuLayersInputRef={gpuLayersInputRef}
                moeLayersInputRef={moeLayersInputRef}
                draftKey={draftKey}
                onExtraArgsLoadableChange={setExtraArgsLoadable}
                focusParallelSlots={focusField === "parallelSlots"}
                served={
                  isActiveModel
                    ? {
                        kvCacheDtype:
                          loadedConfig?.kvCacheDtype == null ? effectiveKv : null,
                        parallelSlots:
                          loadedConfig?.nParallel == null ? loadedParallelSlots : null,
                        nBatch: loadedConfig?.nBatch == null ? loadedEffectiveNBatch : null,
                        nUbatch:
                          loadedConfig?.nUbatch == null ? loadedEffectiveNUbatch : null,
                      }
                    : null
                }
                engramSource={
                  target.ggufVariant
                    ? { repoId: configId, ggufVariant: target.ggufVariant, hfToken: hfToken || null }
                    : null
                }
              />
            )}
          </>
        )}
        {!target.isGguf && (
          <>
            <MaxSeqLengthSetting
              value={maxSeqLengthValue}
              max={maxSeqLengthMax}
              inputMax={targetIsNpu ? maxSeqLengthMax : MAX_SEQ_LENGTH_MAX}
              inputRef={maxSeqLengthInputRef}
              isMlx={pinsContextLength}
              pinned={savedContextPin(config) != null}
              fittedToMemory={
                savedContextPin(config) == null && mlxFittedWindow != null
              }
              windowUnknown={
                savedContextPin(config) == null &&
                mlxServedWindow == null &&
                npuServedWindow == null
              }
              unknownLabel={targetIsNpu ? "Auto" : undefined}
              hint={
                targetIsNpu
                  ? "Context the NPU loads the model with. Auto fits it to the RAM free at load time, up to 65,536 tokens or the model's limit."
                  : undefined
              }
              onChange={(value) =>
                update(contextPinPatch(value, pinsContextLength, config.npuPrefillChunkLen))
              }
            />
            {targetIsNpu &&
              isActiveModel &&
              npuContextFit != null &&
              maxSeqLengthValue > npuContextFit && (
                <p className="text-ui-11 text-amber-500">
                  This window exceeds the free-memory estimate at load time
                  ({npuContextFit.toLocaleString()} tokens).
                </p>
              )}
            <AdvancedSettingsToggle
              checked={showAdvanced}
              onCheckedChange={toggleAdvanced}
            />
            {showAdvanced &&
              (targetIsNpu && npuCatalogOnnx ? (
                <p className="text-ui-12 text-muted-foreground">
                  AMD&apos;s ONNX Runtime GenAI runs this model. It has no
                  advanced settings here.
                </p>
              ) : targetIsNpu ? (
                <NpuAdvancedSettings
                  config={config}
                  update={update}
                  contextLength={maxSeqLengthValue}
                  showImagePreResize={target.meta.isVision === true || npuCatalogVision}
                />
              ) : (
                <>
                  {modelLocationPath && (
                    <ModelLocationRow path={modelLocationPath} />
                  )}
                  <MlxAdvancedSettings
                    config={config}
                    update={update}
                    outcome={mlxKvQuantOutcome}
                    servedByMlx={servedByMlx}
                    int8PrefillAvailable={int8PrefillAvailable}
                    onInt8PrefillChange={(checked) =>
                      checked
                        ? setInt8PrefillConfirmOpen(true)
                        : update({ mlxInt8Prefill: false })
                    }
                    anePrefillAvailable={anePrefillAvailable}
                    onAnePrefillChange={(checked) =>
                      checked
                        ? setAnePrefillConfirmOpen(true)
                        : update({ mlxAnePrefill: false })
                    }
                    fastVerifyAvailable={fastVerifyAvailable}
                    onFastVerifyChange={(checked) =>
                      checked
                        ? setFastVerifyConfirmOpen(true)
                        : update({ mlxFastVerify: false })
                    }
                    offloadable={memoryEstimate.estimate?.mlxOffloadable ?? []}
                    offloadDecided={mlxOffloadDecidedNow}
                    offloadNotes={mlxOffloadNotes}
                    speculativeFallback={speculativeFallback}
                    modelPath={target.id}
                    onEditTemplate={() => setTemplateOpen(true)}
                    templateOutcome={chatTemplateOutcome}
                  />
                </>
              ))}
          </>
        )}
        {!targetIsMlx && !targetIsNpu && !classifiedIsDiffusion && !target.meta.isLora && !target.meta.audioType && (
          <InferenceEnginePicker expanded={advancedExpanded} isGguf={target.isGguf} parallelism={config.engineParallelism ?? "tensor"} onParallelismChange={engineParallelism => update({ engineParallelism })} precision={config.enginePrecision ?? "auto"} onPrecisionChange={enginePrecision => update({ enginePrecision })} kvCacheDtype={config.engineKvCacheDtype ?? "auto"} onKvCacheDtypeChange={engineKvCacheDtype => update({ engineKvCacheDtype })} gpuMemoryUtilization={config.engineGpuMemoryUtilization ?? null} onGpuMemoryUtilizationChange={engineGpuMemoryUtilization => update({ engineGpuMemoryUtilization })} seed={config.engineSeed ?? null} onSeedChange={engineSeed => update({ engineSeed })} value={engineForModel(config.engine, target.isGguf)} onChange={engine => update({ engine })} onReadyChange={setEngineReady} onUse={handleRun} gpuIds={config.selectedGpuIds} onGpuChange={(ids, indexKind) => update({ selectedGpuIds: ids, selectedGpuIndexKind: indexKind ?? "physical" })} />
        )}
      </div>

      {/* Stacked in both variants: a row that wraps on demand reflows when the same click that
          commits a draft mounts Save settings, moving Load out from under the cursor. */}
      <div
        data-pinned-footer={variant === "page" || undefined}
        className={cn(
          "mt-5",
          // Sticky offsets start inside the scroller's 18px padding: -bottom-4.5 reaches the panel edge,
          // and the negative margins cover that padding with the panel's fill.
          variant === "page" &&
            "sticky -bottom-4.5 z-10 -mb-4.5 -ml-[var(--run-settings-pad-l,calc(var(--spacing)*7))] -mr-[var(--run-settings-pad-r,calc(var(--spacing)*5+min(var(--overlay-scrollbar-gutter,0px),var(--spacing)*2)))] bg-popover pb-4.5 pl-[var(--run-settings-pad-l,calc(var(--spacing)*7))] pr-[var(--run-settings-pad-r,calc(var(--spacing)*5+min(var(--overlay-scrollbar-gutter,0px),var(--spacing)*2)))] dark:bg-sidebar",
        )}
      >
      {/* pt-4.25 plus the 1px rule: 18px above the picker, as below the buttons. */}
      <div className="flex flex-col gap-3.5 border-t border-border pt-4.25">
        <RunSettingsPicker
          modelName={modelName}
          sets={savedSets}
          selected={selectedSet}
          pinned={pinnedSet}
          customName={naming ? null : customName}
          onEditName={editName}
          compact={variant === "sidebar"}
          naming={naming}
          // Until the server copy is read: a pick before then could not forget a row it has not seen.
          disabled={sharedVariantUnresolved || extraArgsHydrating || budgetSettling}
          onPick={(name) => pickSet(name)}
          onNamingChange={setNaming}
          onNamingSubmit={submitNaming}
          onDelete={setPendingDelete}
        />
        {/* Always rendered so a status change never moves the buttons; the sidebar's name box already does. */}
        <div
          className={cn(
            "-mt-1.5 -mb-0.5 flex min-h-[calc(1.375em+0.25rem)] min-w-0 items-center gap-2",
            // The sidebar's name box takes this row; the page keeps it, its checkbox disabled meanwhile.
            naming && variant === "sidebar" && "hidden",
          )}
        >
          <Checkbox
            id={alwaysLoadId}
            className="size-[calc(13px*var(--ui-space-scale,1))] rounded-full border-[color-mix(in_oklab,var(--foreground)_calc(30%*var(--contrast-edge-gain,1)),transparent)] disabled:opacity-70"
            aria-label="Always load with these settings"
            aria-describedby={saveStatusId}
            checked={selectedSet !== null && selectedSet === pinnedSet}
            disabled={
              naming !== null ||
              (selectedSet === null && customName === null) ||
              sharedVariantUnresolved ||
              extraArgsHydrating ||
              budgetSettling
            }
            onCheckedChange={(checked) => setAlwaysLoad(checked === true)}
          />
          <label
            htmlFor={alwaysLoadId}
            title={
              selectedSet === null && customName === null
                ? "Change a setting or pick a saved one to always load it"
                : "Every load of this model uses these settings, even after you load it once with others"
            }
            className="shrink-0 cursor-pointer select-none text-ui-12 text-foreground/80 peer-disabled:cursor-default peer-disabled:opacity-70"
          >
            {variant === "sidebar" ? "Always load" : "Always load with these settings"}
          </label>
          <p
            id={saveStatusId}
            aria-live="polite"
            data-state={saveStatus === "Unsaved changes" ? "dirty" : undefined}
            className="ml-auto min-w-0 truncate text-ui-11 leading-snug text-muted-foreground data-[state=dirty]:text-amber-600 dark:data-[state=dirty]:text-amber-400"
            title={saveStatus || undefined}
          >
            {saveStatus}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {!pleTable && (
            <Button
              variant="dark"
              type="button"
              size="sm"
              className="bg-control-accent text-control-accent-foreground hover:bg-control-accent/85"
              disabled={
                sharedVariantUnresolved ||
                ((config.engine ?? "auto") !== "auto" && !engineReady) ||
                stagedMetadataPending ||
                budgetSettling ||
                (!extraArgsLoadable && !sharedExtraArgsCleared) ||
                sharedExtraArgsRefused ||
                extraArgsHydrating ||
                (isActiveModel && atBaseline && !budgetReloadRequired)
              }
              onClick={handleRun}
            >
              {primaryActionLabel}
            </Button>
          )}
          {/* Saves without loading; an edited Default becomes its custom setting. */}
          <Button
            type="button"
            variant="outline"
            size="sm"
            // Same gates as Load: an unclassified model or an in-flight budget PUT would persist
            // settings the load path strips or has already captured.
            disabled={
              sharedVariantUnresolved ||
              !canSave ||
              stagedMetadataPending ||
              budgetSettling ||
              ((selectedSet !== null || customName !== null) && extraArgsBlocked)
            }
            onClick={onSaveClick}
          >
            Save
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={
              (pinnedSet !== null
                ? selectedSet === pinnedSet && !setUnsaved
                : atDefault && selectedSet === null) ||
              extraArgsHydrating ||
              budgetSettling
            }
            onClick={() => pickSet(pinnedSet)}
          >
            Reset all
          </Button>
          {target.isGguf && (
            <SharedRunConfigControls
              className="text-muted-foreground"
              target={target}
              config={config}
              ready={!extraArgsHydrating}
              canImport={variant !== "sidebar"}
              isDiffusion={resolvedIsDiffusion}
              disabled={
                sharedExtraArgsRefused ||
                (!extraArgsLoadable && !sharedExtraArgsCleared)
              }
              onImport={handleSharedConfigImport}
            />
          )}
        </div>
      </div>
      </div>

      <ChatTemplateEditorDialog
        open={templateOpen}
        onOpenChange={setTemplateOpen}
        value={config.chatTemplateOverride}
        defaultTemplate={resolvedDefaultTemplate}
        defaultLoading={resolvedDefaultLoading}
        readOnly={!target.isGguf && !servedByMlx}
        onSave={(override) => update({ chatTemplateOverride: override })}
      />
      <AlertDialog
        open={int8PrefillConfirmOpen}
        onOpenChange={setInt8PrefillConfirmOpen}
      >
        <AlertDialogContent size="sm">
          <AlertDialogHeader>
            <AlertDialogTitle>Turn on Int8 Prefill?</AlertDialogTitle>
            <AlertDialogDescription>
              Long prompts are read faster, but the model&apos;s answers will
              change and may be less accurate. Some models are affected more
              than others. You can turn it off at any time.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                update({ mlxInt8Prefill: true });
                setInt8PrefillConfirmOpen(false);
              }}
            >
              Turn on
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <AlertDialog
        open={anePrefillConfirmOpen}
        onOpenChange={setAnePrefillConfirmOpen}
      >
        <AlertDialogContent size="sm">
          <AlertDialogHeader>
            <AlertDialogTitle>Turn on Neural Engine Prefill?</AlertDialogTitle>
            <AlertDialogDescription>
              Long prompts are read faster, but the model&apos;s answers will
              change slightly. The first load on this Mac takes longer while it
              measures whether this helps; when it does not, the model runs as
              before. You can turn it off at any time.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                update({ mlxAnePrefill: true });
                setAnePrefillConfirmOpen(false);
              }}
            >
              Turn on
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <AlertDialog
        open={fastVerifyConfirmOpen}
        onOpenChange={setFastVerifyConfirmOpen}
      >
        <AlertDialogContent size="sm">
          <AlertDialogHeader>
            <AlertDialogTitle>Turn on Fast Verify?</AlertDialogTitle>
            <AlertDialogDescription>
              Speculative decoding runs faster, but the model&apos;s answers will
              change slightly from plain decoding, the same way on every run. It
              applies only when a drafter loads, and changing it reloads the
              model. You can turn it off at any time.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                update({ mlxFastVerify: true });
                setFastVerifyConfirmOpen(false);
              }}
            >
              Turn on
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <AlertDialog
        open={pendingDelete !== null}
        onOpenChange={(open) => {
          if (!open) {
            setPendingDelete(null);
          }
        }}
      >
        <AlertDialogContent size="sm">
          <AlertDialogHeader>
            <AlertDialogTitle>Delete &ldquo;{pendingDelete}&rdquo;?</AlertDialogTitle>
            <AlertDialogDescription>
              {pendingDelete !== null &&
              quantsSelectingRunSettings(configId, pendingDelete).length > 0
                ? "Anything that loads with these settings goes back to the default settings."
                : "These saved settings will be removed for this model."}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                if (pendingDelete !== null) {
                  deleteSet(pendingDelete);
                }
                setPendingDelete(null);
              }}
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
