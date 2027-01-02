// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  findCanonicalHubResourceId,
  isValidHubResourceId,
  validateHubResourceId,
} from "@/components/resource-picker/hub-resource-id";
import { PICKER_TRIGGER_CLASS } from "@/components/resource-picker/picker-focus";
import {
  type PickerExactQueryCommitResult,
  PickerShell,
} from "@/components/resource-picker/picker-shell";
import { PICKER_TAB } from "@/components/resource-picker/picker-tab-state";
import { useHfErrorToast } from "@/components/resource-picker/use-hf-error-toast";
import { usePickerHubPagination } from "@/components/resource-picker/use-picker-hub-pagination";
import { usePickerState } from "@/components/resource-picker/use-picker-state";
import { usePlatformStore } from "@/config/env";
import {
  MODEL_TYPE_TO_HF_TASKS,
  applyPriorityOrdering,
  priorityTrainingModels,
} from "@/config/training";
import {
  type CachedInventoryRow,
  type HfModelResult,
  type LocalInventoryRow,
  type LocalSource,
  type ModelInventoryFormat,
  classifyUnslothSupport,
  hfApiToken,
  isTextDiffusionLm,
  looksLikeLocalPath,
  matchTokens,
  modelSearchTerms,
  normalizeModelIdentity,
  useHfTokenStore,
  useHubInfiniteScroll,
  useHubInventory,
  useHubModelSearch,
  useOnlineStatus,
} from "@/features/hub";
import {
  type ModelTypeCapabilityFlags,
  TRAINING_MODEL_PICKER_TAB_STORAGE_KEY,
  buildCachedTrainingModelLookup,
  buildLocalTrainingModelLookup,
  inferTrainingModelTypeFromFlags,
  isLocalTrainingModelSelection,
  isTrainingModelTypeSupportedOnDevice,
  trainingModelMatchesTypeConstraint,
  trainingModelTypeFlagsFromMetadata,
  useAutoOffload,
  useTrainingConfigStore,
  validateTrainingModelCandidate,
} from "@/features/training";
import { useGpuInfo } from "@/hooks";
import { type TranslationKey, useT } from "@/i18n";
import { extractParamLabel, parseParamCountB } from "@/lib/model-size";
import { toast } from "@/lib/toast";
import { cn, formatCompact } from "@/lib/utils";
import { buildModelVramMap } from "@/lib/vram";
import type { ModelType, TrainingMethod } from "@/types/training";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useMemo, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  toCachedTrainModelDisplayCandidate,
  toTrainModelDisplayCandidate,
  trainModelDisplayCandidateMatchesSelection,
  trainModelSelectionDisplayName,
} from "../lib/train-model-selection-display";
import {
  TrainModelDeviceList,
  TrainModelHubList,
  type TrainModelVramView,
} from "./train-model-picker-lists";
import {
  TRAIN_MODEL_SORT_DEFAULT_DESC,
  type TrainModelDeviceItem,
  type TrainModelSortKey,
  compareTrainModelDeviceItems,
  hasExactTrainingModelMatch,
  hubTrainingModelCandidate,
  hubTrainingModelTypeFlags,
  resolveExactTrainModelDeviceItem,
  sortTrainModelDeviceItems,
  sortTrainModelHubIds,
  toCachedTrainModelDeviceItem,
  toLocalTrainModelDeviceItem,
} from "./train-model-picker-view-model";
import { ChipIcon } from "@/lib/hugeicons-derived";
import {
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
} from "@/components/ui/dropdown-menu";
import { NonModalDropdownMenu } from "@/components/ui/non-modal-dropdown-menu";
import {
  AiMagicIcon,
  ArrowDown01Icon,
  ArrowUp01Icon,
  FilterMailIcon,
} from "@hugeicons/core-free-icons";

function explicitLocalPath(path: string): string {
  const trimmed = path.trim();
  return looksLikeLocalPath(trimmed) ? trimmed : `./${trimmed}`;
}

function localModelSourceLabelKey(source: LocalSource): TranslationKey {
  switch (source) {
    case "models_dir":
      return "studio.modelPicker.sourceModelsFolder";
    case "hf_cache":
      return "studio.modelPicker.sourceHfCache";
    case "lmstudio":
      return "studio.modelPicker.sourceLmStudio";
    case "ollama":
      return "studio.modelPicker.sourceOllama";
    case "hermes":
      return "studio.modelPicker.sourceHermes";
    case "custom":
      return "studio.modelPicker.sourceCustomFolder";
    default:
      return "studio.modelPicker.sourceLocalModel";
  }
}

function buildTrainModelVramViews(
  ids: readonly string[],
  resultsById: ReadonlyMap<string, HfModelResult>,
  trainingMethod: TrainingMethod,
  gpu: { available: boolean; memoryTotalGb: number; systemRamTotalGb: number },
  autoOffloads: (model: ModelTypeCapabilityFlags) => boolean,
): Map<string, TrainModelVramView> {
  const models = ids.map((id) => {
    const result = resultsById.get(id.toLowerCase());
    const parsedParamCount = parseParamCountB(id);
    return {
      id,
      totalParams:
        result?.totalParams ??
        (parsedParamCount === null ? undefined : parsedParamCount * 1e9),
      // The text-diffusion loader cannot offload layers.
      offloadRamGb:
        !isTextDiffusionLm(id, result?.tags) &&
        autoOffloads(
          hubTrainingModelTypeFlags(id, result, undefined, undefined),
        )
          ? gpu.systemRamTotalGb
          : 0,
    };
  });
  const fitMap = buildModelVramMap(models, trainingMethod, gpu);
  const views = new Map<string, TrainModelVramView>();
  for (const model of models) {
    const result = resultsById.get(model.id.toLowerCase());
    const fit = fitMap.get(model.id);
    views.set(model.id, {
      est: fit?.est ?? 0,
      status: fit?.status ?? null,
      detail: result?.totalParams
        ? formatCompact(result.totalParams)
        : extractParamLabel(model.id),
    });
  }
  return views;
}

interface FreeformTrainingModelPick {
  deviceKey: string | null;
  id: string;
  options: TrainingModelPickOptions;
  modelTypeFlags: ModelTypeCapabilityFlags;
}

interface TrainingModelPickOptions {
  knownCached?: boolean;
  localPath?: string | null;
  modelFormat?: ModelInventoryFormat | null;
}

function trainingModelTaskFilter(requiredModelType: ModelType | undefined) {
  return requiredModelType
    ? MODEL_TYPE_TO_HF_TASKS[requiredModelType]
    : undefined;
}

function commitTrainingModelPick({
  closePicker,
  deviceType,
  id,
  inferredFlags,
  mismatchDescription,
  mismatchTitle,
  options,
  requiredModelType,
  selectTrainingModel,
  unsupportedOnDeviceDescription,
}: {
  closePicker: () => void;
  deviceType: string;
  id: string;
  inferredFlags: ModelTypeCapabilityFlags;
  mismatchDescription: string;
  mismatchTitle: string;
  options: TrainingModelPickOptions;
  requiredModelType: ModelType | undefined;
  selectTrainingModel: (
    model: string,
    modelType: ModelType,
    options: TrainingModelPickOptions & ModelTypeCapabilityFlags,
  ) => void;
  unsupportedOnDeviceDescription: string;
}) {
  const next = id.trim();
  if (!next) {
    return;
  }
  const inferredModelType = inferTrainingModelTypeFromFlags(inferredFlags);
  if (!isTrainingModelTypeSupportedOnDevice(inferredModelType, deviceType)) {
    toast.error(mismatchTitle, { description: unsupportedOnDeviceDescription });
    return;
  }
  if (!trainingModelMatchesTypeConstraint(inferredFlags, requiredModelType)) {
    toast.error(mismatchTitle, { description: mismatchDescription });
    return;
  }
  const selectedModelType =
    requiredModelType && !inferredFlags.hasModelTypeSignal
      ? requiredModelType
      : inferredModelType;
  selectTrainingModel(next, selectedModelType, {
    ...options,
    ...inferredFlags,
  });
  closePicker();
}

function filterTrainableLocalModels(
  models: readonly TrainModelDeviceItem[],
  query: string,
): TrainModelDeviceItem[] {
  const haystack = (model: TrainModelDeviceItem) =>
    `${model.id} ${model.title} ${model.path} ${model.sourceLabel}`;
  const tokens = modelSearchTerms(query, (typed) =>
    models.some((model) => matchTokens(haystack(model), typed)),
  );
  if (tokens.length === 0) {
    return [...models];
  }
  return models.filter((model) => matchTokens(haystack(model), tokens));
}

function shouldShowFreeformModelOption({
  hasExactMatch,
  isLoadingLocalModels,
  query,
  tab,
}: {
  hasExactMatch: boolean;
  isLoadingLocalModels: boolean;
  query: string;
  tab: "device" | "hub";
}): boolean {
  return (
    query.trim().length > 0 &&
    !hasExactMatch &&
    (tab === PICKER_TAB.device
      ? !isLoadingLocalModels
      : isValidHubResourceId(query))
  );
}

function deviceItemFreeformPick(
  item: TrainModelDeviceItem,
): FreeformTrainingModelPick {
  return {
    deviceKey: item.key,
    id: item.id,
    options: {
      knownCached: item.knownCached,
      localPath: item.localPath,
      modelFormat: item.modelFormat,
    },
    modelTypeFlags: item.modelTypeFlags,
  };
}

function resolveFreeformTrainingModelPick(
  localPath: string,
  cached: CachedInventoryRow | undefined,
  local: LocalInventoryRow | undefined,
): FreeformTrainingModelPick {
  if (cached) {
    return deviceItemFreeformPick(toCachedTrainModelDeviceItem(cached, ""));
  }
  if (local) {
    return deviceItemFreeformPick(toLocalTrainModelDeviceItem(local, ""));
  }
  return {
    deviceKey: null,
    id: localPath,
    options: { knownCached: false, localPath, modelFormat: null },
    modelTypeFlags: trainingModelTypeFlagsFromMetadata({
      identifiers: [localPath],
    }),
  };
}

export function TrainModelSelector({
  requiredModelType,
}: {
  requiredModelType?: ModelType;
}) {
  const t = useT();
  const gpu = useGpuInfo();
  const {
    selectedModel,
    modelKnownCached,
    modelLocalPath,
    modelFormat: selectedModelFormat,
    selectTrainingModel,
    trainingMethod,
  } = useTrainingConfigStore(
    useShallow((s) => ({
      selectedModel: s.selectedModel,
      modelKnownCached: s.modelKnownCached,
      modelLocalPath: s.modelLocalPath,
      modelFormat: s.modelFormat,
      selectTrainingModel: s.selectTrainingModel,
      trainingMethod: s.trainingMethod,
    })),
  );
  const [selectedDeviceKey, setSelectedDeviceKey] = useState<string | null>(
    null,
  );
  const [sortKey, setSortKey] = useState<TrainModelSortKey>("default");
  const [sortDesc, setSortDesc] = useState(
    TRAIN_MODEL_SORT_DEFAULT_DESC.default,
  );
  const hfToken = useHfTokenStore((s) => s.token);
  const online = useOnlineStatus();
  const picker = usePickerState({
    storageKey: TRAINING_MODEL_PICKER_TAB_STORAGE_KEY,
    hfToken,
    online,
  });
  const {
    cachedRows,
    localRows,
    inventorySettled,
    inventoryError,
    inventoryWarning,
    refreshInventory,
  } = useHubInventory({ kind: "models" });
  const localModelsError =
    inventoryError && cachedRows.length === 0 && localRows.length === 0
      ? t("studio.modelPicker.couldntScan")
      : null;
  const isLoadingLocalModels = localModelsError === null && !inventorySettled;
  const retryLocalModels = useCallback(() => {
    refreshInventory().catch(() => undefined);
  }, [refreshInventory]);

  const deviceType = usePlatformStore((s) => s.deviceType);
  const isTrainableLocalRow = useCallback(
    (row: LocalInventoryRow) => {
      if (row.partial) {
        return false;
      }
      // Host-app stores hold pre-quantized inference weights, not training bases.
      if (
        row.source === "lmstudio" ||
        row.source === "omlx" ||
        row.source === "ollama"
      ) {
        return false;
      }
      if (!row.capabilities.canTrain) {
        return false;
      }
      if (
        classifyUnslothSupport({
          modelId: row.repoId ?? row.loadId,
          // A copy without its model card has no tag, only the task read from its files.
          pipelineTag: row.pipelineTag ?? row.task,
          tags: row.tags,
          libraryName: row.libraryName,
          quantMethod: row.quantMethod,
          deviceType,
        }).status === "unsupported"
      ) {
        return false;
      }
      return true;
    },
    [deviceType],
  );

  const isTrainableCachedRow = useCallback(
    (row: CachedInventoryRow) => {
      if (row.partial || !row.capabilities.canTrain) {
        return false;
      }
      if (
        classifyUnslothSupport({
          modelId: row.repoId,
          pipelineTag: row.pipelineTag ?? row.task,
          tags: row.tags,
          libraryName: row.libraryName,
          quantMethod: row.quantMethod,
          deviceType,
        }).status === "unsupported"
      ) {
        return false;
      }
      return true;
    },
    [deviceType],
  );

  const cachedModelByLookup = useMemo(() => {
    return buildCachedTrainingModelLookup(cachedRows, isTrainableCachedRow);
  }, [cachedRows, isTrainableCachedRow]);

  const nonPartialUntrainableCachedModelByLookup = useMemo(() => {
    return buildCachedTrainingModelLookup(
      cachedRows.filter((row) => !row.partial),
      (row) => !isTrainableCachedRow(row),
    );
  }, [cachedRows, isTrainableCachedRow]);

  const localModelByLookup = useMemo(() => {
    return buildLocalTrainingModelLookup(localRows, isTrainableLocalRow);
  }, [localRows, isTrainableLocalRow]);

  const nonPartialUntrainableLocalModelByLookup = useMemo(() => {
    return buildLocalTrainingModelLookup(
      localRows.filter((row) => !row.partial),
      (row) => !isTrainableLocalRow(row),
    );
  }, [localRows, isTrainableLocalRow]);

  const blockedGgufModels = useMemo<TrainModelDeviceItem[]>(
    () => [
      ...cachedRows
        .filter(
          (row) =>
            row.modelFormat === "gguf" &&
            !row.partial &&
            row.capabilities.canChat &&
            !row.capabilities.canTrain &&
            row.capabilities.trainBlockReason,
        )
        .map((row) => ({
          ...toCachedTrainModelDeviceItem(
            row,
            t("studio.modelPicker.hfCacheLabel"),
          ),
          disabledReason: row.capabilities.trainBlockReason ?? undefined,
        })),
      ...localRows
        .filter(
          (row) =>
            row.modelFormat === "gguf" &&
            !row.partial &&
            row.capabilities.canChat &&
            !row.capabilities.canTrain &&
            row.capabilities.trainBlockReason,
        )
        .map((row) => ({
          ...toLocalTrainModelDeviceItem(
            row,
            t(localModelSourceLabelKey(row.source)),
          ),
          disabledReason: row.capabilities.trainBlockReason ?? undefined,
        })),
    ],
    [cachedRows, localRows, t],
  );
  const trainableLocalModels = useMemo<TrainModelDeviceItem[]>(
    () =>
      [
        ...cachedRows
          .filter(isTrainableCachedRow)
          .map((row) =>
            toCachedTrainModelDeviceItem(
              row,
              t("studio.modelPicker.hfCacheLabel"),
            ),
          ),
        ...localRows
          .filter(isTrainableLocalRow)
          .map((row) =>
            toLocalTrainModelDeviceItem(
              row,
              t(localModelSourceLabelKey(row.source)),
            ),
          ),
      ].sort(compareTrainModelDeviceItems),
    [cachedRows, localRows, isTrainableCachedRow, isTrainableLocalRow, t],
  );
  const eligibleLocalModels = useMemo(
    () =>
      trainableLocalModels.filter((model) =>
        trainingModelMatchesTypeConstraint(
          model.modelTypeFlags,
          requiredModelType,
        ),
      ),
    [requiredModelType, trainableLocalModels],
  );
  const localModelDisplayCandidates = useMemo(
    () => [
      ...cachedRows.map(toCachedTrainModelDisplayCandidate),
      ...localRows.map(toTrainModelDisplayCandidate),
    ],
    [cachedRows, localRows],
  );

  const hasDeviceItems = eligibleLocalModels.length > 0;
  const pickerView = picker.getViewState({
    hasDeviceItems,
    isDeviceInventorySettled: inventorySettled,
  });
  const { activeQuery, handleOpenChange, handleQueryChange, tab } = pickerView;

  const filteredLocalModels = useMemo(
    () =>
      sortTrainModelDeviceItems(
        filterTrainableLocalModels(eligibleLocalModels, picker.deviceQuery),
        sortKey,
        sortDesc,
      ),
    [eligibleLocalModels, picker.deviceQuery, sortDesc, sortKey],
  );
  const filteredBlockedGgufModels = useMemo(
    () =>
      requiredModelType && requiredModelType !== "text"
        ? []
        : filterTrainableLocalModels(
            [...blockedGgufModels].sort(compareTrainModelDeviceItems),
            picker.deviceQuery,
          ),
    [blockedGgufModels, picker.deviceQuery, requiredModelType],
  );

  const selectedDeviceItemKey = useMemo(() => {
    const matches = filteredLocalModels.filter((item) =>
      trainModelDisplayCandidateMatchesSelection({
        candidate: item,
        selectedModel,
        selectedLocalPath: modelLocalPath,
        selectedFormat: selectedModelFormat,
      }),
    );
    if (matches.length === 0) {
      return null;
    }
    if (
      selectedDeviceKey &&
      matches.some((item) => item.key === selectedDeviceKey)
    ) {
      return selectedDeviceKey;
    }
    return matches[0].key;
  }, [
    filteredLocalModels,
    modelLocalPath,
    selectedDeviceKey,
    selectedModel,
    selectedModelFormat,
  ]);

  const {
    results: hfResults,
    isLoading: isLoadingHf,
    isLoadingMore: isLoadingHfMore,
    fetchMore: fetchMoreHf,
    retry: retryHf,
    error: hfError,
    scannedCount: scannedHfCount,
    hasMore: hasMoreHf,
  } = useHubModelSearch(picker.debouncedHubQuery, {
    task: trainingModelTaskFilter(requiredModelType),
    accessToken: hfApiToken(picker.debouncedHfToken),
    excludeGguf: true,
    priorityIds: priorityTrainingModels(deviceType),
    ownerScope: picker.debouncedHubQuery.trim() ? "all" : "unsloth",
    enabled: online && picker.open && tab === PICKER_TAB.hub,
  });

  const hubSearchActive = online && picker.open && tab === PICKER_TAB.hub;
  useHfErrorToast(hubSearchActive ? hfError : null, "models");

  const hubResultIds = useMemo(() => {
    const ids = hfResults
      .map((result) => result.id)
      .filter(isValidHubResourceId);
    const seen = new Set(ids.map((id) => id.toLowerCase()));
    if (
      selectedModel &&
      isValidHubResourceId(selectedModel) &&
      !isLocalTrainingModelSelection({
        model: selectedModel,
        knownCached: modelKnownCached,
        localPath: modelLocalPath,
      }) &&
      !seen.has(selectedModel.toLowerCase())
    ) {
      ids.push(selectedModel);
    }
    return applyPriorityOrdering(ids, deviceType);
  }, [deviceType, hfResults, modelKnownCached, modelLocalPath, selectedModel]);

  const hfResultById = useMemo(() => {
    const map = new Map<string, HfModelResult>();
    for (const result of hfResults) {
      map.set(result.id.toLowerCase(), result);
    }
    return map;
  }, [hfResults]);

  const autoOffloads = useAutoOffload();
  const vramMap = useMemo(
    () =>
      buildTrainModelVramViews(
        hubResultIds,
        hfResultById,
        trainingMethod,
        gpu,
        autoOffloads,
      ),
    [autoOffloads, gpu, hfResultById, hubResultIds, trainingMethod],
  );

  const sortedHubResultIds = useMemo(
    () => sortTrainModelHubIds(hubResultIds, sortKey, sortDesc, vramMap),
    [hubResultIds, sortDesc, sortKey, vramMap],
  );

  const hubPagination = usePickerHubPagination({
    enabled: hubSearchActive,
    fetchMore: fetchMoreHf,
    hasMore: hasMoreHf,
    isFetching: isLoadingHf || isLoadingHfMore,
    resetKey: picker.debouncedHubQuery,
    resultCount: hfResults.length,
    scannedCount: scannedHfCount,
  });

  const { scrollRef, sentinelRef, fetchMoreManually } = useHubInfiniteScroll(
    hubPagination.fetchMore,
    hubPagination.signal,
    hubPagination.options,
  );

  function pick(
    id: string,
    options: TrainingModelPickOptions,
    inferredFlags: ModelTypeCapabilityFlags,
  ) {
    commitTrainingModelPick({
      closePicker: picker.closePicker,
      deviceType,
      id,
      inferredFlags,
      mismatchDescription: t("studio.modelPicker.reasonTypeMismatch"),
      mismatchTitle: t("studio.modelPicker.cantUseModel"),
      options,
      requiredModelType,
      selectTrainingModel,
      unsupportedOnDeviceDescription: t(
        "studio.params.notSupportedAppleSilicon",
      ),
    });
  }

  function pickHubModel(id: string) {
    const hubId = validateHubResourceId(id);
    if (!hubId.ok) {
      toast.error(t("studio.modelPicker.cantUseModel"), {
        description: t("studio.modelPicker.reasonInvalidHubId"),
      });
      return;
    }
    const key = normalizeModelIdentity(hubId.id);
    const result = hfResultById.get(key);
    const cached = cachedModelByLookup.get(key);
    const local = localModelByLookup.get(key);
    const cachedLocal = local?.source === "hf_cache" ? local : undefined;
    const canonicalId =
      result?.id || cached?.repoId || cachedLocal?.repoId?.trim() || hubId.id;
    const validation = validateTrainingModelCandidate(
      hubTrainingModelCandidate(canonicalId, result, cached, cachedLocal),
      { deviceType },
    );
    if (!validation.ok) {
      toast.error(t("studio.modelPicker.cantUseModel"), {
        description: validation.reasonText ?? t(validation.reasonKey),
      });
      return;
    }
    const inferredFlags = hubTrainingModelTypeFlags(
      canonicalId,
      result,
      cached,
      cachedLocal,
    );
    pick(
      canonicalId,
      {
        knownCached: cached !== undefined || cachedLocal !== undefined,
        localPath: cached?.cachePath ?? cachedLocal?.path ?? null,
        modelFormat: cached?.modelFormat ?? cachedLocal?.modelFormat ?? null,
      },
      inferredFlags,
    );
  }

  function pickFreeformModel(id: string) {
    if (tab === PICKER_TAB.hub) {
      pickHubModel(id);
      return;
    }
    const localPath = explicitLocalPath(id);
    const key = normalizeModelIdentity(localPath);
    const cached = cachedModelByLookup.get(key);
    const local = localModelByLookup.get(key);
    const validationCached =
      cached ?? nonPartialUntrainableCachedModelByLookup.get(key);
    const validationLocal =
      local ?? nonPartialUntrainableLocalModelByLookup.get(key);
    const validation = validateTrainingModelCandidate(
      {
        id: localPath,
        modelFormat:
          validationCached?.modelFormat ?? validationLocal?.modelFormat ?? null,
        capabilities:
          validationCached?.capabilities ??
          validationLocal?.capabilities ??
          null,
        pipelineTag:
          validationCached?.pipelineTag ??
          validationCached?.task ??
          validationLocal?.pipelineTag ??
          validationLocal?.task,
        tags: validationCached?.tags ?? validationLocal?.tags,
        libraryName:
          validationCached?.libraryName ?? validationLocal?.libraryName,
        quantMethod:
          validationCached?.quantMethod ?? validationLocal?.quantMethod,
      },
      { deviceType },
    );
    if (!validation.ok) {
      toast.error(t("studio.modelPicker.cantUseModel"), {
        description: validation.reasonText ?? t(validation.reasonKey),
      });
      return;
    }
    const selection = resolveFreeformTrainingModelPick(
      localPath,
      cached,
      local,
    );
    setSelectedDeviceKey(selection.deviceKey);
    pick(selection.id, selection.options, selection.modelTypeFlags);
  }

  function pickDeviceModel(model: TrainModelDeviceItem) {
    setSelectedDeviceKey(model.key);
    pick(
      model.id,
      {
        knownCached: model.knownCached,
        localPath: model.localPath,
        modelFormat: model.modelFormat,
      },
      model.modelTypeFlags,
    );
  }

  function commitExactQuery(query: string): PickerExactQueryCommitResult {
    if (tab === PICKER_TAB.hub) {
      const canonicalId = findCanonicalHubResourceId(query, hubResultIds);
      if (!canonicalId) {
        return { kind: "unhandled" };
      }
      pickHubModel(canonicalId);
      return { kind: "handled" };
    }
    const resolution = resolveExactTrainModelDeviceItem(
      query,
      eligibleLocalModels,
    );
    if (resolution.kind === "ambiguous") {
      return {
        kind: "ambiguous",
        focusValue: resolution.firstItem.path,
      };
    }
    if (resolution.kind === "none") {
      return { kind: "unhandled" };
    }
    pickDeviceModel(resolution.item);
    return { kind: "handled" };
  }

  const display = useMemo(
    () =>
      trainModelSelectionDisplayName({
        selectedModel,
        knownCached: modelKnownCached,
        selectedLocalPath: modelLocalPath,
        selectedFormat: selectedModelFormat,
        candidates: localModelDisplayCandidates,
      }),
    [
      modelKnownCached,
      modelLocalPath,
      selectedModel,
      selectedModelFormat,
      localModelDisplayCandidates,
    ],
  );
  const hasExactMatch = hasExactTrainingModelMatch(
    activeQuery,
    tab,
    hubResultIds,
    eligibleLocalModels,
  );
  const showUseThis = shouldShowFreeformModelOption({
    hasExactMatch,
    isLoadingLocalModels,
    query: activeQuery,
    tab,
  });
  const useThisLabel =
    tab === PICKER_TAB.hub
      ? t("studio.modelPicker.useAsHubModel")
      : t("studio.modelPicker.useAsLocalPath");
  const sortOptions: readonly { value: TrainModelSortKey; label: string }[] = [
    { value: "default", label: "Default" },
    { value: "memory", label: "Memory" },
    { value: "name", label: "Name" },
  ];
  const sortMenu = (
    <NonModalDropdownMenu
      align="end"
      className="w-auto min-w-36"
      trigger={(ref) => (
        <button
          ref={ref}
          type="button"
          data-testid="train-model-sort-trigger"
          aria-label={`Sort by: ${
            sortOptions.find((o) => o.value === sortKey)?.label ?? sortKey
          }${
            sortKey === "default"
              ? ""
              : sortDesc
                ? " (descending)"
                : " (ascending)"
          }`}
          className="relative grid size-6 shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground data-[state=open]:bg-sidebar-accent"
        >
          <HugeiconsIcon
            icon={FilterMailIcon}
            strokeWidth={1.75}
            className="size-3.5"
          />
          {sortKey !== "default" ? (
            <span className="absolute top-0.5 right-0.5 size-1.5 rounded-full bg-primary" />
          ) : null}
        </button>
      )}
    >
      <DropdownMenuLabel className="px-2 py-1 text-ui-11 font-medium text-muted-foreground">
        Sort
      </DropdownMenuLabel>
      <DropdownMenuRadioGroup value={sortKey}>
        {sortOptions.map(({ value, label }) => {
          const active = value === sortKey;
          const reversible = value !== "default";
          const ArrowIcon = sortDesc ? ArrowDown01Icon : ArrowUp01Icon;
          return (
            <DropdownMenuRadioItem
              key={value}
              value={value}
              className="relative cursor-pointer pr-7 text-ui-12p5 [&_[data-slot=dropdown-menu-radio-item-indicator]]:hidden"
              onSelect={(event) => {
                if (active && reversible) {
                  event.preventDefault();
                  setSortDesc((desc) => !desc);
                  return;
                }
                setSortKey(value);
                setSortDesc(TRAIN_MODEL_SORT_DEFAULT_DESC[value]);
              }}
            >
              {label}
              {active && reversible ? (
                <span className="absolute right-1.5 grid size-5 place-items-center rounded-full">
                  <HugeiconsIcon
                    icon={ArrowIcon}
                    strokeWidth={2}
                    className="size-3.5"
                  />
                </span>
              ) : null}
            </DropdownMenuRadioItem>
          );
        })}
      </DropdownMenuRadioGroup>
    </NonModalDropdownMenu>
  );

  return (
    <PickerShell
      open={picker.open}
      onOpenChange={handleOpenChange}
      tab={tab}
      onTabChange={picker.handleTabChange}
      hubQuery={picker.hubQuery}
      deviceQuery={picker.deviceQuery}
      activeQuery={activeQuery}
      onQueryChange={handleQueryChange}
      online={online}
      noun={t("studio.modelPicker.noun")}
      tabListAriaLabel={t("picker.modelSourceAriaLabel")}
      isHubLoading={isLoadingHf}
      searchTrailing={sortMenu}
      showUseThis={showUseThis}
      useThisLabel={useThisLabel}
      onUseThis={() => pickFreeformModel(activeQuery)}
      onExactQueryCommit={commitExactQuery}
      placeholder={{
        hub: t("studio.modelPicker.hubPlaceholder"),
        device: t("studio.modelPicker.devicePlaceholder"),
      }}
      scrollRef={scrollRef}
      trigger={
        <button
          type="button"
          data-tour="studio-model-picker"
          title={selectedModel ?? undefined}
          aria-label={`${t("studio.wizard.modelLabel")}: ${
            display ?? t("studio.modelPicker.selectModel")
          }`}
          className={cn(
            PICKER_TRIGGER_CLASS,
            "w-full min-w-[calc(180px*var(--ui-space-scale,1))] justify-between",
          )}
        >
          <span className="flex min-w-0 items-center gap-1.5">
            <HugeiconsIcon
              icon={AiMagicIcon}
              strokeWidth={1.75}
              className="size-3.5 shrink-0"
            />
            <span
              className={cn(
                "truncate font-medium",
                display ? "text-foreground" : "text-muted-foreground",
              )}
            >
              {display ?? t("studio.modelPicker.selectModel")}
            </span>
          </span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={1.25}
            className="size-3.5 shrink-0 text-muted-foreground"
          />
        </button>
      }
      deviceContent={
        <TrainModelDeviceList
          items={[...filteredLocalModels, ...filteredBlockedGgufModels]}
          isLoading={isLoadingLocalModels}
          error={localModelsError}
          warning={inventoryWarning}
          activeKey={selectedDeviceItemKey}
          hasQuery={activeQuery.length > 0}
          onPick={pickDeviceModel}
          onRetry={retryLocalModels}
        />
      }
      hubContent={
        <TrainModelHubList
          ids={sortedHubResultIds}
          value={selectedModel}
          vramMap={vramMap}
          isLoading={isLoadingHf}
          isLoadingMore={isLoadingHfMore}
          gpuTotalGb={gpu.available ? gpu.memoryTotalGb : null}
          hasQuery={activeQuery.length > 0}
          error={hfError}
          onPick={pickHubModel}
          onLoadMore={fetchMoreManually}
          onRetry={retryHf}
          showLoadMore={hasMoreHf}
          sentinelRef={sentinelRef}
        />
      }
    />
  );
}
