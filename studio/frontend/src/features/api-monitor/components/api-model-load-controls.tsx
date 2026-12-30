import { steady } from "@/lib/steady";
import {
  type ComposerModelPickerSource,
  ComposerModelPickerContext,
} from "@/components/assistant-ui/composer-model-picker/context";
import { ComposerModelPicker } from "@/components/assistant-ui/composer-model-picker/composer-model-picker";
import {
  chatLocalModelOptions,
  isExternalModelId,
  type useChatModelRuntime,
  useChatRuntimeStore,
  wantsDownloadManagerStaging,
} from "@/features/chat";
import {
  DOWNLOAD_KIND,
  downloadManager,
  ggufVariantsMatch,
  publicModelId,
  useDeviceInventorySources,
  useRepoDownload,
} from "@/features/hub";
import {
  type LoraModelOption,
  type ModelConfigHandoffRequest,
  type ModelOption,
  type ModelSelectorChangeMeta,
  currentRuntimePerModelConfig,
  resolvePickConfig,
  resolveResidentInitialConfig,
  useActiveModelConfig,
} from "@/features/model-picker";
import { isNpuModelId } from "@/features/npu";
import {
  type Dispatch,
  type ReactElement,
  type SetStateAction,
  useCallback,
  useEffect,
  useMemo,
  useState,
} from "react";
import { monitorSelection } from "../use-resident-run-target";
import { ModelLoadError } from "./model-load-error";

// A superseded pick also rejects; the newer pick owns the outcome.
function loadErrorMessage(err: unknown, fallback: string): string | null {
  const runtime = useChatRuntimeStore.getState();
  if (runtime.modelLoading || runtime.loadingModelPick) {
    return null;
  }
  return err instanceof Error ? err.message : fallback;
}

async function startStagedDownload(
  id: string,
  meta: ModelSelectorChangeMeta | undefined,
): Promise<string | null> {
  const outcome = await downloadManager.requestStart({
    kind: DOWNLOAD_KIND.MODEL,
    repoId: id,
    variant: meta?.ggufVariant ?? null,
    expectedBytes: meta?.expectedBytes ?? 0,
    presentation: meta?.downloadPresentation,
    callerToast: {
      title: "Downloading model",
      description: "It'll load once the download finishes.",
    },
  });
  if (outcome === "conflict") {
    return "Resume this download from the Model hub.";
  }
  if (outcome === "busy") {
    return "A download for this model is already in progress.";
  }
  if (outcome === "error") {
    return "Failed to start the download.";
  }
  return null;
}

type SelectModelInput = Parameters<
  ReturnType<typeof useChatModelRuntime>["selectModel"]
>[0];

function localSelection(
  value: string,
  meta: ModelSelectorChangeMeta | undefined,
): SelectModelInput {
  const readLocal = () => {
    const resolved = resolveResidentInitialConfig(
      value,
      meta?.ggufVariant ?? null,
    );
    return resolved.remembered ? resolved.config : null;
  };
  const saved = async () =>
    meta?.nativePathToken
      ? readLocal()
      : resolvePickConfig(
          meta?.loadId ?? value,
          value,
          meta?.ggufVariant,
          readLocal,
        );
  return {
    id: value,
    loadId: meta?.loadId,
    source: meta?.source,
    isLora: meta?.isLora,
    ggufVariant: meta?.ggufVariant,
    isDownloaded: meta?.isDownloaded,
    expectedBytes: meta?.expectedBytes,
    downloadPresentation: meta?.downloadPresentation,
    isGguf: meta?.isGguf,
    isVision: meta?.isVision,
    isDiffusion: meta?.isDiffusion,
    config: meta?.config,
    loadConfig: meta?.config ? undefined : saved,
    // A per-model speculative mode must not become the global preference.
    keepSpeculative: meta?.config !== undefined,
    nativePathToken: meta?.nativePathToken,
    nativePathExpiresAtMs: meta?.nativePathExpiresAtMs,
    forceReload: meta?.forceReload,
    previousConfig: currentRuntimePerModelConfig({ includeMaxSeqLength: true }),
    throwOnError: true,
  };
}

type PendingDownload = {
  id: string;
  meta: ModelSelectorChangeMeta;
  originModel: string | null;
};

// Bind the download listener before the download starts.
function useLoadAfterDownload(
  pending: PendingDownload | null,
  setPending: Dispatch<SetStateAction<PendingDownload | null>>,
  activeModel: string | null,
  load: (id: string, meta: ModelSelectorChangeMeta) => void,
  onStartError: (message: string) => void,
): void {
  const settle = (variant: string | null, loadIt: boolean) => {
    if (!pending || (pending.meta.ggufVariant ?? null) !== (variant ?? null)) {
      return;
    }
    setPending(null);
    // Skip the load if the user has since unloaded, reloaded or switched.
    if (loadIt && pending.originModel === activeModel) {
      load(pending.id, { ...pending.meta, isDownloaded: true });
    }
  };
  useRepoDownload({
    kind: DOWNLOAD_KIND.MODEL,
    repoId: pending?.id ?? "__hub_autoload_idle__",
    activeVariant: pending?.meta.ggufVariant ?? null,
    onComplete: (variant) => settle(variant, true),
    onError: (variant) => settle(variant, false),
    onCancelled: (variant) => settle(variant, false),
  });
  useEffect(() => {
    if (!pending) {
      return;
    }
    let active = true;
    startStagedDownload(pending.id, pending.meta).then((error) => {
      if (active && error) {
        onStartError(error);
        setPending(null);
      }
    });
    return () => {
      active = false;
    };
  }, [pending, setPending, onStartError]);
}

const NO_EXTERNAL_MODELS: ComposerModelPickerSource["externalModels"] = [];
const NO_CONNECTIONS: ComposerModelPickerSource["externalConnections"] = [];

function toModelOptions(
  models: {
    id: string;
    name: string;
    description?: string;
    isGguf?: boolean;
  }[],
): ModelOption[] {
  return models.map((model) => ({
    id: model.id,
    name: model.name,
    description: model.description,
    isGguf: model.isGguf,
  }));
}

export const ApiModelLoadControls = steady(function ApiModelLoadControls({
  runtime,
  activeModel,
  residencyKey,
  onSettled,
  onUnloadActive,
  unloading,
  configRequest = null,
  onConfigRequestAdopted,
  onEjectAll,
  onLastLoadChanged,
}: {
  runtime: ReturnType<typeof useChatModelRuntime>;
  activeModel: string | null | undefined;
  // A kept-model unload or side load leaves active_model unchanged.
  residencyKey: string;
  onSettled: () => void;
  onUnloadActive: () => void;
  // A load started during the page's unload would be unloaded.
  unloading: boolean;
  configRequest?: ModelConfigHandoffRequest | null;
  onConfigRequestAdopted?: (requestId: string) => void;
  onEjectAll?: () => void;
  onLastLoadChanged?: () => void;
}): ReactElement {
  const { selectModel, loadNpuModel, refresh, ejectModel } = runtime;
  const modelsFromStore = useChatRuntimeStore((s) => s.models);
  const lorasFromStore = useChatRuntimeStore((s) => s.loras);
  const modelLoading = useChatRuntimeStore((s) => s.modelLoading);
  const loadedContextLength = useChatRuntimeStore((s) => s.loadedContextLength);
  const runtimeVariant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const residentCheckpoint = useChatRuntimeStore((s) => s.residentCheckpoint);
  const { checkpoint: runtimeCheckpoint, config: runtimeConfig } =
    useActiveModelConfig();
  const localModelInventory = useDeviceInventorySources(["localModels"]);
  const refreshLocalModels = localModelInventory.refresh;

  const [selectorOpen, setSelectorOpen] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [pendingDownload, setPendingDownload] =
    useState<PendingDownload | null>(null);
  useEffect(() => {
    refresh();
    refreshLocalModels();
    onLastLoadChanged?.();
  }, [refresh, refreshLocalModels, onLastLoadChanged]);

  const [openedRequestId, setOpenedRequestId] = useState<string | null>(null);
  if (configRequest && configRequest.requestId !== openedRequestId) {
    setOpenedRequestId(configRequest.requestId);
    setSelectorOpen(true);
  }

  // biome-ignore lint/correctness/useExhaustiveDependencies: residencyKey is the trigger, not an input
  useEffect(() => {
    if (activeModel === undefined) {
      return;
    }
    onLastLoadChanged?.();
    if (!useChatRuntimeStore.getState().modelLoading) {
      refresh({ includeLoras: false });
    }
  }, [activeModel, residencyKey, refresh, onLastLoadChanged]);

  const models = useMemo(
    () => toModelOptions(modelsFromStore),
    [modelsFromStore],
  );

  const loraModels = useMemo<LoraModelOption[]>(() => {
    const fromLoras = lorasFromStore.map((lora) => ({
      id: lora.id,
      name: lora.name,
      baseModel: lora.baseModel,
      updatedAt: lora.updatedAt,
      source: lora.source,
      exportType: lora.exportType,
      ggufBase: lora.ggufBase,
    }));
    return [
      ...fromLoras,
      ...chatLocalModelOptions(localModelInventory.localModels.rows),
    ];
  }, [lorasFromStore, localModelInventory.localModels.rows]);

  const handlePick = useCallback(
    async (value: string, meta?: ModelSelectorChangeMeta) => {
      if (!value || unloading) {
        return;
      }
      setActionError(null);
      setSelectorOpen(false);
      if (meta && wantsDownloadManagerStaging({ id: value, ...meta })) {
        setPendingDownload((current) =>
          current?.id === value &&
          (current.meta.ggufVariant ?? null) === (meta.ggufVariant ?? null)
            ? current
            : { id: value, meta, originModel: activeModel ?? null },
        );
        return;
      }
      setPendingDownload(null);
      if (meta?.source === "external" || isExternalModelId(value)) {
        setActionError("Manage API access for external models under Connected models.");
        onSettled();
        return;
      }
      if (isNpuModelId(value)) {
        await loadNpuModel(value, {
          forceReload: meta?.forceReload,
          config: meta?.config,
        });
        onLastLoadChanged?.();
        onSettled();
        return;
      }
      try {
        await selectModel(localSelection(value, meta));
        onLastLoadChanged?.();
        onSettled();
      } catch (err: unknown) {
        setActionError(loadErrorMessage(err, "Failed to load model"));
      }
    },
    [
      selectModel,
      loadNpuModel,
      onSettled,
      onLastLoadChanged,
      activeModel,
      unloading,
    ],
  );

  useLoadAfterDownload(
    pendingDownload,
    setPendingDownload,
    activeModel ?? null,
    (id, meta) => {
      handlePick(id, meta);
    },
    setActionError,
  );

  const handleEject = useCallback(
    (modelId?: string) => {
      setPendingDownload(null);
      if (modelId) {
        ejectModel(modelId).then(() => onSettled());
      } else {
        onUnloadActive();
      }
    },
    [ejectModel, onSettled, onUnloadActive],
  );

  const busy = modelLoading || unloading;

  const { id: effectiveModel, ggufVariant: activeGgufVariant } =
    monitorSelection(activeModel);
  const isLoaded = Boolean(activeModel);
  const runtimeIsResident =
    isLoaded &&
    runtimeCheckpoint != null &&
    publicModelId(runtimeCheckpoint) === effectiveModel &&
    (!(runtimeVariant && activeGgufVariant) ||
      ggufVariantsMatch(runtimeVariant, activeGgufVariant));

  // Apart from `open`: the picker keeps its rows as long as the handlers stay the same.
  const closedSource = useMemo<ComposerModelPickerSource>(
    () => ({
      models,
      loraModels,
      lorasFromChatStore: true,
      externalModels: NO_EXTERNAL_MODELS,
      onPick: (value, meta) => {
        handlePick(value, meta);
      },
      // Page unload skips the load guard; a mid-load replacement would land after it.
      eject: (modelId) => {
        if (!busy) {
          handleEject(modelId);
        }
      },
      ejectAll: () => {
        if (!busy) {
          onEjectAll?.();
        }
      },
      externalConnections: NO_CONNECTIONS,
      open: false,
      onOpenChange: setSelectorOpen,
      configRequest,
      onConfigRequestAdopted: onConfigRequestAdopted ?? (() => undefined),
      onFoldersChange: refreshLocalModels,
      onModelsChange: () => {
        refresh();
        refreshLocalModels();
      },
      deleteDisabled: modelLoading,
      activeModelConfig: runtimeIsResident ? runtimeConfig : null,
      // Pass only the file the server holds: two files can share the monitor's stem.
      activeModelCheckpoint:
        runtimeIsResident && runtimeCheckpoint === residentCheckpoint
          ? runtimeCheckpoint
          : null,
      loadedContextLength: runtimeIsResident ? loadedContextLength : null,
      loaded: isLoaded,
      connections: false,
      selection: {
        id: effectiveModel,
        ggufVariant: isLoaded ? activeGgufVariant : null,
        loaded: isLoaded && !busy,
        loading: busy,
        placeholder: "Load models",
      },
    }),
    [
      models,
      loraModels,
      handlePick,
      busy,
      handleEject,
      onEjectAll,
      configRequest,
      onConfigRequestAdopted,
      refreshLocalModels,
      refresh,
      modelLoading,
      runtimeIsResident,
      runtimeConfig,
      runtimeCheckpoint,
      residentCheckpoint,
      loadedContextLength,
      isLoaded,
      effectiveModel,
      activeGgufVariant,
    ],
  );
  const pickerSource = useMemo(
    () => ({ ...closedSource, open: selectorOpen && !unloading }),
    [closedSource, selectorOpen, unloading],
  );

  return (
    <div className="flex min-w-0 max-w-full flex-wrap items-center gap-1">
      <div className="ml-1.5 min-w-0 max-w-[62vw] md:max-w-none">
        <ComposerModelPickerContext.Provider value={pickerSource}>
          <ComposerModelPicker side="bottom" align="start" />
        </ComposerModelPickerContext.Provider>
      </div>
      {actionError ? (
        <ModelLoadError
          message={actionError}
          onDismiss={() => setActionError(null)}
        />
      ) : null}
    </div>
  );
}, ["onSettled", "onUnloadActive", "onConfigRequestAdopted", "onEjectAll"]);
