// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  buildExternalModelId,
  chatLocalModelOptions,
  chatModelLoaded,
  isDecisionConnection,
  connectionModelLabel,
  useClaudeAgentModelNames,
  useChatModelRuntime,
  useChatActive,
  useExternalProvidersStore,
  useModelDisplayNamesVersion,
  useChatRuntimeStore,
} from "@/features/chat";
import {
  type ComposerModelPickerSource,
  ComposerModelPickerContext,
} from "@/components/assistant-ui/composer-model-picker/context";
import { isExternalModelId } from "@/features/chat/external-providers";
import { useDeviceInventorySources } from "@/features/hub";
import { useActiveModelConfig } from "@/features/model-picker/hooks/use-active-model-config";
import type {
  DeletedModelRef,
  ExternalConnectionRef,
  ExternalModelOption,
  LoraModelOption,
  ModelOption,
  ModelSelectorChangeMeta,
} from "@/features/model-picker";
import { resolveInitialConfig } from "@/features/model-picker/model-config/per-model-config";
import { type ReactNode, useCallback, useMemo, useState } from "react";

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

/** Side chat sits under the main chat page's picker context but mounts its own chip; isolate open state here. */
export function SideChatComposerModelPickerProvider({
  children,
}: {
  children: ReactNode;
}) {
  const chatActive = useChatActive();
  const [selectorOpen, setSelectorOpen] = useState(false);
  const {
    selectModel,
    ejectModel,
    ejectAllModels,
    refresh,
  } = useChatModelRuntime();
  const modelsFromStore = useChatRuntimeStore((s) => s.models);
  const lorasFromStore = useChatRuntimeStore((s) => s.loras);
  const inferenceCheckpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const activeGgufVariant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const modelLoading = useChatRuntimeStore((s) => s.modelLoading);
  const loadedContextLength = useChatRuntimeStore((s) => s.loadedContextLength);
  const residentCheckpoint = useChatRuntimeStore((s) => s.residentCheckpoint);
  const providers = useExternalProvidersStore((s) => s.providers);
  const connectionsEnabled = useExternalProvidersStore(
    (s) => s.connectionsEnabled,
  );
  const modelNamesVersion = useModelDisplayNamesVersion();
  const claudeAgentNames = useClaudeAgentModelNames((state) => state.names);
  const {
    config: activeModelConfig,
  } = useActiveModelConfig();
  const localModelInventory = useDeviceInventorySources(["localModels"], {
    enabled: chatActive,
  });
  const refreshLocalModels = useCallback(() => {
    void localModelInventory.refresh();
  }, [localModelInventory.refresh]);

  const models = useMemo<ModelOption[]>(
    () =>
      modelsFromStore.map(({ id, name, description, isGguf }) => ({
        id,
        name,
        description,
        isGguf,
      })),
    [modelsFromStore],
  );
  const localModels = useMemo<LoraModelOption[]>(
    () => chatLocalModelOptions(localModelInventory.localModels.rows),
    [localModelInventory.localModels.rows],
  );
  const loraModels = useMemo<LoraModelOption[]>(
    () => [
      ...lorasFromStore.map((lora) => ({
        id: lora.id,
        name: lora.name,
        baseModel: lora.baseModel,
        updatedAt: lora.updatedAt,
        source: lora.source,
        exportType: lora.exportType,
        sizeBytes: lora.sizeBytes,
        audioType: lora.audioType,
        ggufBase: lora.ggufBase,
      })),
      ...localModels,
    ],
    [lorasFromStore, localModels],
  );
  const externalModels = useMemo<ExternalModelOption[]>(
    () =>
      (connectionsEnabled ? providers : [])
        .filter((provider) => !isDecisionConnection(provider))
        .flatMap((provider) =>
          provider.models.map((model) => ({
            id: buildExternalModelId(provider.id, model),
            name: connectionModelLabel(
              provider.providerType,
              model,
              claudeAgentNames,
            ),
            providerId: provider.id,
            providerName: provider.name,
            providerType: provider.providerType,
          })),
        ),
    [connectionsEnabled, providers, modelNamesVersion, claudeAgentNames],
  );
  const externalConnections = useMemo<ExternalConnectionRef[]>(
    () =>
      connectionsEnabled
        ? providers.map(({ id, name, providerType, availableModels }) => ({
            id,
            name,
            providerType,
            availableModels,
          }))
        : [],
    [connectionsEnabled, providers],
  );

  const refreshModelLists = useCallback(
    (deletedModel?: DeletedModelRef) => {
      const { checkpoint } = useChatRuntimeStore.getState().params;
      const variant = useChatRuntimeStore.getState().activeGgufVariant;
      if (
        modelMatchesDeleted(
          { id: checkpoint, ggufVariant: variant },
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

  const handlePick = useCallback(
    (value: string, meta: ModelSelectorChangeMeta) => {
      const store = useChatRuntimeStore.getState();
      const currentCheckpoint = store.params.checkpoint;
      const currentVariant = store.activeGgufVariant;
      const remembered =
        meta.config || meta.source === "external"
          ? null
          : resolveInitialConfig(value, meta.ggufVariant);
      void selectModel({
        id: value,
        loadId: meta.loadId,
        source: meta.source,
        isLora: meta.isLora,
        ggufVariant:
          meta.ggufVariant !== undefined
            ? meta.ggufVariant
            : value === currentCheckpoint
              ? (currentVariant ?? undefined)
              : undefined,
        isDownloaded: meta.isDownloaded,
        expectedBytes: meta.expectedBytes,
        downloadPresentation: meta.downloadPresentation,
        isGguf: meta.isGguf,
        isVision: meta.isVision,
        isDiffusion: meta.isDiffusion,
        config:
          meta.config ??
          (remembered?.remembered ? remembered.config : undefined),
        nativePathToken: meta.nativePathToken,
        nativePathExpiresAtMs: meta.nativePathExpiresAtMs,
        forceReload: meta.forceReload,
        pickedInChat: store.chatOwnsModel,
      });
      setSelectorOpen(false);
    },
    [selectModel],
  );

  const pickerSource = useMemo<ComposerModelPickerSource>(
    () => ({
      models,
      loraModels,
      lorasFromChatStore: true,
      externalModels,
      externalConnections,
      onPick: handlePick,
      eject: (modelId) => {
        void ejectModel(modelId);
      },
      ejectAll: () => {
        void ejectAllModels();
      },
      open: chatActive && selectorOpen,
      onOpenChange: (open) => setSelectorOpen(chatActive && open),
      configRequest: null,
      onConfigRequestAdopted: () => undefined,
      onFoldersChange: refreshLocalModels,
      onModelsChange: refreshModelLists,
      deleteDisabled: modelLoading,
      activeModelConfig: activeModelConfig ?? null,
      loadedContextLength: loadedContextLength ?? null,
      loaded: chatModelLoaded({
        checkpoint: inferenceCheckpoint,
        modelLoading,
        isExternalModel: isExternalModelId(inferenceCheckpoint),
        residentCheckpoint,
      }),
    }),
    [
      models,
      loraModels,
      externalModels,
      externalConnections,
      handlePick,
      ejectModel,
      ejectAllModels,
      chatActive,
      selectorOpen,
      refreshLocalModels,
      refreshModelLists,
      modelLoading,
      activeModelConfig,
      loadedContextLength,
      inferenceCheckpoint,
      residentCheckpoint,
    ],
  );

  return (
    <ComposerModelPickerContext.Provider value={pickerSource}>
      {children}
    </ComposerModelPickerContext.Provider>
  );
}