// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { steady } from "@/lib/steady";
import { ComposerModelPicker } from "@/components/assistant-ui/composer-model-picker/composer-model-picker";
import {
  type ComposerModelPickerSource,
  ComposerModelPickerContext,
} from "@/components/assistant-ui/composer-model-picker/context";
import {
  buildExternalModelId,
  chatLocalModelOptions,
  isDecisionConnection,
  connectionModelLabel,
  useClaudeAgentModelNames,
  useChatRuntimeStore,
  useExternalProvidersStore,
  useModelDisplayNamesVersion,
} from "@/features/chat";
import { useDeviceInventorySources } from "@/features/hub";
import type {
  ExternalConnectionRef,
  ExternalModelOption,
  LoraModelOption,
  ModelOption,
  ModelSelectorChangeMeta,
} from "@/features/model-picker";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { type ReactElement, useMemo, useState } from "react";
import {
  type TaskPickRejection,
  isHubRepoId,
  isTaskLocalRow,
  taskModelSelection,
  taskLoraOption,
  taskModelValue,
  taskPickRejection,
} from "./task-model-pick";

const REJECTION_MESSAGE = {
  incompatible: "scheduledTasks.form.modelIncompatible",
  missing: "scheduledTasks.form.modelMissing",
  adapter: "scheduledTasks.form.modelAdapter",
} as const satisfies Record<TaskPickRejection, string>;

export function useTaskModelMissing(value: string | null): boolean {
  const inventory = useDeviceInventorySources([
    "localModels",
    "cachedGguf",
    "cachedModels",
    "unslothModels",
  ]);
  const { localModels, cachedGguf, cachedModels, unslothModels } = inventory;
  const loras = useChatRuntimeStore((s) => s.loras);
  return useMemo(() => {
    const id = taskModelSelection(value).id;
    if (!id || !isHubRepoId(id)) return false;
    if (
      !(
        localModels.ready &&
        cachedGguf.ready &&
        cachedModels.ready &&
        unslothModels.ready
      )
    )
      return false;
    const wanted = id.toLowerCase();
    const has = (candidate: string | null | undefined) =>
      candidate?.toLowerCase() === wanted;
    return !(
      cachedGguf.rows.some((row) => has(row.repo_id) && !row.partial) ||
      cachedModels.rows.some((row) => has(row.repo_id) && !row.partial) ||
      localModels.rows.some((row) => has(row.id) || has(row.model_id)) ||
      unslothModels.rows.some((row) => has(row.id) || has(row.model_id)) ||
      loras.some((lora) => has(lora.id))
    );
  }, [value, localModels, cachedGguf, cachedModels, unslothModels, loras]);
}

export const TaskModelPicker = steady(function TaskModelPicker({
  value,
  onChange,
  disabled,
  placeholder,
  align = "end",
  gapAbove,
  ejects,
  loading,
  chevron,
  first,
  connectedSettings,
}: {
  value: string | null;
  onChange: (model: string | null) => void;
  disabled?: boolean;
  placeholder?: string;
  align?: "start" | "end";
  gapAbove?: number;
  ejects?: Pick<ComposerModelPickerSource, "eject" | "ejectAll">;
  loading?: boolean;
  chevron?: boolean;
} & Pick<ComposerModelPickerSource, "first" | "connectedSettings">): ReactElement {
  const t = useT();
  const modelNamesVersion = useModelDisplayNamesVersion();
  const claudeAgentNames = useClaudeAgentModelNames((state) => state.names);
  const [open, setOpen] = useState(false);
  const modelsFromStore = useChatRuntimeStore((s) => s.models);
  const lorasFromStore = useChatRuntimeStore((s) => s.loras);
  const providers = useExternalProvidersStore((s) => s.providers);
  const connectionsEnabled = useExternalProvidersStore(
    (s) => s.connectionsEnabled,
  );
  const inventory = useDeviceInventorySources(["localModels"]);
  const refreshLocal = inventory.refresh;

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
  const loraModels = useMemo<LoraModelOption[]>(
    () => [
      ...lorasFromStore.map(taskLoraOption),
      ...chatLocalModelOptions(
        inventory.localModels.rows.filter(isTaskLocalRow),
      ),
    ],
    [lorasFromStore, inventory.localModels.rows],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: the names version is the trigger.
  const externalModels = useMemo<ExternalModelOption[]>(
    () =>
      (connectionsEnabled ? providers : [])
        .filter((provider) => !isDecisionConnection(provider))
        .flatMap((provider) =>
          provider.models.map((model) => ({
            id: buildExternalModelId(provider.id, model),
            name: connectionModelLabel(provider.providerType, model, claudeAgentNames),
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

  const loadedModels = useChatRuntimeStore((s) => s.loadedModels);
  const loaded = useMemo(() => {
    const chosen = taskModelSelection(value);
    const id = chosen.id.toLowerCase();
    const quant = chosen.ggufVariant?.toLowerCase();
    return loadedModels.some(
      (model) =>
        [model.id, model.checkpoint].some((name) => name?.toLowerCase() === id) &&
        (!quant || !model.quant || model.quant.toLowerCase() === quant),
    );
  }, [value, loadedModels]);
  const eject = ejects?.eject;
  const ejectAll = ejects?.ejectAll;

  const source = useMemo<ComposerModelPickerSource>(
    () => ({
      models,
      loraModels,
      lorasFromChatStore: true,
      externalModels,
      externalConnections,
      onPick: (id: string, meta: ModelSelectorChangeMeta) => {
        setOpen(false);
        const rejection = taskPickRejection(meta);
        if (rejection) {
          toast.error(t(REJECTION_MESSAGE[rejection], { model: id }));
          return;
        }
        onChange(taskModelValue(id, meta));
      },
      eject: eject ?? (() => undefined),
      ejectAll: ejectAll ?? (() => undefined),
      open: open && !disabled,
      onOpenChange: (next) => setOpen(next && !disabled),
      configRequest: null,
      onConfigRequestAdopted: () => undefined,
      onFoldersChange: refreshLocal,
      onModelsChange: refreshLocal,
      deleteDisabled: true,
      activeModelConfig: null,
      loadedContextLength: null,
      loaded: false,
      downloadsDisabled: true,
      clearsTrigger: true,
      first,
      connectedSettings,
      listsAudioChat: true,
      selection: {
        ...taskModelSelection(value),
        ...(eject ? { loaded, ejectsAny: true } : {}),
        ...(loading ? { loading } : {}),
        chevron,
        placeholder: placeholder ?? t("scheduledTasks.form.modelLoaded"),
      },
    }),
    [
      models,
      loraModels,
      externalModels,
      externalConnections,
      open,
      disabled,
      refreshLocal,
      value,
      onChange,
      placeholder,
      eject,
      ejectAll,
      loaded,
      loading,
      chevron,
      first,
      connectedSettings,
      t,
    ],
  );

  return (
    <ComposerModelPickerContext.Provider value={source}>
      <ComposerModelPicker side="bottom" align={align} gapAbove={gapAbove} />
    </ComposerModelPickerContext.Provider>
  );
}, ["onChange"]);
