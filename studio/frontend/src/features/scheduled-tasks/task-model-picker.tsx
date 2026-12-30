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
}: {
  value: string | null;
  onChange: (model: string | null) => void;
  disabled?: boolean;
  placeholder?: string;
  align?: "start" | "end";
}): ReactElement {
  const t = useT();
  const modelNamesVersion = useModelDisplayNamesVersion();
  const claudeAgentNames = useClaudeAgentModelNames((state) => state.names);
  const [open, setOpen] = useState(false);
  const modelsFromStore = useChatRuntimeStore((s) => s.models);
  const lorasFromStore = useChatRuntimeStore((s) => s.loras);
  const providers = useExternalProvidersStore((s) => s.providers);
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
      providers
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
    [providers, modelNamesVersion, claudeAgentNames],
  );
  const externalConnections = useMemo<ExternalConnectionRef[]>(
    () =>
      providers.map(({ id, name, providerType, availableModels }) => ({
        id,
        name,
        providerType,
        availableModels,
      })),
    [providers],
  );

  // Apart from `open`: the picker keeps its rows as long as the handlers stay the same.
  const closedSource = useMemo<ComposerModelPickerSource>(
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
      eject: () => undefined,
      ejectAll: () => undefined,
      open: false,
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
      listsAudioChat: true,
      selection: {
        ...taskModelSelection(value),
        placeholder: placeholder ?? t("scheduledTasks.form.modelLoaded"),
      },
    }),
    [
      models,
      loraModels,
      externalModels,
      externalConnections,
      disabled,
      refreshLocal,
      value,
      onChange,
      placeholder,
      t,
    ],
  );
  const source = useMemo(
    () => ({ ...closedSource, open: open && !disabled }),
    [closedSource, open, disabled],
  );

  return (
    <ComposerModelPickerContext.Provider value={source}>
      <ComposerModelPicker side="bottom" align={align} />
    </ComposerModelPickerContext.Provider>
  );
}, ["onChange"]);
