// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ComposerModelPicker } from "@/components/assistant-ui/composer-model-picker/composer-model-picker";
import {
  type ComposerModelPickerSource,
  ComposerModelPickerContext,
} from "@/components/assistant-ui/composer-model-picker/context";
import {
  buildExternalModelId,
  chatLocalModelOptions,
  isDecisionConnection,
  providerModelDisplayName,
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
import { taskPickRejection } from "./task-model-pick";

/** Chat's model picker, choosing what a task runs on: a pick is remembered, never loaded. */
export function TaskModelPicker({
  value,
  onChange,
  disabled,
}: {
  value: string | null;
  onChange: (model: string | null) => void;
  disabled?: boolean;
}): ReactElement {
  const t = useT();
  const modelNamesVersion = useModelDisplayNamesVersion();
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
      ...lorasFromStore.map(
        ({ id, name, baseModel, updatedAt, source, exportType, ggufBase }) => ({
          id,
          name,
          baseModel,
          updatedAt,
          source,
          exportType,
          ggufBase,
        }),
      ),
      ...chatLocalModelOptions(inventory.localModels.rows),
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
            name: providerModelDisplayName(provider.providerType, model),
            providerId: provider.id,
            providerName: provider.name,
            providerType: provider.providerType,
          })),
        ),
    [connectionsEnabled, providers, modelNamesVersion],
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

  const source = useMemo<ComposerModelPickerSource>(
    () => ({
      models,
      loraModels,
      externalModels,
      externalConnections,
      onPick: (id: string, meta: ModelSelectorChangeMeta) => {
        setOpen(false);
        const rejection = taskPickRejection(meta);
        if (rejection) {
          toast.error(
            t(
              rejection === "incompatible"
                ? "scheduledTasks.form.modelIncompatible"
                : "scheduledTasks.form.modelMissing",
              { model: id },
            ),
          );
          return;
        }
        onChange(id);
      },
      eject: () => undefined,
      ejectAll: () => undefined,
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
      selection: {
        id: value ?? "",
        ggufVariant: null,
        placeholder: t("scheduledTasks.form.modelLoaded"),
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
      t,
    ],
  );

  return (
    <ComposerModelPickerContext.Provider value={source}>
      <ComposerModelPicker side="bottom" align="end" />
    </ComposerModelPickerContext.Provider>
  );
}
