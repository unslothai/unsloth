// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { memo, useLayoutEffect, useMemo, useState } from "react";
import { modelConfigInstanceKey } from "../model-config/config-signature";
import {
  adoptResidentSnapshotSettings,
  modelConfigTarget,
  residentModelConfigTarget,
  settingsKeyedPick,
} from "../model-config/model-config-handoff";
import { cachedRepoConfigId } from "../model-config/model-identity";
import {
  type PerModelConfig,
  resolveResidentInitialConfig,
} from "../model-config/per-model-config";
import { ModelConfigPage } from "./model-config-page";
import type { ModelSelectorChangeMeta } from "./model-selector/types";

interface SidebarModelConfigProps {
  modelId: string;
  ggufVariant: string | null;
  isGguf: boolean;
  isLora: boolean;
  isDiffusion: boolean;
  nativeContextLength: number | null;
  loadedContextLength: number | null;
  loadedConfig: PerModelConfig;
  onReload: (config: PerModelConfig) => void;
}

// After commit, before paint: the page reads settings once on mount, so it waits for the move.
function useSnapshotSettingsAdopted(
  modelId: string,
  ggufVariant: string | null | undefined,
): boolean {
  const adoptKey = `${modelId}\n${ggufVariant ?? ""}`;
  const [adopted, setAdopted] = useState<string | null>(null);
  useLayoutEffect(() => {
    if (adopted === adoptKey) return;
    adoptResidentSnapshotSettings(modelId, ggufVariant);
    setAdopted(adoptKey);
  }, [adoptKey, adopted, modelId, ggufVariant]);
  return adopted === adoptKey;
}

// The chat page re-renders on every event.
export const SidebarModelConfig = memo(function SidebarModelConfig({
  modelId,
  ggufVariant,
  isGguf,
  isLora,
  isDiffusion,
  nativeContextLength,
  loadedContextLength,
  loadedConfig,
  onReload,
}: SidebarModelConfigProps) {
  const target = useMemo(
    () =>
      residentModelConfigTarget({
        modelId,
        ggufVariant,
        isGguf,
        isLora,
        contextLength: nativeContextLength,
      }),
    [modelId, ggufVariant, isGguf, isLora, nativeContextLength],
  );
  if (!useSnapshotSettingsAdopted(modelId, target.ggufVariant)) return null;

  return (
    <ModelConfigPage
      key={modelConfigInstanceKey(modelId, target.ggufVariant, loadedConfig)}
      target={target}
      onRun={onReload}
      loadedConfig={loadedConfig}
      loadedContextLength={loadedContextLength}
      variant="sidebar"
      isDiffusion={isDiffusion}
    />
  );
});

interface SidebarFailedLoadConfigProps {
  id: string;
  displayName?: string;
  meta: ModelSelectorChangeMeta;
  onLoad: (config: PerModelConfig, isDiffusion?: boolean) => void;
}

// Keyed like the resident panel, so edits save to its settings.
export const SidebarFailedLoadConfig = memo(function SidebarFailedLoadConfig({
  id,
  displayName,
  meta,
  onLoad,
}: SidebarFailedLoadConfigProps) {
  const target = useMemo(() => {
    const keyed = settingsKeyedPick(id, meta);
    return modelConfigTarget(keyed.id, keyed.meta, displayName);
  }, [id, meta, displayName]);
  // Resolving a bare repo snapshot would migrate records.
  const initialConfig = useMemo(() => {
    if (cachedRepoConfigId(id, null)) {
      return null;
    }
    const resolved = resolveResidentInitialConfig(id, meta.ggufVariant ?? null);
    return resolved.remembered ? resolved.config : null;
  }, [id, meta.ggufVariant]);

  if (!useSnapshotSettingsAdopted(id, meta.ggufVariant)) return null;

  return (
    <div className="flex flex-col gap-3">
      <div className="rounded-lg bg-amber-500/[0.08] px-3 py-2 text-ui-12 leading-[1.4]">
        <p className="truncate font-medium text-foreground">
          {target.displayName}
        </p>
        <p className="mt-0.5 text-ui-11 text-muted-foreground">
          Last load failed. Adjust its settings below and load again.
        </p>
      </div>
      <ModelConfigPage
        key={modelConfigInstanceKey(
          target.configId ?? target.id,
          target.ggufVariant,
          null,
        )}
        target={target}
        onRun={onLoad}
        loadedConfig={null}
        initialConfig={initialConfig}
        variant="sidebar"
        isDiffusion={meta.isDiffusion}
      />
    </div>
  );
});
