// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { memo, useMemo } from "react";
import { modelConfigInstanceKey } from "../model-config/config-signature";
import {
  modelConfigTarget,
  residentModelConfigTarget,
} from "../model-config/model-config-handoff";
import type { PerModelConfig } from "../model-config/per-model-config";
import { ModelConfigPage } from "./model-config-page";
import type { ModelSelectorChangeMeta } from "./model-selector/types";

interface SidebarModelConfigProps {
  modelId: string;
  loadId?: string | null;
  displayName?: string | null;
  ggufVariant: string | null;
  isGguf: boolean;
  isLora: boolean;
  isDiffusion: boolean;
  source?: ModelSelectorChangeMeta["source"];
  isDownloaded?: boolean;
  nativePathToken?: string | null;
  nativeContextLength: number | null;
  loadedContextLength: number | null;
  loadedConfig: PerModelConfig | null;
  failedLoadNotice?: boolean;
  onReload: (config: PerModelConfig) => void;
}

// Memoized: the chat page re-renders it on every event, even with the panel collapsed.
export const SidebarModelConfig = memo(function SidebarModelConfig({
  modelId,
  loadId = null,
  displayName = null,
  ggufVariant,
  isGguf,
  isLora,
  isDiffusion,
  source = "local",
  isDownloaded = true,
  nativePathToken = null,
  nativeContextLength,
  loadedContextLength,
  loadedConfig,
  failedLoadNotice = false,
  onReload,
}: SidebarModelConfigProps) {
  const target = useMemo(
    () =>
      loadedConfig != null
        ? residentModelConfigTarget({
            modelId,
            ggufVariant,
            isGguf,
            isLora,
            contextLength: nativeContextLength,
          })
        : modelConfigTarget(
            modelId,
            {
              source,
              isLora,
              loadId: loadId ?? undefined,
              ggufVariant: ggufVariant ?? undefined,
              isGguf,
              isDiffusion,
              isDownloaded,
              nativePathToken: nativePathToken ?? undefined,
              contextLength: nativeContextLength,
            },
            displayName ?? undefined,
          ),
    [
      loadedConfig,
      modelId,
      loadId,
      displayName,
      ggufVariant,
      isGguf,
      isLora,
      isDiffusion,
      source,
      isDownloaded,
      nativePathToken,
      nativeContextLength,
    ],
  );

  return (
    <div className="flex flex-col gap-3">
      {failedLoadNotice && (
        <div className="rounded-lg bg-amber-500/[0.08] px-3 py-2 text-ui-12 leading-[1.4] text-nav-fg/80">
          <p className="truncate font-medium text-foreground">
            {target.displayName}
          </p>
          <p className="mt-0.5 text-ui-11 text-muted-foreground">
            Last load failed — adjust context or memory settings below and load
            again.
          </p>
        </div>
      )}
      <ModelConfigPage
        key={modelConfigInstanceKey(
          target.configId ?? target.id,
          target.ggufVariant,
          loadedConfig,
        )}
        target={target}
        onRun={onReload}
        loadedConfig={loadedConfig}
        loadedContextLength={loadedContextLength}
        variant="sidebar"
        isDiffusion={isDiffusion}
      />
    </div>
  );
});
