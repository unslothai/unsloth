// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DownloadOffer } from "@/features/media-catalog";
import type { AssetRuntime } from "./use-required-assets-download";
import type { MediaStudioPage } from "../hooks/use-media-companion-bytes";
import type { ModelInventoryFormat } from "../inventory";
import type { HubModelRunSelection } from "../lib/model-run-selection";
import { GgufDownloadCard } from "./gguf-download-card";
import { MlxPrecisionCard } from "./mlx-precision-card";
import { SafetensorsDownloadCard } from "./safetensors-download-card";

export function DownloadSection({
  repoId,
  isGguf,
  isDownloaded,
  isPartial = false,
  partialTransport = null,
  partialResumable = false,
  companionPrefetch = false,
  modelFormat,
  isActive,
  activeQuant,
  preferredGgufFile = null,

  preferredGgufFileIntent = 0,
  startQuant = null,
  startTool = null,
  isLoadingThisModel,
  gpuGb,
  gpuCount,
  audioCppCardGb,
  systemRamGb,
  unifiedLoadBudgetGb,
  cachePath,
  knownBytes,
  knownTotalBytes,
  onRun,
  onConfigure,
  configureIntent,
  onRunCheckpoint,
  onRunPlanned,
  runPending = false,
  onChange,
  showMemoryBar = true,
  mediaPage,
  assetRuntime,
  untagged,
  revision,
  isMlx = false,
  foldersOnly = false,
  onRunPrecision,
  onConfigurePrecision,
  loadId,
}: {
  repoId: string;
  isGguf: boolean;
  isDownloaded: boolean;
  isPartial?: boolean;
  partialTransport?: string | null;
  partialResumable?: boolean;
  companionPrefetch?: boolean;
  modelFormat?: ModelInventoryFormat | null;
  isActive: boolean;
  activeQuant: string | null;
  preferredGgufFile?: string | null;

  preferredGgufFileIntent?: number;
  startQuant?: string | null;
  startTool?: string | null;
  isLoadingThisModel: boolean;
  gpuGb?: number;
  gpuCount?: number;
  audioCppCardGb?: number;
  systemRamGb?: number;
  unifiedLoadBudgetGb?: number | null;
  cachePath?: string | null;
  knownBytes?: number | null;
  knownTotalBytes?: number | null;
  onRun?: (selection: HubModelRunSelection) => void;
  onConfigure?: (selection: HubModelRunSelection) => void;
  configureIntent?: number;
  onRunCheckpoint?: (filename: string) => void;
  /** Run for a model whose download plan has nothing left. */
  onRunPlanned?: (offer?: DownloadOffer) => void;
  runPending?: boolean;
  onChange?: () => void;
  /** False for diffusion/audio/video GGUFs, which don't load through llama.cpp. */
  showMemoryBar?: boolean;
  mediaPage?: MediaStudioPage;
  assetRuntime?: AssetRuntime;
  untagged?: boolean;
  revision?: string;
  isMlx?: boolean;
  /** Only precision folders download, not the repo card's root checkpoint. */
  foldersOnly?: boolean;
  onRunPrecision?: (selection: HubModelRunSelection) => void;
  onConfigurePrecision?: (selection: HubModelRunSelection) => void;
  /** The cached copy's load id: a root update check judges that copy. */
  loadId?: string | null;
}) {
  if (isGguf || preferredGgufFile) {
    return (
      <GgufDownloadCard
        repoId={repoId}
        isActive={isActive}
        activeQuant={activeQuant}
        preferredFile={preferredGgufFile}
        preferredFileIntent={preferredGgufFileIntent}
        startQuant={startQuant}
        startTool={startTool}
        isLoadingThisModel={isLoadingThisModel}
        gpuGb={gpuGb}
        gpuCount={gpuCount}
        audioCppCardGb={audioCppCardGb}
        systemRamGb={systemRamGb}
        unifiedLoadBudgetGb={unifiedLoadBudgetGb}
        cachePath={cachePath}
        isPartial={isPartial}
        onRun={onRun}
        onConfigure={onConfigure}
        configureIntent={configureIntent}
        runPending={runPending}
        onChange={onChange}
        showMemoryBar={showMemoryBar}
        mediaPage={mediaPage}
      />
    );
  }
  const repoCard = (
    <SafetensorsDownloadCard
      assetRuntime={assetRuntime}
      untagged={untagged}
      revision={revision}
      repoId={repoId}
      isDownloaded={isDownloaded && !foldersOnly}
      holdsFolders={foldersOnly}
      isPartial={isPartial}
      partialTransport={partialTransport}
      partialResumable={partialResumable}
      companionPrefetch={companionPrefetch}
      modelFormat={modelFormat}
      isActive={isActive}
      isLoadingThisModel={isLoadingThisModel}
      cachePath={cachePath}
      knownBytes={knownBytes}
      knownTotalBytes={knownTotalBytes}
      onRun={onRun && !foldersOnly ? () => onRun({}) : undefined}
      onConfigure={
        onConfigure && !foldersOnly ? () => onConfigure({}) : undefined
      }
      configureIntent={configureIntent}
      onRunCheckpoint={onRunCheckpoint}
      onRunPlanned={onRunPlanned}
      runPending={runPending}
      onChange={onChange}
      checkMlxUpdate={isMlx}
      loadId={loadId}
    />
  );
  if (!isMlx) return repoCard;
  return (
    <div className="flex w-full flex-col gap-2">
      <MlxPrecisionCard
        repoId={repoId}
        onRun={onRunPrecision}
        onConfigure={onConfigurePrecision}
        configureIntent={foldersOnly ? configureIntent : undefined}
        runPending={runPending}
        cachePath={cachePath}
        activeQuant={activeQuant}
        isLoadingThisModel={isLoadingThisModel}
      />
      {repoCard}
    </div>
  );
}
