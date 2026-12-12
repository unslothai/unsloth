// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  CachedGgufRepo,
  CachedModelRepo,
  LocalModelInfo,
} from "@/features/chat";
import {
  type CachedInventoryRow,
  type LocalInventoryRow,
  type LocalSource,
  epochMillisecondsToSeconds,
  isHiddenModelId,
  studioPageForTask,
  useHubInventory,
} from "@/features/hub";
import { useMemo } from "react";
import { pickerLocalCacheSnapshots } from "./local-cache-snapshot";
import { oneFileModelRepos } from "./one-file-models";
import {
  allowedHiddenModelIdMatches,
  umbrellaFolderRowAllowed,
} from "../components/model-selector/audio-picker-policy";
import {
  type FamilyOverrideArtifactKind,
  taskOpaqueArtifactSupportsFamilyOverride,
} from "../components/model-selector/family-override";

const PICKER_LOCAL_SOURCES: ReadonlySet<LocalSource> = new Set([
  "lmstudio",
  "omlx",
  "models_dir",
  "ollama",
  "hermes",
  "custom",
]);

function isListableCachedRow(row: CachedInventoryRow): boolean {
  return !row.liveDownload;
}

function toCachedGgufRepo(row: CachedInventoryRow): CachedGgufRepo {
  return {
    repo_id: row.repoId,
    load_id: row.loadId,
    size_bytes: row.bytes,
    total_size_bytes: row.totalBytes,
    cache_path: row.cachePath ?? "",
    last_modified: epochMillisecondsToSeconds(row.lastModified),
    has_vision: row.capabilities.supportsVision,
    partial: row.partial,
    partial_resumable: row.partialResumable,
    task: row.task ?? null,
    audio_type: row.audioType ?? null,
    audio_workflows: row.audioWorkflows ?? null,
    audio_tools: row.audioTools ?? null,
    has_variant_state: row.hasVariantState ?? false,
    format_variant: row.formatVariant ?? null,
  };
}

function toCachedModelRepo(row: CachedInventoryRow, opaqueKind?: FamilyOverrideArtifactKind): CachedModelRepo {
  return {
    repo_id: row.repoId,
    load_id: row.loadId,
    // Else the delete hits the active cache.
    cache_path: row.cachePath,
    size_bytes: row.bytes,
    total_size_bytes: row.totalBytes,
    model_format: row.modelFormat,
    format_variant: row.formatVariant ?? null,
    opaque: taskOpaqueArtifactSupportsFamilyOverride(row.task, row.artifact, opaqueKind),
    last_modified: epochMillisecondsToSeconds(row.lastModified),
    partial: row.partial,
    partial_resumable: row.partialResumable,
    task: row.task ?? null,
    audio_type: row.audioType ?? null,
    audio_workflows: row.audioWorkflows ?? null,
    audio_tools: row.audioTools ?? null,
    tags: row.tags,
    library_name: row.libraryName,
    // Single-file checkpoints fail as pipelines; undefined reads as full pipeline.
    single_file: row.singleFile ?? false,
    capabilities: { requires_variant: row.capabilities.requiresVariant },
  };
}

function toLocalModelInfo(row: LocalInventoryRow, opaqueKind?: FamilyOverrideArtifactKind): LocalModelInfo {
  return {
    id: row.loadId,
    load_id: row.loadId,
    display_name: row.displayName ?? row.title,
    path: row.path,
    source: row.source as LocalModelInfo["source"],
    model_id: row.modelId ?? row.repoId,
    model_format: row.modelFormat,
    opaque: taskOpaqueArtifactSupportsFamilyOverride(row.task, row.artifact, opaqueKind),
    updated_at: epochMillisecondsToSeconds(row.updatedAt),
    task: row.task ?? null,
    audio_type: row.audioType ?? null,
    audio_workflows: row.audioWorkflows ?? null,
    audio_tools: row.audioTools ?? null,
    partial: row.partial,
  };
}

export interface ChatPickerInventory {
  cachedGguf: CachedGgufRepo[];
  cachedModels: CachedModelRepo[];
  cachedReady: boolean;
  localModels: LocalModelInfo[];
  refreshInventory: () => Promise<void>;
  refreshInventoryIfOlderThan: (maxAgeMs: number) => Promise<void>;
}

export function useChatPickerInventory(
  options: {
    enabled?: boolean;
    allowedHiddenModelIds?: ReadonlySet<string>;
    opaqueKind?: FamilyOverrideArtifactKind;
  } = {},
): ChatPickerInventory {
  const inventory = useHubInventory({
    kind: "models",
    enabled: options.enabled,
    includeLocal: true,
    includeUmbrellaFolders: true,
  });

  const cachedGguf = useMemo(
    () =>
      inventory.cachedRows
        .filter(
          (row) =>
            row.modelFormat === "gguf" &&
            isListableCachedRow(row) &&
            umbrellaFolderRowAllowed(row, options.allowedHiddenModelIds) &&
            (!isHiddenModelId(row.repoId) ||
              allowedHiddenModelIdMatches(
                options.allowedHiddenModelIds,
                row.repoId,
              )),
        )
        .map(toCachedGgufRepo),
    [inventory.cachedRows, options.allowedHiddenModelIds],
  );
  const cachedModels = useMemo(
    () => [
      ...inventory.cachedRows
        .filter(
          (row) =>
            row.modelFormat !== "gguf" &&
            isListableCachedRow(row) &&
            // sd.cpp companion mirrors look like unclassified chat repos.
            !row.companion &&
            // Borrowed GGUF base repos look torn; clicking one fetches the full denoiser.
            !row.companionPrefetch &&
            (!isHiddenModelId(row.repoId) ||
              allowedHiddenModelIdMatches(
                options.allowedHiddenModelIds,
                row.repoId,
              )),
        )
        .map((row) => toCachedModelRepo(row, options.opaqueKind)),
      ...oneFileModelRepos(inventory.localRows),
    ],
    [
      inventory.cachedRows,
      inventory.localRows,
      options.allowedHiddenModelIds,
      options.opaqueKind,
    ],
  );
  const cacheSnapshots = useMemo(
    () =>
      pickerLocalCacheSnapshots(
        inventory.localRows,
        inventory.cachedRows,
        inventory.hfCacheGgufLoadIds,
      ),
    [inventory.localRows, inventory.cachedRows, inventory.hfCacheGgufLoadIds],
  );
  const localModels = useMemo(
    () =>
      inventory.localRows
        .filter(
          (row) =>
            !(row.modelFormat === "gguf" && row.partial) &&
            (PICKER_LOCAL_SOURCES.has(row.source) || cacheSnapshots.has(row)) &&
            // toLocalModelInfo drops capabilities, so guard here.
            (row.capabilities.canChat ||
              studioPageForTask(row.task) !== undefined ||
              taskOpaqueArtifactSupportsFamilyOverride(row.task, row.artifact, options.opaqueKind)) &&
            (!isHiddenModelId(row.modelId, row.repoId, row.path) ||
              allowedHiddenModelIdMatches(
                options.allowedHiddenModelIds,
                row.modelId,
                row.repoId,
              )),
        )
        .map((row) => toLocalModelInfo(row, options.opaqueKind)),
    [inventory.localRows, cacheSnapshots, options.allowedHiddenModelIds, options.opaqueKind],
  );

  return {
    cachedGguf,
    cachedModels,
    cachedReady: inventory.downloadedReady,
    localModels,
    refreshInventory: inventory.refreshInventory,
    refreshInventoryIfOlderThan: inventory.refreshInventoryIfOlderThan,
  };
}
