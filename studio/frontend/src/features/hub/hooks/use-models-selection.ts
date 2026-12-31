// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type InventoryResourceFormatHint,
  findCompleteHfCacheLocalRow,
  resolveInventoryResource,
} from "@/features/hub/inventory";
import type { HfModelResult } from "@/features/hub/hooks/use-hub-model-search";
import {
  useCallback,
  useDeferredValue,
  useMemo,
  useState,
} from "react";
import {
  discoverDetailSelectionId,
  resolveDiscoverSelection,
  resolveDownloadedSelection,
} from "../lib/selection-resolution";
import { isAudioCppFolderId } from "../../audio/audio-cpp-catalog";
import { useAudioModelLookup } from "../../audio/hooks/use-audio-catalog";
import { type AudioTool, catalogKey } from "../../audio/model-tools";
import { ownerOf, repoOf } from "@/features/hub/lib/format";
import {
  type AudioCppCatalog,
  audioCppResult,
  audioCppUnknown,
  withAudioFacts,
} from "../lib/audio-cpp-models";
import { buildDiscoverRows, isGgufLike } from "../lib/view-models";
import type {
  CachedInventoryRow,
  DiscoverRow,
  LocalInventoryRow,
  SelectedModelView,
} from "../types";
import { useSelectedModelMetadata } from "./use-selected-model-metadata";
import { useSelectedModelView } from "./use-selected-model-view";

export interface ModelsSelection {
  selectedId: string | null;
  selectionInputId: string | null;
  setSelected: (id: string | null) => void;
  selectedModel: SelectedModelView | null;
  metadataUnavailable: boolean;
  selectionHiddenByFilters: boolean;
}

function stubDiscoverRow(id: string): DiscoverRow {
  return {
    id,
    owner: ownerOf(id),
    repo: repoOf(id),
    result: { id, downloads: 0, likes: 0, isGguf: isGgufLike(id) },
    isAvailableOnDevice: false,
    isPartialOnDevice: false,
    summary: "",
    capabilities: [],
  };
}

function preferredLocalRow(
  rows: readonly LocalInventoryRow[],
): LocalInventoryRow | null {
  return (
    rows.find((row) => !row.partial && row.source !== "hf_cache") ??
    rows.find((row) => !row.partial) ??
    rows[0] ??
    null
  );
}

export function useModelsSelection({
  isDiscoverTab,
  isDatasetMode,
  discoverRows,
  cachedRows,
  localRows,
  filteredDiscoverRows,
  filteredCachedRows,
  filteredLocalRows,
  downloadedReady,
  results,
  audioCatalog,
  audioTool,
  accessToken,
  online,
}: {
  isDiscoverTab: boolean;
  isDatasetMode: boolean;
  discoverRows: DiscoverRow[];
  cachedRows: CachedInventoryRow[];
  localRows: LocalInventoryRow[];
  filteredDiscoverRows: DiscoverRow[];
  filteredCachedRows: CachedInventoryRow[];
  filteredLocalRows: LocalInventoryRow[];
  downloadedReady: boolean;
  results: HfModelResult[];
  audioCatalog: AudioCppCatalog;
  audioTool: AudioTool | null;
  accessToken: string | undefined;
  online: boolean;
}): ModelsSelection {
  const [discoverSelectedId, setDiscoverSelectedId] = useState<string | null>(
    null,
  );
  const [downloadedSelectedId, setDownloadedSelectedId] = useState<
    string | null
  >(null);
  const [discoverSelectedSnapshot, setDiscoverSelectedSnapshot] =
    useState<DiscoverRow | null>(null);

  const [prevDatasetMode, setPrevDatasetMode] = useState(isDatasetMode);
  if (prevDatasetMode !== isDatasetMode) {
    setPrevDatasetMode(isDatasetMode);
    setDiscoverSelectedId(null);
    setDiscoverSelectedSnapshot(null);
  }
  // Cleared so returning cannot replay the old pick.
  const [prevIsDiscoverTab, setPrevIsDiscoverTab] = useState(isDiscoverTab);
  if (prevIsDiscoverTab !== isDiscoverTab) {
    setPrevIsDiscoverTab(isDiscoverTab);
    if (!isDiscoverTab) {
      setDiscoverSelectedId(null);
      setDiscoverSelectedSnapshot(null);
    }
  }

  const discoverRowById = useMemo(
    () => new Map(discoverRows.map((row) => [row.id, row])),
    [discoverRows],
  );
  const cachedRowById = useMemo(
    () => new Map(cachedRows.map((row) => [row.id, row])),
    [cachedRows],
  );
  const localRowById = useMemo(
    () => new Map(localRows.map((row) => [row.id, row])),
    [localRows],
  );
  const localRowsByRepo = useMemo(() => {
    const map = new Map<string, LocalInventoryRow[]>();
    for (const row of localRows) {
      if (!row.repoId) {
        continue;
      }
      const key = row.repoId.toLowerCase();
      const rows = map.get(key);
      if (rows) {
        rows.push(row);
      } else {
        map.set(key, [row]);
      }
    }
    return map;
  }, [localRows]);
  const resultByRepo = useMemo(
    () => new Map(results.map((row) => [row.id.toLowerCase(), row])),
    [results],
  );

  const discoverResolution = useMemo(
    () =>
      resolveDiscoverSelection({
        selectedId: discoverSelectedId,
        discoverRows,
        filteredDiscoverRows,
        selectedSnapshotId: discoverSelectedSnapshot?.id ?? null,
      }),
    [
      discoverRows,
      discoverSelectedId,
      discoverSelectedSnapshot,
      filteredDiscoverRows,
    ],
  );
  const downloadedResolution = useMemo(
    () =>
      resolveDownloadedSelection({
        selectedId: downloadedSelectedId,
        inventoryReady: downloadedReady,
        cachedRows,
        localRows,
        filteredCachedRows,
        filteredLocalRows,
      }),
    [
      cachedRows,
      downloadedReady,
      downloadedSelectedId,
      filteredCachedRows,
      filteredLocalRows,
      localRows,
    ],
  );
  const selectedId = isDiscoverTab
    ? discoverResolution.selectedId
    : downloadedResolution.selectedId;
  const selectionInputId = isDiscoverTab
    ? discoverSelectedId
    : downloadedSelectedId;
  const selectionHiddenByFilters = isDiscoverTab
    ? discoverResolution.hiddenByFilters
    : downloadedResolution.hiddenByFilters;
  const deferredDiscoverDetailId = useDeferredValue(
    discoverDetailSelectionId(
      discoverSelectedId,
      discoverResolution.selectedId,
    ),
  );
  const detailSelectedId = isDiscoverTab
    ? deferredDiscoverDetailId
    : selectedId;
  const setSelected = useCallback(
    (id: string | null) => {
      if (isDiscoverTab) {
        setDiscoverSelectedId(id);
        setDiscoverSelectedSnapshot(
          id ? (discoverRowById.get(id) ?? stubDiscoverRow(id)) : null,
        );
      } else {
        setDownloadedSelectedId(id);
      }
    },
    [discoverRowById, isDiscoverTab],
  );

  const selectedDiscoverRow = useMemo(
    () =>
      isDiscoverTab && detailSelectedId
        ? (discoverRowById.get(detailSelectedId) ??
          (discoverSelectedSnapshot?.id === detailSelectedId
            ? discoverSelectedSnapshot
            : null))
        : null,
    [
      detailSelectedId,
      discoverRowById,
      discoverSelectedSnapshot,
      isDiscoverTab,
    ],
  );

  const selectedDiscoverResource = useMemo(() => {
    if (!selectedDiscoverRow) return null;
    const formatHint: InventoryResourceFormatHint = isDatasetMode
      ? null
      : selectedDiscoverRow.result.isGguf
        ? "gguf"
        : "non-gguf";
    return resolveInventoryResource({
      repoId: selectedDiscoverRow.result.id,
      cachedRows,
      localRows,
      formatHint,
    });
  }, [cachedRows, isDatasetMode, localRows, selectedDiscoverRow]);

  const selectedCachedRow = useMemo(() => {
    if (selectedDiscoverResource) return selectedDiscoverResource.cachedRow;
    if (!detailSelectedId) return null;
    const cached = cachedRowById.get(detailSelectedId) ?? null;
    if (!cached?.partial) return cached;
    const completeLocal = findCompleteHfCacheLocalRow(cached, localRows);
    return completeLocal ? null : cached;
  }, [cachedRowById, detailSelectedId, localRows, selectedDiscoverResource]);

  const selectedLocalRow = useMemo(() => {
    if (selectedDiscoverResource) return selectedDiscoverResource.localRow;
    if (!detailSelectedId) return null;
    const direct = localRowById.get(detailSelectedId);
    if (direct) return direct;
    const cached = cachedRowById.get(detailSelectedId);
    if (cached?.partial) {
      return findCompleteHfCacheLocalRow(cached, localRows);
    }
    const repoKey = isDiscoverTab
      ? selectedDiscoverRow?.result.id.toLowerCase()
      : detailSelectedId.toLowerCase();
    return repoKey ? preferredLocalRow(localRowsByRepo.get(repoKey) ?? []) : null;
  }, [
    detailSelectedId,
    cachedRowById,
    isDiscoverTab,
    localRowById,
    localRows,
    localRowsByRepo,
    selectedDiscoverResource,
    selectedDiscoverRow,
  ]);

  const selectedHubRepoId =
    selectedDiscoverRow?.result.id ??
    selectedCachedRow?.repoId ??
    (selectedLocalRow?.source === "hf_cache"
      ? selectedLocalRow.repoId
      : null) ??
    null;
  const selectedMetadataRepoId =
    selectedHubRepoId ?? selectedLocalRow?.baseModelHubId ?? null;

  const selectedFolder = isAudioCppFolderId(selectedMetadataRepoId);
  const selectedResultFromFeed = useMemo(() => {
    if (!selectedMetadataRepoId) return null;
    const entry = selectedFolder
      ? audioCatalog.get(catalogKey(selectedMetadataRepoId))
      : undefined;
    return (
      resultByRepo.get(selectedMetadataRepoId.toLowerCase()) ??
      (entry ? audioCppResult(entry) : null)
    );
  }, [audioCatalog, resultByRepo, selectedFolder, selectedMetadataRepoId]);

  const selectedRepoMetadata = useSelectedModelMetadata(selectedMetadataRepoId, {
    accessToken,
    enabled: !isDatasetMode && !selectedResultFromFeed && !selectedFolder,
    online,
  });
  const selectedHfResult = selectedResultFromFeed ?? selectedRepoMetadata.result;
  const metadataUnavailable =
    !isDatasetMode &&
    !selectedResultFromFeed &&
    !!selectedHubRepoId &&
    selectedRepoMetadata.error;

  const selectedDiscoverRowForView = useMemo(() => {
    if (!selectedDiscoverRow) return null;
    if (discoverRowById.has(selectedDiscoverRow.id)) return selectedDiscoverRow;
    if (
      !isDatasetMode &&
      selectedHfResult &&
      selectedHfResult.id.toLowerCase() === selectedDiscoverRow.id.toLowerCase()
    ) {
      return (
        buildDiscoverRows([selectedHfResult], cachedRows, localRows)[0] ??
        selectedDiscoverRow
      );
    }
    return selectedDiscoverRow;
  }, [
    selectedDiscoverRow,
    discoverRowById,
    isDatasetMode,
    selectedHfResult,
    cachedRows,
    localRows,
  ]);

  const view = useSelectedModelView({
    selectedDiscoverRow: selectedDiscoverRowForView,
    selectedCachedRow,
    selectedLocalRow,
    selectedHfResult,
    isDatasetMode,
  });
  const onDeviceTools = (selectedCachedRow ?? selectedLocalRow)?.audioTools;
  const selectedModel = useMemo(
    () =>
      view && !isDatasetMode ? withAudioFacts(view, onDeviceTools, audioCatalog, audioTool) : view,
    [view, isDatasetMode, onDeviceTools, audioCatalog, audioTool],
  );
  useAudioModelLookup(
    view && !isDatasetMode && online ? audioCppUnknown(view, audioCatalog) : null,
  );

  return {
    selectedId,
    selectionInputId,
    setSelected,
    selectedModel,
    metadataUnavailable,
    selectionHiddenByFilters,
  };
}
