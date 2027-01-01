// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export {
  assetLabel,
  formatDownloadBytes,
  sharedFilesNote,
  clearDownloadTransportCapabilitiesCache,
  DOWNLOAD_KIND,
  DownloadProgressBar,
  downloadManager,
  finishExternalJob,
  jobKeyOf,
  pendingDrafterPresentation,
  scopedVariant,
  type StagedDownloadProgress,
  startExternalJob,
  subscribeJobListeners,
  type TransportMode,
  updateExternalJob,
  TRANSPORT_MODE_STORAGE_KEY,
  DOWNLOAD_DIR_STORAGE_KEY,
  useDownloadManagerStore,
  useHttpPartialsResumable,
  useRepoDownload,
  useTransportMode,
} from "./download-manager";
export { HfTokenIndicator } from "./components/hf-token-indicator";
export { useHubDatasetSearch } from "./hooks/use-hub-dataset-search";
export {
  type HfModelResult,
  type HfSortKey,
  useHubModelSearch,
} from "./hooks/use-hub-model-search";
export { useCachedLoraAdapters } from "./hooks/use-cached-lora-adapters";
export { useHubInfiniteScroll } from "./hooks/use-hub-infinite-scroll";
export type { Capability, CapabilityKey } from "./lib/model-capabilities";
export { detectCapabilities as detectHubCapabilities } from "./lib/model-capabilities";
export { CapabilityGlyph } from "./catalog/shared";
export {
  detectBaseModel,
  HUB_CAPABILITY_FILTERS,
  type HubCapabilityFilter,
  isTextDiffusionLm,
} from "./lib/model-capabilities";
export { useLatestRef } from "./hooks/use-latest-ref";
export { useHubAvailability, useOnlineStatus } from "./hooks/use-online-status";
export { useSelectedModelMetadata } from "./hooks/use-selected-model-metadata";
export { isHuggingFaceOffline } from "./lib/network";
export { HubFailureHint } from "./catalog/catalog-states";
export {
  INVENTORY_HINT_KIND,
  INVENTORY_HINT_KINDS,
  LOCAL_MODEL_SOURCE,
  LOCAL_MODEL_SOURCES,
  type BaseModelSource,
  type CachedDatasetRepo,
  type CachedGgufRepo,
  type CachedInventoryRow,
  type CachedCopyInfo,
  type CachedModelRepo,
  type DeviceInventoryRows,
  type DeviceInventorySource,
  type DeviceInventorySourceState,
  type EngramTableDetail,
  type GgufVariantDetail,
  type GgufVariantsResponse,
  type HubInventory,
  type HubInventoryKind,
  type InventoryHint,
  type InventoryHintKind,
  type InventoryResourceFormatHint,
  type InventoryRow,
  type LocalDatasetInfo,
  type LocalInventoryRow,
  type LocalDeleteResult,
  type LocalModelInfo,
  type LocalModelListResponse,
  type LocalSource,
  type ModelInventoryCapabilities,
  type ModelInventoryFormat,
  type ModelInventoryRuntime,
  type ResolvedInventoryResource,
  type ScanFolderInfo,
  addScanFolder,
  buildCachedInventoryRow,
  buildLocalInventoryRows,
  checkCheckpointUpdate,
  dedupeSameSourceHubCacheRows,
  defaultCapabilities,
  deleteCachedDataset,
  DELETABLE_LOCAL_SOURCES,
  deleteCachedModel,
  deleteEngramTable,
  deleteLocalModel,
  deleteUploadedDataset,
  revealLocalModel,
  epochMillisecondsToSeconds,
  fetchInventorySource,
  findCompleteHfCacheLocalRow,
  formatLocalUpdated,
  invalidateGgufVariantsCache,
  listCachedDatasets,
  listCachedGguf,
  listCachedModels,
  listGgufVariants,
  listLocalGgufVariants,
  listLocalDatasets,
  listLocalModels,
  listScanFolders,
  localSourceLabel,
  normalizeCapabilities,
  normalizeModelFormat,
  normalizeTimestamp,
  partialSetFromRows,
  removeScanFolder,
  resolveInventoryResource,
  useDeviceInventorySources,
  useDeviceInventoryStore,
  useTokenScopedInventoryRequestOptions,
  useGgufVariantsCacheVersion,
  useGgufVariantsCacheVersions,
  useHubInventory,
} from "./inventory";
export { bumpInventoryVersion } from "./stores/inventory-events";
export {
  getHfToken,
  hfApiToken,
  mirrorHfTokenInto,
  useHfTokenStore,
} from "./stores/hf-token-store";
export { useInventoryVersion } from "./stores/inventory-events";
export { looksLikeLocalPath, localPathCacheKey } from "./lib/local-path";
export { scanFolderStatusCopy } from "./lib/scan-folder-status";
export {
  countModelsPerFolder,
  folderDisplayName,
} from "./lib/scan-folder-models";
export {
  addScanFolderToStore,
  refreshScanFolders,
  removeScanFolderFromStore,
  setScanFolderRecursive,
  revalidateScanFolders,
  useScanFolderList,
  useScanFolders,
  type AddScanFolderResult,
  type ScanFoldersState,
} from "./inventory/scan-folders-store";
export type { ScanFolderStatus } from "./lib/scan-folder-status";
export { hubTokenHeader } from "./lib/hub-token-header";
export {
  ggufVariantsMatch,
  isOllamaLinkPath,
  isOllamaModelId,
  normalizeGgufVariantIdentity,
  normalizeModelIdentity,
  pinnedCheckpoint,
  publicModelId,
  residentModelIdMatches,
  servedCheckpoint,
  withoutNamedQuant,
} from "./lib/model-identity";
export {
  formatBytes,
  formatRate,
  formatRelativeShort,
  ownerOf,
  repoOf,
} from "./lib/format";
export { ggufVariantDisplayLabel, ggufVariantTransferBytes } from "./lib/gguf-variant-sort";
export { EMBEDDING_TAGS, isGgufLike } from "./lib/hf-model-meta";
export {
  matchTokens,
  modelSearchQuery,
  modelSearchTerms,
  modelSearchTermsFor,
  tokenizeQuery,
} from "./lib/search-text";
export {
  DeleteConfirmDialog,
  UpdateConfirmDialog,
} from "./catalog/download-card";
export {
  DeleteImpactSummary,
  ForeignFilesNote,
  LocalDeletePlanSummary,
  deleteConfirmGate,
  listedDependents,
  localKeptLine,
  useDeleteImpact,
  useLocalDeletePlan,
} from "./catalog/delete-impact";
export { HubOptionMenu, type HubOption } from "./catalog/hub-option-menu";
export { DotTag } from "./catalog/dot-tag";
export { TransportConflictDialog } from "./catalog/transport-conflict-dialog";
export { TrainIcon } from "./components/train-icon";
export { isHiddenModelId } from "./lib/hidden-models";
export {
  classifyUnslothSupport,
  studioPageForTask,
} from "./lib/unsloth-support";
export {
  INVENTORY_FRESHNESS_WINDOW_MS,
  isInventoryStampFresh,
} from "./inventory/inventory-freshness";
export { withAbort } from "./lib/abort-signals";
export { OwnerAvatar } from "./catalog/owner-avatar";
export { resolveOwnerProviderLogo } from "./lib/provider-logos";
export { matchesRecommendedBrowse } from "./lib/recommended-browse";
export { formatParamCount } from "./lib/view-models";
