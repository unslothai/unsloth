// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  BaseModelSource,
  LocalSource,
  ModelInventoryFormat,
} from "@/features/hub/inventory";
import type { HfModelResult } from "@/features/hub/hooks/use-hub-model-search";
import type { Capability, CapabilityKey } from "./lib/model-capabilities";

export type {
  CachedInventoryRow,
  InventoryHint,
  InventoryRow,
  LocalInventoryRow,
  LocalSource,
} from "@/features/hub/inventory";

export type ModelsTab = "discover" | "downloaded";

export type ResourceTypeFilter = "models" | "datasets";

export type HubModelType = "text" | "vision" | "audio" | "embeddings";

export type ModelFormatFilter =
  | "all"
  | "recommended"
  | "gguf"
  | "checkpoint"
  | "mlx"
  | "npu"
  | "unsloth";

export type CapabilityFilter = "all" | CapabilityKey;

export interface DiscoverRow {
  id: string;
  owner: string;
  repo: string;
  result: HfModelResult;
  isAvailableOnDevice: boolean;
  isPartialOnDevice: boolean;
  isDownloadingOnDevice?: boolean;
  summary: string;
  capabilities: Capability[];
}

export interface SelectedModelView {
  id: string;
  loadId: string | null;
  /** The listed row, for a folder that holds two formats under one path. */
  inventoryId?: string;
  kind: "discover" | "cache" | "local";
  displayId: string;
  hubRepoId: string | null;
  owner: string;
  title: string;
  summary: string;
  sourceLabel: string;
  path: string | null;
  localSource?: LocalSource;
  isLocal: boolean;
  isGguf: boolean;
  requiresVariant?: boolean;
  modelFormat: ModelInventoryFormat | null;
  baseModel?: string | null;
  baseModelSource?: BaseModelSource | null;
  baseModelHubId?: string | null;
  baseModelSummary?: string | null;
  adapterType?: string | null;
  trainingMethod?: string | null;
  isDownloaded: boolean;
  runtimeCanChat: boolean;
  isPartial?: boolean;
  /** Whole though "partial": it has no config, so nothing may load the folder as a pipeline. */
  oneFileReady?: boolean;
  partialTransport?: string | null;
  partialResumable?: boolean;
  /** Only borrowed GGUF companions: deletable, not on device or partial. */
  isStrataPle?: boolean;
  companionPrefetch?: boolean;
  capabilities: Capability[];
  license: string | null;
  pipelineTag?: string;
  /** A cached GGUF has task, not pipelineTag. */
  task?: string | null;
  audioType?: string | null;
  mediaFamily?: string | null;
  problem?: string | null;
  audioTools?: readonly string[] | null;
  audioUnsupported?: string | null;
  audioAbout?: string | null;
  audioStartQuant?: string | null;
  audioStartTool?: string | null;
  libraryName?: string;
  gated?: false | "auto" | "manual";
  private?: boolean;
  downloads?: number;
  downloadsAllTime?: number;
  likes?: number;
  totalParams?: number;
  estimatedSizeBytes?: number;
  cachedBytes?: number;
  cachedTotalBytes?: number;
  updatedAt?: string;
  createdAt?: string;
  localUpdatedAt?: number | null;
  tags?: string[];
  quantMethod?: string;
  revision?: string;
}
