// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { BaseModelSource, LocalArtifactKind, ModelPart } from "./api";
import type { InventoryHintKind, LocalSource } from "./constants";
import type { ModelAnnotation } from "../lib/model-annotations";

export type ModelInventoryFormat =
  | "gguf"
  | "safetensors"
  | "adapter"
  | "checkpoint"
  | "unknown";
export interface ModelInventoryCapabilities {
  canTrain: boolean;
  trainBlockReason?: string | null;
  canChat: boolean;
  canDelete: boolean;
  canDownload: boolean;
  requiresVariant: boolean;
  supportsLora: boolean;
  supportsVision: boolean;
}

export interface InventoryHint {
  kind: InventoryHintKind;
  repoId: string;
  bytes?: number;
  startedAt?: number;
  createdAt?: number;
}

export interface CachedInventoryRow {
  /** Personal presentation only; repoId/loadId and Hub capability tags remain authoritative. */
  annotation?: ModelAnnotation;
  kind: "cache";
  id: string;
  loadId: string;
  repoId: string;
  owner: string;
  repo: string;
  isGguf: boolean;
  modelFormat: ModelInventoryFormat;
  artifact: LocalArtifactKind;
  formatVariant?: string | null;
  capabilities: ModelInventoryCapabilities;
  bytes: number;
  totalBytes?: number;
  elsewhereBytes?: number;
  cachePath?: string | null;
  loadCachePath?: string | null;
  lastModified?: number | null;
  partial?: boolean;
  partialTransport?: string | null;
  partialResumable?: boolean;
  downloading?: boolean;
  /** Any quant has a download manifest or cancel marker. */
  hasVariantState?: boolean;
  pipelineTag?: string | null;
  task?: string | null;
  audioType?: string | null;
  audioWorkflows?: string[] | null;
  audioTools?: string[] | null;
  umbrellaFolder?: boolean;
  hasUnfinishedVariant?: boolean;
  // No pipeline index: not offerable as a pipeline load.
  singleFile?: boolean;
  // Delete-only, never picked.
  companion?: boolean;
  companionPrefetch?: boolean;
  partOf?: string | null;
  missingParts?: ModelPart[];
  tags?: string[];
  libraryName?: string | null;
  quantMethod?: string | null;
  liveDownload?: boolean;
  optimistic?: boolean;
}

export interface LocalInventoryRow {
  /** Personal presentation only; path/loadId remain authoritative for model actions. */
  annotation?: ModelAnnotation;
  kind: "local";
  id: string;
  loadId: string;
  repoId: string | null;
  owner: string;
  title: string;
  source: LocalSource;
  sourceLabel: string;
  datasetSource?: "recipe" | "upload" | "linked";
  modelId?: string | null;
  displayName?: string;
  path: string;
  bytes?: number | null;
  totalBytes?: number;
  elsewhereBytes?: number;
  oneFileReady?: boolean;
  isGguf: boolean;
  modelFormat: ModelInventoryFormat;
  artifact: LocalArtifactKind;
  formatVariant?: string | null;
  capabilities: ModelInventoryCapabilities;
  baseModel?: string | null;
  baseModelSource?: BaseModelSource | null;
  baseModelHubId?: string | null;
  adapterType?: string | null;
  trainingMethod?: string | null;
  task?: string | null;
  audioType?: string | null;
  audioWorkflows?: string[] | null;
  audioTools?: string[] | null;
  mediaFamily?: string | null;
  problem?: string | null;
  updatedAt: number | null;
  partial?: boolean;
  partialTransport?: string | null;
  partialResumable?: boolean;
  downloading?: boolean;
  isStrataPle?: boolean;
  companionPrefetch?: boolean;
  partOf?: string | null;
  missingParts?: ModelPart[];
  activeCache?: boolean | null;
  pipelineTag?: string | null;
  tags?: string[];
  libraryName?: string | null;
  quantMethod?: string | null;
}

export type InventoryRow = CachedInventoryRow | LocalInventoryRow;
