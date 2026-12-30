// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUDIO_CPP_REPO } from "../../audio/audio-cpp-catalog.ts";
import { ownerOf, repoOf } from "../lib/format";
import { looksLikeLocalPath } from "../lib/local-path";
import { isGgufLike } from "../lib/model-identifiers";
import { isUnfinishedRow } from "./inventory-dedupe";
import { normalizeTimestamp } from "./inventory-timestamps";
import type {
  BackendModelCapabilities,
  LocalModelInfo,
  ModelInventoryFormat,
} from "./api";
import type {
  ModelInventoryCapabilities,
  CachedInventoryRow,
  LocalInventoryRow,
} from "./types";

export function localSourceLabel(source: LocalModelInfo["source"]): string {
  switch (source) {
    case "lmstudio":
      return "LM Studio";
    case "omlx":
      return "oMLX";
    case "ollama":
      return "Ollama";
    case "hermes":
      return "Hermes";
    case "custom":
      return "Custom folder";
    case "unsloth":
      return "Unsloth";
    case "models_dir":
      return "Models folder";
    case "hf_cache":
      return "HF Cache";
    default:
      return "Local model";
  }
}

export function formatLocalUpdated(value?: number | null): string {
  const normalized = normalizeTimestamp(value);
  if (!normalized) return "Unknown update";
  const formatter = new Intl.DateTimeFormat("en", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
  return formatter.format(new Date(normalized));
}

function getLocalHubId(model: LocalModelInfo): string | null {
  if (model.source !== "hf_cache") return null;
  const candidate = model.model_id?.trim();
  if (candidate?.toLowerCase().startsWith("ollama/")) {
    return null;
  }
  if (candidate && candidate.includes("/") && !looksLikeLocalPath(candidate)) {
    return candidate;
  }
  return null;
}

function getBaseModelHubId(model: LocalModelInfo): string | null {
  const baseModel = model.base_model?.trim();
  return model.base_model_source === "huggingface" && baseModel
    ? baseModel
    : null;
}

function isOllamaInventoryModel(model: LocalModelInfo): boolean {
  return (
    model.source === "ollama" ||
    model.id.toLowerCase().startsWith("ollama-manifest:") ||
    (model.model_id?.toLowerCase().startsWith("ollama/") ?? false)
  );
}

export function normalizeModelFormat(
  value: string | null | undefined,
  fallback: ModelInventoryFormat = "unknown",
): ModelInventoryFormat {
  if (
    value === "gguf" ||
    value === "safetensors" ||
    value === "adapter" ||
    value === "checkpoint" ||
    value === "unknown"
  ) {
    return value;
  }
  return fallback;
}

export function defaultCapabilities(
  modelFormat: ModelInventoryFormat,
  partial = false,
  requiresVariant = false,
): ModelInventoryCapabilities {
  const complete = !partial;
  const canChat =
    complete &&
    (modelFormat === "gguf" ||
      modelFormat === "safetensors" ||
      modelFormat === "adapter" ||
      modelFormat === "checkpoint");
  return {
    canTrain:
      complete &&
      (modelFormat === "safetensors" || modelFormat === "checkpoint"),
    canChat,
    canDelete: false,
    canDownload: false,
    requiresVariant,
    supportsLora:
      complete &&
      (modelFormat === "safetensors" || modelFormat === "checkpoint"),
    supportsVision: false,
  };
}

export function normalizeCapabilities(
  value: BackendModelCapabilities | null | undefined,
  modelFormat: ModelInventoryFormat,
  partial = false,
  requiresVariant = false,
): ModelInventoryCapabilities {
  const fallback = defaultCapabilities(modelFormat, partial, requiresVariant);
  return {
    canTrain: value?.can_train ?? fallback.canTrain,
    trainBlockReason: value?.train_block_reason ?? null,
    canChat: value?.can_chat ?? fallback.canChat,
    canDelete: value?.can_delete ?? fallback.canDelete,
    canDownload: value?.can_download ?? fallback.canDownload,
    requiresVariant: value?.requires_variant ?? fallback.requiresVariant,
    supportsLora: value?.supports_lora ?? fallback.supportsLora,
    supportsVision: value?.supports_vision ?? fallback.supportsVision,
  };
}

export function cachedInventoryId(
  modelFormat: ModelInventoryFormat,
  repoId: string,
): string {
  return `cache:${modelFormat}:${encodeURIComponent(repoId)}`;
}

export function optimisticInventoryId(
  modelFormat: ModelInventoryFormat,
  repoId: string,
): string {
  return `download:${modelFormat}:${encodeURIComponent(repoId)}`;
}

export function buildCachedInventoryRow(
  row: {
    repo_id: string;
    size_bytes: number;
    total_size_bytes?: number | null;
    elsewhere_size_bytes?: number | null;
    cache_path?: string;
    load_cache_path?: string;
    partial?: boolean;
    partial_transport?: string | null;
    partial_resumable?: boolean;
    has_variant_state?: boolean;
    pipeline_tag?: string | null;
    task?: string | null;
    audio_type?: string | null;
    audio_workflows?: string[] | null;
    audio_tools?: string[] | null;
    umbrella_folder?: boolean;
    has_unfinished_variant?: boolean;
    single_file?: boolean;
    companion?: boolean;
    companion_prefetch?: boolean;
    tags?: string[];
    library_name?: string | null;
    quant_method?: string | null;
    inventory_id?: string | null;
    load_id?: string | null;
    model_format?: ModelInventoryFormat | null;
    artifact_kind?: import("./api").LocalArtifactKind | null;
    format_variant?: string | null;
    capabilities?: BackendModelCapabilities | null;
    last_modified?: number | null;
    optimistic?: boolean;
  },
  fallbackFormat: ModelInventoryFormat,
): CachedInventoryRow {
  const rawModelFormat = normalizeModelFormat(row.model_format, "unknown");
  const modelFormat =
    rawModelFormat === "unknown" ? fallbackFormat : rawModelFormat;
  const inferredFromEndpoint =
    rawModelFormat === "unknown" && modelFormat !== "unknown";
  const requiresVariant = modelFormat === "gguf";
  const capabilities = normalizeCapabilities(
    inferredFromEndpoint ? null : row.capabilities,
    modelFormat,
    row.partial ?? false,
    requiresVariant,
  );
  if (row.optimistic) {
    capabilities.canChat = false;
  }
  return {
    kind: "cache",
    id:
      row.optimistic
        ? optimisticInventoryId(modelFormat, row.repo_id)
        : !inferredFromEndpoint && row.inventory_id
          ? row.inventory_id
          : cachedInventoryId(modelFormat, row.repo_id),
    loadId: row.load_id ?? row.repo_id,
    repoId: row.repo_id,
    owner: row.repo_id.includes("/") ? ownerOf(row.repo_id) : "Hub",
    repo: row.repo_id.includes("/") ? repoOf(row.repo_id) : row.repo_id,
    isGguf: modelFormat === "gguf",
    modelFormat,
    artifact: row.artifact_kind ?? "unknown",
    formatVariant: row.format_variant ?? null,
    capabilities,
    bytes: row.size_bytes,
    totalBytes: row.total_size_bytes ?? undefined,
    elsewhereBytes: row.elsewhere_size_bytes ?? undefined,
    cachePath: row.cache_path ?? null,
    loadCachePath: row.load_cache_path ?? null,
    lastModified: normalizeTimestamp(row.last_modified),
    partial: row.partial ?? false,
    partialTransport: row.partial_transport ?? null,
    partialResumable: row.partial_resumable === true,
    hasVariantState: row.has_variant_state ?? false,
    pipelineTag: row.pipeline_tag ?? null,
    task: row.task ?? null,
    audioType: row.audio_type ?? null,
    audioWorkflows: row.audio_workflows ?? null,
    audioTools: row.audio_tools ?? null,
    umbrellaFolder: row.umbrella_folder === true,
    hasUnfinishedVariant: row.has_unfinished_variant === true,
    singleFile: row.single_file ?? false,
    companion: row.companion ?? false,
    companionPrefetch: row.companion_prefetch ?? false,
    tags: row.tags,
    libraryName: row.library_name ?? null,
    quantMethod: row.quant_method ?? null,
    optimistic: row.optimistic,
  };
}

const UMBRELLA_LEFTOVER_BYTES = 1_000_000;

export function withUmbrellaFolderRows(
  rows: CachedInventoryRow[],
  include: boolean,
): CachedInventoryRow[] {
  if (!include) return rows.filter((row) => !row.umbrellaFolder);
  const folders = rows.filter((row) => row.umbrellaFolder);
  const held = folders.reduce((sum, row) => sum + (row.bytes ?? 0), 0);
  return rows.filter(
    (row) =>
      folders.length === 0 ||
      row.repoId.toLowerCase() !== AUDIO_CPP_REPO.toLowerCase() ||
      row.partial ||
      row.hasUnfinishedVariant ||
      (row.bytes ?? 0) - held > UMBRELLA_LEFTOVER_BYTES,
  );
}

function sourceSortWeight(source: LocalModelInfo["source"]): number {
  switch (source) {
    case "models_dir":
      return 0;
    case "custom":
      return 1;
    case "lmstudio":
    case "omlx":
      return 2;
    case "ollama":
      return 3;
    case "hermes":
      return 4;
    case "hf_cache":
      return 5;
    default:
      return 6;
  }
}

export function buildLocalInventoryRows(
  models: LocalModelInfo[],
): LocalInventoryRow[] {
  return models
    .map((model) => {
      const repoId = getLocalHubId(model);
      const baseModel = model.base_model?.trim() || null;
      const owner = repoId ? ownerOf(repoId) : localSourceLabel(model.source);
      const title = repoId ? repoOf(repoId) : model.display_name;
      const fallbackIsGguf =
        isOllamaInventoryModel(model) ||
        isGgufLike(model.path) ||
        isGgufLike(model.id) ||
        isGgufLike(model.model_id) ||
        isGgufLike(model.display_name);
      const modelFormat = normalizeModelFormat(
        model.model_format,
        fallbackIsGguf ? "gguf" : "unknown",
      );
      const fallbackRequiresVariant =
        modelFormat === "gguf" && !model.path.toLowerCase().endsWith(".gguf");
      const capabilities = normalizeCapabilities(
        model.capabilities,
        modelFormat,
        model.partial ?? false,
        fallbackRequiresVariant,
      );
      return {
        kind: "local" as const,
        id: model.inventory_id ?? model.id,
        loadId: model.load_id ?? model.id,
        repoId,
        owner,
        title,
        source: model.source,
        sourceLabel: localSourceLabel(model.source),
        modelId: model.model_id ?? null,
        displayName: model.display_name,
        path: model.path,
        isGguf: modelFormat === "gguf",
        modelFormat,
        artifact: model.artifact_kind ?? "unknown",
        formatVariant: model.format_variant ?? null,
        capabilities,
        baseModel,
        baseModelSource: model.base_model_source ?? null,
        baseModelHubId: getBaseModelHubId(model),
        adapterType: model.adapter_type ?? null,
        trainingMethod: model.training_method ?? null,
        updatedAt: normalizeTimestamp(model.updated_at),
        bytes: model.size_bytes ?? null,
        totalBytes: model.total_size_bytes ?? undefined,
        elsewhereBytes: model.elsewhere_size_bytes ?? undefined,
        oneFileReady: model.one_file_ready === true,
        partial: model.partial ?? false,
        partialTransport: model.partial_transport ?? null,
        partialResumable: model.partial_resumable === true,
        isStrataPle: model.is_strata_ple,
        companionPrefetch: model.companion_prefetch === true,
        partOf: model.part_of ?? null,
        missingParts: model.missing_parts ?? [],
        activeCache: model.active_cache ?? null,
        pipelineTag: model.pipeline_tag ?? null,
        task: model.task ?? null,
        audioType: model.audio_type ?? null,
        audioWorkflows: model.audio_workflows ?? null,
        audioTools: model.audio_tools ?? null,
        mediaFamily: model.media_family ?? null,
        problem: model.problem ?? null,
        tags: model.tags,
        libraryName: model.library_name ?? null,
        quantMethod: model.quant_method ?? null,
      };
    })
    .sort((a, b) => {
      const unfinished = isUnfinishedRow(a);
      if (unfinished !== isUnfinishedRow(b)) return unfinished ? 1 : -1;
      const sourceWeight = sourceSortWeight(a.source) - sourceSortWeight(b.source);
      if (sourceWeight !== 0) return sourceWeight;
      if (a.updatedAt && b.updatedAt && a.updatedAt !== b.updatedAt) {
        return b.updatedAt - a.updatedAt;
      }
      return a.title.localeCompare(b.title);
    });
}
