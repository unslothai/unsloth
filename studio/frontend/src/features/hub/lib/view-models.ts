// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { HfModelResult } from "@/features/hub/hooks/use-hub-model-search";
import {
  repoKey,
  resolveInventoryResource,
} from "@/features/hub/inventory/resource-resolver";
import type {
  CachedInventoryRow,
  LocalInventoryRow,
} from "@/features/hub/inventory/types";
import { ownerOf, repoOf } from "@/features/hub/lib/format";
import type {
  CapabilityFilter,
  DiscoverRow,
  ModelFormatFilter,
} from "../types";
import { isUnfinishedRow } from "../inventory/inventory-dedupe";
import { estimateSizeFromDtypes } from "./hf-model-meta";
import { hubRepoIsGguf } from "./model-identifiers";
import { ggufRepoParams } from "@/lib/model-size";
import {
  type CapabilityKey,
  detectBaseModel,
  detectCapabilities,
  generationKinds,
  isVideoFamilyName,
  HUB_CAPABILITY_FILTERS,
  type HubCapabilityFilter,
} from "./model-capabilities";
export {
  detectResultFormat,
  hasRecommendedCheckpointLikes,
  isUnslothFinetunable,
  matchesFormat,
  matchesRecommended,
  matchesRecommendedDiffusion,
  runsRecommendedFormat,
} from "./format-filters";
export {
  formatLocalUpdated,
  localSourceLabel,
} from "@/features/hub/inventory";
export { isGgufLike } from "./hf-model-meta";

export const CAPABILITY_FILTER_OPTIONS: ReadonlyArray<{
  value: HubCapabilityFilter;
  label: string;
}> = [
  // Models with none of the others, so ticking every box lists every model.
  { value: "text", label: "Text only" },
  { value: "reasoning", label: "Reasoning" },
  { value: "vision", label: "Vision" },
  { value: "audio", label: "Audio" },
  { value: "embedding", label: "Embeddings" },
  { value: "image-gen", label: "Image gen" },
  { value: "video-gen", label: "Video gen" },
];

export const FORMAT_FILTER_OPTIONS: ReadonlyArray<{
  value: ModelFormatFilter;
  label: string;
}> = [
  { value: "all", label: "All formats" },
  { value: "recommended", label: "Recommended" },
  { value: "gguf", label: "GGUF" },
  { value: "checkpoint", label: "Safetensors" },
  { value: "mlx", label: "MLX" },
  { value: "unsloth", label: "Exports & Fine-tunes" },
];

const BILLION = 1_000_000_000;

export function formatParamCount(totalParams: number | undefined): string {
  if (!totalParams || totalParams <= 0) return "N/A";
  const billions = totalParams / BILLION;
  if (billions >= 1) {
    return `${billions >= 100 ? Math.round(billions) : Number(billions.toFixed(billions >= 10 ? 0 : 1))}B`;
  }
  const millions = totalParams / 1_000_000;
  return `${Math.round(millions)}M`;
}

const PARAM_IN_ID_RE = /(\d+(?:\.\d+)?)\s*[bB](?=$|[^a-z0-9])/gi;

export function paramLabelFromId(repo: string): string | null {
  let bestLabel: string | null = null;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (const match of repo.matchAll(PARAM_IN_ID_RE)) {
    const value = Number.parseFloat(match[1]);
    if (Number.isFinite(value) && value > bestValue) {
      bestValue = value;
      bestLabel = match[1];
    }
  }
  return bestLabel ? `${bestLabel}B` : null;
}

export function formatModelParamLabel(
  repo: string,
  totalParams: number | undefined,
): string {
  return paramLabelFromId(repo) ?? formatParamCount(totalParams);
}

export function formatPipelineTag(tag: string | undefined): string | null {
  if (!tag) return null;
  return tag
    .split(/[-_]/)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export function formatLibrary(name: string | undefined): string | null {
  if (!name) return null;
  if (name === "transformers") return "Transformers";
  return name;
}

export function buildSummary(result: HfModelResult): string {
  const parts: string[] = [];
  const pipeline = formatPipelineTag(result.pipelineTag);
  if (pipeline) parts.push(pipeline);
  if (result.totalParams)
    parts.push(`${compactNumber(result.totalParams)} params`);
  if (result.isGguf) {
    parts.push("GGUF");
  } else {
    const library = formatLibrary(result.libraryName);
    if (library) parts.push(library);
  }
  return parts.join(" · ") || "Hugging Face model";
}

function compactNumber(value: number): string {
  return new Intl.NumberFormat("en", {
    notation: "compact",
    maximumFractionDigits: value < 10 ? 1 : 0,
  }).format(value);
}

function finiteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value)
    ? value
    : undefined;
}

export function toHfModelResult(raw: unknown): HfModelResult | null {
  if (!raw || typeof raw !== "object") {
    return null;
  }

  const model = raw as {
    name?: string;
    downloads?: number;
    likes?: number;
    private?: boolean;
    gated?: false | "auto" | "manual";
    task?: string;
    pipeline_tag?: string;
    library_name?: string;
    updatedAt?: Date | string;
    createdAt?: Date | string;
    downloadsAllTime?: number;
    safetensors?: { total?: number; parameters?: Record<string, number> };
    gguf?: { total?: number; architecture?: string };
    tags?: string[];
    config?: { quantization_config?: { quant_method?: string } };
    sha?: string;
  };

  if (!model.name) return null;

  const isGguf = hubRepoIsGguf({
    name: model.name,
    gguf: model.gguf,
    tags: model.tags,
    library_name: model.library_name,
  });
  const updatedAt =
    model.updatedAt instanceof Date
      ? model.updatedAt.toISOString()
      : typeof model.updatedAt === "string"
        ? model.updatedAt
        : undefined;
  const createdAt =
    model.createdAt instanceof Date
      ? model.createdAt.toISOString()
      : typeof model.createdAt === "string"
        ? model.createdAt
        : undefined;

  return {
    id: model.name,
    downloads: finiteNumber(model.downloads) ?? 0,
    likes: finiteNumber(model.likes) ?? 0,
    private: model.private,
    gated: model.gated,
    totalParams:
      finiteNumber(model.safetensors?.total) ??
      (model.gguf
        ? ggufRepoParams(model.name, finiteNumber(model.gguf.total))
        : undefined),
    estimatedSizeBytes: estimateSizeFromDtypes(model.safetensors?.parameters),
    isGguf,
    baseModel: detectBaseModel(model.tags),
    tags: model.tags,
    pipelineTag: model.task ?? model.pipeline_tag,
    updatedAt,
    createdAt,
    downloadsAllTime: finiteNumber(model.downloadsAllTime),
    libraryName: model.library_name,
    quantMethod: model.config?.quantization_config?.quant_method,
    ...(typeof model.sha === "string" && model.sha ? { revision: model.sha } : {}),
  };
}

// Must cover every row field buildDiscoverRows reads, or the memoised grid goes stale.
export function discoveryInventorySignature(
  cachedRows: readonly CachedInventoryRow[],
  localRows: readonly LocalInventoryRow[],
): string {
  const state = (row: {
    partial?: boolean;
    downloading?: boolean;
    companionPrefetch?: boolean;
    oneFileReady?: boolean;
  }) =>
    row.companionPrefetch
      ? "x"
      : isUnfinishedRow(row)
        ? row.downloading
          ? "d"
          : "p"
        : "c";
  const parts: string[] = [];
  for (const row of cachedRows) {
    parts.push(
      `c:${row.repoId.toLowerCase()}:${row.modelFormat}:${state(row)}`,
    );
  }
  for (const row of localRows) {
    parts.push(
      `l:${(row.repoId ?? row.id).toLowerCase()}:${row.modelFormat}:${state(row)}`,
    );
  }
  return parts.sort().join("|");
}

function rowsByRepo<T extends { repoId?: string | null }>(
  rows: readonly T[],
): Map<string, T[]> {
  const byRepo = new Map<string, T[]>();
  for (const row of rows) {
    const key = repoKey(row.repoId);
    const known = byRepo.get(key);
    if (known) known.push(row);
    else byRepo.set(key, [row]);
  }
  return byRepo;
}

/** `built` caches rows across pages; drop it when the inventory signature changes. */
export function buildDiscoverRows(
  results: HfModelResult[],
  cachedRows: CachedInventoryRow[],
  localRows: LocalInventoryRow[],
  built?: WeakMap<HfModelResult, DiscoverRow>,
): DiscoverRow[] {
  const cachedByRepo = rowsByRepo(cachedRows);
  const localByRepo = rowsByRepo(localRows);
  return results.map((result) => {
    const known = built?.get(result);
    if (known) return known;
    const key = repoKey(result.id);
    const resource = resolveInventoryResource({
      repoId: result.id,
      cachedRows: cachedByRepo.get(key) ?? [],
      localRows: localByRepo.get(key) ?? [],
      formatHint: result.isGguf ? "gguf" : "non-gguf",
    });
    const companionPrefetch =
      (resource.cachedRow?.companionPrefetch ??
        resource.localRow?.companionPrefetch) === true;
    const partial =
      !companionPrefetch &&
      isUnfinishedRow(resource.cachedRow ?? resource.localRow ?? {});
    const downloading =
      partial &&
      Boolean(
        resource.cachedRow?.downloading ?? resource.localRow?.downloading,
      );
    const row = {
      id: result.id,
      owner: ownerOf(result.id),
      repo: repoOf(result.id),
      result,
      isAvailableOnDevice:
        !companionPrefetch && Boolean(resource.cachedRow || resource.localRow),
      isPartialOnDevice: partial,
      isDownloadingOnDevice: downloading,
      summary: buildSummary(result),
      capabilities: detectCapabilities(
        result.tags,
        result.pipelineTag,
        result.id,
      ),
    };
    built?.set(result, row);
    return row;
  });
}

// Pipelines that make pictures, video or sound, which Text only must never list.
const MEDIA_OUTPUT_TASKS: ReadonlySet<string> = new Set([
  "text-to-image",
  "image-to-image",
  "image-text-to-image",
  "unconditional-image-generation",
  "text-to-video",
  "image-to-video",
  "image-text-to-video",
  "video-to-video",
  "text-to-speech",
  "text-to-audio",
  "audio-to-audio",
  "text-to-3d",
  "image-to-3d",
]);

export function matchesHubCapability(
  row: {
    capabilities: Array<{ key: CapabilityKey }>;
    result: Pick<HfModelResult, "tags" | "pipelineTag" | "id">;
  },
  key: HubCapabilityFilter,
): boolean {
  if (key === "text") {
    return (
      !HUB_CAPABILITY_FILTERS.some(
        (other) => other !== "text" && matchesHubCapability(row, other),
      ) &&
      // A generator neither box claims (video-to-video), or a media task the detector misses.
      !matchesCapability(row.capabilities, "diffusion") &&
      !MEDIA_OUTPUT_TASKS.has(row.result.pipelineTag?.toLowerCase() ?? "") &&
      !(row.result.tags ?? []).some((tag) =>
        MEDIA_OUTPUT_TASKS.has(tag.toLowerCase()),
      )
    );
  }
  if (key !== "image-gen" && key !== "video-gen")
    return matchesCapability(row.capabilities, key);
  // LTX GGUFs lack a pipeline tag; generationKinds still excludes video-to-video.
  if (key === "video-gen" && isVideoFamilyName(row.result.id))
    return generationKinds(
      row.result.tags,
      row.result.pipelineTag,
      row.result.id,
    ).video;
  if (!matchesCapability(row.capabilities, "diffusion")) return false;
  const kinds = generationKinds(
    row.result.tags,
    row.result.pipelineTag,
    row.result.id,
  );
  return key === "image-gen" ? kinds.image : kinds.video;
}

export function matchesCapability(
  capabilities: Array<{ key: CapabilityKey }>,
  capabilityFilter: CapabilityFilter,
): boolean {
  if (capabilityFilter === "all") return true;
  return capabilities.some((capability) => capability.key === capabilityFilter);
}

const LANGUAGE_TAG_PREFIX = "language:";

export function parseLanguageTags(
  tags: readonly string[] | null | undefined,
): string[] {
  const langs: string[] = [];
  for (const tag of tags ?? []) {
    if (!tag.startsWith(LANGUAGE_TAG_PREFIX)) continue;
    const code = tag.slice(LANGUAGE_TAG_PREFIX.length);
    if (code && !langs.includes(code)) langs.push(code);
  }
  return langs;
}
