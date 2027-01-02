// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import {
  disposableTimeoutSignal,
  withAbort,
} from "@/features/hub/lib/abort-signals";
import { hubTokenHeader } from "@/features/hub/lib/hub-token-header";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { localPathCacheKey } from "@/features/hub/lib/local-path";
import { isHuggingFaceOffline } from "@/features/hub/lib/network";
import { fingerprintToken } from "@/features/hub/lib/token-fingerprint";
import { bumpInventoryVersion } from "@/features/hub/stores/inventory-events";
import { notifyModelDeleted } from "@/lib/model-lifecycle-events";
import {
  discardDeletedInventoryHints,
  discardDeletedModelInventoryHints,
} from "../download-manager/download-manager-state";
import type { SharedFiles } from "../lib/freed-bytes";
import type { ScanFolderStatus } from "../lib/scan-folder-status";
import type { LocalSource } from "./constants";
import { bumpGgufVariantsCacheVersion } from "./gguf-variants-cache-events";

export type ModelInventoryFormat =
  | "gguf"
  | "safetensors"
  | "adapter"
  | "checkpoint"
  | "unknown";
export type ModelInventoryRuntime =
  | "llama_cpp"
  | "transformers"
  | "adapter"
  | "unknown";
export type BaseModelSource = "huggingface" | "local" | "unknown";

export interface BackendModelCapabilities {
  can_train?: boolean;
  train_block_reason?: string | null;
  can_chat?: boolean;
  can_delete?: boolean;
  can_download?: boolean;
  requires_variant?: boolean;
  supports_lora?: boolean;
  supports_vision?: boolean;
}

export interface CachedGgufRepo {
  repo_id: string;
  inventory_id?: string | null;
  load_id?: string | null;
  model_format?: ModelInventoryFormat | null;
  runtime?: ModelInventoryRuntime | null;
  format_variant?: string | null;
  capabilities?: BackendModelCapabilities | null;
  size_bytes: number;
  total_size_bytes?: number | null;
  elsewhere_size_bytes?: number | null;
  cache_path?: string;
  /** Epoch seconds. */
  last_modified?: number | null;
  partial?: boolean;
  partial_transport?: string | null;
  partial_resumable?: boolean;
  pipeline_tag?: string | null;
  task?: string | null;
  audio_type?: string | null;
  audio_workflows?: string[] | null;
  audio_tools?: string[] | null;
  umbrella_folder?: boolean;
  has_unfinished_variant?: boolean;
  tags?: string[];
  library_name?: string | null;
}

export interface CachedModelRepo {
  repo_id: string;
  inventory_id?: string | null;
  load_id?: string | null;
  model_format?: ModelInventoryFormat | null;
  artifact_kind?: LocalArtifactKind | null;
  runtime?: ModelInventoryRuntime | null;
  format_variant?: string | null;
  capabilities?: BackendModelCapabilities | null;
  size_bytes: number;
  total_size_bytes?: number | null;
  elsewhere_size_bytes?: number | null;
  cache_path?: string;
  /** Epoch seconds. */
  last_modified?: number | null;
  partial?: boolean;
  partial_transport?: string | null;
  partial_resumable?: boolean;
  pipeline_tag?: string | null;
  task?: string | null;
  audio_type?: string | null;
  audio_workflows?: string[] | null;
  audio_tools?: string[] | null;
  tags?: string[];
  library_name?: string | null;
  quant_method?: string | null;
}

export interface CachedInventoryResponse<Repo> {
  cached: Repo[];
  scan_confirmed?: boolean;
}

export interface LocalModelInfo {
  is_strata_ple?: boolean;
  id: string;
  inventory_id?: string | null;
  load_id?: string | null;
  display_name: string;
  path: string;
  size_bytes?: number;
  total_size_bytes?: number | null;
  elsewhere_size_bytes?: number | null;
  one_file_ready?: boolean;
  model_format?: ModelInventoryFormat | null;
  artifact_kind?: LocalArtifactKind | null;
  runtime?: ModelInventoryRuntime | null;
  format_variant?: string | null;
  capabilities?: BackendModelCapabilities | null;
  source: LocalSource;
  model_id?: string | null;
  active_cache?: boolean | null;
  base_model?: string | null;
  base_model_source?: BaseModelSource | null;
  adapter_type?: string | null;
  training_method?: string | null;
  updated_at?: number | null;
  partial?: boolean;
  partial_transport?: string | null;
  partial_resumable?: boolean;
  /** Holds only a GGUF load's VAE or text encoder: not a download to continue. */
  companion_prefetch?: boolean;
  part_of?: string | null;
  missing_parts?: ModelPart[];
  pipeline_tag?: string | null;
  task?: string | null;
  audio_type?: string | null;
  audio_workflows?: string[] | null;
  audio_tools?: string[] | null;
  media_family?: string | null;
  problem?: string | null;
  tags?: string[];
  library_name?: string | null;
  quant_method?: string | null;
}

export type ModelPart = "model" | "text_encoder" | "vae" | "settings";

export type LocalArtifactKind =
  | "diffusers_pipeline"
  | "diffusers_modular_pipeline"
  | "diffusers_dual_pipeline"
  | "transformers_model"
  | "single_file_checkpoint"
  | "gguf"
  | "adapter"
  | "unknown";

export interface LocalModelListResponse {
  models_dir: string;
  hf_cache_dir?: string | null;
  lmstudio_dirs: string[];
  ollama_dirs?: string[];
  hermes_dirs?: string[];
  models: LocalModelInfo[];
}

export interface CachedDatasetRepo {
  repo_id: string;
  size_bytes: number;
  /** Epoch seconds. */
  last_modified?: number | null;
  cache_path?: string;
  load_cache_path?: string;
  partial?: boolean;
  partial_transport?: string | null;
  partial_resumable?: boolean;
}

export type LocalDatasetInfo = {
  metadata?: {
    actual_num_records?: number | null;
    target_num_records?: number | null;
    total_num_batches?: number | null;
    num_completed_batches?: number | null;
    columns?: string[] | null;
  } | null;
  id: string;
  label: string;
  path: string;
  source: "recipe" | "upload" | "linked";
  rows?: number | null;
  updated_at?: number | null;
};

export type LocalDatasetsResponse = {
  datasets: LocalDatasetInfo[];
};

export interface ScanFolderInfo {
  id: number;
  path: string;
  created_at: string;
  recursive?: boolean;
  /** Absent on older backends, which means "ok". */
  status?: ScanFolderStatus;
}

export interface GgufVariantDetail {
  is_strata_ple?: boolean;
  context_length?: number | null;
  cache_path?: string | null;
  /** Opaque stand-in for `cache_path` under host-path redaction. */
  cache_ref?: string | null;
  filename: string;
  quant: string;
  display_label?: string | null;
  size_bytes: number;
  download_size_bytes?: number;
  estimated_resident_gb?: number | null;
  /** Included in `size_bytes`; 0 when none or on an older backend. */
  lookup_table_bytes?: number;
  task_default?: boolean;
  pending_drafter_filename?: string | null;
  pending_drafter_size_bytes?: number;
  download_remaining_bytes?: number | null;
  downloaded?: boolean;
  update_available?: boolean;
  partial?: boolean;
  partial_transport?: string | null;
  partial_resumable?: boolean;
  /** Empty leftover quant folder, listed only for deletion; no such file exists. */
  cleanable?: boolean;
  /** Variants sharing this key share one companion download footprint. */
  dependency_key?: string | null;
  audio_tools?: string[] | null;
  engram_precision?: string | null;
  engram_ready?: string[];
}

export interface EngramTableDetail {
  precision: string;
  filename: string;
  size_bytes: number;
  downloaded: boolean;
  deletable?: boolean;
}

export interface GgufVariantsResponse {
  repo_id: string;
  variants: GgufVariantDetail[];
  has_vision: boolean;
  default_variant: string | null;
  audio_tool_variants?: Record<string, string> | null;
  dependencies_resolved?: boolean;
  variant_format?: string | null;
  /** Most precise first. */
  engram_tables?: EngramTableDetail[];
  /** Whether this server's llama.cpp takes --ple; null when there are no tables or no probe. */
  engram_supported?: boolean | null;
  drafter_kinds?: string[] | null;
  extras_pending?: boolean;
}

async function parseJsonOrThrow<T>(
  response: Response,
  fallback?: string,
): Promise<T> {
  if (!response.ok) {
    throw new Error(await readFastApiError(response, fallback));
  }
  return response.json();
}

async function throwIfNotOk(
  response: Response,
  fallback?: string,
): Promise<void> {
  if (!response.ok) {
    throw new Error(await readFastApiError(response, fallback));
  }
}

const INVENTORY_TIMEOUT_MS = 30_000;

async function withHubTimeout<T>(
  ms: number,
  request: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  const timeout = disposableTimeoutSignal(ms);
  try {
    return await request(timeout.signal);
  } finally {
    timeout.dispose();
  }
}

export async function listLocalModels(): Promise<LocalModelListResponse> {
  const response = await withHubTimeout(INVENTORY_TIMEOUT_MS, (signal) =>
    authFetch("/api/hub/local", { signal }),
  );
  return parseJsonOrThrow<LocalModelListResponse>(response);
}

export async function listUnslothModels(): Promise<LocalModelListResponse> {
  const response = await withHubTimeout(INVENTORY_TIMEOUT_MS, (signal) =>
    authFetch("/api/hub/unsloth-models", { signal }),
  );
  return parseJsonOrThrow<LocalModelListResponse>(response);
}

export async function fetchCachedGgufInventory(
  hfToken?: string | null,
): Promise<CachedInventoryResponse<CachedGgufRepo>> {
  const response = await withHubTimeout(INVENTORY_TIMEOUT_MS, (signal) =>
    authFetch("/api/hub/cached-gguf", {
      headers: hubTokenHeader(hfToken),
      signal,
    }),
  );
  return await parseJsonOrThrow<CachedInventoryResponse<CachedGgufRepo>>(
    response,
  );
}

export async function listCachedGguf(
  hfToken?: string | null,
): Promise<CachedGgufRepo[]> {
  return (await fetchCachedGgufInventory(hfToken)).cached;
}

export interface CachedLoraAdapter {
  repo_id: string;
  filename: string;
  path: string;
}

export async function listCachedLoraAdapters(): Promise<CachedLoraAdapter[]> {
  const response = await withHubTimeout(INVENTORY_TIMEOUT_MS, (signal) =>
    authFetch("/api/hub/cached-lora-adapters", { signal }),
  );
  return (await parseJsonOrThrow<{ adapters: CachedLoraAdapter[] }>(response))
    .adapters;
}

export async function fetchCachedModelsInventory(
  hfToken?: string | null,
): Promise<CachedInventoryResponse<CachedModelRepo>> {
  const response = await withHubTimeout(INVENTORY_TIMEOUT_MS, (signal) =>
    authFetch("/api/hub/cached-models", {
      headers: hubTokenHeader(hfToken),
      signal,
    }),
  );
  return await parseJsonOrThrow<CachedInventoryResponse<CachedModelRepo>>(
    response,
  );
}

export async function listCachedModels(
  hfToken?: string | null,
): Promise<CachedModelRepo[]> {
  return (await fetchCachedModelsInventory(hfToken)).cached;
}

export async function listLocalDatasets(): Promise<LocalDatasetsResponse> {
  const response = await withHubTimeout(INVENTORY_TIMEOUT_MS, (signal) =>
    authFetch("/api/hub/datasets/local", { signal }),
  );
  return parseJsonOrThrow<LocalDatasetsResponse>(response);
}

export async function listCachedDatasets(): Promise<CachedDatasetRepo[]> {
  const response = await withHubTimeout(INVENTORY_TIMEOUT_MS, (signal) =>
    authFetch("/api/hub/datasets/cached", { signal }),
  );
  const data = await parseJsonOrThrow<{ cached: CachedDatasetRepo[] }>(response);
  return data.cached;
}

export async function deleteCachedDataset(
  repoId: string,
  cachePath?: string | null,
): Promise<void> {
  const payload: Record<string, string> = { repo_id: repoId };
  if (cachePath) {
    payload.cache_path = cachePath;
  }
  const response = await authFetch("/api/hub/datasets/cached", {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  await throwIfNotOk(response, `Failed to delete dataset (${response.status})`);
  discardDeletedInventoryHints(repoId, ["dataset"]);
  bumpInventoryVersion();
}

export interface CompanionAssetInfo {
  repo_id: string;
  size_bytes: number;
  needed_by: string[];
}

export interface CachedCopyInfo {
  repo_id: string;
  size_bytes: number;
  cache_path?: string | null;
  cache_ref?: string | null;
}

export interface DeleteImpact {
  cache_path?: string | null;
  repo_id: string;
  variant?: string | null;
  reclaimed_bytes: number;
  retained_companions: CompanionAssetInfo[];
  freeable_companions: CompanionAssetInfo[];
  blocked_by: string[];
  own_parts?: CachedCopyInfo[];
  /** Copies that must be deleted with this one, in the order the server deletes them. */
  delete_with?: CachedCopyInfo[];
  own_files_blocking?: string[];
  unread_folders?: string[];
}

export interface OrphanCompanions {
  companions: CachedCopyInfo[];
  shared_files?: SharedFiles[];
  total_bytes: number;
  unread_folders?: string[];
  withheld?: boolean;
}

export async function fetchDeleteImpact(
  repoId: string,
  variant?: string | null,
  cachePath?: string | null,
  hfToken?: string | null,
): Promise<DeleteImpact | null> {
  try {
    const response = await authFetch("/api/hub/delete-impact", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...hubTokenHeader(hfToken) },
      body: JSON.stringify(
        variant
          ? { repo_id: repoId, variant, ...(cachePath ? { cache_path: cachePath } : {}) }
          : { repo_id: repoId, ...(cachePath ? { cache_path: cachePath } : {}) },
      ),
    });
    if (!response.ok) return null;
    return (await response.json()) as DeleteImpact;
  } catch {
    return null;
  }
}

export interface SharedBytes {
  sharedBytes: number;
  downloadBytes: number;
}

/** What another model on this PC already has of a whole-model download; null when nothing or not known. */
export async function fetchSharedBytes(
  repoId: string,
  hfToken?: string | null,
  signal?: AbortSignal,
): Promise<SharedBytes | null> {
  const response = await authFetch(`/api/hub/shared-bytes?repo_id=${encodeURIComponent(repoId)}`, {
    headers: hubTokenHeader(hfToken),
    signal,
  });
  if (!response.ok) return null;
  const answer = (await response.json()) as { shared_bytes: number; download_bytes: number };
  return answer.shared_bytes > 0
    ? { sharedBytes: answer.shared_bytes, downloadBytes: answer.download_bytes }
    : null;
}

export async function fetchOrphanCompanions(): Promise<OrphanCompanions> {
  const response = await authFetch("/api/hub/orphan-companions");
  return await parseJsonOrThrow<OrphanCompanions>(response);
}

export async function deleteCachedModel(
  repoId: string,
  variant?: string,
  hfToken?: string | null,
  cachePath?: string | null,
  onlyIfOrphan?: boolean,
  together: CachedCopyInfo[] = [],
): Promise<void> {
  const payload: Record<string, unknown> = { repo_id: repoId };
  if (variant) {
    payload.variant = variant;
  }
  if (cachePath) {
    payload.cache_path = cachePath;
  }
  if (onlyIfOrphan) {
    payload.only_if_orphan = true;
  }
  if (together.length > 0) {
    payload.delete_with = together.map((copy) => ({
      repo_id: copy.repo_id,
      cache_path: copy.cache_ref ?? copy.cache_path,
    }));
  }
  const response = await authFetch("/api/hub/delete-cached", {
    method: "DELETE",
    headers: { "Content-Type": "application/json", ...hubTokenHeader(hfToken) },
    body: JSON.stringify(payload),
  });
  try {
    await throwIfNotOk(response);
    discardDeletedModelInventoryHints(repoId, variant);
    bumpInventoryVersion();
    notifyModelDeleted(repoId);
    for (const copy of together) {
      discardDeletedModelInventoryHints(copy.repo_id);
      notifyModelDeleted(copy.repo_id);
    }
  } catch (error) {
    // A group delete that stops midway has already removed some copies.
    if (together.length > 0) bumpInventoryVersion();
    throw error;
  } finally {
    invalidateGgufVariantsCache(repoId);
    for (const copy of together) invalidateGgufVariantsCache(copy.repo_id);
  }
}

export async function deleteEngramTable(
  repoId: string,
  precision: string,
): Promise<void> {
  const response = await authFetch("/api/hub/engram-table", {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo_id: repoId, precision }),
  });
  try {
    await throwIfNotOk(response, `Failed to delete the ${precision} Engram table`);
    bumpInventoryVersion();
  } finally {
    invalidateGgufVariantsCache(repoId);
  }
}

export const DELETABLE_LOCAL_SOURCES: ReadonlySet<string> = new Set([
  "models_dir",
  "lmstudio",
  "custom",
  "ollama",
  "hermes",
  "omlx",
]);

/** `id` picks between Ollama tags that share one blob path. */
export async function revealLocalModel(path: string, id?: string): Promise<void> {
  const response = await authFetch("/api/hub/local/reveal", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, id }),
  });
  await throwIfNotOk(response);
}

export async function deleteUploadedDataset(id: string): Promise<void> {
  const response = await authFetch("/api/hub/datasets/local/upload", {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id }),
  });
  await throwIfNotOk(response);
  bumpInventoryVersion();
}

/** What `deleteLocalModel` with the same arguments removes, and what it leaves in the folder. */
export interface LocalDeletePlan {
  file_count: number;
  size_bytes: number;
  kept: string[];
  kept_count: number;
  refusal: string | null;
  foreign?: [string, number | null][];
  foreign_count?: number;
}

export async function fetchLocalDeletePlan(path: string, id?: string, trained?: boolean): Promise<LocalDeletePlan> {
  const response = await authFetch("/api/hub/local/delete-plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, id, trained }),
  });
  return parseJsonOrThrow<LocalDeletePlan>(response);
}

/** What stayed in the folder; an Ollama tag answers neither. */
export type LocalDeleteResult = Partial<Pick<LocalDeletePlan, "kept" | "kept_count">>;

/** `id`: an `inventory_id` deletes one format of a folder that holds two. */
export async function deleteLocalModel(path: string, id?: string): Promise<LocalDeleteResult> {
  const response = await authFetch("/api/hub/local/delete", {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, id }),
  });
  try {
    const result = await parseJsonOrThrow<LocalDeleteResult>(response);
    bumpInventoryVersion();
    return result ?? {};
  } finally {
    invalidateGgufVariantsCache(path);
  }
}

export const MOVABLE_LOCAL_SOURCES: ReadonlySet<string> = new Set([
  "hf_cache",
  "custom",
  "models_dir",
  "lmstudio",
]);

export interface MoveLocalModelResult {
  status: string;
  source_path: string;
  destination_path: string;
  symlink_created?: boolean;
}

export async function getModelsFolder(): Promise<string> {
  const response = await authFetch("/api/hub/models-folder");
  const data = await parseJsonOrThrow<{ path?: string }>(response);
  return typeof data?.path === "string" ? data.path : "";
}

export async function moveLocalModel(
  path: string,
  destinationDir: string,
  options?: { id?: string; leaveSymlink?: boolean },
): Promise<MoveLocalModelResult> {
  const response = await authFetch("/api/hub/local/move", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      path,
      destination_dir: destinationDir,
      id: options?.id,
      leave_symlink: Boolean(options?.leaveSymlink),
    }),
  });
  try {
    const result = await parseJsonOrThrow<MoveLocalModelResult>(response);
    bumpInventoryVersion();
    return result;
  } finally {
    invalidateGgufVariantsCache();
  }
}

export async function listScanFolders(): Promise<ScanFolderInfo[]> {
  const response = await authFetch("/api/hub/scan-folders");
  const data = await parseJsonOrThrow<{ folders?: ScanFolderInfo[] }>(
    response,
  );
  // A body without this list must not crash the page.
  return Array.isArray(data?.folders) ? data.folders : [];
}

export async function addScanFolder(
  path: string,
  recursive?: boolean,
): Promise<ScanFolderInfo> {
  const response = await authFetch("/api/hub/scan-folders", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, recursive }),
  });
  const folder = await parseJsonOrThrow<ScanFolderInfo>(response);
  bumpInventoryVersion();
  return folder;
}

export async function removeScanFolder(id: number): Promise<void> {
  const response = await authFetch(`/api/hub/scan-folders/${id}`, {
    method: "DELETE",
  });
  await throwIfNotOk(response);
  bumpInventoryVersion();
}

const GGUF_VARIANTS_TTL_MS = 30 * 1000;
const GGUF_VARIANTS_LOCAL_TTL_MS = 10 * 60 * 1000;
const GGUF_VARIANTS_TIMEOUT_MS = 30_000;
const GGUF_VARIANTS_CACHE_MAX_ENTRIES = 64;

interface GgufVariantsCacheEntry {
  expiresAt: number;
  promise: Promise<GgufVariantsResponse>;
}

const ggufVariantsCache = new Map<string, GgufVariantsCacheEntry>();

function pruneGgufVariantsCache(now = Date.now()): void {
  for (const [key, entry] of ggufVariantsCache) {
    if (entry.expiresAt <= now) {
      ggufVariantsCache.delete(key);
    }
  }
  while (ggufVariantsCache.size > GGUF_VARIANTS_CACHE_MAX_ENTRIES) {
    const oldest = ggufVariantsCache.keys().next().value;
    if (!oldest) {
      break;
    }
    ggufVariantsCache.delete(oldest);
  }
}

function ggufVariantsTtlMs(
  response: GgufVariantsResponse,
  preferLocalCache: boolean,
): number {
  if (
    preferLocalCache &&
    response.variants.some((variant) => variant.downloaded)
  ) {
    return GGUF_VARIANTS_LOCAL_TTL_MS;
  }
  return GGUF_VARIANTS_TTL_MS;
}

function ggufVariantsCacheKey(
  repoId: string,
  hfToken: string | undefined,
  mode: "offline" | "local" | "remote",
  localPath: string | null,
  includeCacheLocations: boolean,
): string {
  return `${repoId}::${fingerprintToken(hfToken)}::${mode}::${localPathCacheKey(localPath)}::${includeCacheLocations}`;
}

export async function listGgufVariants(
  repoId: string,
  hfToken?: string,
  options?: {
    localOnly?: boolean;
    preferLocalCache?: boolean;
    includeCacheLocations?: boolean;
    localPath?: string | null;
    signal?: AbortSignal;
  },
): Promise<GgufVariantsResponse> {
  const offline = options?.localOnly === true || isHuggingFaceOffline();
  const localPath = options?.localPath?.trim() || null;
  const preferLocalCache = !!options?.preferLocalCache || offline;
  const signal = options?.signal;
  const key = ggufVariantsCacheKey(
    repoId,
    hfToken,
    offline ? "offline" : preferLocalCache ? "local" : "remote",
    localPath,
    !!options?.includeCacheLocations,
  );
  const now = Date.now();
  const hit = ggufVariantsCache.get(key);
  if (hit && now < hit.expiresAt) {
    ggufVariantsCache.delete(key);
    ggufVariantsCache.set(key, hit);
    return withAbort(hit.promise, signal);
  }
  if (hit) {
    ggufVariantsCache.delete(key);
  }
  const params = new URLSearchParams({ repo_id: repoId });
  if (options?.includeCacheLocations) {
    params.set("include_cache_locations", "true");
  }
  if (preferLocalCache) {
    params.set("prefer_local_cache", "true");
  }
  if (localPath) {
    params.set("local_path", localPath);
  }
  if (offline) {
    params.set("offline", "true");
  }
  const requestPromise = withHubTimeout(
    GGUF_VARIANTS_TIMEOUT_MS,
    async (signal) => {
      const response = await authFetch(`/api/hub/gguf-variants?${params}`, {
        headers: hubTokenHeader(hfToken),
        signal,
      });
      return parseJsonOrThrow<GgufVariantsResponse>(response);
    },
  );
  const promise = requestPromise.then((result) => {
    const current = ggufVariantsCache.get(key);
    if (current?.promise === promise) {
      current.expiresAt = result.extras_pending
        ? 0
        : Date.now() + ggufVariantsTtlMs(result, preferLocalCache);
    }
    return result;
  });
  ggufVariantsCache.set(key, {
    expiresAt: now + GGUF_VARIANTS_TTL_MS,
    promise,
  });
  pruneGgufVariantsCache(now);
  promise.catch(() => {
    if (ggufVariantsCache.get(key)?.promise === promise) {
      ggufVariantsCache.delete(key);
    }
  });
  return withAbort(promise, signal);
}

/** Drops older cached listings so later single reads hit the disk too. */
export async function listLocalGgufVariants(
  targets: { id: string; localPath: string | null }[],
  hfToken?: string,
): Promise<(GgufVariantsResponse | null)[]> {
  for (const { id, localPath } of targets) {
    ggufVariantsCache.delete(
      ggufVariantsCacheKey(id, hfToken, "offline", localPath, true),
    );
  }
  const results = await withHubTimeout(
    GGUF_VARIANTS_TIMEOUT_MS,
    async (signal) => {
      const response = await authFetch("/api/hub/gguf-variants/local", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...hubTokenHeader(hfToken),
        },
        body: JSON.stringify({
          targets: targets.map(({ id, localPath }) => ({
            repo_id: id,
            local_path: localPath,
          })),
        }),
        signal,
      });
      return parseJsonOrThrow<{ results: (GgufVariantsResponse | null)[] }>(
        response,
      );
    },
  ).then(
    (answer) => answer.results,
    () => [],
  );
  return targets.map((_, i) => results[i] ?? null);
}

export async function checkCheckpointUpdate(
  repoId: string,
  hfToken?: string,
  loadId?: string | null,
): Promise<boolean> {
  const params = new URLSearchParams({ repo_id: repoId });
  // A path load id means the row loads a pinned snapshot.
  if (loadId && loadId.toLowerCase() !== repoId.toLowerCase()) {
    params.set("load_path", loadId);
  }
  const result = await withHubTimeout(
    GGUF_VARIANTS_TIMEOUT_MS,
    async (signal) =>
      parseJsonOrThrow<{ update_available?: boolean }>(
        await authFetch(`/api/hub/checkpoint-update?${params}`, {
          headers: hubTokenHeader(hfToken),
          signal,
        }),
      ),
  );
  return result.update_available === true;
}

export function invalidateGgufVariantsCache(repoId?: string): void {
  if (!repoId) {
    ggufVariantsCache.clear();
    bumpGgufVariantsCacheVersion();
    return;
  }
  const repoPrefix = `${repoId}::`.toLowerCase();
  for (const key of ggufVariantsCache.keys()) {
    if (key.toLowerCase().startsWith(repoPrefix)) {
      ggufVariantsCache.delete(key);
    }
  }
  bumpGgufVariantsCacheVersion(repoId);
}
