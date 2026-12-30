// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import { getHfEndpoint, useHfEndpoint } from "@/lib/hf-endpoint";
import type { PipelineType } from "@huggingface/hub";
import { listModels, modelInfo } from "@huggingface/hub";
import {
  startTransition,
  useCallback,
  useEffect,
  useMemo,
  useState,
} from "react";
import {
  type CachedResult,
  cachedModelInfo,
  primeCacheFromListing,
} from "../lib/hf-cache";
import { EMBEDDING_TAGS, estimateSizeFromDtypes } from "../lib/hf-model-meta";
import { mergeTaskIterators } from "../lib/merge-task-iterators";
import { detectBaseModel } from "../lib/model-capabilities";
import { isGgufLike } from "../lib/model-identifiers";
import { ggufRepoParams } from "@/lib/model-size";
import { type FreshRankable, rankFresh } from "../lib/fresh-ranking";
import { type ProviderLogo, resolveOwnerProviderLogo } from "../lib/provider-logos";
import {
  matchProviderByQuery,
  providerHubOrgs,
  providerSearchTerms,
} from "../lib/provider-search";
import { fetchWithTimeout, getHubPhase } from "../lib/network";
import { LruMap } from "../lib/lru-map";
import { fingerprintToken } from "../lib/token-fingerprint";
import {
  modelSearchText,
  normalizeForSearch,
  parseOwnerSearchQuery,
} from "../lib/search-text";
import {
  type UnslothSupport,
  type UnslothSupportStatus,
  classifyUnslothSupport,
} from "../lib/unsloth-support";
import {
  filterModelListing,
  hasModelSearchFilters,
  needsModelMetadata,
  parameterRange,
  type ModelSearchFilters,
} from "../lib/model-search-filters";
import {
  MAX_RAW_ITEMS_PER_BATCH,
  pullBatch,
  useHubPaginatedSearch,
} from "./use-hub-paginated-search";

// "gguf" is missing from the SDK's key type but works; it fills m.gguf.total.
const ALL_FIELDS = [
  "safetensors",
  "tags",
  "library_name",
  "config",
  "createdAt",
  "downloadsAllTime",
  "gguf",
  "trendingScore",
] as unknown as (
  | "safetensors"
  | "tags"
  | "library_name"
  | "config"
  | "createdAt"
  | "downloadsAllTime"
)[];

export { classifyUnslothSupport };
export type { UnslothSupport, UnslothSupportStatus };

export type HfSortKey =
  // Not a Hub sort; ranked client-side in lib/fresh-ranking.ts.
  | "fresh"
  | "trendingScore"
  | "downloads"
  | "likes"
  | "lastModified"
  | "createdAt";

export type HfSortDirection = "desc" | "asc";

export function hubListingSort(sortBy: HfSortKey): Exclude<HfSortKey, "fresh"> {
  return sortBy === "fresh" ? "createdAt" : sortBy;
}
export type HfTaskFilter = PipelineType | readonly PipelineType[] | undefined;

function normalizeTaskFilter(task: HfTaskFilter): readonly PipelineType[] {
  if (!task) return [];
  return typeof task === "string" ? [task] : task;
}

function taskMatches(
  pipelineTag: string | undefined,
  tasks: readonly PipelineType[],
): boolean {
  return (
    tasks.length === 0 ||
    !pipelineTag ||
    tasks.includes(pipelineTag as PipelineType)
  );
}

export interface HfModelResult {
  id: string;
  downloads: number;
  likes: number;
  statsUnknown?: boolean;
  private?: boolean;
  gated?: false | "auto" | "manual";
  totalParams?: number;
  estimatedSizeBytes?: number;
  estimatedResidentGb?: number;
  smallestResidentGb?: number;
  curatedSizeBytes?: number;
  isGguf: boolean;
  ggufArchitecture?: string;
  baseModel?: string | null;
  tags?: string[];
  pipelineTag?: string;
  updatedAt?: string;
  createdAt?: string;
  downloadsAllTime?: number;
  libraryName?: string;
  quantMethod?: string;
}

const DESC_ONLY_SORTS = new Set<HfSortKey>(["trendingScore"]);
const HF_SEARCH_TIMEOUT_MS = 15_000;
const FILTER_METADATA_TTL_MS = 5 * 60 * 1000;

function withGgufExpand(input: Parameters<typeof fetch>[0]): string {
  const rawUrl =
    typeof input === "string"
      ? input
      : input instanceof URL
        ? input.toString()
        : input.url;
  const url = new URL(rawUrl);
  if (!url.searchParams.getAll("expand").includes("gguf")) {
    url.searchParams.append("expand", "gguf");
  }
  return url.toString();
}

function makeHfFetch(signal?: AbortSignal): typeof fetch {
  return (input, init) =>
    fetchWithTimeout(
      withGgufExpand(input),
      signal ? { ...init, signal } : init,
      HF_SEARCH_TIMEOUT_MS,
    );
}

/** An SDK `limit` would end the listing, so set the page size in fetch. */
export function makeSortFetch(
  sortBy: HfSortKey | undefined,
  direction: HfSortDirection,
  signal?: AbortSignal,
  parameterFilter = "",
  firstPageLimit = MAX_RAW_ITEMS_PER_BATCH + 1, // mergeTaskIterators reads one row ahead
  send = fetchWithTimeout,
): typeof fetch {
  let pageLimit: string | null = null;
  return (input, init) => {
    const rawUrl =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;
    const url = new URL(rawUrl);
    if (parameterFilter)
      url.searchParams.set("num_parameters", parameterFilter);
    if (!url.searchParams.has("cursor")) {
      pageLimit = url.searchParams.get("limit");
      if (!pageLimit || Number(pageLimit) > firstPageLimit) {
        url.searchParams.set("limit", String(firstPageLimit));
      }
    } else if (pageLimit) {
      // The Hub's next link repeats the first page's limit.
      url.searchParams.set("limit", pageLimit);
    }

    if (sortBy && !url.searchParams.has("sort")) {
      url.searchParams.set("sort", hubListingSort(sortBy));
    }
    const effectiveSort = (url.searchParams.get("sort") ?? sortBy) as
      | HfSortKey
      | undefined;
    const effectiveDir =
      effectiveSort && DESC_ONLY_SORTS.has(effectiveSort) ? "desc" : direction;
    url.searchParams.set("direction", effectiveDir === "asc" ? "1" : "-1");

    return send(
      url,
      signal ? { ...init, signal } : init,
      HF_SEARCH_TIMEOUT_MS,
    );
  };
}

function makeMapModel(
  excludeGguf: boolean,
  keepUnsupportedTags: boolean,
  idSuffix: string,
  deviceType: string | null,
  hideEmptyUploads = false,
) {
  const suffixLower = idSuffix.toLowerCase();
  return (raw: unknown): HfModelResult | null => {
    if (raw === null) return null;
    const m = raw as {
      name: string;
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
      safetensors?: { total: number; parameters?: Record<string, number> };
      gguf?: { total?: number; architecture?: string };
      tags?: string[];
      config?: { quantization_config?: { quant_method?: string } };
    };
    if (suffixLower && !m.name?.toLowerCase().endsWith(suffixLower)) {
      return null;
    }
    const isEmbedding = m.tags?.some((t) => EMBEDDING_TAGS.has(t));
    // A "gguf"-tagged diffusers pipeline ships no .gguf files.
    const isDiffusersPipeline =
      m.library_name?.toLowerCase() === "diffusers" ||
      Boolean(m.tags?.some((tag) => tag.toLowerCase().startsWith("diffusers:")));
    const isGguf =
      isGgufLike(m.name) ||
      Boolean(m.gguf) ||
      (Boolean(m.tags?.some((tag) => tag.toLowerCase() === "gguf")) &&
        !isDiffusersPipeline);
    if (excludeGguf && isGguf) {
      return null;
    }
    if (
      hideEmptyUploads &&
      isGgufLike(m.name) &&
      !m.gguf &&
      !m.tags?.some((tag) => tag.toLowerCase() === "gguf")
    ) {
      return null;
    }
    const pipelineTag = m.task ?? m.pipeline_tag;
    const quantMethod = m.config?.quantization_config?.quant_method;
    // Embeddings skip the gate: unsupported for chat but trainable.
    if (!keepUnsupportedTags && !isEmbedding) {
      const support = classifyUnslothSupport({
        modelId: m.name,
        pipelineTag,
        tags: m.tags,
        libraryName: m.library_name,
        deviceType,
        quantMethod,
      });
      if (support.status === "unsupported") return null;
    }
    const updatedAtIso =
      m.updatedAt instanceof Date
        ? m.updatedAt.toISOString()
        : typeof m.updatedAt === "string"
          ? m.updatedAt
          : undefined;
    const createdAtIso =
      m.createdAt instanceof Date
        ? m.createdAt.toISOString()
        : typeof m.createdAt === "string"
          ? m.createdAt
          : undefined;
    return {
      id: m.name,
      downloads: m.downloads ?? 0,
      likes: m.likes ?? 0,
      private: m.private,
      gated: m.gated,
      totalParams:
        m.safetensors?.total ??
        (m.gguf ? ggufRepoParams(m.name, m.gguf.total) : undefined),
      estimatedSizeBytes: estimateSizeFromDtypes(m.safetensors?.parameters),
      isGguf,
      ggufArchitecture: m.gguf?.architecture,
      baseModel: detectBaseModel(m.tags),
      tags: m.tags,
      pipelineTag,
      updatedAt: updatedAtIso,
      createdAt: createdAtIso,
      downloadsAllTime: m.downloadsAllTime,
      libraryName: m.library_name,
      quantMethod,
    };
  };
}

const UNSLOTH_PREFETCH = 20;
const UNSLOTH_QUERY_PREFETCH = 3;
// Newest-first lists a release's variants by upload time, so three rows can miss the GGUF.
const POPULARITY_SORTS = new Set<HfSortKey>(["downloads", "likes", "trendingScore"]);
const UNSLOTH_FILTER_REJECT_LIMIT = 40;

/** Gated or private models must only be primed under the caller's token. */
function primeFromListing(
  name: string,
  accessToken: string | undefined,
  model: unknown,
): void {
  const data = model as CachedResult;
  primeCacheFromListing(name, accessToken, data);
  if (accessToken && !data.private && !data.gated) {
    primeCacheFromListing(name, undefined, data);
  }
}

type ModelListingTransform = (
  iterator: AsyncGenerator<unknown>,
) => AsyncGenerator<unknown>;

function prefetchListing(
  create: (signal: AbortSignal) => AsyncGenerator<unknown>,
  signal?: AbortSignal,
) {
  const controller = new AbortController();
  const follow = () => controller.abort(signal?.reason);
  if (signal?.aborted) follow();
  else signal?.addEventListener("abort", follow, { once: true });
  const unfollow = () => signal?.removeEventListener("abort", follow);
  const iter = create(controller.signal);
  // A tick later, so the listing read first still sends its request first.
  const first = Promise.resolve().then(() => iter.next());
  first.catch(() => {});
  return {
    async *read(): AsyncGenerator<unknown> {
      try {
        const head = await first;
        if (head.done) return;
        yield head.value;
        yield* iter;
      } finally {
        unfollow();
        await iter.return(undefined);
      }
    },
    cancel() {
      unfollow();
      controller.abort();
      iter.return(undefined).catch(() => {});
    },
  };
}

async function* mergedModelIterator(
  query: string,
  task?: HfTaskFilter,
  accessToken?: string,
  sortBy: HfSortKey = "downloads",
  direction: HfSortDirection = "desc",
  signal?: AbortSignal,
  parameterFilter = "",
  filterPriority?: ModelListingTransform,
  keepUnslothRow?: (raw: unknown) => boolean,
): AsyncGenerator<unknown> {
  const tasks = normalizeTaskFilter(task);
  const common = {
    additionalFields: ALL_FIELDS,
    ...(accessToken ? { credentials: { accessToken } } : {}),
  };

  const limit =
    query.trim() && POPULARITY_SORTS.has(sortBy) ? UNSLOTH_QUERY_PREFETCH : UNSLOTH_PREFETCH;
  // Slots go to rows the list shows: top hits are often GGUFs a training search hides.
  const unslothListing = (sort: HfSortKey, rows?: number, tags?: string[]) =>
    prefetchListing(
      (listingSignal) =>
        mergeTaskIterators(
          tasks,
          (task, taskSignal) =>
            listModels({
              hubUrl: getHfEndpoint(),
              search: {
                query,
                owner: "unsloth",
                ...(tags ? { tags } : {}),
                ...(task ? { task } : {}),
              },
              fetch: makeSortFetch(
                sort,
                direction,
                taskSignal,
                parameterFilter,
                keepUnslothRow ? UNSLOTH_FILTER_REJECT_LIMIT : undefined,
              ),
              ...(rows ? { limit: rows } : {}),
              ...common,
            }) as AsyncGenerator<unknown>,
          listingSignal,
        ),
      signal,
    );
  const lanes: [AsyncGenerator<unknown>, number, () => void][] = [];
  if (query.trim() && !keepUnslothRow) {
    // Old releases all trend at zero, and "gemma 2" also finds gemma-4-26B, so family names go first.
    const ggufs = unslothListing(
      sortBy === "fresh" || sortBy === "trendingScore" ? "downloads" : sortBy,
      UNSLOTH_PREFETCH,
      ["gguf"],
    );
    const family = normalizeForSearch(query);
    const named = (model: unknown) =>
      normalizeForSearch((model as { name?: string }).name ?? "").includes(family)
        ? 0
        : 1;
    const ranked = async function* () {
      const pool: unknown[] = [];
      for await (const model of ggufs.read()) pool.push(model);
      yield* pool.sort((a, b) => named(a) - named(b));
    };
    const supplemental = async function* () {
      try {
        yield* filterPriority ? filterPriority(ranked()) : ranked();
      } catch {
        signal?.throwIfAborted();
      }
    };
    lanes.push([supplemental(), UNSLOTH_QUERY_PREFETCH, ggufs.cancel]);
  }
  const head = unslothListing(
    sortBy,
    filterPriority || parameterFilter || keepUnslothRow ? undefined : limit,
  );
  lanes.push([filterPriority ? filterPriority(head.read()) : head.read(), limit, head.cancel]);
  const general = prefetchListing(
    (generalSignal) =>
      mergeTaskIterators(
        tasks,
        (task, taskSignal) =>
          listModels({
            hubUrl: getHfEndpoint(),
            search: { query, ...(task ? { task } : {}) },
            fetch: makeSortFetch(sortBy, direction, taskSignal, parameterFilter),
            ...common,
          }) as AsyncGenerator<unknown>,
        generalSignal,
      ),
    signal,
  );

  const seen = new Set<string>();
  let phase1Done = false;
  try {
    for (const [lane, cap] of lanes) {
      let count = 0;
      let rejected = 0;
      for await (const model of lane) {
        if (model === null) {
          yield null;
          if (++rejected >= UNSLOTH_FILTER_REJECT_LIMIT) break;
          continue;
        }
        if (keepUnslothRow && !keepUnslothRow(model)) {
          if (++rejected >= UNSLOTH_FILTER_REJECT_LIMIT) break;
          continue;
        }
        const m = model as { name?: string };
        if (m.name) {
          if (seen.has(m.name)) continue;
          seen.add(m.name);
          primeFromListing(m.name, accessToken, model);
        }
        yield model;
        if (++count >= cap) break;
      }
    }
    phase1Done = true;
  } finally {
    for (const [, , cancel] of lanes) cancel();
    if (!phase1Done) general.cancel();
  }

  for await (const model of general.read()) {
    const m = model as { name?: string };
    if (m.name && seen.has(m.name)) continue;
    if (m.name) {
      primeFromListing(m.name, accessToken, model);
    }
    yield model;
  }
}

/** The Hub's owner filter is case-sensitive. */
async function* ownerModelIterator(
  owner: string,
  query: string,
  accessToken?: string,
  pinnedId?: string,
  sortBy: HfSortKey = "downloads",
  direction: HfSortDirection = "desc",
  signal?: AbortSignal,
  parameterFilter = "",
  tags?: string[],
): AsyncGenerator<unknown> {
  const credentials = accessToken ? { credentials: { accessToken } } : {};
  const listing = (author: string) =>
    listModels({
      hubUrl: getHfEndpoint(),
      search: { owner: author, ...(query ? { query } : {}), ...(tags ? { tags } : {}) },
      fetch: makeSortFetch(sortBy, direction, signal, parameterFilter),
      additionalFields: ALL_FIELDS,
      ...credentials,
    }) as AsyncGenerator<unknown>;

  const seen = new Set<string>();
  if (pinnedId) {
    const pinned = (await cachedModelInfo({
      hubUrl: getHfEndpoint(),
      name: pinnedId,
      additionalFields: ALL_FIELDS,
      fetch: makeHfFetch(signal),
      ...credentials,
    }).catch(() => null)) as { name?: string } | null;
    if (pinned?.name) {
      seen.add(pinned.name);
      owner = pinned.name.split("/")[0];
      yield pinned;
    }
  }

  for (let author: string | null = owner; author; ) {
    for await (const model of listing(author)) {
      const name = (model as { name?: string }).name;
      if (name && seen.has(name)) continue;
      if (name) {
        seen.add(name);
        primeFromListing(name, accessToken, model);
      }
      yield model;
    }
    if (seen.size > 0 || author !== owner) return;
    author = null;
    for await (const model of listModels({
      hubUrl: getHfEndpoint(),
      search: { query: `${owner}/` },
      limit: 20,
      fetch: makeHfFetch(signal),
      ...credentials,
    })) {
      const canonical: string = model.name.split("/")[0];
      if (canonical !== owner && canonical.toLowerCase() === owner.toLowerCase()) {
        author = canonical;
        break;
      }
    }
  }
}

async function* priorityThenListingIterator(
  priorityIds: readonly string[],
  task?: HfTaskFilter,
  accessToken?: string,
  sortBy: HfSortKey = "downloads",
  direction: HfSortDirection = "desc",
  signal?: AbortSignal,
  parameterFilter = "",
): AsyncGenerator<unknown> {
  const tasks = normalizeTaskFilter(task);
  const common = {
    additionalFields: ALL_FIELDS,
    ...(accessToken ? { credentials: { accessToken } } : {}),
  };

  const seen = new Set<string>();
  const priority = Promise.allSettled(
    priorityIds.map((id) =>
      cachedModelInfo({
        hubUrl: getHfEndpoint(),
        name: id,
        additionalFields: ALL_FIELDS,
        fetch: makeHfFetch(signal),
        ...(accessToken ? { credentials: { accessToken } } : {}),
      }),
    ),
  );
  const listing = prefetchListing(
    (listingSignal) =>
      mergeTaskIterators(
        tasks,
        (task, taskSignal) =>
          listModels({
            hubUrl: getHfEndpoint(),
            search: { owner: "unsloth", ...(task ? { task } : {}) },
            fetch: makeSortFetch(sortBy, direction, taskSignal, parameterFilter),
            ...common,
          }) as AsyncGenerator<unknown>,
        listingSignal,
      ),
    signal,
  );
  let phase1Done = false;
  try {
    for (const result of await priority) {
      if (result.status === "fulfilled") {
        const m = result.value as { name?: string; pipeline_tag?: string };
        if (!taskMatches(m.pipeline_tag, tasks)) continue;
        if (m.name) seen.add(m.name);
        yield result.value;
      }
    }
    phase1Done = true;
  } finally {
    if (!phase1Done) listing.cancel();
  }

  for await (const model of listing.read()) {
    const m = model as { name?: string };
    if (m.name && seen.has(m.name)) continue;
    if (m.name) {
      primeFromListing(m.name, accessToken, model);
    }
    yield model;
  }
}

export interface HfModelSearchChannel {
  owner?: string;
  tags?: readonly string[];
  query?: string;
  idSuffix?: string;
}

const PROVIDER_POOL = 100;

function rankListing(
  models: FreshRankable[],
  sortBy: HfSortKey,
  direction: HfSortDirection,
): FreshRankable[] {
  if (sortBy === "fresh") {
    return rankFresh(models, Date.now());
  }
  const key = (model: FreshRankable & { downloads?: number }) => {
    if (sortBy === "trendingScore") return model.trendingScore ?? 0;
    if (sortBy === "likes") return model.likes ?? 0;
    if (sortBy === "downloads") return model.downloads ?? 0;
    const date = sortBy === "createdAt" ? model.createdAt : model.updatedAt;
    return date ? new Date(date).getTime() : 0;
  };
  const sign = direction === "asc" ? 1 : -1;
  return [...models].sort((a, b) => sign * (key(a) - key(b)));
}

/**
 * A search naming a model maker ("meta", "alibaba"): Unsloth's uploads of that maker's models, the
 * ones shown with its avatar, then (beyond Unsloth-only) the maker's own org uploads. Each group's
 * first pool is ranked by the listing's sort; the rest of each listing follows in its own order,
 * then the search's own results without repeats.
 */
async function* providerUnslothFirstIterator(
  provider: ProviderLogo,
  inner: AsyncGenerator<unknown>,
  opts: {
    sortBy: HfSortKey;
    sortDirection: HfSortDirection;
    accessToken?: string;
    signal: AbortSignal;
    parameterFilter?: string;
    includeOrgs: boolean;
    filterPriority?: ModelListingTransform;
  },
): AsyncGenerator<unknown> {
  const listing = (search: { query?: string; owner: string }) =>
    listModels({
      hubUrl: getHfEndpoint(),
      search,
      additionalFields: ALL_FIELDS,
      fetch: makeSortFetch(
        opts.sortBy,
        opts.sortDirection,
        opts.signal,
        opts.parameterFilter,
        PROVIDER_POOL,
      ),
      sort: hubListingSort(opts.sortBy),
      ...(opts.accessToken ? { credentials: { accessToken: opts.accessToken } } : {}),
    }) as AsyncGenerator<unknown>;
  // Read by hand: breaking a for-await would close the listing its tail continues.
  const take = async (iter: AsyncGenerator<unknown>) => {
    const items: unknown[] = [];
    try {
      while (items.length < PROVIDER_POOL) {
        const next = await iter.next();
        if (next.done) break;
        items.push(next.value);
      }
    } catch {
      // One failed listing leaves the others.
    }
    return items;
  };
  const drain = async function* (iter: AsyncGenerator<unknown>) {
    try {
      yield* iter;
    } catch {
      // A failed page ends that listing only.
    }
  };
  const nameOf = (model: unknown) => (model as { name?: string } | null)?.name;
  const isProviders = (name: string) =>
    resolveOwnerProviderLogo("unsloth", name.split("/")[1])?.id === provider.id;
  const unslothIters = providerSearchTerms(provider).map((term) =>
    listing({ query: term, owner: "unsloth" }),
  );
  const orgIters = opts.includeOrgs
    ? providerHubOrgs(provider).map((owner) => listing({ owner }))
    : [];
  const orgFirst = Promise.all(orgIters.map(take));
  const unslothFirst = await Promise.all(unslothIters.map(take));
  const shown = new Set<string>();
  const ranked = function* (models: unknown[], keep: (name: string) => boolean) {
    const group = new Map<string, FreshRankable>();
    for (const model of models) {
      const name = nameOf(model);
      if (name && !shown.has(name) && !group.has(name) && keep(name)) {
        group.set(name, model as FreshRankable);
      }
    }
    for (const model of rankListing([...group.values()], opts.sortBy, opts.sortDirection)) {
      const name = nameOf(model) as string;
      shown.add(name);
      primeFromListing(name, opts.accessToken, model);
      yield model as unknown;
    }
  };
  const tail = async function* (iters: AsyncGenerator<unknown>[], keep: (name: string) => boolean) {
    for (const iter of iters) {
      for await (const model of drain(iter)) {
        const name = nameOf(model);
        if (!name || shown.has(name) || !keep(name)) continue;
        shown.add(name);
        primeFromListing(name, opts.accessToken, model);
        yield model;
      }
    }
  };
  const prefix = async function* () {
    yield* ranked(unslothFirst.flat(), isProviders);
    yield* ranked((await orgFirst).flat(), () => true);
    yield* tail(unslothIters, isProviders);
    yield* tail(orgIters, () => true);
  };
  let rejected = 0;
  for await (const model of opts.filterPriority ? opts.filterPriority(prefix()) : prefix()) {
    if (model === null) {
      yield null;
      if (++rejected >= UNSLOTH_FILTER_REJECT_LIMIT) break;
      continue;
    }
    yield model;
  }
  for await (const model of inner) {
    const name = nameOf(model);
    if (name && shown.has(name)) continue;
    yield model;
  }
}

const RECENT_PAGE_TTL_MS = 5 * 60 * 1000;
const recentPages = new LruMap<string, { at: number; body: string; link: string | null }>(4);

/** Never reuses a page while the Hub is unavailable: only the Hub's answer ends that state. */
function reuseRecentPage(accessToken?: string): typeof fetchWithTimeout {
  return async (input, init, timeoutMs) => {
    const url = String(input instanceof Request ? input.url : input);
    if (new URL(url).searchParams.has("cursor")) return fetchWithTimeout(input, init, timeoutMs);
    const key = `${fingerprintToken(accessToken)} ${url}`;
    let page = recentPages.get(key);
    if (
      !page ||
      Date.now() - page.at >= RECENT_PAGE_TTL_MS ||
      getHubPhase() !== "available"
    ) {
      const response = await fetchWithTimeout(input, init, timeoutMs);
      if (!response.ok) return response;
      page = { at: Date.now(), body: await response.text(), link: response.headers.get("Link") };
      recentPages.set(key, page);
    }
    return new Response(page.body, {
      headers: { "content-type": "application/json", ...(page.link ? { Link: page.link } : {}) },
    });
  };
}

const FRESH_POOL = 100;

async function* freshChannelIterator(
  channel: HfModelSearchChannel,
  opts: Omit<Parameters<typeof createChannelIterator>[1], "sortBy" | "task"> & {
    tasks?: readonly PipelineType[];
  },
): AsyncGenerator<unknown> {
  const { tasks = [], ...listingOpts } = opts;
  const listing = (sortBy: HfSortKey, limit?: number) =>
    mergeTaskIterators(
      tasks,
      (task, signal) =>
        createChannelIterator(channel, {
          ...listingOpts,
          sortBy,
          sortDirection: "desc",
          signal,
          task,
          limit,
          reuseRecent: true,
        }),
      opts.signal,
    );
  const newest = listing("createdAt");
  // Read by hand: breaking a for-await would close the listing the tail continues.
  const poolSize = FRESH_POOL * Math.max(1, tasks.length);
  const take = async (iter: AsyncGenerator<unknown>) => {
    const items: unknown[] = [];
    while (items.length < poolSize) {
      const next = await iter.next();
      if (next.done) break;
      items.push(next.value);
    }
    return items;
  };
  const trending = listing("trendingScore", poolSize);
  const [byDate, byTrend] = await Promise.all([take(newest), take(trending)]);
  void trending.return(undefined);
  const pool = new Map<string, FreshRankable>();
  for (const model of [...byDate, ...byTrend]) {
    const name = (model as { name?: string }).name;
    if (name && !pool.has(name)) pool.set(name, model as FreshRankable);
  }
  yield* rankFresh([...pool.values()], Date.now());
  for await (const model of newest) {
    const name = (model as { name?: string }).name;
    if (!name || !pool.has(name)) yield model;
  }
}

function createChannelIterator(
  channel: HfModelSearchChannel,
  opts: {
    query?: string;
    sortBy: HfSortKey;
    sortDirection: HfSortDirection;
    accessToken?: string;
    signal: AbortSignal;
    parameterFilter?: string;
    task?: PipelineType;
    limit?: number;
    reuseRecent?: boolean;
  },
): AsyncGenerator<unknown> {
  if (opts.sortBy === "fresh") {
    return freshChannelIterator(channel, opts);
  }
  const channelTags =
    channel.tags && channel.tags.length ? [...channel.tags] : undefined;
  const queryString = opts.query || channel.query || undefined;
  return listModels({
    hubUrl: getHfEndpoint(),
    search: {
      ...(queryString ? { query: queryString } : {}),
      ...(channel.owner ? { owner: channel.owner } : {}),
      ...(channelTags ? { tags: channelTags } : {}),
      ...(opts.task ? { task: opts.task } : {}),
    },
    additionalFields: ALL_FIELDS,
    fetch: makeSortFetch(
      opts.sortBy,
      opts.sortDirection,
      opts.signal,
      opts.parameterFilter,
      undefined,
      opts.reuseRecent ? reuseRecentPage(opts.accessToken) : undefined,
    ),
    sort: hubListingSort(opts.sortBy),
    ...(opts.limit ? { limit: opts.limit } : {}),
    ...(opts.accessToken
      ? { credentials: { accessToken: opts.accessToken } }
      : {}),
  }) as AsyncGenerator<unknown>;
}

const UNSLOTH_CHANNEL_PREFETCH = 60;

async function* channelUnslothFirstIterator(
  channel: { tags?: string[]; query?: string },
  opts: {
    query?: string;
    sortBy: HfSortKey;
    sortDirection: HfSortDirection;
    accessToken?: string;
    signal: AbortSignal;
    parameterFilter?: string;
    filterPriority?: ModelListingTransform;
  },
): AsyncGenerator<unknown> {
  const queryString = opts.query || channel.query || undefined;
  const creds = opts.accessToken
    ? { credentials: { accessToken: opts.accessToken } }
    : {};
  const seen = new Set<string>();

  const unslothIter = listModels({
    hubUrl: getHfEndpoint(),
    search: {
      ...(queryString ? { query: queryString } : {}),
      owner: "unsloth",
      ...(channel.tags ? { tags: channel.tags } : {}),
    },
    additionalFields: ALL_FIELDS,
    fetch: makeSortFetch(
      opts.sortBy,
      opts.sortDirection,
      opts.signal,
      opts.parameterFilter,
      UNSLOTH_CHANNEL_PREFETCH + UNSLOTH_FILTER_REJECT_LIMIT,
    ),
    sort: hubListingSort(opts.sortBy),
    ...creds,
  }) as AsyncGenerator<unknown>;
  let count = 0;
  let rejected = 0;
  for await (const model of opts.filterPriority
    ? opts.filterPriority(unslothIter)
    : unslothIter) {
    if (model === null) {
      yield null;
      if (++rejected >= UNSLOTH_FILTER_REJECT_LIMIT) break;
      continue;
    }
    const name = (model as { name?: string }).name;
    if (name) seen.add(name);
    yield model;
    if (++count >= UNSLOTH_CHANNEL_PREFETCH) break;
  }

  const generalIter = listModels({
    hubUrl: getHfEndpoint(),
    search: {
      ...(queryString ? { query: queryString } : {}),
      ...(channel.tags ? { tags: channel.tags } : {}),
    },
    additionalFields: ALL_FIELDS,
    fetch: makeSortFetch(
      opts.sortBy,
      opts.sortDirection,
      opts.signal,
      opts.parameterFilter,
    ),
    sort: hubListingSort(opts.sortBy),
    ...creds,
  }) as AsyncGenerator<unknown>;
  for await (const model of generalIter) {
    const name = (model as { name?: string }).name;
    if (name && seen.has(name)) continue;
    yield model;
  }
}

export interface FetchChannelFirstPageOptions {
  channel: HfModelSearchChannel;
  sortBy: HfSortKey;
  sortDirection?: HfSortDirection;
  accessToken?: string;
  signal: AbortSignal;
  pageSize?: number;
  deviceType: string | null;
  excludeGguf?: boolean;
  keepUnsupportedTags?: boolean;
}

export interface FetchChannelFirstPageResult {
  results: HfModelResult[];
  scanned: number;
  done: boolean;
}

export async function fetchChannelFirstPage(
  options: FetchChannelFirstPageOptions,
): Promise<FetchChannelFirstPageResult> {
  const {
    channel,
    sortBy,
    sortDirection = "desc",
    accessToken,
    signal,
    pageSize = 20,
    deviceType,
    excludeGguf = false,
    keepUnsupportedTags = true,
  } = options;
  const mapModel = makeMapModel(
    excludeGguf,
    keepUnsupportedTags,
    channel.idSuffix ?? "",
    deviceType,
  );
  async function* primed(): AsyncGenerator<unknown> {
    const iter = createChannelIterator(channel, {
      sortBy,
      sortDirection,
      accessToken,
      signal,
      limit: MAX_RAW_ITEMS_PER_BATCH,
    });
    for await (const model of iter) {
      const name = (model as { name?: string }).name;
      if (name) primeFromListing(name, accessToken, model);
      yield model;
    }
  }
  const { items, done, scanned } = await pullBatch(
    primed(),
    mapModel,
    pageSize,
  );
  return { results: items, scanned, done };
}

export function useHubModelSearch(
  query: string,
  options?: {
    task?: HfTaskFilter;
    accessToken?: string;
    excludeGguf?: boolean;
    priorityIds?: readonly string[];
    sortBy?: HfSortKey;
    sortDirection?: HfSortDirection;
    pinUnslothFirst?: boolean;
    /** Owner-fixed channel presets ignore this. */
    ownerScope?: "unsloth" | "all";
    enabled?: boolean;
    keepUnsupportedTags?: boolean;
    hideEmptyUploads?: boolean;
    channel?: HfModelSearchChannel | null;
    filters?: ModelSearchFilters;
    keepResult?: (result: HfModelResult) => boolean;
  },
) {
  const {
    task,
    accessToken,
    excludeGguf = false,
    priorityIds,
    sortBy = "downloads",
    sortDirection = "desc",
    pinUnslothFirst = true,
    ownerScope = "all",
    enabled = true,
    keepUnsupportedTags = false,
    hideEmptyUploads = false,
    channel = null,
    filters,
    keepResult,
  } = options ?? {};
  const unslothOnly = ownerScope === "unsloth";

  const channelOwner = channel?.owner ?? null;
  const channelTagsKey = channel?.tags ? channel.tags.join("|") : "";
  const channelQuery = channel?.query ?? "";
  const channelIdSuffix = channel?.idSuffix ?? "";
  const priorityIdsKey = priorityIds?.join("|") ?? "";
  const stablePriorityIds = useMemo(
    () => (priorityIdsKey ? priorityIdsKey.split("|") : undefined),
    [priorityIdsKey],
  );

  const { publisher, searchQuery, pinnedId, trimmed } = useMemo(() => {
    const t = modelSearchText(query);
    const parsed = parseOwnerSearchQuery(t);
    const unslothOwned = parsed?.owner.toLowerCase() === "unsloth";
    return {
      publisher: parsed,
      // The org search matches a whole unsloth/ id, but another owner's repo by name.
      searchQuery: parsed && !unslothOwned ? parsed.query : t,
      pinnedId: parsed?.query ? t : undefined,
      trimmed: t,
    };
  }, [query]);
  const isPublisherQuery = publisher !== null;

  // An owner/repo query must not widen to a maker's Unsloth uploads.
  const queryProvider = useMemo(
    () => (isPublisherQuery || !trimmed ? null : matchProviderByQuery(trimmed)),
    [isPublisherQuery, trimmed],
  );
  const hfEndpoint = useHfEndpoint();
  // Retries reuse settled metadata; another Hub or token must not.
  const filterMetadata = useMemo(
    () =>
      new LruMap<
        string,
        { data: Record<string, unknown> | null; expires: number }
      >(2048),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [hfEndpoint, accessToken],
  );
  const hasFilters = !!filters && hasModelSearchFilters(filters);
  const filterRange = filters ? parameterRange(filters) : "";
  const deviceType = usePlatformStore((s) => s.deviceType);
  const mapModel = useMemo(
    () =>
      makeMapModel(
        excludeGguf,
        keepUnsupportedTags,
        channelIdSuffix,
        deviceType,
        hideEmptyUploads,
      ),
    [
      excludeGguf,
      keepUnsupportedTags,
      channelIdSuffix,
      deviceType,
      hideEmptyUploads,
    ],
  );
  const keepUnslothRow = useMemo(
    () =>
      excludeGguf
        ? (raw: unknown) => {
            try {
              return mapModel(raw) !== null;
            } catch {
              return false;
            }
          }
        : undefined,
    [excludeGguf, mapModel],
  );
  const createListing = useCallback(
    (signal: AbortSignal, filterPriority?: ModelListingTransform) => {
      if (publisher && !unslothOnly && !channelOwner && !channelQuery) {
        return ownerModelIterator(
          publisher.owner,
          publisher.query,
          accessToken,
          hasFilters || channelTagsKey ? undefined : pinnedId,
          sortBy,
          sortDirection,
          signal,
          filterRange,
          channelTagsKey ? channelTagsKey.split("|") : undefined,
        );
      }
      // A hard owner/tag channel filter bypasses the unsloth merge.
      if (channelOwner || channelTagsKey || channelQuery) {
        const channelTags = channelTagsKey
          ? channelTagsKey.split("|")
          : undefined;
        if (unslothOnly && !channelOwner) {
          return createChannelIterator(
            {
              owner: "unsloth",
              tags: channelTags,
              query: channelQuery || undefined,
            },
            {
              query: trimmed || undefined,
              sortBy,
              sortDirection,
              accessToken,
              signal,
              parameterFilter: filterRange,
            },
          );
        }
        if (pinUnslothFirst && channelTagsKey && !channelOwner) {
          return channelUnslothFirstIterator(
            { tags: channelTags, query: channelQuery || undefined },
            {
              query: trimmed || undefined,
              sortBy,
              sortDirection,
              accessToken,
              signal,
              parameterFilter: filterRange,
              filterPriority,
            },
          );
        }
        return createChannelIterator(
          {
            owner: channelOwner ?? undefined,
            tags: channelTags,
            query: channelQuery || undefined,
          },
          {
            query: trimmed || undefined,
            sortBy,
            sortDirection,
            accessToken,
            signal,
            parameterFilter: filterRange,
          },
        );
      }
      if (sortBy === "fresh" && !trimmed) {
        return freshChannelIterator(
          { owner: unslothOnly ? "unsloth" : undefined },
          {
            sortDirection,
            accessToken,
            signal,
            parameterFilter: filterRange,
            tasks: normalizeTaskFilter(task),
          },
        );
      }
      if (!trimmed) {
        if (stablePriorityIds && stablePriorityIds.length > 0) {
          return priorityThenListingIterator(
            stablePriorityIds,
            task,
            accessToken,
            sortBy,
            sortDirection,
            signal,
            filterRange,
          ) as AsyncGenerator<unknown>;
        }
        if (hasFilters && pinUnslothFirst && !unslothOnly) {
          return mergedModelIterator(
            "",
            task,
            accessToken,
            sortBy,
            sortDirection,
            signal,
            filterRange,
            filterPriority,
            keepUnslothRow,
          );
        }
        return mergeTaskIterators(
          normalizeTaskFilter(task),
          (task, taskSignal) =>
            listModels({
              hubUrl: getHfEndpoint(),
              search: {
                ...(unslothOnly ? { owner: "unsloth" } : {}),
                ...(task ? { task } : {}),
              },
              additionalFields: ALL_FIELDS,
              fetch: makeSortFetch(
                sortBy,
                sortDirection,
                taskSignal,
                filterRange,
              ),
              sort: hubListingSort(sortBy),
              ...(accessToken ? { credentials: { accessToken } } : {}),
            }) as AsyncGenerator<unknown>,
          signal,
        );
      }
      const providerOpts = {
        sortBy,
        sortDirection,
        accessToken,
        signal,
        parameterFilter: filterRange,
      };
      if (unslothOnly) {
        const orgSearch = listModels({
          hubUrl: getHfEndpoint(),
          search: { query: searchQuery, owner: "unsloth" },
          additionalFields: ALL_FIELDS,
          fetch: makeSortFetch(sortBy, sortDirection, signal, filterRange),
          sort: hubListingSort(sortBy),
          ...(accessToken ? { credentials: { accessToken } } : {}),
        }) as AsyncGenerator<unknown>;
        return queryProvider
          ? providerUnslothFirstIterator(queryProvider, orgSearch, {
              ...providerOpts,
              includeOrgs: false,
              filterPriority,
            })
          : orgSearch;
      }
      // No task filter, as HF task metadata may be wrong or missing.
      const merged = mergedModelIterator(
        searchQuery,
        undefined,
        accessToken,
        sortBy,
        sortDirection,
        signal,
        filterRange,
        filterPriority,
        keepUnslothRow,
      ) as AsyncGenerator<unknown>;
      return queryProvider
        ? providerUnslothFirstIterator(queryProvider, merged, {
            ...providerOpts,
            includeOrgs: true,
            filterPriority,
          })
        : merged;
    },
    [
      trimmed,
      publisher,
      searchQuery,
      pinnedId,
      queryProvider,
      task,
      accessToken,
      stablePriorityIds,
      sortBy,
      sortDirection,
      channelOwner,
      channelTagsKey,
      channelQuery,
      pinUnslothFirst,
      unslothOnly,
      hasFilters,
      filterRange,
      keepUnslothRow,
    ],
  );

  const needsMetadata = !!filters && needsModelMetadata(filters);
  const keepRow = useMemo(
    () =>
      needsMetadata
        ? (raw: unknown) => {
            try {
              const result = mapModel(raw);
              return result !== null && (keepResult?.(result) ?? true);
            } catch {
              return false;
            }
          }
        : undefined,
    [needsMetadata, mapModel, keepResult],
  );

  const createIter = useCallback(
    (signal: AbortSignal) => {
      if (!filters || !hasFilters) return createListing(signal);
      const metadata = new Map<
        string,
        Promise<Record<string, unknown> | null>
      >();
      const requestJson = async (path: string) => {
        const cached = filterMetadata.get(path);
        if (cached && cached.expires > Date.now()) return cached.data;
        const response = await fetchWithTimeout(
          `${hfEndpoint}${path}`,
          {
            signal,
            ...(accessToken
              ? { headers: { Authorization: `Bearer ${accessToken}` } }
              : {}),
          },
          HF_SEARCH_TIMEOUT_MS,
        );
        if ([401, 403].includes(response.status)) return null;
        if (!response.ok && response.status !== 404) {
          throw new Error(
            `Model filter metadata request failed (HTTP ${response.status})`,
          );
        }
        try {
          const data = response.status === 404 ? null : await response.json();
          if (!signal.aborted) {
            filterMetadata.set(path, {
              data,
              expires: Date.now() + FILTER_METADATA_TTL_MS,
            });
          }
          return data;
        } catch {
          return null;
        }
      };
      const fetchJson = (path: string) => {
        let request = metadata.get(path);
        if (!request) {
          request = requestJson(path).catch((error) => {
            metadata.delete(path);
            throw error;
          });
          metadata.set(path, request);
        }
        return request;
      };
      const filterPriority: ModelListingTransform = (iterator) =>
        filterModelListing(iterator, filters, fetchJson, undefined, keepRow);
      const iterator = createListing(signal, filterPriority);
      const pinnedPromise =
        pinnedId &&
        !unslothOnly &&
        !channelOwner &&
        !channelTagsKey &&
        !channelQuery
          ? modelInfo({
              hubUrl: hfEndpoint,
              name: pinnedId,
              additionalFields: ALL_FIELDS,
              fetch: makeHfFetch(signal),
              ...(accessToken ? { credentials: { accessToken } } : {}),
            }).catch(() => null)
          : undefined;
      return filterModelListing(
        iterator,
        filters,
        fetchJson,
        pinnedPromise,
        keepRow,
      );
    },
    [
      createListing,
      filters,
      hasFilters,
      pinnedId,
      unslothOnly,
      channelOwner,
      channelTagsKey,
      channelQuery,
      hfEndpoint,
      accessToken,
      filterMetadata,
      keepRow,
    ],
  );

  const search = useHubPaginatedSearch(createIter, mapModel, { enabled });
  const { retry: restart } = search;
  const retry = useCallback(() => {
    recentPages.clear();
    restart();
  }, [restart]);

  const [stableCache, setStableCache] = useState<{
    source: HfModelResult[] | null;
    length: number;
    results: HfModelResult[];
    sorted: boolean;
  }>({ source: null, length: 0, results: [], sorted: false });

  const incoming = search.results;
  const sortingDisabled =
    !pinUnslothFirst || isPublisherQuery || trimmed || Boolean(channelOwner);
  const { results, nextCache } = useMemo(() => {
    let results: HfModelResult[];
    let nextCache = stableCache;

    if (sortingDisabled) {
      results = incoming;
      if (stableCache.results !== incoming || stableCache.sorted) {
        nextCache = {
          source: incoming,
          length: incoming.length,
          results: incoming,
          sorted: false,
        };
      }
    } else if (incoming.length === 0) {
      results = incoming;
      if (
        stableCache.length !== 0 ||
        stableCache.results !== incoming ||
        !stableCache.sorted
      ) {
        nextCache = {
          source: incoming,
          length: 0,
          results: incoming,
          sorted: true,
        };
      }
    } else if (
      !stableCache.sorted ||
      stableCache.length === 0 ||
      incoming.length < stableCache.length ||
      (incoming.length === stableCache.length &&
        stableCache.source !== incoming)
    ) {
      const sorted = [...incoming].sort((a, b) => {
        const aFirst = a.id.startsWith("unsloth/") ? 0 : 1;
        const bFirst = b.id.startsWith("unsloth/") ? 0 : 1;
        return aFirst - bFirst;
      });
      results = sorted;
      nextCache = {
        source: incoming,
        length: incoming.length,
        results: sorted,
        sorted: true,
      };
    } else if (incoming.length === stableCache.length) {
      results = stableCache.results;
    } else {
      const newTail = incoming.slice(stableCache.length);
      const merged = stableCache.results.concat(newTail);
      results = merged;
      nextCache = {
        source: incoming,
        length: incoming.length,
        results: merged,
        sorted: true,
      };
    }

    return { results, nextCache };
  }, [incoming, sortingDisabled, stableCache]);

  const cacheNeedsUpdate = nextCache !== stableCache;
  useEffect(() => {
    if (!cacheNeedsUpdate) return;
    startTransition(() => {
      setStableCache((current) =>
        current === stableCache ? nextCache : current,
      );
    });
  }, [cacheNeedsUpdate, nextCache, stableCache]);

  return { ...search, results, retry };
}
