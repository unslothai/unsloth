// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { listDatasets, listModels, modelInfo } from "@huggingface/hub";
import type * as DatasetModule from "../src/features/hub/hooks/use-hub-dataset-search.ts";
import type * as SearchModule from "../src/features/hub/hooks/use-hub-model-search.ts";
import * as datasetFilters from "../src/features/hub/lib/dataset-filters.ts";
import { LruMap } from "../src/features/hub/lib/lru-map.ts";
import { fingerprintToken } from "../src/features/hub/lib/token-fingerprint.ts";
import { mergeTaskIterators } from "../src/features/hub/lib/merge-task-iterators.ts";
import * as filters from "../src/features/hub/lib/model-search-filters.ts";
import * as searchText from "../src/features/hub/lib/search-text.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Options = NonNullable<
  Parameters<typeof SearchModule.useHubModelSearch>[1]
>;

const range = (n: number, name: (i: number) => string) =>
  Array.from({ length: n }, (_, i) => name(i));

function rowsFor(url: URL): string[] {
  const author = url.searchParams.get("author");
  const search = url.searchParams.get("search");
  const sort = url.searchParams.get("sort");
  if (author === "unsloth" && search === "coder") {
    return [
      "unsloth/Coder-A",
      "unsloth/Coder-B",
      "unsloth/Coder-C",
      "unsloth/Coder-D",
    ];
  }
  if (search === "coder") {
    return range(700, (i) =>
      i === 1
        ? "unsloth/Coder-B"
        : i === 250
          ? "unsloth/Coder-D"
          : `org/Coder-${i}`,
    );
  }
  if (author === "unsloth" && search === "qwen") {
    return range(260, (i) =>
      i % 3 === 2 ? `unsloth/DeepSeek-Distill-Qwen-${i}` : `unsloth/Qwen-${i}`,
    );
  }
  if (url.searchParams.getAll("filter").includes("gguf")) {
    return author === "unsloth"
      ? range(230, (i) => `unsloth/Gguf-${i}`)
      : range(600, (i) => (i === 7 ? "unsloth/Gguf-2" : `org/Gguf-${i}`));
  }
  if (author === "Qwen") return range(230, (i) => `Qwen/Qwen-${i}`);
  if (search === "qwen")
    return range(40, (i) => (i === 3 ? "Qwen/Qwen-3" : `org/qwen-${i}`));
  if (author === "unsloth") return range(600, (i) => `unsloth/${sort}-${i}`);
  return range(600, (i) => `any/${sort}-${i}`);
}

/** A Hub that pages like the real one: its next link repeats the request's limit. */
function fakeHub(pageSize?: (requested: number) => number) {
  const requests: URL[] = [];
  const fetchWithTimeout = async (input: string) => {
    const url = new URL(input);
    requests.push(url);
    const id = /^\/api\/models\/([^/]+\/[^/]+)/.exec(url.pathname)?.[1];
    if (id) return Response.json({ _id: id, id });
    const names = rowsFor(url);
    const offset = Number(url.searchParams.get("cursor") ?? 0);
    const requested = Number(url.searchParams.get("limit") ?? 500);
    const size = pageSize ? pageSize(requested) : requested;
    const rows = names.slice(offset, offset + size).map((id, i) => ({
      _id: id,
      id,
      pipeline_tag: "text-generation",
      downloads: names.length - offset - i,
      lastModified: "2026-01-01T00:00:00.000Z",
    }));
    const headers = new Headers();
    if (offset + size < names.length) {
      const next = new URL(url);
      next.searchParams.set("cursor", String(offset + size));
      headers.set("Link", `<${next}>; rel="next"`);
    }
    return Response.json(rows, { headers });
  };
  return { requests, fetchWithTimeout };
}

const QWEN = { id: "qwen" };

async function pullBatch(
  iter: AsyncGenerator<unknown>,
  map: (raw: unknown) => unknown,
  size: number,
) {
  const items: unknown[] = [];
  let scanned = 0;
  while (items.length < size && scanned < 192) {
    const next = await iter.next();
    if (next.done) return { items, done: true, scanned };
    scanned++;
    const mapped = map(next.value);
    if (mapped) items.push(mapped);
  }
  return { items, done: false, scanned };
}

function load(hub: ReturnType<typeof fakeHub>) {
  let iterator!: AsyncGenerator<unknown>;
  const stubs: Record<string, unknown> = {
    react: {
      useMemo: (create: () => unknown) => create(),
      useCallback: (fn: unknown) => fn,
      useState: (value: unknown) => [value, () => {}],
      useEffect: () => {},
      startTransition: (fn: () => void) => fn(),
    },
    "@/config/env": {
      usePlatformStore: (select: (s: unknown) => unknown) =>
        select({ deviceType: "linux" }),
    },
    "@/lib/model-size": { ggufRepoParams: () => undefined },
    "@/lib/hf-endpoint": {
      getHfEndpoint: () => "https://huggingface.co",
      useHfEndpoint: () => "https://huggingface.co",
    },
    "@/lib/hf-hub-client": { listModels, modelInfo },
    "../lib/hf-cache": {
      cachedModelInfo: modelInfo,
      primeCacheFromListing: () => {},
    },
    "../lib/hf-model-meta": {
      EMBEDDING_TAGS: new Set(),
      estimateSizeFromDtypes: () => undefined,
    },
    "../lib/merge-task-iterators": { mergeTaskIterators },
    "../lib/model-capabilities": { detectBaseModel: () => undefined },
    "../lib/model-identifiers": { isGgufLike: () => false, hubRepoIsGguf: () => false },
    "../lib/fresh-ranking": { rankFresh: (models: unknown[]) => models },
    "../lib/provider-logos": {
      resolveOwnerProviderLogo: (_owner: string, repo = "") =>
        repo.toLowerCase().startsWith("qwen") ? QWEN : null,
    },
    "../lib/provider-search": {
      matchProviderByQuery: (query: string) =>
        query === "qwen" ? QWEN : null,
      providerSearchTerms: () => ["qwen"],
      providerHubOrgs: () => ["Qwen"],
    },
    "../lib/network": { fetchWithTimeout: hub.fetchWithTimeout },
    "../lib/unsloth-support": {
      classifyUnslothSupport: () => ({ status: "supported" }),
    },
    "../lib/model-search-filters": filters,
    "../lib/lru-map": { LruMap },
    "../lib/token-fingerprint": { fingerprintToken },
    "../lib/search-text": searchText,
    "./use-hub-paginated-search": {
      MAX_RAW_ITEMS_PER_BATCH: 192,
      pullBatch,
      useHubPaginatedSearch: (
        create: (signal: AbortSignal) => AsyncGenerator<unknown>,
      ) => {
        iterator = create(new AbortController().signal);
        return { results: [] };
      },
    },
  };
  const at = (file: string) =>
    new URL(`../src/features/hub/hooks/${file}`, import.meta.url);
  const mod = loadWithStubs<typeof SearchModule>(
    at("use-hub-model-search.ts"),
    stubs,
  );
  const datasets = loadWithStubs<typeof DatasetModule>(
    at("use-hub-dataset-search.ts"),
    {
      ...stubs,
      "@/lib/hf-hub-client": { listDatasets },
      "../lib/dataset-filters": datasetFilters,
      "./use-hub-model-search": mod,
    },
  );
  return {
    mod,
    open(query: string, options: Options = {}) {
      mod.useHubModelSearch(query, options);
      return iterator;
    },
    openDatasets(query: string) {
      datasets.useHubDatasetSearch(query);
      return iterator;
    },
  };
}

async function drain(iter: AsyncGenerator<unknown>): Promise<string[]> {
  const rows: string[] = [];
  for await (const row of iter) rows.push((row as { name: string }).name);
  return rows;
}

async function uncapped(query: string, options: Options = {}) {
  const hub = fakeHub(() => 500);
  return drain(load(hub).open(query, options));
}

const listing = (url: URL) =>
  [
    url.searchParams.get("author") ?? "",
    url.searchParams.get("search") ?? "",
    ...url.searchParams.getAll("filter"),
  ].join(":");
const limits = (requests: URL[], key: string) =>
  requests
    .filter((url) => listing(url) === key)
    .map(
      (url) =>
        `${url.searchParams.has("cursor") ? "next" : "first"}=${url.searchParams.get("limit")}`,
    );

test("a typed search asks for 193 general rows first, then pages on at 500 with the same order", async () => {
  const hub = fakeHub();
  const rows = await drain(load(hub).open("coder"));
  assert.deepEqual(limits(hub.requests, "unsloth:coder"), ["first=3"]);
  assert.deepEqual(limits(hub.requests, ":coder"), [
    "first=193",
    "next=500",
    "next=500",
  ]);
  assert.deepEqual(rows, await uncapped("coder"));
  assert.equal(rows.length, 3 + 699);
  const general = rows.slice(3);
  assert.equal(general[190], "org/Coder-191");
  assert.equal(general[191], "org/Coder-192");
});

test("a model maker's listings ask for their pool first and continue past it unchanged", async () => {
  const hub = fakeHub();
  const rows = await drain(load(hub).open("qwen"));
  assert.deepEqual(limits(hub.requests, "unsloth:qwen").slice(0, 2), [
    "first=100",
    "next=500",
  ]);
  assert.deepEqual(limits(hub.requests, "Qwen:"), ["first=100", "next=500"]);
  assert.ok(limits(hub.requests, "unsloth:qwen").includes("first=3"));
  assert.deepEqual(limits(hub.requests, ":qwen"), ["first=193"]);
  assert.deepEqual(rows, await uncapped("qwen"));
  assert.equal(new Set(rows).size, rows.length);
});

test("the Unsloth-only typed search and a channel listing ask for 193 rows first", async () => {
  const hub = fakeHub();
  const search = load(hub);
  const org = await drain(search.open("coder", { ownerScope: "unsloth" }));
  assert.deepEqual(limits(hub.requests, "unsloth:coder"), ["first=193"]);
  assert.deepEqual(org, await uncapped("coder", { ownerScope: "unsloth" }));

  hub.requests.length = 0;
  const channel = { owner: "unsloth" };
  const rows = await drain(search.open("", { channel, sortBy: "likes" }));
  assert.deepEqual(limits(hub.requests, "unsloth:"), ["first=193", "next=500"]);
  assert.deepEqual(rows, await uncapped("", { channel, sortBy: "likes" }));
  assert.equal(rows.length, 600);
});

test("listings that already set their size keep it", async () => {
  const hub = fakeHub();
  const { mod } = load(hub);
  const first = await mod.fetchChannelFirstPage({
    channel: { owner: "unsloth" },
    sortBy: "trendingScore",
    signal: new AbortController().signal,
    deviceType: "linux",
    pageSize: 1000,
  });
  // An SDK limit ends the listing: one request, never a next page.
  assert.deepEqual(limits(hub.requests, "unsloth:"), ["first=192"]);
  assert.equal(first.scanned, 192);

  hub.requests.length = 0;
  await mod.fetchChannelFirstPage({
    channel: { owner: "unsloth" },
    sortBy: "fresh",
    signal: new AbortController().signal,
    deviceType: "linux",
  });
  const bySort = (sort: string) =>
    hub.requests
      .filter((url) => url.searchParams.get("sort") === sort)
      .map((url) => url.searchParams.get("limit"));
  assert.deepEqual(bySort("trendingScore"), ["100"]);
  assert.deepEqual(bySort("createdAt"), ["193"]);
});

test("browsing, an owner's repos and the convert card ask for 193 rows first", async () => {
  const cases: [string, Options, Record<string, string[]>, number][] = [
    ["", { sortBy: "likes" }, { ":": ["first=193", "next=500"] }, 600],
    ["Qwen/", {}, { "Qwen:": ["first=193", "next=500"] }, 230],
    [
      "",
      { priorityIds: ["unsloth/downloads-4"], ownerScope: "unsloth" },
      { "unsloth:": ["first=193", "next=500"] },
      600,
    ],
    [
      "",
      { channel: { tags: ["gguf"] } },
      { "unsloth::gguf": ["first=100"], "::gguf": ["first=193", "next=500"] },
      659,
    ],
  ];
  for (const [query, options, wanted, count] of cases) {
    const hub = fakeHub();
    const rows = await drain(load(hub).open(query, options));
    for (const [key, requests] of Object.entries(wanted)) {
      assert.deepEqual(limits(hub.requests, key), requests, key);
    }
    assert.deepEqual(rows, await uncapped(query, options));
    assert.equal(rows.length, count);
  }
});

test("a dataset search asks for 193 rows first, then pages on at 500 with the same order", async () => {
  for (const [query, key, count] of [
    ["", ":", 600],
    ["coder", ":coder", 700],
  ] as const) {
    const hub = fakeHub();
    const rows = await drain(load(hub).openDatasets(query));
    assert.deepEqual(limits(hub.requests, key), [
      "first=193",
      ...(count > 692 ? ["next=500", "next=500"] : ["next=500"]),
    ]);
    const first = hub.requests[0].searchParams;
    assert.equal(first.get("sort"), "trendingScore");
    assert.equal(first.get("direction"), "-1");
    assert.ok(!first.getAll("expand").includes("gguf"));
    const all = await drain(load(fakeHub(() => 500)).openDatasets(query));
    assert.deepEqual(rows, all);
    assert.equal(rows.length, count);
  }
});

test("a filter that rejects the whole first page still reaches the rows after it", async () => {
  const hub = fakeHub();
  const map = (raw: unknown) => {
    const { name } = raw as { name: string };
    return Number(name.split("-").at(-1)) >= 300 ? name : null;
  };
  const batches = async (iter: AsyncGenerator<unknown>) => {
    const out: string[][] = [];
    for (let i = 0; i < 4; i++) {
      out.push((await pullBatch(iter, map, 48)).items as string[]);
    }
    return out;
  };
  // A batch that scans all 192 rows leaves the next page for the batch that needs it.
  const once = fakeHub();
  await pullBatch(load(once).open("", { sortBy: "likes" }), map, 48);
  await new Promise((resolve) => setTimeout(resolve, 5));
  assert.deepEqual(limits(once.requests, ":"), ["first=193"]);

  const wide = load(fakeHub(() => 500)).open("", { sortBy: "likes" });
  const got = await batches(load(hub).open("", { sortBy: "likes" }));
  assert.deepEqual(got, await batches(wide));
  assert.deepEqual(
    got.map((rows) => rows.length),
    [0, 48, 48, 48],
  );
  assert.deepEqual(limits(hub.requests, ":"), ["first=193", "next=500"]);
});
