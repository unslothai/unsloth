// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { listModels, modelInfo } from "@huggingface/hub";
import type * as SearchModule from "../src/features/hub/hooks/use-hub-model-search.ts";
import { LruMap } from "../src/features/hub/lib/lru-map.ts";
import { fingerprintToken } from "../src/features/hub/lib/token-fingerprint.ts";
import { mergeTaskIterators } from "../src/features/hub/lib/merge-task-iterators.ts";
import * as filters from "../src/features/hub/lib/model-search-filters.ts";
import { hubRepoIsGguf, isGgufLike } from "../src/features/hub/lib/model-identifiers.ts";
import * as searchText from "../src/features/hub/lib/search-text.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Options = NonNullable<
  Parameters<typeof SearchModule.useHubModelSearch>[1]
>;

const UNSLOTH = [
  "unsloth/Inkling-2-Mini-GGUF",
  "unsloth/Inkling-Small-GGUF",
  "unsloth/Inkling-2-Small-GGUF",
  "unsloth/inkling-GGUF",
  "unsloth/inkling-NVFP4",
  "unsloth/Inkling-Small",
  "unsloth/Inkling-2-Mini",
  "unsloth/Inkling-2-Mini-unsloth-bnb-4bit",
];
const LLAMA = [
  "unsloth/Llama-3.2-1B",
  "unsloth/Llama-3.2-1B-bnb-4bit",
  "unsloth/Llama-3.2-3B",
  ...Array.from({ length: 30 }, (_, i) => `unsloth/Llama-3.2-${i}B-unsloth-bnb-4bit`),
  "unsloth/Llama-3.2-1B-Instruct-GGUF",
  "unsloth/Llama-3.2-3B-Instruct-GGUF",
];
const GEMMA = [
  "unsloth/gemma-4-26B-A4B-it-GGUF",
  "unsloth/gemma-4-E2B-it-GGUF",
  "unsloth/gemma-4-26B-A4B-it",
  "unsloth/gemma-3-27b-it-GGUF",
  "unsloth/gemma-2-9b-it-bnb-4bit",
  "unsloth/gemma-2-it-GGUF",
];
const GENERAL = [
  "thinkingmachines/Inkling",
  ...Array.from({ length: 400 }, (_, i) => `org/Inkling-${i}`),
  "unsloth/Inkling-Small",
  "unsloth/Inkling-2-Mini",
];

function fakeHub() {
  const fetchWithTimeout = async (input: string) => {
    const url = new URL(input);
    const search = url.searchParams.get("search");
    const unsloth = search === "llama 3.2" ? LLAMA : search === "gemma 2" ? GEMMA : UNSLOTH;
    const names =
      url.searchParams.get("author") !== "unsloth"
        ? GENERAL
        : url.searchParams.getAll("filter").includes("gguf")
          ? unsloth.filter(isGgufLike)
          : unsloth;
    const offset = Number(url.searchParams.get("cursor") ?? 0);
    const size = Number(url.searchParams.get("limit") ?? 500);
    const rows = names.slice(offset, offset + size).map((id, i) => ({
      _id: id,
      id,
      pipeline_tag: "image-text-to-text",
      tags: isGgufLike(id) ? ["gguf"] : [],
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
  return { fetchWithTimeout };
}

function search(query: string, options: Options) {
  let iterator!: AsyncGenerator<unknown>;
  let map!: (raw: unknown) => { id: string } | null;
  const mod = loadWithStubs<typeof SearchModule>(
    new URL("../src/features/hub/hooks/use-hub-model-search.ts", import.meta.url),
    {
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
      "../lib/model-identifiers": { hubRepoIsGguf, isGgufLike },
      "../lib/fresh-ranking": { rankFresh: (models: unknown[]) => models },
      "../lib/provider-logos": { resolveOwnerProviderLogo: () => null },
      "../lib/provider-search": {
        matchProviderByQuery: () => null,
        providerSearchTerms: () => [],
        providerHubOrgs: () => [],
      },
      "../lib/network": { fetchWithTimeout: fakeHub().fetchWithTimeout },
      "../lib/unsloth-support": {
        classifyUnslothSupport: ({ modelId }: { modelId: string }) => ({
          status: modelId.endsWith("-NVFP4") ? "unsupported" : "supported",
        }),
      },
      "../lib/model-search-filters": filters,
      "../lib/lru-map": { LruMap },
      "../lib/token-fingerprint": { fingerprintToken },
      "../lib/search-text": searchText,
      "./use-hub-paginated-search": {
        MAX_RAW_ITEMS_PER_BATCH: 192,
        useHubPaginatedSearch: (
          create: (signal: AbortSignal) => AsyncGenerator<unknown>,
          mapItem: typeof map,
        ) => {
          iterator = create(new AbortController().signal);
          map = mapItem;
          return { results: [] };
        },
      },
    },
  );
  mod.useHubModelSearch(query, options);
  return { iterator, map };
}

async function shown(query: string, options: Options): Promise<string[]> {
  const { iterator, map } = search(query, options);
  const ids: string[] = [];
  for await (const raw of iterator) {
    const row = map(raw);
    if (row) ids.push(row.id);
  }
  return ids;
}

test("a GGUF-hiding search floats Unsloth uploads it can show past the GGUF and unsupported ones", async () => {
  const ids = await shown("inkling", { excludeGguf: true });
  assert.deepEqual(ids.slice(0, 3), [
    "unsloth/Inkling-Small",
    "unsloth/Inkling-2-Mini",
    "unsloth/Inkling-2-Mini-unsloth-bnb-4bit",
  ]);
  assert.equal(ids.filter((id) => id === "unsloth/Inkling-2-Mini").length, 1);
});

test("a search that keeps GGUFs still floats the org's top three as uploaded", async () => {
  const ids = await shown("inkling", {});
  assert.deepEqual(ids.slice(0, 3), UNSLOTH.slice(0, 3));
});

test("a family search floats Unsloth's GGUFs past the org's other uploads of it", async () => {
  for (const sortBy of ["fresh", "trendingScore", "downloads"] as const) {
    const ids = await shown("llama 3.2", { sortBy, hideEmptyUploads: true });
    assert.deepEqual(
      ids.slice(0, 2),
      ["unsloth/Llama-3.2-1B-Instruct-GGUF", "unsloth/Llama-3.2-3B-Instruct-GGUF"],
      sortBy,
    );
    assert.equal(ids.filter((id) => id.endsWith("-GGUF")).length, 2, sortBy);
  }
});

test("a GGUF-hiding family search keeps the org's own order", async () => {
  const ids = await shown("llama 3.2", { excludeGguf: true });
  assert.deepEqual(ids.slice(0, 3), LLAMA.slice(0, 3));
});

test("a family search puts that family's GGUF ahead of the Hub's looser matches", async () => {
  const ids = await shown("gemma 2", { sortBy: "trendingScore" });
  assert.equal(ids[0], "unsloth/gemma-2-it-GGUF");
});
