// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The model picker starts its browse list anew after every pick. Within five minutes that must not
// ask the Hub again, except for another token or endpoint, or after a failure.

import assert from "node:assert/strict";
import test from "node:test";
import { listModels, modelInfo } from "@huggingface/hub";
import type * as SearchModule from "../src/features/hub/hooks/use-hub-model-search.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Options = NonNullable<Parameters<typeof SearchModule.useHubModelSearch>[1]>;

function setup() {
  let iterator!: AsyncGenerator<unknown>;
  const hub = {
    endpoint: "https://huggingface.co",
    requests: [] as URL[],
    fail: false,
    release: 1,
    truncate: false,
    phase: "available",
  };
  const fetchWithTimeout = async (input: string | URL) => {
    const url = new URL(input);
    hub.requests.push(url);
    if (hub.fail) return new Response("busy", { status: 429 });
    if (hub.truncate) {
      const body = new ReadableStream({
        start: (c) => c.error(new DOMException("aborted", "AbortError")),
      });
      return new Response(body);
    }
    const offset = Number(url.searchParams.get("cursor") ?? 0);
    const size = Number(url.searchParams.get("limit"));
    const rows = Array.from({ length: Math.min(size, 400 - offset) }, (_, i) => ({
      _id: `${offset + i}`,
      id: `unsloth/${url.searchParams.get("sort")}-r${hub.release}-${offset + i}`,
      lastModified: "2026-01-01T00:00:00.000Z",
    }));
    const next = new URL(url);
    next.searchParams.set("cursor", String(offset + size));
    return Response.json(rows, {
      headers: offset + size < 400 ? { Link: `<${next}>; rel="next"` } : {},
    });
  };
  const stubs: Record<string, unknown> = {
    react: {
      useMemo: (create: () => unknown) => create(),
      useCallback: (fn: unknown) => fn,
      useState: (value: unknown) => [value, () => {}],
      useEffect: () => {},
      startTransition: (fn: () => void) => fn(),
    },
    "@/config/env": {
      usePlatformStore: (select: (s: unknown) => unknown) => select({ deviceType: "linux" }),
    },
    "@/lib/model-size": { ggufRepoParams: () => undefined },
    "@/lib/hf-endpoint": {
      getHfEndpoint: () => hub.endpoint,
      useHfEndpoint: () => hub.endpoint,
    },
    "@huggingface/hub": { listModels, modelInfo },
    "../lib/hf-cache": { cachedModelInfo: modelInfo, primeCacheFromListing: () => {} },
    "../lib/hf-model-meta": {
      EMBEDDING_TAGS: new Set(),
      estimateSizeFromDtypes: () => undefined,
    },
    "../lib/model-capabilities": { detectBaseModel: () => undefined },
    "../lib/model-identifiers": { isGgufLike: () => false },
    "../lib/fresh-ranking": { rankFresh: (models: unknown[]) => models },
    "../lib/provider-logos": { resolveOwnerProviderLogo: () => null },
    "../lib/provider-search": {
      matchProviderByQuery: () => null,
      providerSearchTerms: () => [],
      providerHubOrgs: () => [],
    },
    "../lib/network": { fetchWithTimeout, getHubPhase: () => hub.phase },
    "../lib/unsloth-support": { classifyUnslothSupport: () => ({ status: "supported" }) },
    "./use-hub-paginated-search": {
      MAX_RAW_ITEMS_PER_BATCH: 192,
      useHubPaginatedSearch: (create: (signal: AbortSignal) => AsyncGenerator<unknown>) => {
        const start = () => {
          iterator = create(new AbortController().signal);
        };
        start();
        return { results: [], retry: start };
      },
    },
  };
  const mod = loadWithStubs<typeof SearchModule>(
    new URL("../src/features/hub/hooks/use-hub-model-search.ts", import.meta.url),
    stubs,
    { relativePassthrough: true },
  );
  /** The picker's own options; names of the first `count` rows. */
  const browse = async (count = 60, query = "", options: Options = {}, refresh = false) => {
    const { retry } = mod.useHubModelSearch(query, {
      ownerScope: query ? "all" : "unsloth",
      sortBy: "fresh",
      sortDirection: "desc",
      pinUnslothFirst: true,
      ...options,
    } as Options);
    if (refresh) retry();
    const names: string[] = [];
    while (names.length < count) {
      const next = await iterator.next();
      if (next.done) break;
      const name = (next.value as { name?: string } | null)?.name;
      if (name) names.push(name);
    }
    return names;
  };
  return { hub, browse };
}

const sorts = (requests: URL[]) => requests.map((url) => url.searchParams.get("sort")).sort();

test("the list after a pick comes from the pages just read", async () => {
  const { hub, browse } = setup();
  const first = await browse();
  assert.deepEqual(sorts(hub.requests), ["createdAt", "trendingScore"]);
  hub.requests.length = 0;
  assert.deepEqual(await browse(), first);
  assert.equal(hub.requests.length, 0);
});

test("reading past the first page still pages from the Hub, without gaps or repeats", async () => {
  const { hub, browse } = setup();
  const all = await browse(1000);
  hub.requests.length = 0;
  assert.deepEqual(await browse(1000), all);
  assert.equal(new Set(all).size, all.length);
  assert.ok(hub.requests.length > 0);
  assert.ok(hub.requests.every((url) => url.searchParams.has("cursor")));
});

test("after five minutes the Hub is asked again", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: 1_000_000 });
  const { hub, browse } = setup();
  await browse();
  hub.release = 2;
  t.mock.timers.setTime(1_000_000 + 5 * 60 * 1000 - 1);
  assert.match((await browse())[0], /-r1-/);
  t.mock.timers.setTime(1_000_000 + 5 * 60 * 1000);
  assert.match((await browse())[0], /-r2-/);
});

test("another token or endpoint never sees the kept pages", async () => {
  const { hub, browse } = setup();
  await browse();
  for (const change of [
    () => browse(60, "", { accessToken: "hf_a" }),
    () => browse(60, "", { accessToken: "hf_b" }),
    () => {
      hub.endpoint = "https://hf-mirror.com";
      return browse();
    },
  ]) {
    hub.requests.length = 0;
    await change();
    assert.equal(hub.requests.length, 2);
  }
});

test("another size filter asks the Hub", async () => {
  const { hub, browse } = setup();
  await browse(60, "", { filters: { maxParams: 3e9 } } as Options);
  hub.requests.length = 0;
  await browse(60, "", { filters: { minParams: 3e9 } } as Options);
  assert.equal(hub.requests.filter((url) => !url.searchParams.has("cursor")).length, 2);
  assert.ok(hub.requests.every((url) => url.searchParams.get("num_parameters") === "min:3000000000"));
});

test("later pages keep their size after a reuse", async () => {
  const fresh = setup();
  await fresh.browse(1000);
  const asked = fresh.hub.requests
    .filter((url) => url.searchParams.has("cursor"))
    .map((url) => url.searchParams.get("limit"));
  fresh.hub.requests.length = 0;
  await fresh.browse(1000);
  assert.deepEqual(fresh.hub.requests.map((url) => url.searchParams.get("limit")), asked);
});

test("a refused or interrupted answer is not kept", async () => {
  const { hub, browse } = setup();
  for (const broken of ["fail", "truncate"] as const) {
    hub[broken] = true;
    await assert.rejects(browse());
    hub[broken] = false;
  }
  hub.requests.length = 0;
  assert.equal((await browse()).length, 60);
  assert.equal(hub.requests.length, 2);
});

test("Refresh and Retry ask the Hub, and the list after them is the new one", async () => {
  const { hub, browse } = setup();
  await browse();
  hub.requests.length = 0;
  hub.release = 2;
  assert.match((await browse(60, "", {}, true))[0], /-r2-/);
  assert.equal(hub.requests.length, 2);
  assert.match((await browse())[0], /-r2-/);
  assert.equal(hub.requests.length, 2);
});

test("after a lost connection the list asks the Hub, so its answer ends the offline state", async () => {
  const { hub, browse } = setup();
  await browse();
  hub.requests.length = 0;
  hub.phase = "probing";
  await browse();
  assert.equal(hub.requests.length, 2);
});

test("a typed search is always asked", async () => {
  const { hub, browse } = setup();
  await browse(10, "qwen");
  hub.requests.length = 0;
  await browse(10, "qwen");
  assert.ok(hub.requests.length > 0);
});
