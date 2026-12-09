// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import ts from "@typescript/typescript6";
import {
  filterModelListing,
  hasModelSearchFilters,
  matchesRange,
  modelContextLength,
  parameterRange,
} from "../src/features/hub/lib/model-search-filters.ts";

async function collect<T>(iterator: AsyncIterable<T>): Promise<T[]> {
  const result: T[] = [];
  for await (const value of iterator) {
    result.push(value);
  }
  return result;
}

async function* listing(models: unknown[]) {
  yield* models;
}
const noFetch = async () => {
  throw new Error("unexpected metadata request");
};

test("parameter ranges are inclusive and exclude unknown counts only when active", () => {
  assert.equal(
    parameterRange({ minParams: 2e9, maxParams: 8e9 }),
    "min:2000000000,max:8000000000",
  );
  assert.equal(parameterRange({ maxParams: 5e8 }), "max:500000000");
  assert.equal(parameterRange({ minParams: 4.1 * 1e9 }), "min:4100000000");
  assert.equal(matchesRange(undefined), true);
  for (const count of [2e9, 4e9, 8e9]) {
    assert.equal(matchesRange(count, 2e9, 8e9), true);
  }
  for (const count of [
    undefined,
    0,
    Number.NaN,
    Number.POSITIVE_INFINITY,
    1.9e9,
    8.1e9,
  ]) {
    assert.equal(matchesRange(count, 2e9, 8e9), false);
  }
  assert.equal(hasModelSearchFilters({ uploaders: undefined }), false);
  assert.equal(hasModelSearchFilters({ minParams: 0 }), true);
});

test("context comes from text configuration rather than vision position counts", () => {
  assert.equal(modelContextLength({ max_position_embeddings: 40960 }), 40960);
  assert.equal(
    modelContextLength({
      max_position_embeddings: 256,
      text_config: { max_position_embeddings: 131072 },
    }),
    131072,
  );
  for (const field of ["n_positions", "max_seq_len", "seq_length"]) {
    assert.equal(modelContextLength({ [field]: 8192 }), 8192);
  }
  assert.equal(
    modelContextLength({
      max_position_embeddings: 32768,
      rope_scaling: { factor: 4 },
    }),
    32768,
  );
  assert.equal(modelContextLength({ max_position_embeddings: -1 }), undefined);
});

test("combined filters use actual parameters, GGUF context, and organization owners", async () => {
  const rows = [
    { name: "verified/model", safetensors: { total: 4e9 } },
    {
      name: "verified/model-GGUF",
      gguf: { total: 4e9, context_length: 32768 },
    },
    { name: "community/model", safetensors: { total: 4e9 } },
    { name: "verified/7B-misleading", safetensors: { total: 12e9 } },
    { name: "verified/unknown" },
    { name: "verified/short", safetensors: { total: 2e9 } },
  ];
  const requests: string[] = [];
  const output = await collect(
    filterModelListing(
      listing(rows),
      {
        minParams: 2e9,
        maxParams: 8e9,
        minContext: 32768,
        maxContext: 131072,
        uploaders: ["unsloth", "organization"],
      },
      async (path) => {
        requests.push(path);
        // Personal accounts 404 on the organization overview (fetchJson maps that to null).
        if (path.includes("/organizations/")) {
          return path.includes("/verified/") ? { isVerified: false } : null;
        }
        return {
          max_position_embeddings: path.includes("/short/") ? 8192 : 131072,
        };
      },
    ),
  );
  assert.deepEqual(
    output.filter(Boolean).map((m) => (m as { name: string }).name),
    ["verified/model", "verified/model-GGUF"],
  );
  assert.equal(output.length, rows.length);
  assert.equal(
    requests.filter((p) => p.includes("/organizations/verified/")).length,
    1,
  );
  assert.equal(
    requests.some((p) => p.includes("model-GGUF/resolve")),
    false,
  );
});

test("unfiltered searches neither drop models nor fetch metadata", async () => {
  const rows = [
    { name: "user/unknown" },
    { name: "user/other", gguf: { total: 1 } },
  ];
  assert.deepEqual(
    await collect(filterModelListing(listing(rows), {}, noFetch)),
    rows,
  );
});

test("missing or inaccessible config is excluded while service errors propagate", async () => {
  const rows = [{ name: "user/gated", safetensors: { total: 2e9 } }];
  assert.deepEqual(
    await collect(
      filterModelListing(listing(rows), { minContext: 1 }, async () => null),
    ),
    [null],
  );
  await assert.rejects(
    collect(
      filterModelListing(listing(rows), { minContext: 1 }, async () => {
        throw new Error("HTTP 429");
      }),
    ),
    /HTTP 429/,
  );
});

test("a sparse result remains reachable beyond the pagination scan budget", async () => {
  const rows = Array.from({ length: 200 }, (_, i) => ({
    name: `user/${i}`,
    gguf: { total: i === 199 ? 4e9 : 70e9 },
  }));
  const iter = filterModelListing(listing(rows), { maxParams: 8e9 }, noFetch);
  for (let i = 0; i < 192; i++) {
    assert.equal((await iter.next()).value, null);
  }
  const rest = await collect(iter);
  assert.equal((rest.filter(Boolean)[0] as { name: string }).name, "user/199");
});

test("metadata work is bounded and cancellation closes the source iterator", async () => {
  let active = 0;
  let peak = 0;
  let closed = false;
  async function* source() {
    try {
      for (let i = 0; i < 20; i++) {
        yield { name: `user/${i}` };
      }
    } finally {
      closed = true;
    }
  }
  const iter = filterModelListing(source(), { minContext: 1 }, async () => {
    active++;
    peak = Math.max(peak, active);
    await new Promise((resolve) => setTimeout(resolve, 1));
    active--;
    return { n_positions: 4096 };
  });
  await iter.next();
  await iter.return(undefined);
  assert.equal(peak, 4);
  assert.equal(active, 0);
  assert.equal(closed, true);
});

test("context filters inspect supported language wrappers recursively", () => {
  for (const key of ["llm_config", "language_config", "thinker_config"]) {
    assert.equal(
      modelContextLength({
        [key]: { text_config: { max_position_embeddings: 32768 } },
      }),
      32768,
    );
  }
  assert.equal(
    modelContextLength({
      llm_config: { max_position_embeddings: 32768 },
      max_position_embeddings: 256,
    }),
    32768,
  );
});

test("an exact publisher match is filtered and pinned ahead of a sparse listing", async () => {
  const pinned = {
    name: "publisher/model",
    gguf: { total: 4e9, context_length: 32768 },
  };
  const rows = [
    ...Array.from({ length: 200 }, (_, i) => ({
      name: `user/${i}`,
      gguf: { total: 70e9 },
    })),
    pinned,
  ];
  const iter = filterModelListing(
    listing(rows),
    { maxParams: 8e9, minContext: 32768 },
    noFetch,
    Promise.resolve(pinned),
  );
  assert.deepEqual((await iter.next()).value, pinned);
  assert.equal((await collect(iter)).filter(Boolean).length, 0);
  const excluded = await collect(
    filterModelListing(
      listing([]),
      { maxParams: 2e9 },
      noFetch,
      Promise.resolve(pinned),
    ),
  );
  assert.deepEqual(excluded.filter(Boolean), []);
});

test("an incomplete pinned response does not hide a matching listing entry", async () => {
  const model = { name: "publisher/model-GGUF", gguf: { total: 4e9 } };
  const output = await collect(
    filterModelListing(
      listing([model]),
      { maxParams: 8e9 },
      noFetch,
      Promise.resolve({ name: model.name }),
    ),
  );
  assert.deepEqual(output.filter(Boolean), [model]);
});

test("rejected priority rows retain the pagination scan budget", async () => {
  const accepted = {
    name: "unsloth/match",
    gguf: { total: 4e9, context_length: 32768 },
  };
  const rows = await collect(
    filterModelListing(
      listing([null, null, accepted]),
      { minContext: 32768 },
      noFetch,
      Promise.resolve(accepted),
    ),
  );
  assert.deepEqual(rows, [accepted, null, null, null]);
});

test("context filters accept established config key aliases", async () => {
  for (const field of [
    "max_seq_length",
    "max_sequence_length",
    "n_ctx",
    "context_length",
    "model_max_length",
  ]) {
    const model = { name: "publisher/model" };
    const rows = await collect(
      filterModelListing(
        listing([model]),
        { minContext: 2048, maxContext: 2048 },
        async () => ({ [field]: 2048 }),
      ),
    );
    assert.deepEqual(rows, [model], field);
    assert.equal(modelContextLength({ [field]: 0 }), undefined);
  }
});

// Runs the production channel iterator with a stubbed listing, as hub-search-mixed-formats does.
function channelIterator(listings: Record<string, unknown[]>) {
  const source = readFileSync(
    new URL(
      "../src/features/hub/hooks/use-hub-model-search.ts",
      import.meta.url,
    ),
    "utf8",
  );
  const start = source.indexOf("async function* channelUnslothFirstIterator(");
  assert.notEqual(start, -1);
  const end = source.indexOf("\n}\n", start) + 2;
  const limit = Number(
    /const UNSLOTH_FILTER_REJECT_LIMIT = (\d+);/.exec(source)?.[1],
  );
  assert.ok(limit > 0);
  const listModels = ({ search }: { search: { owner?: string } }) =>
    listing(listings[search.owner ?? "all"] ?? []);
  const fn = new Function(
    "listModels",
    "getHfEndpoint",
    "ALL_FIELDS",
    "makeSortFetch",
    "UNSLOTH_CHANNEL_PREFETCH",
    "UNSLOTH_FILTER_REJECT_LIMIT",
    "hubListingSort",
    `${
      ts.transpileModule(source.slice(start, end), {
        compilerOptions: { target: ts.ScriptTarget.ES2022 },
      }).outputText
    }; return channelUnslothFirstIterator;`,
  )(
    listModels,
    () => "",
    [],
    () => undefined,
    60,
    limit,
    (sortBy: string) => sortBy,
  );
  return { fn, limit };
}

test("rejected Unsloth rows stop delaying other publishers after a bounded scan", async () => {
  const unsloth = Array.from({ length: 200 }, (_, i) => ({
    name: `unsloth/short-${i}`,
  }));
  const { fn, limit } = channelIterator({
    unsloth,
    all: [{ name: "Qwen/match" }],
  });
  const rows = await collect(
    fn(
      {},
      {
        sortBy: "downloads",
        sortDirection: "desc",
        signal: new AbortController().signal,
        filterPriority: (it: AsyncGenerator<unknown>) =>
          (async function* () {
            for await (const row of it) {
              yield (row as { name: string }).name.startsWith("unsloth/")
                ? null
                : row;
            }
          })(),
      },
    ) as AsyncGenerator<unknown>,
  );
  assert.equal(rows.length, limit + 1);
  assert.deepEqual(rows.at(-1), { name: "Qwen/match" });
});

test("uploaders split Unsloth, other organizations and personal accounts", async () => {
  const rows = [
    { name: "unsloth/a" },
    { name: "Qwen/b" },
    { name: "someone/c" },
  ];
  const requests: string[] = [];
  const fetchJson = async (path: string) => {
    requests.push(path);
    return path.includes("/organizations/Qwen/") ? {} : null;
  };
  const names = async (uploaders: ("unsloth" | "organization" | "personal")[]) =>
    (await collect(filterModelListing(listing(rows), { uploaders }, fetchJson)))
      .filter(Boolean)
      .map((m) => (m as { name: string }).name);
  assert.deepEqual(await names(["personal"]), ["someone/c"]);
  assert.deepEqual(await names(["unsloth", "personal"]), ["unsloth/a", "someone/c"]);
  assert.deepEqual(await names(["organization"]), ["Qwen/b"]);
  requests.length = 0;
  // Organizations and personal accounts together need no lookup.
  assert.deepEqual(await names(["organization", "personal"]), ["Qwen/b", "someone/c"]);
  assert.deepEqual(await names(["unsloth"]), ["unsloth/a"]);
  assert.deepEqual(requests, []);
});

test("ModelScope rows filter by their listed parameters and relayed config", async () => {
  // Shapes from hub/modelscope/upstream.py hub_entry: no GGUF context, no num_parameters query.
  const rows = [
    { name: "Qwen/Qwen3-8B", safetensors: { total: 8_190_735_360 } },
    { name: "unsloth/Qwen3-8B-GGUF", gguf: { total: 8_190_735_360 } },
    { name: "Qwen/Qwen3-32B", safetensors: { total: 32_762_123_264 } },
    { name: "someone/no-params" },
  ];
  const fetched: string[] = [];
  const kept = await collect(
    filterModelListing(
      listing(rows),
      { minParams: 4e9, maxParams: 16e9, minContext: 32_768 },
      async (path) => {
        fetched.push(path);
        return { max_position_embeddings: 40_960 };
      },
    ),
  );
  assert.deepEqual(
    kept.filter(Boolean).map((row) => (row as { name: string }).name),
    ["Qwen/Qwen3-8B", "unsloth/Qwen3-8B-GGUF"],
  );
  assert.deepEqual(fetched.sort(), [
    "/Qwen/Qwen3-8B/resolve/main/config.json",
    "/unsloth/Qwen3-8B-GGUF/resolve/main/config.json",
  ]);
});

test("the Hub's size and context limits are offered on ModelScope too", () => {
  const toolbar = readFileSync(
    new URL("../src/features/hub/catalog/models-toolbar.tsx", import.meta.url),
    "utf8",
  );
  const page = readFileSync(
    new URL("../src/features/hub/hub-page.tsx", import.meta.url),
    "utf8",
  );
  assert.match(toolbar, /showModelFilters=\{showCapabilities\}/);
  assert.doesNotMatch(page, /NO_SEARCH_FILTERS/);
});
