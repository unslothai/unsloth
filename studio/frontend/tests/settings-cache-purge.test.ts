// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type CachesApi = {
  loadCacheBreakdown: (key: string) => Promise<
    {
      path: string;
      repoId?: string;
      repoType?: string;
      cachePath?: string;
      deleteAllowed?: boolean;
    }[]
  >;
  loadCacheInventory: () => Promise<unknown>;
  purgeCaches: (keys: readonly string[]) => Promise<unknown>;
  inventoryFromApi: (value: unknown) => {
    caches: { key: string; sizeBytes: number; optIn: boolean }[];
    totalBytes: number;
    reclaimableBytes: number;
    freeBytes: number | null;
  };
  bulkPurgeKeys: (inventory: unknown) => string[];
  storedBytes: (inventory: unknown) => { models: number; caches: number };
};

type Request = { url: string; init: RequestInit | undefined };

function loadApi(responder: (url: string, init?: RequestInit) => Response): {
  api: CachesApi;
  requests: Request[];
} {
  const requests: Request[] = [];
  const api = loadWithStubs<CachesApi>(
    new URL("../src/features/settings/api/caches.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (url: string, init?: RequestInit) => {
          requests.push({ url, init });
          return responder(url, init);
        },
      },
      "@/lib/format-fastapi-error": {
        readFastApiError: async (_response: Response, fallback: string) =>
          fallback,
      },
    },
  );
  return { api, requests };
}

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

test("breakdown preserves each model copy's action identity and requires an explicit permission boolean", async () => {
  const first = "/active/hub/models--Org--Model";
  const second = "/previous/hub/models--Org--Model";
  const { api, requests } = loadApi(() =>
    json({
      entries: [
        {
          name: "models--Org--Model",
          path: first,
          size_bytes: 30,
          repo_id: "Org/Model",
          repo_type: "model",
          cache_path: first,
          delete_allowed: true,
        },
        {
          name: "models--Org--Model",
          path: second,
          size_bytes: 50,
          repo_id: "Org/Model",
          repo_type: "model",
          cache_path: second,
          delete_allowed: true,
        },
        {
          name: ".locks",
          path: "/locks",
          size_bytes: 1,
          delete_allowed: false,
        },
        {
          name: "unverified",
          path: "/unverified",
          size_bytes: 1,
          delete_allowed: "true",
        },
      ],
    }),
  );
  const rows = await api.loadCacheBreakdown("hf_hub");
  assert.equal(requests[0].url, "/api/settings/caches/hf_hub/breakdown");
  assert.deepEqual(
    rows
      .slice(0, 2)
      .map((row) => [
        row.repoId,
        row.repoType,
        row.cachePath,
        row.deleteAllowed,
      ]),
    [
      ["Org/Model", "model", first, true],
      ["Org/Model", "model", second, true],
    ],
  );
  assert.equal(rows[2].deleteAllowed, false);
  assert.equal(rows[3].deleteAllowed, false);
});

const apiEntry = (
  key: string,
  overrides: Record<string, unknown> = {},
): Record<string, unknown> => ({
  key,
  group: "packages",
  opt_in: false,
  paths: [`/cache/${key}`],
  size_bytes: 1000,
  entry_count: 2,
  present: true,
  purgeable: true,
  blocked_reason: null,
  ...overrides,
});

const apiInventory = (
  caches: Record<string, unknown>[],
): Record<string, unknown> => ({
  caches,
  total_bytes: 1000,
  reclaimable_bytes: 1000,
  free_bytes: 42,
  total_disk_bytes: 100,
});

test("downloaded models are counted apart from the caches", () => {
  const { api } = loadApi(() => json({}));
  const inventory = api.inventoryFromApi(
    apiInventory([
      apiEntry("uv", { size_bytes: 8 }),
      apiEntry("hf_datasets", { size_bytes: 16, opt_in: true }),
      apiEntry("hf_hub", { size_bytes: 1300, opt_in: true }),
      apiEntry("npu_models", { size_bytes: 5, opt_in: true }),
      apiEntry("pip", { size_bytes: 99, present: false }),
    ]),
  );
  assert.deepEqual(api.storedBytes(inventory), { models: 1305, caches: 24 });
  assert.deepEqual(api.storedBytes(null), { models: 0, caches: 0 });
});

test("a purge posts cache keys and nothing that could be a path", async () => {
  const { api, requests } = loadApi(() =>
    json({
      results: [
        {
          key: "uv",
          freed_bytes: 5,
          removed_entries: 1,
          errors: [],
        },
      ],
      freed_bytes: 5,
      inventory: apiInventory([]),
    }),
  );

  await api.purgeCaches(["uv", "triton"]);

  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, "/api/settings/caches/purge");
  assert.equal(requests[0].init?.method, "POST");
  const body = JSON.parse(String(requests[0].init?.body));
  assert.deepEqual(Object.keys(body), ["keys"]);
  assert.deepEqual(body.keys, ["uv", "triton"]);
});

test("the client offers no way to name a directory", () => {
  const source = readFileSync(
    new URL("../src/features/settings/api/caches.ts", import.meta.url),
    "utf8",
  );
  assert.match(source, /JSON\.stringify\(\{ keys \}\)/);
  assert.doesNotMatch(source, /path:\s*[^;]*JSON\.stringify/);
});

test("a failed purge surfaces the backend's own message", async () => {
  const { api } = loadApi(() => new Response(null, { status: 400 }));
  await assert.rejects(api.purgeCaches(["uv"]), /Failed to clear the caches/);
});

test("the inventory maps the API's snake_case into the app's shape", async () => {
  const { api } = loadApi(() =>
    json(
      apiInventory([
        apiEntry("uv"),
        apiEntry("hf_hub", { opt_in: true, group: "models" }),
      ]),
    ),
  );
  const inventory = (await api.loadCacheInventory()) as ReturnType<
    CachesApi["inventoryFromApi"]
  >;
  assert.equal(inventory.caches[0].sizeBytes, 1000);
  assert.equal(inventory.caches[0].optIn, false);
  assert.equal(inventory.caches[1].optIn, true);
  assert.equal(inventory.freeBytes, 42);
});

test("a bulk clear leaves out the model cache, the blocked and the empty", () => {
  const { api } = loadApi(() => json({}));
  const inventory = api.inventoryFromApi(
    apiInventory([
      apiEntry("uv"),
      apiEntry("hf_hub", { opt_in: true }),
      apiEntry("hf_datasets", { opt_in: true }),
      apiEntry("triton", {
        purgeable: false,
        blocked_reason: "sits inside the protected folder /outputs",
      }),
      apiEntry("numba", { present: false, size_bytes: 0, entry_count: 0 }),
      apiEntry("vllm", { size_bytes: 0, entry_count: 0 }),
    ]),
  );
  assert.deepEqual(api.bulkPurgeKeys(inventory), ["uv"]);
});

test("a cache that measures zero bytes but holds entries is still cleared", () => {
  const { api } = loadApi(() => json({}));
  const inventory = api.inventoryFromApi(
    apiInventory([apiEntry("triton", { size_bytes: 0, entry_count: 40000 })]),
  );
  assert.deepEqual(api.bulkPurgeKeys(inventory), ["triton"]);
});

test("historical cache occupancy never enables a clear of an empty active cache", () => {
  const { api } = loadApi(() => json({}));
  const inventory = api.inventoryFromApi(
    apiInventory([
      apiEntry("hf_xet", {
        size_bytes: 10000,
        entry_count: 100,
        clear_size_bytes: 0,
        clear_entry_count: 0,
        measured_paths: ["/old/xet"],
        system_disk_bytes: 10000,
      }),
    ]),
  );
  assert.deepEqual(api.bulkPurgeKeys(inventory), []);
});
