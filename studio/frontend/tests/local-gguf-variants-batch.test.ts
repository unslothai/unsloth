// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type Listing = { repo_id: string; variants: { quant: string; downloaded: boolean }[] };
type Target = { id: string; localPath: string | null };
type Reply = { ok: boolean; body: unknown };

const listing = (id: string): Listing => ({
  repo_id: id,
  variants: [{ quant: "Q4_K_M", downloaded: true }],
});

function loadApi(reply: (url: string, init: RequestInit) => Reply | Promise<Reply>) {
  const requests: { url: string; init: RequestInit }[] = [];
  const api = loadWithStubs<{
    listLocalGgufVariants: (
      targets: Target[],
      token?: string,
    ) => Promise<(Listing | null)[]>;
    listGgufVariants: (id: string, token?: string, options?: object) => Promise<Listing>;
  }>(new URL("../src/features/hub/inventory/api.ts", import.meta.url), {
    "@/features/auth": {
      authFetch: async (url: string, init: RequestInit) => {
        requests.push({ url, init });
        const { ok, body } = await reply(url, init);
        return { ok, status: ok ? 200 : 500, json: async () => body };
      },
    },
    "@/features/hub/lib/abort-signals": {
      withAbort: (promise: Promise<unknown>) => promise,
      disposableTimeoutSignal: () => ({ signal: undefined, dispose: () => undefined }),
    },
    "@/features/hub/lib/hub-token-header": {
      hubTokenHeader: (token?: string) => (token ? { "X-HF-Token": token } : {}),
    },
    "@/lib/format-fastapi-error": { readFastApiError: async () => "failed" },
    "@/features/hub/lib/local-path": { localPathCacheKey: (path: string | null) => path ?? "" },
    "@/features/hub/lib/network": { isHuggingFaceOffline: () => false },
    "@/features/hub/lib/token-fingerprint": { fingerprintToken: (token?: string) => token ?? "" },
    "@/features/hub/stores/inventory-events": { bumpInventoryVersion: () => undefined },
    "@/lib/model-lifecycle-events": {},
    "../download-manager/download-manager-state": {},
    "./gguf-variants-cache-events": { bumpGgufVariantsCacheVersion: () => undefined },
  });
  return { api, requests };
}

const sentIds = (init: RequestInit): string[] =>
  JSON.parse(String(init.body)).targets.map((t: { repo_id: string }) => t.repo_id);
const answerAll = (_url: string, init: RequestInit): Reply => ({
  ok: true,
  body: { results: sentIds(init).map(listing) },
});
const target = (id: string): Target => ({ id, localPath: null });

test("many models take one request, answered in order", async () => {
  const { api, requests } = loadApi(answerAll);
  const found = await api.listLocalGgufVariants([target("o/a"), target("o/b")], "tok");
  assert.deepEqual(found.map((r) => r?.repo_id), ["o/a", "o/b"]);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, "/api/hub/gguf-variants/local");
  assert.equal(new Headers(requests[0].init.headers).get("X-HF-Token"), "tok");
});

test("a batch reads the disk again and drops the older single listing", async () => {
  let quant = "Q4_K_M";
  const { api } = loadApi((_url, init) => {
    const read = (id: string) => ({ repo_id: id, variants: [{ quant, downloaded: true }] });
    return {
      ok: true,
      body: init.body ? { results: sentIds(init).map(read) } : read("o/a"),
    };
  });
  const single = async () =>
    (
      await api.listGgufVariants("o/a", undefined, {
        localOnly: true,
        includeCacheLocations: true,
      })
    ).variants[0].quant;
  assert.equal(await single(), "Q4_K_M");
  quant = "Q8_0";
  assert.equal(await single(), "Q4_K_M");
  const [listed] = await api.listLocalGgufVariants([target("o/a")]);
  assert.equal(listed?.variants[0].quant, "Q8_0");
  assert.equal(await single(), "Q8_0");
});

test("a model without an answer is null and leaves the others in place", async () => {
  const { api } = loadApi((_url, init) => ({
    ok: true,
    body: { results: sentIds(init).map((id) => (id === "o/bad" ? null : listing(id))) },
  }));
  const found = await api.listLocalGgufVariants([target("o/bad"), target("o/a")]);
  assert.deepEqual(found.map((r) => r?.repo_id ?? null), [null, "o/a"]);
});

test("a failed request answers null for each model instead of throwing", async () => {
  const { api } = loadApi(() => ({ ok: false, body: {} }));
  assert.deepEqual(await api.listLocalGgufVariants([target("o/a"), target("o/b")]), [null, null]);
});

test("a model asked for while its batch waits on another folder is answered alone", async () => {
  let release: () => void = () => undefined;
  const { api } = loadApi((url, init) =>
    init.body
      ? new Promise<Reply>((resolve) => {
          release = () => resolve(answerAll(url, init));
        })
      : { ok: true, body: listing("o/healthy") },
  );
  const batch = api.listLocalGgufVariants([target("o/stalled"), target("o/healthy")]);
  const picked = await api.listGgufVariants("o/healthy", undefined, {
    localOnly: true,
    includeCacheLocations: true,
  });
  assert.equal(picked.repo_id, "o/healthy");
  release();
  assert.equal((await batch).filter(Boolean).length, 2);
});
