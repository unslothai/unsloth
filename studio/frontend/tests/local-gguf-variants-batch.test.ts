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
    invalidateGgufVariantsCache: (id?: string) => void;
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

test("a batch always reads the disk, and single listings share its answers", async () => {
  let quant = "Q4_K_M";
  const { api, requests } = loadApi((_url, init) => ({
    ok: true,
    body: {
      results: sentIds(init).map((id) => ({
        repo_id: id,
        variants: [{ quant, downloaded: true }],
      })),
    },
  }));
  const single = async () =>
    (
      await api.listGgufVariants("o/a", undefined, {
        localOnly: true,
        includeCacheLocations: true,
      })
    ).variants[0].quant;
  await api.listLocalGgufVariants([target("o/a")]);
  assert.equal(await single(), "Q4_K_M");
  quant = "Q8_0";
  const again = await api.listLocalGgufVariants([target("o/a")]);
  assert.equal(again[0]?.variants[0].quant, "Q8_0");
  assert.equal(await single(), "Q8_0");
  assert.equal(requests.length, 2);
});

test("a library larger than the shared cache still takes one request per batch", async () => {
  const { api, requests } = loadApi(answerAll);
  const targets = Array.from({ length: 93 }, (_, i) => target(`o/${i}`));
  const found = await api.listLocalGgufVariants(targets);
  assert.equal(found.filter(Boolean).length, 93);
  assert.equal(requests.length, 1);
});

test("one failed model is null, and only that one is not shared", async () => {
  const { api, requests } = loadApi((_url, init) =>
    init.body
      ? {
          ok: true,
          body: { results: sentIds(init).map((id) => (id === "o/bad" ? null : listing(id))) },
        }
      : { ok: true, body: listing("o/bad") },
  );
  const found = await api.listLocalGgufVariants([target("o/bad"), target("o/a")]);
  assert.deepEqual(found.map((r) => r?.repo_id ?? null), [null, "o/a"]);
  const options = { localOnly: true, includeCacheLocations: true };
  await api.listGgufVariants("o/a", undefined, options);
  assert.equal(requests.length, 1);
  assert.equal((await api.listGgufVariants("o/bad", undefined, options)).repo_id, "o/bad");
  assert.equal(requests.length, 2);
});

test("a failed request answers null for each model instead of throwing", async () => {
  const { api } = loadApi(() => ({ ok: false, body: {} }));
  assert.deepEqual(await api.listLocalGgufVariants([target("o/a"), target("o/b")]), [null, null]);
});

test("a model asked for while its batch waits on another folder is answered alone", async () => {
  let answer: (reply: Reply) => void = () => undefined;
  const { api, requests } = loadApi((_url, init) =>
    init.body
      ? new Promise<Reply>((resolve) => {
          answer = resolve;
        })
      : { ok: true, body: listing("o/healthy") },
  );
  const options = { localOnly: true, includeCacheLocations: true };
  const batch = api.listLocalGgufVariants([target("o/stalled"), target("o/healthy")]);
  const picked = await api.listGgufVariants("o/healthy", undefined, options);
  assert.equal(picked.repo_id, "o/healthy");
  answer({ ok: true, body: { results: [null, null] } });
  assert.deepEqual(await batch, [null, null]);
  // The batch's missing answer does not undo the one already in.
  await api.listGgufVariants("o/healthy", undefined, options);
  assert.equal(requests.length, 2);
});

test("an invalidated listing is dropped before it reaches the picker", async () => {
  let answer: () => void = () => undefined;
  const { api, requests } = loadApi((url, init) =>
    init.body
      ? new Promise<Reply>((resolve) => {
          answer = () => resolve(answerAll(url, init));
        })
      : { ok: true, body: listing("o/a") },
  );
  const batch = api.listLocalGgufVariants([target("o/a")]);
  api.invalidateGgufVariantsCache("o/a");
  answer();
  assert.deepEqual(await batch, [null]);
  await api.listGgufVariants("o/a", undefined, { localOnly: true, includeCacheLocations: true });
  assert.equal(requests.length, 2);
});

for (const newer of ["batch", "single"] as const) {
  test(`a delayed batch cannot replace a newer ${newer} listing`, async () => {
    const id = "org/Model-GGUF";
    const fresh = listing(id);
    fresh.variants[0].quant = "Q8_0";
    let release!: (reply: Reply) => void;
    const pending = new Promise<Reply>((resolve) => {
      release = resolve;
    });
    const { api } = loadApi((_url, init) => {
      if (!init.body) return { ok: true, body: fresh };
      if (sentIds(init).length > 1) return pending;
      return { ok: true, body: { results: [fresh] } };
    });
    const single = () =>
      api.listGgufVariants(id, undefined, {
        localOnly: true,
        includeCacheLocations: true,
      });
    // The first scan finished reading Q4, but another folder delayed its response.
    const older = api.listLocalGgufVariants([target(id), target("org/slow")]);
    const current = newer === "batch"
      ? (await api.listLocalGgufVariants([target(id)]))[0]
      : await single();
    assert.equal(current?.variants[0].quant, "Q8_0");
    const slow = listing("org/slow");
    release({ ok: true, body: { results: [listing(id), slow] } });
    // The picker displays the batch result directly, then retries missing entries.
    assert.deepEqual(await older, [null, slow]);
    assert.equal((await single()).variants[0].quant, "Q8_0");
  });
}

test("a delayed batch stays replaced after the newer answer leaves the cache", async () => {
  let release: () => void = () => undefined;
  const { api, requests } = loadApi((url, init) => {
    if (!init.body) return { ok: true, body: listing("o/a") };
    return sentIds(init).includes("o/slow")
      ? new Promise<Reply>((resolve) => {
          release = () => resolve(answerAll(url, init));
        })
      : answerAll(url, init);
  });
  const older = api.listLocalGgufVariants([target("o/a"), target("o/slow")]);
  await api.listLocalGgufVariants([target("o/a")]);
  // The shared cache holds 64 models: a larger library pushes the newer answer out.
  await api.listLocalGgufVariants(Array.from({ length: 70 }, (_, i) => target(`o/${i}`)));
  release();
  assert.equal((await older)[0], null);
  const before = requests.length;
  await api.listGgufVariants("o/a", undefined, { localOnly: true, includeCacheLocations: true });
  assert.equal(requests.length, before + 1);
});
