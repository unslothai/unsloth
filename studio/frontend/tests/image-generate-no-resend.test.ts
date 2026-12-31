// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as paddedReply from "../src/lib/padded-reply.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type AuthApi = { authFetch: (...args: unknown[]) => Promise<Response> };
type ImagesApi = {
  generateDiffusionImage: (body: unknown) => Promise<unknown>;
  GenerateResponseLostError: new (message: string) => Error;
};

function loadApis(): ImagesApi {
  const auth = loadWithStubs<AuthApi>(
    new URL("../src/features/auth/api.ts", import.meta.url),
    {
      "@/lib/api-base": {
        apiUrl: (path: string) => path,
        getApiPort: () => 1,
        isTauri: true,
      },
      "@/lib/account-transition": { accountTransitionPending: () => false },
      "./session": {
        clearAuthTokens: () => {},
        getAuthToken: () => "access-token",
        getRefreshToken: () => null,
        mustChangePassword: () => false,
        setMustChangePassword: () => {},
        storeAuthTokens: () => {},
      },
      "@tauri-apps/api/core": { invoke: async () => false },
    },
  );
  return loadWithStubs<ImagesApi>(
    new URL("../src/features/images/api.ts", import.meta.url),
    {
      "@/lib/model-lifecycle-events": { withBackgroundLoadNotice: (f: unknown) => f },
      "@/features/settings/api/vram-budget": {
        dropVramBudgetRetry: () => {},
        loadVramBudgetSettings: async () => null,
        settleVramBudgetSave: () => null,
        setVramBudgetLocked: () => {},
      },
      "@/features/auth": { authFetch: auth.authFetch },
      "@/lib/download-folder": { requestPlan: () => assert.fail("no plan here") },
      "@/lib/format-fastapi-error": { readFastApiError: async () => "" },
      "@/lib/multi-model-refusal": { parseLoadJson: async () => ({}) },
      "@/lib/padded-reply": paddedReply,
      "@/lib/unified-memory-load-refusal": { withAllowOversizedLoad: (body: unknown) => body },
    },
    { relativePassthrough: true },
  );
}

test("a dropped generate reply is surfaced as lost, not re-sent", async () => {
  const api = loadApis();
  const originalFetch = globalThis.fetch;
  let posts = 0;
  globalThis.fetch = (async () => {
    posts += 1;
    throw new TypeError("Load failed");
  }) as typeof fetch;
  try {
    await assert.rejects(
      api.generateDiffusionImage({ prompt: "x" }),
      (err: Error) => err instanceof api.GenerateResponseLostError,
    );
    assert.equal(posts, 1);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

async function withFetch(fetchStub: typeof fetch, run: (api: ImagesApi) => Promise<void>): Promise<void> {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = fetchStub;
  try {
    await run(loadApis());
  } finally {
    globalThis.fetch = originalFetch;
  }
}

test("the generate POST asks for an early, padded reply and reads it like a plain one", async () => {
  let asked: string | null = null;
  await withFetch(
    (async (_input: unknown, init?: RequestInit) => {
      asked = new Headers(init?.headers).get("X-Unsloth-Padded-Reply");
      return new Response('   {"images":[{"id":"img0"}]}');
    }) as typeof fetch,
    async (api) => {
      assert.deepEqual(await api.generateDiffusionImage({ prompt: "x" }), { images: [{ id: "img0" }] });
      assert.equal(asked, "1");
    },
  );
});

test("a refusal that arrives after the reply started is still the memory refusal", async () => {
  const body = {
    _deferred_error: { status_code: 400, detail: "needs 34 GB", headers: { "x-unsloth-refusal": "memory-estimate" } },
  };
  await withFetch(
    (async () => new Response(`  ${JSON.stringify(body)}`)) as typeof fetch,
    (api) =>
      assert.rejects(api.generateDiffusionImage({ prompt: "x" }), (err: Error) => err.name === "MemoryEstimateRefusalError"),
  );
});

test("a padded reply that is cut off counts as lost, so the page waits for the image", async () => {
  const cut = new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode("  "));
      controller.error(new TypeError("network error"));
    },
  });
  for (const body of [cut, "   "]) {
    await withFetch(
      (async () => new Response(body)) as typeof fetch,
      (api) =>
        assert.rejects(
          api.generateDiffusionImage({ prompt: "x" }),
          (err: Error) => err instanceof api.GenerateResponseLostError,
        ),
    );
  }
});
