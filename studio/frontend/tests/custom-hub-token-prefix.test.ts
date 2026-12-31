// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A self-hosted Hub may issue tokens without the hf_ prefix: they reach it, and only it. */

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./bundler-resolver.mjs", import.meta.url);

const { DEFAULT_DATASETS_SERVER, DEFAULT_HF_ENDPOINT, resetHfEndpoints, setHfEndpoints } =
  await import("../src/lib/hf-endpoint.ts");
const { hubFetch, resetHubRateLimits } = await import("../src/lib/hub-fetch.ts");
const { listDatasets, listFiles, listModels, modelInfo } = await import(
  "../src/lib/hf-hub-client.ts"
);
const { hfTokenError } = await import("../src/lib/hf-token-shape.ts");
const { hfApiToken } = await import("../src/features/hub/stores/hf-token-store.ts");

const TOKEN = "hgr_0123456789abcdef";
const HF_TOKEN = `hf_${"a".repeat(34)}`;
const MIRROR = "https://hangar.example.com";
const RELAY = "http://127.0.0.1:8888/api/hub/proxy/0123456789ab";

type Sent = { url: string; authorization: string | null; relayed: string | null };
let sent: Sent[] = [];
const realFetch = globalThis.fetch;

test.beforeEach(() => {
  resetHfEndpoints();
  resetHubRateLimits();
  sent = [];
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = input instanceof Request ? input.url : String(input);
    const headers = new Headers(init?.headers);
    sent.push({
      url,
      authorization: headers.get("Authorization"),
      relayed: headers.get("X-HF-Authorization"),
    });
    const model = { _id: "1", id: "team/model", private: true, gated: false, downloads: 0, likes: 0, lastModified: "2026-01-01" };
    const single = new URL(url).pathname.endsWith("/api/models/team/model");
    return Response.json(single ? model : url.includes("/tree/") ? [] : [model], {
      headers: { "X-Hub-Upstream": "1" },
    });
  }) as typeof fetch;
});
test.after(() => {
  globalThis.fetch = realFetch;
});

async function drain(rows: AsyncIterable<unknown>): Promise<void> {
  for await (const row of rows) assert.ok(row);
}

test("a token without hf_ is usable only on a custom endpoint", () => {
  assert.equal(hfApiToken(TOKEN), undefined);
  setHfEndpoints(MIRROR);
  assert.equal(hfApiToken(TOKEN), TOKEN);
  assert.equal(hfApiToken("  "), undefined);
  setHfEndpoints(RELAY, null, "modelscope");
  assert.equal(hfApiToken(TOKEN), undefined);
  assert.equal(hfApiToken(HF_TOKEN), HF_TOKEN);
});

test("the token field accepts any clean token on a custom endpoint only", () => {
  assert.match(hfTokenError(TOKEN, false) ?? "", /must start with hf_/);
  assert.equal(hfTokenError(HF_TOKEN, false), null);
  assert.equal(hfTokenError(TOKEN, true), null);
  setHfEndpoints(MIRROR);
  for (const pasted of [`\u201c${TOKEN}\u201d`, `${TOKEN}\n${TOKEN}`, "two words"]) {
    assert.ok(hfTokenError(pasted, true));
    assert.equal(hfApiToken(pasted), undefined);
  }
});

test("every SDK listing sends the custom token to the custom endpoint", async () => {
  setHfEndpoints(MIRROR);
  const common = { hubUrl: MIRROR, fetch: hubFetch };
  await drain(listModels({ ...common, credentials: { accessToken: TOKEN } }));
  await drain(listDatasets({ ...common, credentials: { accessToken: TOKEN } }));
  await modelInfo({ ...common, name: "team/model", accessToken: TOKEN });
  await drain(listFiles({ ...common, repo: { type: "model", name: "team/model" }, accessToken: TOKEN }));
  assert.equal(sent.length, 4);
  for (const { url, authorization } of sent) {
    assert.ok(url.startsWith(MIRROR));
    assert.equal(authorization, `Bearer ${TOKEN}`);
  }
});

test("the relay receives the custom token in its own header", async () => {
  setHfEndpoints(RELAY, null, "huggingface", { endpoint: true });
  await drain(listModels({ hubUrl: RELAY, fetch: hubFetch, credentials: { accessToken: TOKEN } }));
  assert.deepEqual(
    sent.map((s) => s.relayed),
    [`Bearer ${TOKEN}`],
  );
});

test("a custom token never reaches huggingface.co, an hf_ token still does", async () => {
  setHfEndpoints(MIRROR);
  const urls = [`${DEFAULT_DATASETS_SERVER}/splits?dataset=a/b`, `${DEFAULT_HF_ENDPOINT}/api/models`];
  for (const token of [TOKEN, HF_TOKEN]) {
    for (const url of urls) {
      await hubFetch(url, { headers: { Authorization: `Bearer ${token}` } });
    }
  }
  assert.deepEqual(
    sent.map((s) => s.authorization),
    [null, null, `Bearer ${HF_TOKEN}`, `Bearer ${HF_TOKEN}`],
  );
});
