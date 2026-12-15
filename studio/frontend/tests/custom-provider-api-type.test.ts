// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-26: verify keyless MLX routing uses the Custom transport.

import assert from "node:assert/strict";
import test, { after } from "node:test";
import { createServer } from "vite";
import { installLocalStorageFake } from "./helpers/kit.ts";

installLocalStorageFake();
Object.assign(window.location, { href: "http://localhost/" });
const vite = await createServer({ server: { middlewareMode: true } });
after(() => vite.close());
test("Responses survives provider requests and cache while legacy cache defaults", async () => {
  const api = await vite.ssrLoadModule("/src/features/chat/api/providers-api.ts");
  const providers = await vite.ssrLoadModule("/src/features/chat/external-providers.ts");
  const bodies: Record<string, unknown>[] = [];
  const previous = globalThis.fetch;
  globalThis.fetch = (async (_url, init) => {
    bodies.push(JSON.parse(String(init?.body))); return Response.json({});
  }) as typeof fetch;
  try {
    await api.createProviderConfig({ providerType: "custom", displayName: "Gateway", apiType: "responses" });
    await api.updateProviderConfig("gateway", { apiType: "responses" });
    await api.testProviderConnection({ providerType: "custom", apiKey: "", apiType: "responses" });
  } finally {
    globalThis.fetch = previous;
  }
  assert.equal(bodies.length, 3);
  assert.ok(bodies.every((body) => body.api_type === "responses"));
  const config = { id: "gateway", providerType: "custom", name: "Gateway",
    baseUrl: "https://gateway.example/v1", models: ["responses-only"], createdAt: 1, updatedAt: 1 };
  providers.saveExternalProviders([{ ...config, apiType: "responses" }]);
  assert.equal(providers.loadExternalProviders()[0].apiType, "responses");
  providers.saveExternalProviders([config]);
  assert.equal(providers.loadExternalProviders()[0].apiType, "chat_completions");
});

test("MLX routes keyless chat through the existing Custom transport", async () => {
  const routing = await vite.ssrLoadModule("/src/features/chat/utils/chat-title.ts");
  const fields = await routing.buildExternalRoutingFields({
    provider: {
      id: "mac-mlx",
      providerType: "mlx",
      name: "MLX",
      baseUrl: "http://localhost:11234/v1",
      models: ["mlx-community/Qwen3-8B-4bit"],
      createdAt: 1,
      updatedAt: 1,
    },
    modelId: "mlx-community/Qwen3-8B-4bit",
    apiKey: "",
  });

  assert.equal(fields.provider_type, "custom");
  assert.equal(fields.external_model, "mlx-community/Qwen3-8B-4bit");
  assert.equal("encrypted_api_key" in fields, false);
});

test("managed Studio registration uses the mesh API and skips empty-key encryption", async () => {
  const api = await vite.ssrLoadModule("/src/features/chat/api/providers-api.ts");
  const calls: {
    url: string;
    body: { display_name: string; models: string[]; encrypted_api_key: string | null };
  }[] = [];
  const previous = globalThis.fetch;
  globalThis.fetch = (async (url, init) => {
    calls.push({ url: String(url), body: JSON.parse(String(init?.body)) });
    return Response.json({ id: "studio-node:node1", provider_id: "node1", health: "healthy" });
  }) as typeof fetch;
  try {
    await api.registerMeshNode({
      displayName: "Remote Studio",
      baseUrl: "http://studio:8888/v1",
      models: ["qwen3"],
      apiKey: "",
    });
  } finally {
    globalThis.fetch = previous;
  }

  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /\/api\/mesh\/nodes\/register$/);
  assert.equal(calls[0].body.display_name, "Remote Studio");
  assert.deepEqual(calls[0].body.models, ["qwen3"]);
  assert.equal(calls[0].body.encrypted_api_key, null);
});

test("managed Studio lifecycle calls the node-scoped route", async () => {
  const api = await vite.ssrLoadModule("/src/features/chat/api/providers-api.ts");
  const calls: { url: string; body: { model: string } }[] = [];
  const previous = globalThis.fetch;
  globalThis.fetch = (async (url, init) => {
    calls.push({ url: String(url), body: JSON.parse(String(init?.body)) });
    return Response.json({ success: true, model: "qwen3" });
  }) as typeof fetch;
  try {
    await api.manageMeshModel("studio-node:node1", "load", "qwen3");
  } finally {
    globalThis.fetch = previous;
  }

  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /\/api\/mesh\/nodes\/studio-node%3Anode1\/models\/load$/);
  assert.deepEqual(calls[0].body, { model: "qwen3" });
});

test("extra header drafts round-trip and reject reserved names", async () => {
  const headers = await vite.ssrLoadModule("/src/features/chat/extra-headers.ts");
  const parsed = headers.parseExtraHeadersDraft(
    "X-LiteLLM-Session-Id: unsloth-{{CHAT_SESSION_ID}}\nX-Title: Unsloth\n",
  );
  assert.equal(parsed["X-LiteLLM-Session-Id"], "unsloth-{{CHAT_SESSION_ID}}");
  assert.equal(
    headers.extraHeadersToDraft(parsed),
    "X-LiteLLM-Session-Id: unsloth-{{CHAT_SESSION_ID}}\nX-Title: Unsloth",
  );
  assert.throws(() => headers.parseExtraHeadersDraft("Authorization: Bearer secret"));
  const json = headers.parseExtraHeadersDraft('{"X-Title":"Studio"}');
  assert.equal(json["X-Title"], "Studio");
  assert.throws(() => headers.parseExtraHeadersDraft('{"Authorization":"nope","X-Title":"ok"}'));
  assert.throws(() => headers.parseExtraHeadersDraft('{"X-Count":1}'));
  const many = Object.fromEntries(Array.from({ length: 17 }, (_, i) => [`X-H${i}`, "v"]));
  assert.throws(() => headers.parseExtraHeadersDraft(JSON.stringify(many)), /At most 16/);
});

test("explicit-key routing sends extra headers; a saved key leaves them on the record", async () => {
  const routing = await vite.ssrLoadModule("/src/features/chat/utils/chat-title.ts");
  const extraHeaders = { "X-Title": "Unsloth" };
  const provider = {
    id: "gateway",
    providerType: "custom",
    name: "Gateway",
    baseUrl: "https://gateway.example/v1",
    models: ["proxy-model"],
    extraHeaders,
    createdAt: 1,
    updatedAt: 1,
  };
  const saved = await routing.buildExternalRoutingFields({
    provider,
    modelId: "proxy-model",
    apiKey: "",
  });
  assert.equal("extra_headers" in saved, false);
  assert.equal("encrypted_api_key" in saved, false);

  const previous = globalThis.fetch;
  globalThis.fetch = (async () =>
    Response.json({
      public_key: `-----BEGIN PUBLIC KEY-----
MIGfMA0GCSqGSIb3DQEBAQUAA4GNADCBiQKBgQC1n8QOqkDXkFEOC62kiqZcBCN3
l/DmD+0BGvjg8h1fFJD2Fla1ibcnmKb9Vok+PmR6jm1JX0yu8JHXPw1om01RwQWe
nehl2VzGfdEdNaRoKhW5oVsnnfmxlWJ/qWuV2rDK8DK/6UK9sC/duMkRWaRGdhyl
l+8/fuJc9JDRVzx7HwIDAQAB
-----END PUBLIC KEY-----`,
    })) as typeof fetch;
  try {
    const explicit = await routing.buildExternalRoutingFields({
      provider,
      modelId: "proxy-model",
      apiKey: "sk-browser-held",
    });
    assert.deepEqual(explicit.extra_headers, extraHeaders);
    assert.equal(typeof explicit.encrypted_api_key, "string");
  } finally {
    globalThis.fetch = previous;
  }
});
