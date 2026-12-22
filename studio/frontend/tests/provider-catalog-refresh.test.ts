// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createServer, type ViteDevServer } from "vite";

import { readSrc } from "./helpers/kit.ts";

let vite: ViteDevServer;

before(async () => {
  vite = await createServer({ appType: "custom", server: { middlewareMode: true } });
});

after(async () => {
  await vite.close();
});

test("a failing OpenRouter connection leaves the catalog for the next connection to refresh", async () => {
  const { refreshProviderModelCatalogs } = await vite.ssrLoadModule(
    "/src/features/chat/sync-external-providers.ts",
  );
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  catalog.setModelsDevCatalog({ fetched_at: Date.now() / 1000, providers: {} });
  const asked: string[] = [];
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    const { provider_id: providerId } = JSON.parse(String(init?.body));
    asked.push(providerId);
    return providerId === "expired-key"
      ? Response.json({ detail: "Invalid API key" }, { status: 502 })
      : Response.json([{ id: "acme/fresh", reasoning: { supported_efforts: ["low", "high"] } }]);
  }) as typeof fetch;
  try {
    await refreshProviderModelCatalogs([
      { id: "expired-key", providerType: "openrouter" },
      { id: "working-key", providerType: "openrouter" },
      { id: "second-working-key", providerType: "openrouter" },
    ]);
  } finally {
    globalThis.fetch = realFetch;
  }
  assert.deepEqual(asked, ["expired-key", "working-key"]);
  assert.deepEqual(catalog.resolveModelCatalogEntry("openrouter", "acme/fresh")?.efforts, ["low", "high"]);
  catalog.clearProviderModelCatalog("openrouter");
});

test("replay reads the selected gateway's catalog without changing the public catalog", async () => {
  const { refreshProviderModelCatalogs } = await vite.ssrLoadModule(
    "/src/features/chat/sync-external-providers.ts",
  );
  const { providerModelTakesMcpImages } = await vite.ssrLoadModule("/src/features/chat/external-providers.ts");
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  catalog.setModelsDevCatalog({ fetched_at: Date.now() / 1000, providers: {} });
  const gateway = { id: "gateway", providerType: "openrouter", baseUrl: "https://gateway.example/api/v1" };
  const other = { ...gateway, id: "other" };
  const official = { ...gateway, id: "official", baseUrl: "https://openrouter.ai/api/v1/" };
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (_input, init) => {
    const { provider_id } = JSON.parse(String(init?.body));
    return Response.json([
      { id: "acme/fresh", input_modalities: provider_id === gateway.id ? ["image"] : ["text"] },
      { id: "acme/public", input_modalities: provider_id === official.id ? ["image"] : ["text"] },
    ]);
  };
  try {
    await refreshProviderModelCatalogs([official, gateway, other]);
    assert.equal(providerModelTakesMcpImages("openrouter", "acme/fresh", gateway), true);
    assert.equal(providerModelTakesMcpImages("openrouter", "acme/fresh", other), false);
    assert.equal(providerModelTakesMcpImages("openrouter", "acme/fresh", official), false);
    assert.equal(providerModelTakesMcpImages("openrouter", "acme/public", official), true);
    assert.equal(providerModelTakesMcpImages("openrouter", "acme/public", gateway), false);
    const edited = { ...gateway, baseUrl: "https://another.example/v1" };
    assert.equal(providerModelTakesMcpImages("openrouter", "acme/fresh", edited), false);
    assert.equal(providerModelTakesMcpImages("openrouter", "acme/public", edited), false);
  } finally {
    globalThis.fetch = realFetch;
    for (const connection of [gateway, other, official]) {
      catalog.clearProviderModelCatalog(catalog.providerLiveCatalogKey("openrouter", connection));
    }
  }
});

test("editing a connection refreshes the catalog with the saved base URL, not the one it replaced", async () => {
  const dialog = readSrc("features/chat/chat-providers-dialog.tsx");
  const saveAt = dialog.indexOf("async function saveProviderEdits()");
  const save = dialog.slice(saveAt, dialog.indexOf("\n  async function ", saveAt + 1));
  const refreshed = save.match(/refreshProviderModelCatalogs\(\[(\w+)\]\)/)?.[1];
  assert.ok(saveAt > 0 && refreshed, "the edit save path no longer refreshes the catalog");
  const literalAt = save.indexOf(`const ${refreshed}: ExternalProviderConfig = {`);
  assert.ok(literalAt > 0, `${refreshed} is not the edited connection`);
  assert.match(save.slice(literalAt, save.indexOf("\n      };", literalAt)), /baseUrl: updated\.base_url/);

  const { refreshProviderModelCatalogs } = await vite.ssrLoadModule(
    "/src/features/chat/sync-external-providers.ts",
  );
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  const asked: string[] = [];
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    asked.push(JSON.parse(String(init?.body)).provider_id);
    return Response.json([{ id: "acme/fresh", reasoning: { supported_efforts: ["low", "high"] } }]);
  }) as typeof fetch;
  try {
    await refreshProviderModelCatalogs([
      { id: "edited", providerType: "openrouter", baseUrl: "https://openrouter.ai/api/v1" },
    ]);
    assert.deepEqual(asked, ["edited"]);
  } finally {
    globalThis.fetch = realFetch;
    catalog.clearProviderModelCatalog("openrouter");
  }
});

test("a llama.cpp model the catalog cannot name takes the thinking controls its server reports", async () => {
  const { refreshProviderModelCatalogs } = await vite.ssrLoadModule(
    "/src/features/chat/sync-external-providers.ts",
  );
  const {
    getExternalReasoningCapabilities,
    reasoningFieldsAfterCatalogRefresh,
    resolveExternalReasoningEffort,
  } = await vite.ssrLoadModule("/src/features/chat/provider-capabilities.ts");
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  catalog.setModelsDevCatalog({ fetched_at: Date.now() / 1000, providers: {} });
  const connection = { id: "local", providerType: "llama_cpp", baseUrl: "http://127.0.0.1:8080/v1" };
  const model = "qwen4-35b-a3b-uncensored-iq4_xs-3060";
  const caps = (id: string, baseUrl = connection.baseUrl) =>
    getExternalReasoningCapabilities("llama_cpp", id, { baseUrl });
  const named = caps("Qwen3-0.6B-Q4_K_M.gguf");
  let served: object[] = [
    { id: model, reasoning: { supported_efforts: ["low", "high", "xhigh"], default_effort: "high" } },
    { id: "Qwen3-0.6B-Q4_K_M.gguf", reasoning: null },
  ];
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async () => Response.json(served)) as typeof fetch;
  try {
    assert.equal(caps(model).supportsReasoning, false);
    await refreshProviderModelCatalogs([connection]);
    assert.deepEqual([...caps(model).reasoningEffortLevels], ["none", "low", "high", "xhigh"]);
    assert.equal(caps(model).defaultEffort, "high");
    const stored = (reasoningEffort: string) => [
      reasoningFieldsAfterCatalogRefresh({ reasoningEffort, reasoningEnabled: true }, caps(model))
        .reasoningEffort,
      resolveExternalReasoningEffort({
        caps: caps(model),
        providerType: "llama_cpp",
        current: reasoningEffort,
        restore: true,
      }),
    ];
    assert.deepEqual(stored("medium"), ["high", "high"], "a level it lacks keeps the server's own");
    assert.deepEqual(stored("low"), ["low", "low"], "a level it offers is kept");
    const refreshedFrom = (supportsReasoning: boolean) =>
      reasoningFieldsAfterCatalogRefresh(
        { reasoningEffort: "low", reasoningEnabled: true, supportsReasoning },
        caps(model),
      ).reasoningEffort;
    assert.equal(refreshedFrom(false), "high", "a control that just appeared starts at the default");
    assert.equal(refreshedFrom(true), "low", "a later refresh keeps the chosen level");
    assert.deepEqual(caps("Qwen3-0.6B-Q4_K_M.gguf"), named);
    assert.equal(caps(model, "http://127.0.0.1:9090/v1").supportsReasoning, false);

    served = [{ id: "other-finetune", reasoning: { supported_efforts: null } }];
    await refreshProviderModelCatalogs([connection]);
    assert.equal(caps("other-finetune").reasoningStyle, "enable_thinking");
    assert.equal(caps("other-finetune").supportsReasoningOff, true);
    assert.equal(caps(model).supportsReasoning, true);

    served = [{ id: "off-by-default", reasoning: { supported_efforts: ["high"], default_effort: "none" } }];
    await refreshProviderModelCatalogs([connection]);
    assert.deepEqual([...caps("off-by-default").reasoningEffortLevels], ["none", "high"]);
    assert.equal(caps("off-by-default").defaultEffort, "none");

    served = [{ id: model, reasoning: null }];
    await refreshProviderModelCatalogs([connection]);
    assert.equal(caps(model).supportsReasoning, false);
  } finally {
    globalThis.fetch = realFetch;
    catalog.clearProviderModelCatalog(catalog.providerLiveCatalogKey("llama_cpp", connection));
  }
});

test("an unreachable llama.cpp server does not hold up the other connections", async () => {
  const { refreshProviderModelCatalogs } = await vite.ssrLoadModule(
    "/src/features/chat/sync-external-providers.ts",
  );
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  catalog.setModelsDevCatalog({ fetched_at: Date.now() / 1000, providers: {} });
  catalog.clearProviderModelCatalog("openrouter");
  let giveUp = () => {};
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    if (JSON.parse(String(init?.body)).provider_type === "openrouter") {
      return Response.json([{ id: "acme/fresh", reasoning: { supported_efforts: ["high"] } }]);
    }
    await new Promise<void>((resolve) => {
      giveUp = resolve;
    });
    return new Response("{}", { status: 502 });
  }) as typeof fetch;
  try {
    const refreshed = refreshProviderModelCatalogs([
      { id: "down", providerType: "llama_cpp", baseUrl: "http://10.255.255.1:8080/v1" },
      { id: "or", providerType: "openrouter", baseUrl: "https://openrouter.ai/api/v1" },
    ]);
    for (let i = 0; i < 50 && catalog.providerModelCatalogFetchedAt("openrouter") == null; i++) {
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    assert.notEqual(catalog.providerModelCatalogFetchedAt("openrouter"), null);
    giveUp();
    await refreshed;
  } finally {
    giveUp();
    globalThis.fetch = realFetch;
    catalog.clearProviderModelCatalog("openrouter");
  }
});

test("picking a llama.cpp model whose server came up after Studio opened reads its thinking controls", async () => {
  const { ensureServedWindow } = await vite.ssrLoadModule(
    "/src/features/chat/served-window-refresh.ts",
  );
  const { getExternalReasoningCapabilities } = await vite.ssrLoadModule(
    "/src/features/chat/provider-capabilities.ts",
  );
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  const connection = { id: "late", providerType: "llama_cpp", baseUrl: "http://127.0.0.1:8081/v1" };
  const model = "my-finetune";
  const caps = () =>
    getExternalReasoningCapabilities("llama_cpp", model, { baseUrl: connection.baseUrl });
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL) =>
    Response.json([
      String(input).includes("model-capabilities")
        ? { id: model, reasoning: { supported_efforts: ["low", "high"] } }
        : { id: model, context_length: 4096 },
    ])) as typeof fetch;
  try {
    assert.equal(caps().supportsReasoning, false);
    ensureServedWindow(connection);
    for (let i = 0; i < 50 && !caps().supportsReasoning; i++) {
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    assert.deepEqual([...caps().reasoningEffortLevels], ["none", "low", "high"]);
  } finally {
    globalThis.fetch = realFetch;
    catalog.clearProviderModelCatalog(catalog.providerLiveCatalogKey("llama_cpp", connection));
  }
});

test("a renamed llama.cpp model keeps its server's level in new chats until the user picks one", async () => {
  const { getExternalReasoningCapabilities, reasoningFieldsAfterCatalogRefresh, resolveExternalReasoningEffort } =
    await vite.ssrLoadModule("/src/features/chat/provider-capabilities.ts");
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  const { useChatRuntimeStore: store } = await vite.ssrLoadModule(
    "/src/features/chat/stores/chat-runtime-store.ts",
  );
  const connection = { id: "strata", providerType: "llama_cpp", baseUrl: "http://127.0.0.1:8082/v1" };
  const key = catalog.providerLiveCatalogKey("llama_cpp", connection);
  catalog.setProviderModelCatalog(key, [
    { id: "strata", reasoning: { supported_efforts: ["low", "medium", "xhigh"], default_effort: "xhigh" } },
  ]);
  const caps = getExternalReasoningCapabilities("llama_cpp", "strata", { baseUrl: connection.baseUrl });
  const reopened = (chosen: boolean) =>
    resolveExternalReasoningEffort({
      caps,
      providerType: "llama_cpp",
      current: "medium",
      restore: true,
      chosen,
    });
  const before = store.getState();
  try {
    assert.equal(reopened(false), "xhigh");
    assert.equal(reopened(true), "medium", "a picked level is kept");
    store.setState({ params: { ...before.params, checkpoint: "external::strata::strata" } });
    store.setState(reasoningFieldsAfterCatalogRefresh(store.getState(), caps));
    store.getState().applyThreadScopedSettings("chat-1", { reasoningEffort: "low" });
    assert.equal(store.getState().reasoningEffort, "low");
    store.getState().applyThreadScopedSettings(null, null);
    assert.equal(store.getState().reasoningEffort, "xhigh");
  } finally {
    store.setState(before, true);
    catalog.clearProviderModelCatalog(key);
  }
});
