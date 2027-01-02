// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import type { ViteDevServer } from "vite";

import { readSrc } from "./helpers/kit.ts";
import { createSsrServer } from "./helpers/vite-ssr.ts";

let vite: ViteDevServer;

before(async () => {
  vite = await createSsrServer();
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
  assert.match(save.slice(literalAt, save.indexOf("\n      };", literalAt)), /\.\.\.savedConnectionFields\(updated\),/);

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
    getExternalReasoningCapabilities("llama_cpp", id, { id: connection.id, baseUrl });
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
    const refreshed = (chosen: boolean) =>
      reasoningFieldsAfterCatalogRefresh({ reasoningEffort: "low", reasoningEnabled: true }, caps(model), chosen)
        .reasoningEffort;
    assert.equal(refreshed(false), "high", "until a level is picked, the server's own applies");
    assert.equal(refreshed(true), "low", "a picked or restored level is kept");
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

test("a Custom connection offers the levels its server lists for each model", async () => {
  const { refreshProviderModelCatalogs } = await vite.ssrLoadModule(
    "/src/features/chat/sync-external-providers.ts",
  );
  const { ensureServedModelControls } = await vite.ssrLoadModule(
    "/src/features/chat/served-model-catalog.ts",
  );
  const { getExternalReasoningCapabilities } = await vite.ssrLoadModule(
    "/src/features/chat/provider-capabilities.ts",
  );
  const { useExternalProvidersStore: store } = await vite.ssrLoadModule(
    "/src/features/chat/stores/external-providers-store.ts",
  );
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  catalog.setModelsDevCatalog({ fetched_at: Date.now() / 1000, providers: {} });
  const custom = (id: string, style = "reasoning_effort", extra = {}) => ({
    id,
    providerType: "custom",
    baseUrl: "http://127.0.0.1:8083/v1",
    reasoningConfig: { enabled: true, style },
    ...extra,
  });
  const splash = custom("splash");
  const other = custom("other", "reasoning");
  const caps = (model: string, connection: object = splash) =>
    getExternalReasoningCapabilities("custom", model, connection);
  const fixed = caps("muse");
  assert.deepEqual([...fixed.reasoningEffortLevels], ["none", "low", "medium", "high"]);
  let served: object[] = [
    { id: "muse", reasoning: { supported_efforts: ["low", "xhigh"], default_effort: "xhigh" } },
    { id: "always", reasoning: { supported_efforts: ["low", "max"], mandatory: true } },
  ];
  const asked: string[] = [];
  let up = true;
  const before = store.getState();
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    const id = JSON.parse(String(init?.body)).provider_id;
    asked.push(id);
    if (!up) return new Response("{}", { status: 502 });
    return Response.json(id === "splash" ? served : []);
  }) as typeof fetch;
  const open = async (now: number) => {
    ensureServedModelControls("external::splash::muse", now);
    await new Promise((resolve) => setTimeout(resolve, 50));
  };
  try {
    store.setState({ providers: [splash] });
    up = false;
    const start = Date.now();
    await open(start);
    assert.deepEqual(caps("muse"), fixed, "a server that is down keeps the usual levels");
    up = true;
    await open(start + 6_000);
    assert.deepEqual([...caps("muse").reasoningEffortLevels], ["none", "low", "xhigh"]);
    assert.deepEqual([caps("muse").defaultEffort, caps("muse").fallbackEffort], ["xhigh", "xhigh"]);
    assert.deepEqual([...caps("always").reasoningEffortLevels], ["low", "max"]);
    assert.equal(caps("always").reasoningAlwaysOn, true);
    assert.deepEqual(caps("unlisted"), fixed);
    assert.deepEqual(caps("muse", other), fixed, "another connection to the same server keeps its own");
    assert.equal(caps("muse", custom("splash", "thinking")).reasoningStyle, "enable_thinking");

    served = [];
    asked.length = 0;
    await refreshProviderModelCatalogs([
      splash,
      other,
      custom("toggle", "thinking"),
      custom("off", "reasoning_effort", { reasoningConfig: { enabled: false, style: "reasoning_effort" } }),
      custom("responses", "reasoning_effort", { apiType: "responses" }),
    ]);
    assert.deepEqual(asked, ["splash", "other", "toggle"], "only connections with reasoning on are read");
    assert.deepEqual(caps("muse"), fixed, "levels the server no longer lists are dropped");
    await open(start + 30_000);
    assert.equal(asked.length, 3, "an empty answer is still an answer");
    await open(start + 120_000);
    assert.equal(asked.length, 4, "an old answer is read again, since the server may have restarted");
  } finally {
    store.setState(before, true);
    globalThis.fetch = realFetch;
    for (const connection of [splash, other]) {
      catalog.clearProviderModelCatalog(catalog.providerLiveCatalogKey("custom", connection));
    }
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

test("a llama.cpp model still loading when Studio opened gets its thinking controls when the picker opens", async () => {
  const { ensureServedModelControls } = await vite.ssrLoadModule(
    "/src/features/chat/served-model-catalog.ts",
  );
  const { getExternalReasoningCapabilities } = await vite.ssrLoadModule(
    "/src/features/chat/provider-capabilities.ts",
  );
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  const { useExternalProvidersStore: store } = await vite.ssrLoadModule(
    "/src/features/chat/stores/external-providers-store.ts",
  );
  const connection = { id: "late", providerType: "llama_cpp", baseUrl: "http://127.0.0.1:8081/v1" };
  const model = "my-finetune";
  const caps = () =>
    getExternalReasoningCapabilities("llama_cpp", model, connection);
  const before = store.getState();
  const realFetch = globalThis.fetch;
  let asked = 0;
  let loading = true;
  globalThis.fetch = (async () => {
    asked += 1;
    return loading
      ? new Response("{}", { status: 502 })
      : Response.json([{ id: model, reasoning: { supported_efforts: ["low", "high"] } }]);
  }) as typeof fetch;
  const open = async (now: number) => {
    ensureServedModelControls(`external::late::${model}`, now);
    await new Promise((resolve) => setTimeout(resolve, 50));
  };
  try {
    store.setState({ providers: [connection] });
    await open(0);
    assert.deepEqual([asked, caps().supportsReasoning], [1, false]);
    loading = false;
    await open(1_000);
    assert.equal(asked, 1, "a server that just failed is not asked again at once");
    await open(6_000);
    assert.deepEqual([...caps().reasoningEffortLevels], ["none", "low", "high"]);
    await open(60_000);
    assert.equal(asked, 2, "an answered model is not asked about again");
  } finally {
    store.setState(before, true);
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
  const caps = getExternalReasoningCapabilities("llama_cpp", "strata", connection);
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

test("llama.cpp connections sharing a gateway and model keep separate effort levels", async () => {
  const { refreshServedModelCatalog } = await vite.ssrLoadModule(
    "/src/features/chat/served-model-catalog.ts",
  );
  const { getExternalReasoningCapabilities } = await vite.ssrLoadModule(
    "/src/features/chat/provider-capabilities.ts",
  );
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  const first = { id: "first", providerType: "llama_cpp", baseUrl: "http://localhost:8080/v1" };
  const second = { ...first, id: "second" };
  const levels = (connection: typeof first) =>
    getExternalReasoningCapabilities("llama_cpp", "my-tune", connection).reasoningEffortLevels;
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    const effort = JSON.parse(String(init?.body)).provider_id === first.id ? "high" : "low";
    return Response.json([{ id: "my-tune", reasoning: { supported_efforts: [effort] } }]);
  }) as typeof fetch;
  try {
    await refreshServedModelCatalog(first);
    await refreshServedModelCatalog(second);
    assert.deepEqual([...levels(first)], ["none", "high"]);
    assert.deepEqual([...levels(second)], ["none", "low"]);
  } finally {
    globalThis.fetch = realFetch;
    for (const connection of [first, second]) {
      catalog.clearProviderModelCatalog(catalog.providerLiveCatalogKey("llama_cpp", connection));
    }
  }
});

test("a slow vLLM or remote Unsloth holds one request, whoever asks", async () => {
  const { refreshServedModelCatalog } = await vite.ssrLoadModule("/src/features/chat/served-model-catalog.ts");
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  const realFetch = globalThis.fetch;
  let asked = 0;
  let answer = () => {};
  const answered = new Promise<void>((resolve) => (answer = resolve));
  globalThis.fetch = (async () => {
    asked += 1;
    await answered;
    return Response.json([{ id: "m", reasoning: { preserve_thinking_default: true } }]);
  }) as typeof fetch;
  try {
    for (const providerType of ["vllm", "unsloth_studio"]) {
      asked = 0;
      const connection = { id: providerType, providerType, baseUrl: "http://127.0.0.1:8000/v1", updatedAt: 1 };
      const asks = [
        refreshServedModelCatalog(connection, () => false),
        refreshServedModelCatalog(connection),
        refreshServedModelCatalog({ ...connection, updatedAt: 2 }),
      ];
      answer();
      await Promise.all(asks);
      assert.equal(asked, 2, "a saved edit asks for itself");
      assert.equal(catalog.resolveModelCatalogEntry(providerType, "m", connection)?.preserveThinking, true);
      await refreshServedModelCatalog(connection);
      assert.equal(asked, 3);
    }
  } finally {
    globalThis.fetch = realFetch;
  }
});

test("the models.dev list is downloaded only for a provider that bills per token", async () => {
  const { refreshProviderModelCatalogs } = await vite.ssrLoadModule(
    "/src/features/chat/sync-external-providers.ts",
  );
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  const asked: string[] = [];
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    asked.push(String(input));
    return Response.json({ fetched_at: Date.now() / 1000, providers: {} });
  }) as typeof fetch;
  const downloads = async (...providers: [string, string][]) => {
    catalog.setModelsDevCatalog({ fetched_at: 0, providers: {} });
    asked.length = 0;
    await refreshProviderModelCatalogs(
      providers.map(([providerType, baseUrl]) => ({ id: providerType, providerType, baseUrl })),
    );
    return asked.filter((url) => url.includes("/model-catalog")).length;
  };
  const chatgpt: [string, string] = ["openai_codex", "https://chatgpt.com/backend-api"];
  try {
    assert.equal(await downloads(), 0);
    for (const free of [
      chatgpt,
      ["claude_agent", ""],
      ["github_copilot", "https://github.com"],
      ["opencode_go", "https://opencode.ai/inference/go/v1"],
      ["ollama", "https://my-tunnel.example.com/v1"],
      ["custom", "http://192.168.1.20:8000/v1"],
      ["openai", "http://localhost:1234/v1"],
    ] as [string, string][]) {
      assert.equal(await downloads(free), 0, free[0]);
    }
    assert.equal(await downloads(["openai", "https://api.openai.com/v1"]), 1);
    assert.equal(await downloads(chatgpt, ["openrouter", "https://openrouter.ai/api/v1"]), 1);
  } finally {
    globalThis.fetch = realFetch;
    catalog.setModelsDevCatalog({ fetched_at: 0, providers: {} });
  }
});
