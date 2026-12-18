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

test("a successful empty refresh replaces stale Custom capabilities", async () => {
  const { refreshProviderModelCatalogs } = await vite.ssrLoadModule(
    "/src/features/chat/sync-external-providers.ts",
  );
  const catalog = await vite.ssrLoadModule("/src/features/chat/model-catalog.ts");
  const custom = {
    id: "custom-gateway",
    providerType: "custom",
    baseUrl: "https://gateway.example/v1",
  };
  const catalogKey = catalog.providerLiveCatalogKey("custom", custom);
  // A previous fetch published an xhigh ladder; it is now past the 24h TTL.
  catalog.setProviderModelCatalog(
    catalogKey,
    [{ id: "acme/model", reasoning: { supported_efforts: ["low", "xhigh"], default_effort: "xhigh" } }],
    Date.now() - 25 * 60 * 60 * 1000,
  );
  assert.deepEqual(
    catalog.resolveModelCatalogEntry("custom", "acme/model", custom)?.efforts,
    ["low", "xhigh"],
  );
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (_input: RequestInfo | URL, _init?: RequestInit) =>
    Response.json([])) as typeof fetch;
  try {
    await refreshProviderModelCatalogs([custom]);
  } finally {
    globalThis.fetch = realFetch;
  }
  // The gateway published nothing this time: the stale ladder must not survive.
  assert.equal(catalog.resolveModelCatalogEntry("custom", "acme/model", custom), null);
  assert.ok(catalog.providerModelCatalogFetchedAt(catalogKey) != null);
  catalog.clearProviderModelCatalog(catalogKey);
});

test("an empty shared OpenRouter result does not block other connections", async () => {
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
    // First connection sees only an unlisted alias: empty. Second has capabilities.
    return providerId === "alias-only"
      ? Response.json([])
      : Response.json([{ id: "acme/fresh", reasoning: { supported_efforts: ["low", "high"] } }]);
  }) as typeof fetch;
  try {
    await refreshProviderModelCatalogs([
      { id: "alias-only", providerType: "openrouter", baseUrl: "https://openrouter.ai/api/v1" },
      { id: "working-key", providerType: "openrouter", baseUrl: "https://openrouter.ai/api/v1" },
    ]);
  } finally {
    globalThis.fetch = realFetch;
  }
  // The empty first result must not mark the shared catalog fresh and skip the second.
  assert.deepEqual(asked, ["alias-only", "working-key"]);
  assert.deepEqual(catalog.resolveModelCatalogEntry("openrouter", "acme/fresh")?.efforts, ["low", "high"]);
  catalog.clearProviderModelCatalog("openrouter");
});
