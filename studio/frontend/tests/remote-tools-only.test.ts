// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";
import { createServer } from "vite";
import type { ExternalProviderConfig } from "../src/features/chat/external-providers.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

installLocalStorageFake();
Object.assign(window.location, { href: "http://localhost/" });
// sonner injects its stylesheet at import.
Object.assign(document, {
  head: { appendChild() {} },
  createElement: () => ({ appendChild() {} }),
  createTextNode: () => ({}),
});
const vite = await createServer({
  appType: "custom",
  logLevel: "silent",
  optimizeDeps: { noDiscovery: true },
  server: { middlewareMode: true, watch: null },
});
after(() => vite.close());
const providers = await vite.ssrLoadModule(
  "/src/features/chat/external-providers.ts",
);
const api = await vite.ssrLoadModule("/src/features/chat/api/providers-api.ts");
const sync = await vite.ssrLoadModule(
  "/src/features/chat/sync-external-providers.ts",
);

const connection: ExternalProviderConfig = {
  id: "gpu-box",
  providerType: "unsloth_studio",
  backendProviderType: "unsloth_studio",
  name: "GPU box",
  baseUrl: "http://192.168.1.20:8888/v1",
  models: ["m"],
  createdAt: 1,
  updatedAt: 1,
};

async function withFetch(fake: typeof fetch, run: () => Promise<void>) {
  const original = globalThis.fetch;
  globalThis.fetch = fake;
  try {
    await run();
  } finally {
    globalThis.fetch = original;
  }
}

test("the switch maps to remote_tools_only on create and update, and only when set", async () => {
  const bodies: Record<string, unknown>[] = [];
  await withFetch(
    (async (_url, init) => {
      bodies.push(JSON.parse(String(init?.body)));
      return Response.json({});
    }) as typeof fetch,
    async () => {
      const base = { providerType: "unsloth_studio", displayName: "GPU box" };
      await api.createProviderConfig({ ...base, remoteToolsOnly: true });
      await api.createProviderConfig(base);
      await api.updateProviderConfig("gpu-box", { remoteToolsOnly: false });
      await api.updateProviderConfig("gpu-box", { displayName: "Renamed" });
    },
  );
  assert.deepEqual(
    bodies.map((body) => body.remote_tools_only),
    [true, undefined, false, undefined],
  );
  assert.equal("remote_tools_only" in bodies[3], false);
});

test("only a Remote Unsloth connection keeps the setting", () => {
  providers.saveExternalProviders([
    { ...connection, remoteToolsOnly: true },
    { ...connection, id: "b" },
    { ...connection, id: "c", providerType: "vllm", remoteToolsOnly: true },
  ]);
  assert.deepEqual(
    providers
      .loadExternalProviders()
      .map((p: ExternalProviderConfig) => p.remoteToolsOnly),
    [true, false, undefined],
  );
});

test("server sync takes the server's setting over the local copy", async () => {
  await withFetch(
    (async (url) => {
      const path = String(url);
      if (path.includes("/registry")) return Response.json([]);
      if (path.endsWith("/api/providers/"))
        return Response.json(
          ["a", "b"].map((id, index) => ({
            id,
            provider_type: "unsloth_studio",
            display_name: "GPU box",
            base_url: connection.baseUrl,
            is_enabled: true,
            models: ["m"],
            available_models: ["m"],
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
            remote_tools_only: index === 1,
          })),
        );
      return Response.json({ fetched_at: 1, providers: {} });
    }) as typeof fetch,
    async () => {
      const synced = await sync.syncExternalProvidersFromBackend([
        { ...connection, id: "a", remoteToolsOnly: true },
        { ...connection, id: "b" },
      ]);
      assert.deepEqual(
        synced.map((p: ExternalProviderConfig) => p.remoteToolsOnly),
        [false, true],
      );
    },
  );
});

test("the form stops saying tools may run on this machine once the switch is on", () => {
  const dialog = readSrc("features/chat/chat-providers-dialog.tsx");
  assert.match(
    dialog,
    /remoteToolsOnly\s*\?\s*null\s*:\s*"Search, Tools and MCP run on the remote Unsloth when it allows them, otherwise on this machine\."/,
  );
});
