// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";
import { createServer } from "vite";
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
const load = (path: string) => vite.ssrLoadModule(`/src/features/chat/${path}`);
const api = await load("api/providers-api.ts");
const providers = await load("external-providers.ts");
const sync = await load("sync-external-providers.ts");

const connection = (id: string, remoteToolsOnly: boolean, providerType = "unsloth_studio") => ({
  id,
  providerType,
  name: "GPU box",
  baseUrl: "http://192.168.1.20:8888/v1",
  models: ["m"],
  createdAt: 1,
  updatedAt: 1,
  remoteToolsOnly,
});

test("the setting is sent only when given, and only a Remote Unsloth keeps it", async (t) => {
  const sent: unknown[] = [];
  t.mock.method(globalThis, "fetch", async (_url: string, init: RequestInit) => {
    sent.push(JSON.parse(String(init.body)).remote_tools_only);
    return Response.json({});
  });
  const base = { providerType: "unsloth_studio", displayName: "GPU box" };
  await api.createProviderConfig({ ...base, remoteToolsOnly: true });
  await api.updateProviderConfig("a", { remoteToolsOnly: false });
  await api.updateProviderConfig("a", { displayName: "Renamed" });
  assert.deepEqual(sent, [true, false, undefined]);

  providers.saveExternalProviders([connection("a", true), connection("b", true, "vllm")]);
  const kept = providers.loadExternalProviders();
  assert.deepEqual(kept.map((p: any) => p.remoteToolsOnly), [true, undefined]);
});

test("the server's setting wins over the local copy", async (t) => {
  t.mock.method(globalThis, "fetch", async (url: string) => {
    if (url.includes("/registry")) return Response.json([]);
    if (!url.endsWith("/api/providers/")) return Response.json({ fetched_at: 1, providers: {} });
    const row = {
      provider_type: "unsloth_studio",
      display_name: "GPU box",
      base_url: "http://192.168.1.20:8888/v1",
      is_enabled: true,
      models: ["m"],
      available_models: ["m"],
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    };
    return Response.json([
      { ...row, id: "a", remote_tools_only: false },
      { ...row, id: "b", remote_tools_only: true },
    ]);
  });
  const local = [connection("a", true), connection("b", false)];
  const synced = await sync.syncExternalProvidersFromBackend(local);
  assert.deepEqual(synced.map((p: any) => p.remoteToolsOnly), [false, true]);
});

test("Advanced settings open when the switch in them is on", () => {
  const dialog = readSrc("features/chat/chat-providers-dialog.tsx");
  assert.match(dialog, /setAdvancedOpen\(\s*provider[^;]+provider\.remoteToolsOnly === true/);
});

test("a refusal links to its own connection, and only while the switch is on", () => {
  const link = (name: string, on = true, extra = {}) =>
    providers.remoteToolsRefusalConnection(
      `This message was not sent, because ${name} is set to never run tools on this computer. Why.`,
      [{ ...connection("a", true), name: "Laptop" }, { ...connection("b", on), ...extra }],
    );
  assert.equal(link("GPU box"), "b");
  assert.equal(link("GPU box", false), undefined);
  assert.equal(link("GPU box", true, { sharedByOwner: true }), undefined);
  assert.equal(link("Other"), undefined);
});
