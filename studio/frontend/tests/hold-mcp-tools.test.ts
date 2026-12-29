// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import { createSsrServer } from "./helpers/vite-ssr.ts";

installLocalStorageFake();
const vite = await createSsrServer();
after(() => vite.close());
const api = await vite.ssrLoadModule("/src/features/chat/api/providers-api.ts");

test("the setting is sent only when given", async (t) => {
  const sent: unknown[] = [];
  t.mock.method(globalThis, "fetch", async (_url: string, init: RequestInit) => {
    sent.push(JSON.parse(String(init.body)).hold_mcp_tools);
    return Response.json({});
  });
  await api.createProviderConfig({ providerType: "vllm", displayName: "Box", holdMcpTools: true });
  await api.updateProviderConfig("a", { holdMcpTools: false });
  await api.updateProviderConfig("a", { displayName: "Renamed" });
  assert.deepEqual(sent, [true, false, undefined]);
});

test("a new connection does not start with the switch of the one edited before it", () => {
  const dialog = readSrc("features/chat/chat-providers-dialog.tsx");
  const preset = dialog.slice(
    dialog.indexOf("seededProviderTypeRef.current = providerType;"),
    dialog.indexOf("}, [providerType, editingProviderId, registryByType]);"),
  );
  assert.match(preset, /setHoldMcpTools\(false\);/);
  assert.match(dialog, /function resetForm\(\) \{[^}]+\{\}[^}]+setHoldMcpTools\(false\);[^}]+\}/);
  assert.match(dialog, /setAdvancedOpen\(\s*provider[^;]+provider\.holdMcpTools === true/);
});
