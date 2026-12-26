// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

installLocalStorageFake();
register("./store-settings-resolver.mjs", import.meta.url);
const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { updateMcpServer } = await import("../src/features/chat/api/mcp-servers-api.ts");
const { announceMcpDataCleared } = await import("../src/features/chat/api/mcp-server-mutation-tracker.ts");

test("clearing an app's data forgets its always-allow choices in every chat, and no other app's", () => {
  const { allowToolAlways } = useChatRuntimeStore.getState();
  for (const chat of ["a", "b"]) {
    allowToolAlways(chat, "mcp__blender__run");
    allowToolAlways(chat, "mcp__cafe__send");
    allowToolAlways(chat, "terminal");
  }
  const allowed = () =>
    [...useChatRuntimeStore.getState().alwaysAllowToolsBySession.values()].map((tools) => [...tools.keys()]);
  announceMcpDataCleared("mcp__blender__");
  assert.deepEqual(allowed(), [["mcp__cafe__send", "terminal"], ["mcp__cafe__send", "terminal"]]);
  announceMcpDataCleared("mcp__");
  assert.deepEqual(allowed(), [["terminal"], ["terminal"]]);
});

test("a stricter permission forgets the app's remembered approvals; allowing a tool does not", async () => {
  const { allowToolAlways } = useChatRuntimeStore.getState();
  const allowed = () => [...(useChatRuntimeStore.getState().alwaysAllowToolsBySession.get("c")?.keys() ?? [])];
  allowToolAlways("c", "mcp__cafe__send");
  allowToolAlways("c", "mcp__other__send");
  await updateMcpServer("cafe", { toolPermissions: { read: "allow" } });
  await updateMcpServer("cafe", { isEnabled: true });
  assert.deepEqual(allowed(), ["mcp__cafe__send", "mcp__other__send"]);
  await updateMcpServer("cafe", { toolPermissions: { send: "ask" } });
  assert.deepEqual(allowed(), ["mcp__other__send"]);
});
