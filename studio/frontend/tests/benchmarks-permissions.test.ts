// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";

import type * as ChatSession from "../src/features/benchmarks/api/chat-session.ts";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { createSsrServer } from "./helpers/vite-ssr.ts";

installLocalStorageFake();
Object.assign(window, { setTimeout, clearTimeout, dispatchEvent: () => true });
Object.assign(window.location, { href: "http://localhost/", origin: "http://localhost" });
Object.assign(document, {
  head: { appendChild() {} },
  documentElement: { style: {} },
  createElement: () => ({ appendChild() {} }),
  createTextNode: () => ({}),
});
const later = globalThis.setTimeout;
Object.assign(globalThis, {
  BroadcastChannel: undefined,
  MessageChannel: undefined,
  requestAnimationFrame: setImmediate,
  cancelAnimationFrame: clearImmediate,
  setTimeout: (...args: Parameters<typeof later>) => later(...args).unref(),
});

const sent: Record<string, unknown>[] = [];
const chunk = (delta: object, finish_reason: string | null) =>
  `data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", choices: [{ index: 0, delta, finish_reason }] })}\n\n`;
globalThis.fetch = (async (url, init) => {
  const { pathname } = new URL(String(url), "http://localhost");
  if (!pathname.endsWith("/chat/completions")) return Response.json(pathname.endsWith("/agents-md") ? { text: "" } : { active_model: "local" });
  sent.push(JSON.parse(String(init?.body)));
  return new Response(`${chunk({ content: "Hello." }, null)}${chunk({}, "stop")}data: [DONE]\n\n`, {
    headers: { "Content-Type": "text/event-stream" },
  });
}) as typeof fetch;

const vite = await createSsrServer();
after(() => vite.close());
const adapter = await vite.ssrLoadModule("/src/features/chat/api/chat-adapter.ts");
const { createOpenAIStreamAdapter } = adapter;
const { useChatRuntimeStore } = await vite.ssrLoadModule("/src/features/chat/stores/chat-runtime-store.ts");
const { useCharactersStore } = await vite.ssrLoadModule("/src/features/characters/store.ts");
const { holdChatSettings } = await vite.ssrLoadModule("/src/features/benchmarks/lib/chat-hold.ts");
const state = () => useChatRuntimeStore.getState();
useCharactersStore.setState({ indexLoaded: true });

test("a downgrade during the hold survives model updates, release and the next local Chat send", async () => {
  useChatRuntimeStore.setState({
    settingsHydrated: true, supportsTools: true, toolsEnabled: true, codeToolsEnabled: true,
    autoCompactPercent: 0, externalContextWindows: {}, runningByThreadId: {}, localRunByThreadId: {},
    loadedContextLength: 32_768, params: { ...state().params, checkpoint: "local", systemPrompt: "" },
  });
  state().setActiveThreadId("main");
  state().setPermissionMode("full");
  const hold = holdChatSettings(useChatRuntimeStore);
  try {
    // This subscription is still active while the runner waits to release it after cleanup.
    state().setCodeToolsEnabled(false);
    assert.equal(state().codeToolsDeclinedUnderFullAccess, true);
    state().setPermissionMode("ask");
    useChatRuntimeStore.setState({ supportsTools: false, toolsEnabled: false });
    assert.equal(state().toolsEnabled, true);
    assert.equal(state().codeToolsEnabled, false);
    assert.equal(state().permissionMode, "ask");
    assert.equal(state().bypassPermissions, false);
  } finally {
    hold.release();
  }
  assert.equal(state().permissionMode, "ask");
  assert.equal(state().bypassPermissions, false);
  const run = createOpenAIStreamAdapter({ modelType: "base" }).run({
    messages: [{ id: "q", role: "user", createdAt: new Date(1), content: [{ type: "text", text: "Hello" }] }],
    runConfig: {}, abortSignal: new AbortController().signal, unstable_threadId: "main",
  });
  for await (const _ of run);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].permission_mode, "ask");
  assert.equal(sent[0].confirm_tool_calls, true);
  assert.equal(sent[0].bypass_permissions, false);
});

test("a scoped grant stays in its own chat across synthetic turns, chat switches and release", async () => {
  const { snapshotChatTurn, sessionTurnFields, userMessage } = loadWithStubs<typeof ChatSession>(
    new URL("../src/features/benchmarks/api/chat-session.ts", import.meta.url),
    {
      "@/features/chat": { useChatRuntimeStore },
      "@/features/chat/api/chat-adapter": adapter,
      "@/features/chat/types/runtime": { modelReadsSamplingSeed: () => false },
      "../lib/bench-math": math,
    },
  );
  state().setActiveThreadId("a");
  useChatRuntimeStore.setState({
    settingsHydrated: true, supportsTools: true, toolsEnabled: true, codeToolsEnabled: false,
    params: { ...state().params, checkpoint: "local", systemPrompt: "" },
  });
  state().setPermissionMode("auto");
  state().grantChatFullAccess({ threadId: "a", runId: "run-a", sessionId: "project" });
  assert.equal(state().permissionMode, "full");
  const hold = holdChatSettings(useChatRuntimeStore);
  try {
    const snapshot = await snapshotChatTurn();
    assert.ok(snapshot.features.tools.includes("web_search"));
    assert.ok(!snapshot.features.tools.includes("python"));
    const turn = () => sessionTurnFields(snapshot, [userMessage("u", "Hello")], "bench-session");
    const fields = await turn();
    assert.equal(fields.session_id, "bench-session");
    assert.equal(fields.thread_id, undefined);
    assert.equal(fields.permission_mode, "ask");
    assert.equal(fields.confirm_tool_calls, true);
    assert.equal(fields.bypass_permissions, false);
    assert.equal(state().permissionMode, "full");
    state().setActiveThreadId("b");
    assert.equal((await turn()).permission_mode, "ask");
    assert.equal(state().permissionMode, "auto");
    assert.equal(state().bypassPermissions, false);
    state().setActiveThreadId("a");
    assert.equal(state().permissionMode, "full");
    state().setPermissionMode("auto");
  } finally {
    hold.release();
  }
  assert.equal(state().chatFullAccessGrants["run-a"], undefined);
  assert.equal(state().chatFullAccessPreviousMode, null);
  assert.equal(state().permissionMode, "auto");
  assert.equal(state().bypassPermissions, false);
});
