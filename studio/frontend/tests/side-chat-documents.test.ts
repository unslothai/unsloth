// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";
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

type Scope = { thread_id?: string; main_thread_id?: string; kb_id?: string };
let sent: { rag_scope?: Scope }[] = [];
const chunk = (delta: object, finish_reason: string | null) =>
  `data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", choices: [{ index: 0, delta, finish_reason }] })}\n\n`;
globalThis.fetch = (async (url, init) => {
  const { pathname } = new URL(String(url), "http://localhost");
  if (!pathname.endsWith("/chat/completions")) return Response.json(pathname.endsWith("/agents-md") ? { text: "" } : { active_model: "local" });
  sent.push(JSON.parse(String(init?.body)));
  return new Response(`${chunk({ content: "Hartmann." }, null)}${chunk({}, "stop")}data: [DONE]\n\n`, {
    headers: { "Content-Type": "text/event-stream" },
  });
}) as typeof fetch;

const vite = await createSsrServer();
after(() => vite.close());
const { createOpenAIStreamAdapter } = await vite.ssrLoadModule("/src/features/chat/api/chat-adapter.ts");
const { useChatRuntimeStore } = await vite.ssrLoadModule("/src/features/chat/stores/chat-runtime-store.ts");
const { useCharactersStore } = await vite.ssrLoadModule("/src/features/characters/store.ts");
const { markThreadIncognito } = await vite.ssrLoadModule("/src/features/chat/utils/chat-history-storage.ts");
const { followMainThread } = await vite.ssrLoadModule("/src/features/chat/side-chat-return.ts");
const { saveExternalProviders, setProviderModelCapabilities } = await vite.ssrLoadModule("/src/features/chat/external-providers.ts");
saveExternalProviders([
  { id: "p", providerType: "custom", backendProviderType: "custom", name: "Mine", baseUrl: "http://localhost:9/v1", models: ["m"], createdAt: 1, updatedAt: 1 },
]);
setProviderModelCapabilities("custom", { m: { studio_tools: true } });
useCharactersStore.setState({ indexLoaded: true });
markThreadIncognito("side");

async function scope({ chat = "single:main", checkpoint = "local", ...state }: Record<string, unknown> = {}) {
  sent = [];
  const { params } = useChatRuntimeStore.getState();
  useChatRuntimeStore.setState({
    settingsHydrated: true, supportsTools: true, toolsEnabled: false, codeToolsEnabled: false, autoCompactPercent: 0,
    externalContextWindows: {}, runningByThreadId: {}, localRunByThreadId: {}, loadedContextLength: 32_768,
    ragEnabled: true, ragSource: { type: "thread" }, params: { ...params, checkpoint, systemPrompt: "" }, ...state,
  });
  const run = createOpenAIStreamAdapter({
    modelType: "base",
    ...(chat ? { side: { context: () => [], messages: () => [], chat: () => chat } } : {}),
  }).run({
    messages: [{ id: "q", role: "user", createdAt: new Date(1), content: [{ type: "text", text: "Who clears the snow?" }] }],
    runConfig: {}, abortSignal: new AbortController().signal, unstable_threadId: chat ? "side" : "main",
  });
  for await (const _ of run);
  const { thread_id, main_thread_id, kb_id } = sent[0].rag_scope ?? {};
  return { thread_id, main_thread_id, kb_id };
}
const none = { thread_id: undefined, main_thread_id: undefined, kb_id: undefined };

test("a side chat searches the main chat's files beside its own", async () => {
  for (const checkpoint of ["local", "external::p::m"])
    assert.deepEqual(await scope({ checkpoint }), { ...none, thread_id: "side", main_thread_id: "main" }, checkpoint);
});

test("the files of a main chat that has not sent anything yet are under another id than its key", async () => {
  followMainThread("single:nonce", "item", null);
  followMainThread("single:nonce", "item", "saved");
  assert.equal((await scope({ chat: "single:nonce" })).main_thread_id, "saved");
});

test("a knowledge base, the main chat, and Chat with files switched off are as before", async () => {
  assert.deepEqual(await scope({ ragSource: { type: "kb", kbId: "kb" } }), { ...none, kb_id: "kb" });
  assert.deepEqual(await scope({ chat: "" }), { ...none, thread_id: "main" });
  assert.deepEqual(await scope({ ragEnabled: false }), none);
});

test("beside Compare there is no chat whose files could be searched", async () => {
  assert.deepEqual(await scope({ chat: "compare:pair" }), { ...none, thread_id: "side" });
});
