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

let sent: { model: string; enabled_tools?: string[] }[] = [];
globalThis.fetch = (async (url, init) => {
  const { pathname } = new URL(String(url), "http://localhost");
  if (pathname !== "/v1/chat/completions")
    return Response.json(pathname.endsWith("/agents-md") ? { text: "" } : { active_model: "local" });
  sent.push(JSON.parse(String(init?.body)));
  const chunk = { id: "c", object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: "Bath." }, finish_reason: "stop" }] };
  return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`, {
    headers: { "Content-Type": "text/event-stream" },
  });
}) as typeof fetch;

const vite = await createSsrServer();
after(() => vite.close());
const { createOpenAIStreamAdapter } = await vite.ssrLoadModule("/src/features/chat/api/chat-adapter.ts");
const { useChatRuntimeStore: store } = await vite.ssrLoadModule("/src/features/chat/stores/chat-runtime-store.ts");
const { useCharactersStore } = await vite.ssrLoadModule("/src/features/characters/store.ts");
useCharactersStore.setState({ indexLoaded: true });

function load(checkpoint: string, supportsTools = true) {
  store.setState({
    settingsHydrated: true, supportsTools, codeToolsEnabled: supportsTools, autoCompactPercent: 0,
    loadedContextLength: 32768, params: { ...store.getState().params, checkpoint, systemPrompt: "" },
  });
}

async function ask(modelType: string, compareSearch?: boolean, pairId?: string) {
  sent = [];
  const run = createOpenAIStreamAdapter({ modelType, pairId }).run({
    messages: [{ id: "q", role: "user", createdAt: new Date(1), content: [{ type: "text", text: "Where is Bath?" }] }],
    runConfig: compareSearch === undefined ? {} : { custom: { compareSearch } },
    abortSignal: new AbortController().signal,
  });
  for await (const update of run) assert.ok(update);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].model, store.getState().params.checkpoint);
  const tools = sent[0].enabled_tools ?? [];
  assert.equal(tools.includes("python"), store.getState().supportsTools);
  return tools.includes("web_search");
}

for (const initial of [true, false]) {
  test(`changing Search to ${!initial} applies to both local requests without rewriting model defaults`, async () => {
    const pair = `pair-${initial}`;
    const a = `left-${pair}`, b = `right-${pair}`;
    load(a);
    store.getState().setToolsEnabled(initial);
    assert.equal(await ask("model1", initial, pair), initial);
    load(b);
    assert.equal(await ask("model2", initial, pair), initial);

    store.getState().setToolsEnabled(!initial);
    const before = localStorage.getItem("unsloth_chat_pills_by_model");
    assert.deepEqual([JSON.parse(before!)[a].toolsEnabled, JSON.parse(before!)[b].toolsEnabled], [initial, !initial]);
    load(a);
    const left = await ask("model1", !initial, pair);
    load(b);
    const right = await ask("model2", !initial, pair);
    assert.deepEqual([left, right], [!initial, !initial]);
    assert.equal(localStorage.getItem("unsloth_chat_pills_by_model"), before);
    load(a);
    assert.equal(await ask("model1", undefined, pair), initial);
    assert.equal(await ask("base"), initial);
  });
}

test("Search cannot turn on for an unsupported pane or override a single chat or LoRA run", async () => {
  load("local");
  store.getState().setToolsEnabled(false);
  assert.equal(await ask("base", true), false);
  assert.equal(await ask("lora", true, "adapter"), false);
  load("no-tools", false);
  assert.equal(await ask("model1", true, "pair"), false);
});
