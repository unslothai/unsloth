// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test, { after } from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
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

async function openPage() {
  vite.moduleGraph.invalidateAll();
  const { createOpenAIStreamAdapter } = await vite.ssrLoadModule("/src/features/chat/api/chat-adapter.ts");
  const { useChatRuntimeStore: store, setCompareModels } = await vite.ssrLoadModule("/src/features/chat/stores/chat-runtime-store.ts");
  const { useCharactersStore } = await vite.ssrLoadModule("/src/features/characters/store.ts");
  useCharactersStore.setState({ indexLoaded: true });
  store.setState({ settingsHydrated: true });

  const load = (checkpoint: string) =>
    store.setState({
      supportsTools: true, autoCompactPercent: 0, loadedContextLength: 32768,
      params: { ...store.getState().params, checkpoint, systemPrompt: "" },
    });

  const compare = (left: string, right: string) => {
    let close = () => {};
    mountCompare({ id: left }, { id: right }, setCompareModels, (effect: () => () => void) => { close = effect(); });
    return close;
  };

  const ask = async (modelType: string, model: string) => {
    load(model);
    sent = [];
    const run = createOpenAIStreamAdapter({ modelType, pairId: "pair" }).run({
      messages: [{ id: "q", role: "user", createdAt: new Date(1), content: [{ type: "text", text: "Where is Bath?" }] }],
      runConfig: {},
      abortSignal: new AbortController().signal,
    });
    for await (const update of run) assert.ok(update);
    assert.equal(sent.length, 1);
    assert.equal(sent[0].model, model);
    const tools = sent[0].enabled_tools ?? [];
    return { search: tools.includes("web_search"), tools: tools.includes("python") };
  };
  const askBoth = async (left: string, right: string) => [await ask("model1", left), await ask("model2", right)];
  return { store, load, compare, askBoth };
}

const composer = readSrc("features/chat/shared-composer.tsx");
const from = composer.indexOf("useEffect(() => {\n    setCompareModels(");
const end = "}, [model1?.id, model2?.id]);";
const to = composer.indexOf(end, from);
assert.ok(from > 0 && to > from);
const mountCompare = new Function(
  "model1", "model2", "setCompareModels", "useEffect",
  stripTypeScriptTypes(composer.slice(from, to + end.length)),
);

const savedSwitches = (model: string) =>
  JSON.parse(localStorage.getItem("unsloth_chat_pills_by_model") ?? "{}")[model] ?? {};

test("Search and Tools switched in Compare count for both models, also after a reload", async () => {
  let page = await openPage();
  for (const on of [false, true]) {
    const [left, right] = [`left-${on}`, `right-${on}`];
    page.load(left);
    page.store.getState().setToolsEnabled(!on);
    page.store.getState().setCodeToolsEnabled(!on);
    const close = page.compare(left, right);
    const before = { search: !on, tools: !on };
    assert.deepEqual(await page.askBoth(left, right), [before, before]);
    page.store.getState().setToolsEnabled(on);
    assert.deepEqual(await page.askBoth(left, right), [{ search: on, tools: !on }, { search: on, tools: !on }]);
    page.store.getState().setCodeToolsEnabled(on);
    assert.deepEqual(await page.askBoth(left, right), [{ search: on, tools: on }, { search: on, tools: on }]);
    close();
  }

  page = await openPage();
  for (const on of [false, true]) {
    const [left, right] = [`left-${on}`, `right-${on}`];
    page.load(right);
    assert.deepEqual(await page.askBoth(left, right), [{ search: on, tools: on }, { search: on, tools: on }]);
    const { toolsEnabled, codeToolsEnabled } = page.store.getState();
    assert.deepEqual([toolsEnabled, codeToolsEnabled], [on, on]);
  }

  const connected = "external::server::model";
  const switches = {
    toolsEnabled: "setToolsEnabled",
    codeToolsEnabled: "setCodeToolsEnabled",
    webFetchToolsEnabled: "setWebFetchToolsEnabled",
    mcpEnabledForChat: "setMcpEnabledForChat",
  };
  for (const [key, set] of Object.entries(switches)) {
    page.load("other");
    page.store.getState()[set](true);
    page.load("local");
    const close = page.compare(connected, "local");
    page.store.getState()[set](true);
    page.store.getState()[set](false);
    assert.deepEqual([connected, "local", "other"].map((model) => savedSwitches(model)[key]), [false, false, true], key);
    close();
    page.store.getState()[set](true);
    assert.deepEqual([connected, "local"].map((model) => savedSwitches(model)[key]), [false, true], `${key} after Compare`);
  }
});
