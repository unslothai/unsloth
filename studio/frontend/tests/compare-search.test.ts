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
  const { useChatRuntimeStore: store, rememberPillForModels } = await vite.ssrLoadModule("/src/features/chat/stores/chat-runtime-store.ts");
  const { isExternalModelId } = await vite.ssrLoadModule("/src/features/chat/external-providers.ts");
  const { useCharactersStore } = await vite.ssrLoadModule("/src/features/characters/store.ts");
  useCharactersStore.setState({ indexLoaded: true });
  store.setState({ settingsHydrated: true });

  const load = (checkpoint: string) =>
    store.setState({
      supportsTools: true, autoCompactPercent: 0, loadedContextLength: 32768,
      params: { ...store.getState().params, checkpoint, systemPrompt: "" },
    });

  const switches = (left: string, right: string) =>
    composerSwitches(
      { id: left }, { id: right },
      (select: (state: unknown) => unknown) => select(store.getState()),
      (state: { codeToolsEnabled: boolean }) => state.codeToolsEnabled,
      rememberPillForModels, isExternalModelId,
    );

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
  return { store, load, switches, askBoth };
}

const composer = readSrc("features/chat/shared-composer.tsx");
const from = composer.indexOf("const toolsEnabled = useChatRuntimeStore");
const to = composer.indexOf("const createImageEnabled", from);
assert.ok(from > 0 && to > from);
const composerSwitches = new Function(
  "model1", "model2", "useChatRuntimeStore", "codeToolsOn", "rememberPillForModels", "isExternalModelId",
  `${stripTypeScriptTypes(composer.slice(from, to))}
  return { toolsEnabled, setToolsEnabled, codeToolsEnabled, setCodeToolsEnabled };`,
);

test("Search and Tools switched in Compare count for both models, also after a reload", async () => {
  let page = await openPage();
  for (const on of [false, true]) {
    const [left, right] = [`left-${on}`, `right-${on}`];
    page.load(left);
    page.store.getState().setToolsEnabled(!on);
    page.store.getState().setCodeToolsEnabled(!on);
    const before = { search: !on, tools: !on };
    assert.deepEqual(await page.askBoth(left, right), [before, before]);

    page.switches(left, right).setToolsEnabled(on);
    assert.deepEqual(await page.askBoth(left, right), [{ search: on, tools: !on }, { search: on, tools: !on }]);
    page.switches(left, right).setCodeToolsEnabled(on);
    assert.deepEqual(await page.askBoth(left, right), [{ search: on, tools: on }, { search: on, tools: on }]);
  }

  page = await openPage();
  for (const on of [false, true]) {
    const [left, right] = [`left-${on}`, `right-${on}`];
    page.load(right);
    assert.deepEqual(await page.askBoth(left, right), [{ search: on, tools: on }, { search: on, tools: on }]);
    const { toolsEnabled, codeToolsEnabled } = page.switches(left, right);
    assert.deepEqual([toolsEnabled, codeToolsEnabled], [on, on]);
  }

  for (const model of ["other", "pair-left"]) {
    page.load(model);
    page.store.getState().setToolsEnabled(true);
  }
  page.load("pair-right");
  page.switches("pair-left", "pair-right").setToolsEnabled(false);
  const saved = JSON.parse(localStorage.getItem("unsloth_chat_pills_by_model")!);
  assert.deepEqual(
    ["other", "pair-left", "pair-right"].map((model) => saved[model].toolsEnabled),
    [true, false, false],
  );
});
