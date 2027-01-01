// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The saved answer is module state, so order matters.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { createContainer } from "./helpers/small-dom.ts";
import * as React from "react";
import { createRoot } from "react-dom/client";

import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const {
  flushPendingChatSettings,
  localPreserveThinkingField,
  resolvePreserveThinkingOnLoad,
  useChatRuntimeStore,
} = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { useExternalProvidersStore } = await import(
  "../src/features/chat/stores/external-providers-store.ts"
);
const { buildExternalModelId } = await import("../src/features/chat/external-providers.ts");
const { providerLiveCatalogKey, setProviderModelCatalog } = await import(
  "../src/features/chat/model-catalog.ts"
);
const { useComposerReasoning } = await import(
  "../src/components/assistant-ui/composer-model-picker/use-composer-reasoning.ts"
);

const KEEPS = { supports_preserve_thinking: true, preserve_thinking_default: true };
const DROPS = { supports_preserve_thinking: true, preserve_thinking_default: false };
const EFFORT = { reasoningStyle: "enable_thinking_effort", reasoningEffortLevels: ["low", "high"] };
const EFFORT_ONLY = { reasoningStyle: "reasoning_effort", supportsReasoningOff: false };
const NONE = { ...EFFORT_ONLY, reasoningEffortLevels: ["none", "low", "high"] };

const live = () => useChatRuntimeStore.getState();
await live().hydratePersistedSettings();

type Reasoning = ReturnType<typeof useComposerReasoning>;
let menu: Reasoning;
function Menu({ onRender }: { onRender: (now: Reasoning) => void }) {
  onRender(useComposerReasoning());
  return null;
}
const click = (press: () => void) => React.act(press);
const root = createRoot(createContainer() as unknown as Element);
click(() => root.render(React.createElement(Menu, { onRender: (now) => { menu = now; } })));

function load(model: typeof KEEPS, patch: Record<string, unknown> = {}) {
  click(() =>
    useChatRuntimeStore.setState({
      params: { ...live().params, checkpoint: "acme/model-GGUF" },
      supportsReasoning: true,
      supportsReasoningOff: true,
      reasoningAlwaysOn: false,
      reasoningStyle: "enable_thinking",
      reasoningEffortLevels: [],
      reasoningEnabled: true,
      reasoningEffort: "high",
      autoCompactEnabled: true,
      supportsPreserveThinking: true,
      preserveThinking: resolvePreserveThinkingOnLoad(model),
      ...patch,
    } as never),
  );
}

async function preserve() {
  settingsHttp.puts.length = 0;
  await React.act(() => flushPendingChatSettings());
  const saved = settingsHttp.puts.map((put) => put.preserveThinking).filter((value) => value !== undefined);
  return { shown: menu.preserve, sent: localPreserveThinkingField(live()).preserve_thinking, saved };
}

const SWITCHES: Record<string, [Record<string, unknown>, () => void, () => void]> = {
  "the Thinking switch": [{}, () => menu.setEnabled(false), () => menu.setEnabled(true)],
  "the Effort slider": [EFFORT, () => menu.setValue("off"), () => menu.setValue("high")],
  "the level None": [NONE, () => menu.setValue("none"), () => menu.setValue("high")],
};

for (const [name, [patch, off, on]] of Object.entries(SWITCHES)) {
  test(`${name} pauses Preserve thinking and saves nothing about it`, async () => {
    load(KEEPS, patch);
    assert.deepEqual(await preserve(), { shown: true, sent: true, saved: [] });
    click(off);
    assert.deepEqual(await preserve(), { shown: false, sent: false, saved: [] });
    assert.equal(resolvePreserveThinkingOnLoad(KEEPS), true);
    assert.equal(resolvePreserveThinkingOnLoad(DROPS), false);
    click(on);
    assert.deepEqual(await preserve(), { shown: true, sent: true, saved: [] });
  });
}

test("Thinking off is sent as off without auto-compaction too", () => {
  load(KEEPS, { autoCompactEnabled: false });
  assert.deepEqual(localPreserveThinkingField(live()), {});
  click(() => menu.setEnabled(false));
  assert.deepEqual(localPreserveThinkingField(live()), { preserve_thinking: false });
});

test("a model that always thinks, or has no Thinking switch, keeps its thoughts", async () => {
  const off = { reasoningEnabled: false };
  for (const patch of [
    { reasoningAlwaysOn: true },
    { ...EFFORT_ONLY, reasoningEffortLevels: ["low", "high"] },
    { supportsReasoning: false },
  ]) {
    load(KEEPS, { ...off, ...patch });
    assert.deepEqual(await preserve(), { shown: true, sent: true, saved: [] });
  }
});

test("a side of a Compare with Thinking off gets no earlier thoughts, the other side does", () => {
  load(KEEPS);
  const sent = (reasoningEnabled: boolean) =>
    localPreserveThinkingField({ ...live(), reasoningEnabled }).preserve_thinking;
  assert.deepEqual([sent(false), sent(true)], [false, true]);
});

test("switching Preserve thinking on while Thinking is off turns both on, and that is saved", async () => {
  load(KEEPS);
  click(() => menu.setEnabled(false));
  click(() => menu.setPreserve(true));
  assert.equal(menu.enabled, true);
  assert.deepEqual(await preserve(), { shown: true, sent: true, saved: [true] });
  assert.equal(resolvePreserveThinkingOnLoad(DROPS), true);

  load(KEEPS, { ...NONE, reasoningEffort: "none" });
  assert.equal(menu.preserve, false);
  click(() => menu.setPreserve(true));
  assert.deepEqual([menu.preserve, menu.value], [true, "low"]);
});

test("a choice made by hand is the same after Thinking was off", async () => {
  for (const choice of [true, false]) {
    load(DROPS);
    click(() => menu.setPreserve(choice));
    await preserve();
    click(() => menu.setEnabled(false));
    assert.deepEqual(await preserve(), { shown: false, sent: false, saved: [] });
    click(() => menu.setEnabled(true));
    assert.deepEqual(await preserve(), { shown: choice, sent: choice, saved: [] });
    assert.equal(resolvePreserveThinkingOnLoad(KEEPS), choice);
  }
});

test("a connected model with a Thinking switch works the same", () => {
  const connection = { id: "c1", name: "Server", providerType: "llama_cpp", baseUrl: "http://localhost:8080/v1" };
  click(() => useExternalProvidersStore.setState({ providers: [connection as never] }));
  click(() =>
    setProviderModelCatalog(providerLiveCatalogKey("llama_cpp", connection), [
      { id: "acme", reasoning: { supported_efforts: ["low", "medium", "high"], default_effort: "none" } },
    ]),
  );
  const params = (id: string) => ({ ...live().params, checkpoint: buildExternalModelId("c1", id) });
  load(KEEPS, { params: params("unsloth/Qwen3.5-9B-GGUF"), preserveThinking: true });
  assert.equal(menu.preserve, true);
  click(() => menu.setEnabled(false));
  assert.deepEqual([menu.preserve, live().preserveThinking], [false, true]);
  click(() => menu.setPreserve(true));
  assert.deepEqual([menu.preserve, menu.enabled], [true, true]);

  load(KEEPS, { params: params("acme"), preserveThinking: true, reasoningEffort: "none" });
  assert.deepEqual([menu.value, menu.preserve], ["off", false]);
  click(() => menu.setPreserve(true));
  assert.deepEqual([menu.value, menu.preserve], ["medium", true]);

  load(KEEPS, { params: params("unknown"), preserveThinking: false, reasoningEnabled: false });
  click(() => menu.setPreserve(true));
  assert.deepEqual([menu.preserve, live().reasoningEnabled], [true, false]);
});
