// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { guardReasoningChange, useReasoningPrefixGuardStore } = await import(
  "../src/features/chat/lib/reasoning-prefix-guard.ts"
);

const tick = () => new Promise((r) => setTimeout(r, 0));

test("turning thinking on in a long chat waits for the confirm", async () => {
  useChatRuntimeStore.setState({
    reasoningEnabled: false,
    reasoningPrefixGroups: { off: 0, on: 1 },
    contextUsage: { contextTokens: 9000 } as never,
  });
  let applied = 0;
  guardReasoningChange({ enabled: true }, () => applied++);
  await tick();
  assert.equal(applied, 0);
  useReasoningPrefixGuardStore.getState().pending?.apply();
  assert.equal(applied, 1);
  useReasoningPrefixGuardStore.setState({ pending: null });
});

test("Preserve thinking turns thinking on through the guard", () => {
  const src = readFileSync(
    new URL(
      "../src/components/assistant-ui/composer-model-picker/use-composer-reasoning.ts",
      import.meta.url,
    ),
    "utf8",
  );
  const body = src.slice(src.indexOf("const setPreserve"), src.indexOf("const modelLoaded"));
  assert.match(body, /guard\(\{ enabled: true \}/);
});

test("a background load restores the visible model's prefix groups", () => {
  const src = readFileSync(new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url), "utf8");
  const list = src.slice(
    src.indexOf("const VISIBLE_MODEL_RUNTIME_KEYS = ["),
    src.indexOf("] as const satisfies"),
  );
  assert.match(list, /"reasoningPrefixGroups"/);
});

test("a stored effort the model lacks is compared as the effort it runs at", async () => {
  useChatRuntimeStore.setState({
    reasoningEnabled: true,
    reasoningEffort: "medium",
    reasoningEffortLevels: ["high", "max"],
    reasoningEffortDefault: "high",
    reasoningPrefixGroups: { off: 0, high: 1, max: 2 },
    contextUsage: { contextTokens: 9000 } as never,
  });
  let applied = 0;
  guardReasoningChange({ effort: "max" }, () => applied++);
  await tick();
  assert.equal(applied, 0);
  assert.ok(useReasoningPrefixGuardStore.getState().pending);
  useReasoningPrefixGuardStore.setState({ pending: null });
});

test("a pending change is dropped once the chat it came from is gone", async () => {
  useChatRuntimeStore.setState({
    activeThreadId: "thread-a",
    reasoningEnabled: false,
    reasoningPrefixGroups: { off: 0, on: 1 },
    contextUsage: { contextTokens: 9000 } as never,
  });
  let applied = 0;
  guardReasoningChange({ enabled: true }, () => applied++);
  await tick();
  useChatRuntimeStore.setState({ activeThreadId: "thread-b" });
  useReasoningPrefixGuardStore.getState().pending?.apply();
  assert.equal(applied, 0);
  useReasoningPrefixGuardStore.setState({ pending: null });
});

test("every effort-shortcut path goes through the guard", () => {
  const src = readFileSync(new URL("../src/features/chat/chat-page.tsx", import.meta.url), "utf8");
  const body = src.slice(src.indexOf("const current = levels.indexOf("), src.indexOf('useShortcut("cycleReasoningEffort"'));
  assert.doesNotMatch(body, /state\.setReasoningEffort\(/);
  assert.equal(body.match(/guardReasoningChange\(/g)?.length, 2);
});

test("a locked-on model with thinking stored off still asks before changing effort", async () => {
  useChatRuntimeStore.setState({
    supportsReasoning: true,
    reasoningAlwaysOn: false,
    supportsReasoningOff: false,
    reasoningEnabled: false,
    reasoningEffort: "high",
    reasoningEffortLevels: ["low", "medium", "high"],
    reasoningEffortDefault: "high",
    reasoningPrefixGroups: { low: 0, medium: 1, high: 2 },
    contextUsage: { contextTokens: 9000 } as never,
  });
  let applied = 0;
  guardReasoningChange({ enabled: true, effort: "low" }, () => applied++);
  await tick();
  assert.equal(applied, 0);
  assert.ok(useReasoningPrefixGuardStore.getState().pending);
  useReasoningPrefixGuardStore.setState({ pending: null });
});

test("the dialog names effort changes as reasoning effort", async () => {
  useChatRuntimeStore.setState({
    supportsReasoning: true,
    reasoningAlwaysOn: false,
    supportsReasoningOff: false,
    reasoningEnabled: true,
    reasoningEffort: "medium",
    reasoningEffortLevels: ["low", "medium", "high"],
    reasoningEffortDefault: "medium",
    reasoningPrefixGroups: { low: 0, medium: 1, high: 2 },
    contextUsage: { contextTokens: 9000 } as never,
  });
  guardReasoningChange({ enabled: true, effort: "high" }, () => {});
  await tick();
  assert.equal(useReasoningPrefixGuardStore.getState().pending?.subject, "effort");
  useReasoningPrefixGuardStore.setState({ pending: null });
  useChatRuntimeStore.setState({
    supportsReasoningOff: true,
    reasoningPrefixGroups: { off: 0, on: 1 },
  });
  guardReasoningChange({ enabled: false }, () => {});
  await tick();
  assert.equal(useReasoningPrefixGuardStore.getState().pending?.subject, "thinking");
  useReasoningPrefixGuardStore.setState({ pending: null });
});

test("an unknown launch effort asks before a long chat changes effort", async () => {
  useChatRuntimeStore.setState({
    supportsReasoning: true,
    reasoningAlwaysOn: false,
    supportsReasoningOff: false,
    reasoningEnabled: false,
    reasoningEffort: "low",
    reasoningEffortLevels: ["low", "medium", "high"],
    reasoningEffortDefault: null,
    reasoningPrefixGroups: { low: 0, medium: 1, high: 2 },
    contextUsage: { contextTokens: 9000 } as never,
  });
  let applied = 0;
  guardReasoningChange({ enabled: true, effort: "low" }, () => applied++);
  await tick();
  assert.equal(applied, 0);
  assert.ok(useReasoningPrefixGuardStore.getState().pending);
  useReasoningPrefixGuardStore.setState({ pending: null });
});

test("a pending change carries the chat and model it belongs to", async () => {
  useChatRuntimeStore.setState({
    activeThreadId: "thread-a",
    supportsReasoningOff: true,
    reasoningEnabled: false,
    reasoningPrefixGroups: { off: 0, on: 1 },
    contextUsage: { contextTokens: 9000 } as never,
  });
  guardReasoningChange({ enabled: true }, () => {});
  await tick();
  const { reasoningScope } = await import("../src/features/chat/lib/reasoning-prefix-guard.ts");
  assert.equal(
    useReasoningPrefixGuardStore.getState().pending?.origin,
    reasoningScope(useChatRuntimeStore.getState()),
  );
  useReasoningPrefixGuardStore.setState({ pending: null });
});
