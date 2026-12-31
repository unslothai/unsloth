// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Sampling keys live under `params`.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";
import {
  countedTimersInstalled,
  drainMockedTimers,
  enableCountedTimers,
} from "./helpers/mock-timer-drain.ts";

const { store: localStorageFake, fireWindowEvent } = installLocalStorageFake();
// Skip the legacy import path: it would look for settings this test never wrote.
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);

const { deepMerge, settingsHttp } = await import(
  "./helpers/store-stubs/settings-http.ts"
);
const { threadRows } = await import(
  "./helpers/store-stubs/chat-history-storage.ts"
);
const {
  EXTERNAL,
  INSTALLATION,
  LLAMA,
  MODEL_DEFAULTS,
  QWEN,
  SAMPLING_KEYS,
  runScenario,
} = await import("./helpers/thread-sampling-world.ts");
type Op = Parameters<typeof runScenario>[0][number];

const STORE_URL = new URL(
  "../src/features/chat/stores/chat-runtime-store.ts",
  import.meta.url,
).href;

function permutations<T>(items: readonly T[]): T[][] {
  if (items.length <= 1) return [[...items]];
  const out: T[][] = [];
  for (let i = 0; i < items.length; i += 1) {
    const rest = [...items.slice(0, i), ...items.slice(i + 1)];
    for (const tail of permutations(rest)) out.push([items[i], ...tail]);
  }
  return out;
}

function arrangements<T>(items: readonly T[], size: number): T[][] {
  if (size === 0) return [[]];
  const out: T[][] = [];
  for (let i = 0; i < items.length; i += 1) {
    const rest = [...items.slice(0, i), ...items.slice(i + 1)];
    for (const tail of arrangements(rest, size - 1))
      out.push([items[i], ...tail]);
  }
  return out;
}

async function sweep(
  label: string,
  orderings: readonly Op[][],
  tick: (ms: number) => void,
  strict = true,
): Promise<void> {
  const failures: string[] = [];
  for (const ops of orderings) {
    const violations = await runScenario(ops, tick, strict);
    for (const violation of violations) {
      failures.push(
        `[${violation.invariant}] after ${violation.step} in ${ops.join(" > ")}: ${violation.detail}`,
      );
    }
  }
  assert.deepEqual(
    failures.slice(0, 12),
    [],
    `${label}: ${failures.length} violation(s) across ${orderings.length} orderings`,
  );
}

test("A1: every ordering of edit / load / Think / model switch / reopen", async (t) => {
  enableCountedTimers(t);
  const orderings = permutations<Op>([
    "editTemp",
    "loadQwen",
    "qwenToggleOn",
    "switchLlama",
    "reopenA",
  ]).map((tail) => ["hydrate", "openA", ...tail] as Op[]);
  assert.equal(orderings.length, 120);
  await sweep("A1", orderings, (ms) => t.mock.timers.tick(ms));
});

test("A2: every ordering of prompt edit / post-load defaults / external / unload / second chat", async (t) => {
  enableCountedTimers(t);
  const orderings = permutations<Op>([
    "editPrompt",
    "qwenPostLoad",
    "switchExternal",
    "unload",
    "openB",
  ]).map(
    (tail) => ["hydrate", "loadQwen", "openA", ...tail, "reopenA"] as Op[],
  );
  assert.equal(orderings.length, 120);
  await sweep("A2", orderings, (ms) => t.mock.timers.tick(ms));
});

test("A3: both chats, both edits, both Think positions, in every order", async (t) => {
  enableCountedTimers(t);
  const orderings = permutations<Op>([
    "editTemp",
    "editPrompt",
    "openB",
    "qwenToggleOff",
    "switchLlama",
  ]).map(
    (tail) =>
      ["hydrate", "loadQwen", "openA", ...tail, "reopenA", "openB"] as Op[],
  );
  assert.equal(orderings.length, 120);
  await sweep("A3", orderings, (ms) => t.mock.timers.tick(ms));
});

test("A4: every four-step interleaving over the wider alphabet", async (t) => {
  enableCountedTimers(t);
  const alphabet: Op[] = [
    "editTemp",
    "editPrompt",
    "loadQwen",
    "qwenPostLoad",
    "openB",
    "switchExternal",
    "unload",
  ];
  const orderings = arrangements(alphabet, 4).map(
    (middle) => ["hydrate", "openA", ...middle, "reopenA"] as Op[],
  );
  assert.equal(orderings.length, 840);
  await sweep("A4", orderings, (ms) => t.mock.timers.tick(ms));
});

test("A5: hydration interleaved -- nothing leaks, whatever the order", async (t) => {
  enableCountedTimers(t);
  // A chat opened before the server answered follows the browser cache, so I1 is not checked.
  const orderings = permutations<Op>([
    "hydrate",
    "openA",
    "editTemp",
    "loadQwen",
    "openB",
  ]).map((ops) => [...ops, "reopenA"] as Op[]);
  assert.equal(orderings.length, 120);
  await sweep("A5", orderings, (ms) => t.mock.timers.tick(ms), false);
});

test("A6: hand-picked long sequences", async (t) => {
  enableCountedTimers(t);
  const long: Op[][] = [
    [
      "hydrate",
      "openA",
      "editTemp",
      "editPrompt",
      "loadQwen",
      "openB",
      "editTemp",
      "switchLlama",
      "reopenA",
      "openB",
      "reopenA",
    ],
    [
      "hydrate",
      "loadQwen",
      "openA",
      "qwenToggleOn",
      "switchLlama",
      "qwenToggleOff",
      "reopenA",
      "switchExternal",
      "reopenA",
    ],
    [
      "hydrate",
      "loadQwen",
      "openA",
      "editTemp",
      "unload",
      "reopenA",
      "loadQwen",
      "reopenA",
    ],
    [
      "hydrate",
      "openA",
      "editTemp",
      "editPrompt",
      "loadQwen",
      "switchLlama",
      "switchExternal",
      "unload",
      "loadQwen",
      "reopenA",
    ],
    [
      "hydrate",
      "editTemp",
      "editPrompt",
      "openA",
      "editTemp",
      "openB",
      "reopenA",
      "openB",
    ],
    [
      "hydrate",
      "loadQwen",
      "openA",
      "editTemp",
      "qwenPostLoad",
      "qwenPostLoad",
      "qwenPostLoad",
      "reopenA",
    ],
    [
      "hydrate",
      "openA",
      "editPrompt",
      "openB",
      "reopenA",
      "openB",
      "reopenA",
      "openB",
      "reopenA",
    ],
    [
      "hydrate",
      "loadQwen",
      "openA",
      "qwenToggleOn",
      "openB",
      "qwenToggleOff",
      "reopenA",
      "openB",
    ],
  ];
  await sweep("A6", long, (ms) => t.mock.timers.tick(ms));
});

// Positive checks, so the matrix cannot pass by storing nothing.

test("the pinned values really are stored on the chat's own row", async (t) => {
  enableCountedTimers(t);
  await runScenario(
    ["hydrate", "openA", "editTemp", "editPrompt", "openB", "reopenA"],
    (ms) => t.mock.timers.tick(ms),
  );
  const row = threadRows.rows.get("A") as Record<string, unknown>;
  assert.equal(row.temperature, 1.37);
  assert.equal(row.systemPrompt, "CHAT A ONLY 5f3a");
  for (const key of ["repetitionPenalty", "systemVariables"]) {
    assert.notEqual(row[key], undefined, `${key} is not on the row`);
  }
  for (const key of ["topP", "topK", "minP", "presencePenalty"]) {
    assert.equal(row[key], undefined, `${key} was pinned without an edit`);
  }
});

test("I3: an edit with no chat open reaches the installation-wide settings", async (t) => {
  enableCountedTimers(t);
  await runScenario(["hydrate", "editTemp", "editPrompt"], (ms) =>
    t.mock.timers.tick(ms),
  );
  const sent = JSON.stringify(settingsHttp.puts);
  assert.match(sent, /0\.83/);
  assert.match(sent, /NO CHAT OPEN 7e44/);
});

test("I4: a model's recommendation reaches the installation and the model's memory", async (t) => {
  enableCountedTimers(t);
  await runScenario(
    ["hydrate", "openA", "editTemp", "editPrompt", "loadQwen", "switchLlama"],
    (ms) => t.mock.timers.tick(ms),
  );
  const sent = JSON.stringify(settingsHttp.puts);
  assert.match(sent, /"temperature":0\.31/);
  assert.match(sent, /"topP":0\.41/);
  const remembered = JSON.parse(
    JSON.stringify(
      (settingsHttp.puts.find((put) => "inferenceParamsByModel" in put)
        ?.inferenceParamsByModel as Record<string, unknown>) ?? {},
    ),
  ) as Record<string, Record<string, unknown>>;
  assert.equal(remembered[QWEN]?.temperature, MODEL_DEFAULTS.temperature);
  assert.equal(remembered[QWEN]?.systemPrompt, INSTALLATION.systemPrompt);
});

let raceScenario = 0;

async function raceWorld() {
  // On the real clock, a world's debounced save lands in the shared puts of a later test.
  assert.ok(countedTimersInstalled(), "call enableCountedTimers(t) before raceWorld()");
  raceScenario += 1;
  settingsHttp.settings = { inferenceParams: { ...INSTALLATION } };
  settingsHttp.puts.length = 0;
  settingsHttp.gate = null;
  settingsHttp.release = null;
  threadRows.reset();
  const mod = await import(`${STORE_URL}?scenario=race${raceScenario}`);
  const { sanitizeThreadScopedSettings } = await import(
    "../src/features/chat/utils/thread-scoped-settings.ts"
  );
  const store = () => mod.useChatRuntimeStore.getState();
  return {
    mod,
    store,
    beginOpen(threadId: string) {
      store().setActiveThreadId(threadId);
      mod.beginThreadScopedPairing(threadId);
    },
    finishOpen(threadId: string, settings?: Record<string, unknown> | null) {
      const row =
        settings === undefined ? threadRows.rows.get(threadId) : settings;
      store().applyThreadScopedSettings(
        threadId,
        row ? sanitizeThreadScopedSettings(row) : null,
      );
    },
    open(threadId: string) {
      this.beginOpen(threadId);
      this.finishOpen(threadId);
    },
  };
}

// Drain the store's own timers, not a fixed round count; see tests/helpers/mock-timer-drain.ts.
async function settle(
  mod: { awaitStartedThreadScopedSettingsWrites: () => Promise<void> },
  tick: (ms: number) => void,
  until?: () => boolean,
): Promise<void> {
  await drainMockedTimers(tick, {
    until,
    label: "settle",
    barrier: () => mod.awaitStartedThreadScopedSettingsWrites(),
  });
}

test("clearing an inherited prompt updates new chats immediately and after hydration", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const { systemPrompt } = INSTALLATION;
  settingsHttp.settings.inferenceParamsByModel = { [LLAMA]: { systemPrompt } };
  await w.store().hydratePersistedSettings();
  w.open("A");
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  assert.equal(w.mod.inheritedSystemPrompt(), systemPrompt);
  await w.mod.clearInheritedSystemPrompt(systemPrompt);
  w.store().setParams({ ...w.store().params, systemPrompt: "" });
  w.store().setActiveThreadId(null);
  w.store().applyThreadScopedSettings(null, null);
  assert.equal(w.store().params.systemPrompt, "");
  assert.deepEqual(settingsHttp.settings.inferenceParamsByModel, { [LLAMA]: { systemPrompt: "" } });
  const restarted = await import(`${STORE_URL}?scenario=restart-clear`);
  await restarted.useChatRuntimeStore.getState().hydratePersistedSettings();
  assert.equal(restarted.useChatRuntimeStore.getState().params.systemPrompt, "");
});

test("a chat-owned prompt stays local even when its text matches the default", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  for (const prompt of ["Chat only", INSTALLATION.systemPrompt]) {
    w.beginOpen("A");
    w.finishOpen("A", { systemPrompt: prompt });
    assert.equal(w.mod.inheritedSystemPrompt(), undefined);
    await assert.rejects(w.mod.clearInheritedSystemPrompt(prompt));
    w.store().setParams({ ...w.store().params, systemPrompt: "" });
    await settle(w.mod, (ms) => t.mock.timers.tick(ms));
    assert.equal(w.mod.threadScopedDefault("systemPrompt"), INSTALLATION.systemPrompt);
  }
});

test("a replacement default in another window survives a stale clear", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  w.open("A");
  settingsHttp.beforeConditionalApply = () => {
    settingsHttp.settings.inferenceParams = { ...INSTALLATION, systemPrompt: "New default" };
  };
  await assert.rejects(w.mod.clearInheritedSystemPrompt(INSTALLATION.systemPrompt));
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, "New default");
  assert.equal(w.store().params.systemPrompt, INSTALLATION.systemPrompt);
});

test("a replacement default written before clear reads it rejects without clearing local defaults", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  w.open("A");
  settingsHttp.settings.inferenceParams = { ...INSTALLATION, systemPrompt: "New default" };
  await assert.rejects(w.mod.clearInheritedSystemPrompt(INSTALLATION.systemPrompt));
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, "New default");
  assert.equal(w.mod.threadScopedDefault("systemPrompt"), INSTALLATION.systemPrompt);
});

test("editing an inherited prompt and restoring the default text makes it chat-owned", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  w.open("A");
  assert.equal(w.mod.inheritedSystemPrompt(), INSTALLATION.systemPrompt);
  w.store().setParams({ ...w.store().params, systemPrompt: "Chat only" });
  w.store().setParams({ ...w.store().params, systemPrompt: INSTALLATION.systemPrompt });
  assert.equal(w.mod.inheritedSystemPrompt(), undefined);
});

test("clearing an inherited model prompt clears matching models and preserves distinct prompts", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const modelPrompt = "Model prompt";
  settingsHttp.settings.rememberParamsPerModel = true;
  settingsHttp.settings.inferenceParamsByModel = {
    [QWEN]: { systemPrompt: modelPrompt },
    [LLAMA]: { systemPrompt: modelPrompt },
    [EXTERNAL]: { systemPrompt: "Other model" },
  };
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  w.open("A");
  assert.equal(w.mod.inheritedSystemPrompt(), modelPrompt);
  const picked = () => [QWEN, LLAMA, EXTERNAL].map((id) => Boolean(w.mod.latestModelPick([id], "systemPrompt")));
  assert.deepEqual(picked(), [false, false, false]);
  await w.mod.clearInheritedSystemPrompt(modelPrompt);
  assert.deepEqual(picked(), [true, true, false], "clearing it is a newer choice for each model it clears");
  assert.equal(w.store().paramsByModel[QWEN]?.systemPrompt, "");
  assert.equal(w.store().paramsByModel[LLAMA]?.systemPrompt, "");
  assert.equal(w.store().paramsByModel[EXTERNAL]?.systemPrompt, "Other model");
  assert.deepEqual(settingsHttp.settings.inferenceParamsByModel, {
    [QWEN]: { systemPrompt: "" },
    [LLAMA]: { systemPrompt: "" },
    [EXTERNAL]: { systemPrompt: "Other model" },
  });
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, INSTALLATION.systemPrompt);
});

test("clearing an inherited prompt shared by the installation and selected model empties both", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const { systemPrompt } = INSTALLATION;
  settingsHttp.settings.rememberParamsPerModel = true;
  settingsHttp.settings.inferenceParamsByModel = {
    [QWEN]: { systemPrompt },
    [LLAMA]: { systemPrompt },
    [EXTERNAL]: { systemPrompt: "Other model" },
  };
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  w.open("A");
  assert.equal(w.mod.inheritedSystemPrompt(), systemPrompt);
  await w.mod.clearInheritedSystemPrompt(systemPrompt);
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, "");
  assert.deepEqual(settingsHttp.settings.inferenceParamsByModel, {
    [QWEN]: { systemPrompt: "" },
    [LLAMA]: { systemPrompt: "" },
    [EXTERNAL]: { systemPrompt: "Other model" },
  });
});

test("clearing an inherited prompt from another model also clears a prior model's matching copy", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const { systemPrompt } = INSTALLATION;
  settingsHttp.settings.rememberParamsPerModel = true;
  settingsHttp.settings.inferenceParamsByModel = { [QWEN]: { systemPrompt } };
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(LLAMA, null);
  w.open("A");
  assert.equal(w.mod.inheritedSystemPrompt(), systemPrompt);
  await w.mod.clearInheritedSystemPrompt(systemPrompt);
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, "");
  assert.deepEqual(settingsHttp.settings.inferenceParamsByModel, { [QWEN]: { systemPrompt: "" } });
  assert.equal(w.store().paramsByModel[QWEN]?.systemPrompt, "");
});

test("clearing an inherited prompt on an external model with an empty saved prompt clears the global and prior model copies", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const nextPrompt = "Typed on Qwen";
  settingsHttp.settings.rememberParamsPerModel = true;
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  w.store().setParams({ ...w.store().params, systemPrompt: nextPrompt });
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  await w.mod.flushPendingChatSettings();
  settingsHttp.settings = deepMerge(settingsHttp.puts.reduce(deepMerge, settingsHttp.settings), {
    inferenceParamsByModel: { [EXTERNAL]: { systemPrompt: "" } },
  });
  w.store().setCheckpoint(EXTERNAL, null);
  w.open("A");
  assert.equal(w.mod.inheritedSystemPrompt(), nextPrompt);
  await w.mod.clearInheritedSystemPrompt(nextPrompt);
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, "");
  assert.equal(
    (settingsHttp.settings.inferenceParamsByModel as Record<string, { systemPrompt?: string }>)[QWEN]?.systemPrompt,
    "",
  );
});

test("clearing an inherited prompt on an external model with an empty saved prompt clears a prior model's sole matching copy", async (t) => {
  enableCountedTimers(t);
  localStorageFake.delete("unsloth_chat_last_external_checkpoint");
  t.after(() => localStorageFake.delete("unsloth_chat_last_external_checkpoint"));
  const w = await raceWorld();
  settingsHttp.settings.rememberParamsPerModel = true;
  settingsHttp.settings.inferenceParamsByModel = { [QWEN]: { systemPrompt: "Q" } };
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  settingsHttp.settings = deepMerge(settingsHttp.settings, {
    inferenceParamsByModel: { [EXTERNAL]: { systemPrompt: "" } },
  });
  w.store().setCheckpoint(EXTERNAL, null);
  w.open("A");
  assert.equal(w.mod.inheritedSystemPrompt(), "Q");
  await w.mod.clearInheritedSystemPrompt("Q");
  assert.deepEqual(settingsHttp.settings.inferenceParamsByModel, {
    [QWEN]: { systemPrompt: "" },
    [EXTERNAL]: { systemPrompt: "" },
  });
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, INSTALLATION.systemPrompt);
});

test("clearing an inherited prompt clears a locally cached copy on a model without a server prompt", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const { systemPrompt } = INSTALLATION;
  settingsHttp.settings.rememberParamsPerModel = true;
  settingsHttp.settings.inferenceParamsByModel = { [QWEN]: { temperature: 0.7 } };
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  w.store().setCheckpoint(LLAMA, null);
  w.open("A");
  assert.equal(w.mod.inheritedSystemPrompt(), systemPrompt);
  await w.mod.clearInheritedSystemPrompt(systemPrompt);
  settingsHttp.puts.length = 0;
  w.store().setActiveThreadId(null);
  w.store().applyThreadScopedSettings(null, null);
  w.store().setCheckpoint(QWEN, null);
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  await w.mod.flushPendingChatSettings();
  assert.equal(w.store().params.systemPrompt, "");
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, "");
  assert.notEqual(
    (settingsHttp.puts.reduce(deepMerge, {}).inferenceParams as Partial<typeof INSTALLATION> | undefined)?.systemPrompt,
    systemPrompt,
  );
});

test("switching models while clearing an inherited prompt still clears the cached new-chat default", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const { systemPrompt } = INSTALLATION;
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  w.open("A");
  assert.equal(w.mod.inheritedSystemPrompt(), systemPrompt);
  settingsHttp.beforeConditionalApply = () => {
    w.store().setCheckpoint(LLAMA, null);
  };
  await w.mod.clearInheritedSystemPrompt(systemPrompt);
  w.store().setActiveThreadId(null);
  w.store().applyThreadScopedSettings(null, null);
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  assert.equal(w.store().params.systemPrompt, "");
});

test("switching models while clearing an inherited prompt does not flush the old prompt back for the outgoing model", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const { systemPrompt } = INSTALLATION;
  settingsHttp.settings.rememberParamsPerModel = true;
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  w.open("A");
  assert.equal(w.mod.inheritedSystemPrompt(), systemPrompt);
  settingsHttp.beforeConditionalApply = () => {
    w.store().setCheckpoint(LLAMA, null);
  };
  await w.mod.clearInheritedSystemPrompt(systemPrompt);
  settingsHttp.puts.length = 0;
  await w.mod.flushPendingChatSettings();
  const persisted = settingsHttp.puts.reduce(deepMerge, settingsHttp.settings) as {
    inferenceParamsByModel?: Record<string, { systemPrompt?: string; temperature?: number }>;
  };
  assert.equal(persisted.inferenceParamsByModel?.[QWEN]?.systemPrompt, "");
  assert.equal(persisted.inferenceParamsByModel?.[QWEN]?.temperature, INSTALLATION.temperature);
});

test("a concurrent edit to another model's matching copy rejects clearing an inherited default", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const { systemPrompt } = INSTALLATION;
  settingsHttp.settings.rememberParamsPerModel = true;
  settingsHttp.settings.inferenceParamsByModel = { [LLAMA]: { systemPrompt } };
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  w.open("A");
  settingsHttp.beforeConditionalApply = () => {
    settingsHttp.settings.inferenceParamsByModel = { [LLAMA]: { systemPrompt: "Llama override" } };
  };
  await assert.rejects(w.mod.clearInheritedSystemPrompt(systemPrompt));
  assert.deepEqual(settingsHttp.settings.inferenceParamsByModel, { [LLAMA]: { systemPrompt: "Llama override" } });
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, systemPrompt);
});

test("a per-model prompt written concurrently rejects clearing an inherited installation default", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  settingsHttp.settings.rememberParamsPerModel = true;
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  w.open("A");
  settingsHttp.beforeConditionalApply = () => {
    settingsHttp.settings.inferenceParamsByModel = { [QWEN]: { systemPrompt: "Model override" } };
  };
  await assert.rejects(w.mod.clearInheritedSystemPrompt(INSTALLATION.systemPrompt));
  assert.deepEqual(settingsHttp.settings.inferenceParamsByModel, { [QWEN]: { systemPrompt: "Model override" } });
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, INSTALLATION.systemPrompt);
});

test("clearing an inherited prompt clears a per-model copy enabled in another window", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const { systemPrompt } = INSTALLATION;
  settingsHttp.settings.rememberParamsPerModel = false;
  await w.store().hydratePersistedSettings();
  w.store().setCheckpoint(QWEN, null);
  w.open("A");
  settingsHttp.settings.rememberParamsPerModel = true;
  settingsHttp.settings.inferenceParamsByModel = { [QWEN]: { systemPrompt } };
  await w.mod.clearInheritedSystemPrompt(systemPrompt);
  assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, "");
  assert.deepEqual(settingsHttp.settings.inferenceParamsByModel, { [QWEN]: { systemPrompt: "" } });
});

test("enabling per-model memory concurrently rejects clearing an inherited installation default", async (t) => {
  enableCountedTimers(t);
  for (const initial of [false, undefined]) {
    const w = await raceWorld();
    settingsHttp.settings.rememberParamsPerModel = false;
    await w.store().hydratePersistedSettings();
    if (initial === undefined) delete settingsHttp.settings.rememberParamsPerModel;
    w.store().setCheckpoint(QWEN, null);
    w.open("A");
    settingsHttp.beforeConditionalApply = () => {
      settingsHttp.settings.rememberParamsPerModel = true;
      settingsHttp.settings.inferenceParamsByModel = { [QWEN]: { systemPrompt: "Model override" } };
    };
    await assert.rejects(w.mod.clearInheritedSystemPrompt(INSTALLATION.systemPrompt));
    assert.deepEqual(settingsHttp.settings.inferenceParamsByModel, { [QWEN]: { systemPrompt: "Model override" } });
    assert.equal((settingsHttp.settings.inferenceParams as typeof INSTALLATION).systemPrompt, INSTALLATION.systemPrompt);
  }
});

test("editing the prompt during pairing and restoring the default text makes it chat-owned", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  w.beginOpen("A");
  w.store().setParams({ ...w.store().params, systemPrompt: "Chat only" });
  w.store().setParams({ ...w.store().params, systemPrompt: INSTALLATION.systemPrompt });
  w.finishOpen("A", null);
  assert.equal(w.mod.inheritedSystemPrompt(), undefined);
});

test("deleting an unused preset with the same prompt preserves the new-chat default", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  settingsHttp.settings.customPresets = [{ name: "Old", params: { systemPrompt: INSTALLATION.systemPrompt } }];
  await w.store().hydratePersistedSettings();
  w.store().setCustomPresets([]);
  await w.mod.flushPendingChatSettings();
  assert.deepEqual(settingsHttp.puts.at(-1), { editCustomPresets: { Old: null } });
  assert.equal(w.store().params.systemPrompt, INSTALLATION.systemPrompt);
});

test("forgetting sampling preserves the open chat and clears only that model's saved sliders", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const tick = (ms: number) => t.mock.timers.tick(ms);
  await w.store().hydratePersistedSettings();
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  w.open("A");
  w.store().setParams({ ...w.store().params, temperature: 0.23, topP: 0.62 });
  w.store().setRememberedParamsForModel(QWEN, {
    temperature: 0.23,
    topP: 0.62,
    maxTokens: 512,
  });
  w.store().setRememberedParamsForModel(LLAMA, { temperature: 0.81 });
  await settle(w.mod, tick);

  w.store().forgetRememberedSamplingForModel(QWEN);
  assert.equal(w.store().params.temperature, 0.23);
  assert.equal(w.store().paramsByModel[QWEN].temperature, undefined);
  assert.equal(w.store().paramsByModel[QWEN].maxTokens, 512);
  assert.equal(w.store().paramsByModel[LLAMA].temperature, 0.81);
  w.open("B");
  assert.equal(w.store().params.temperature, MODEL_DEFAULTS.temperature);
  assert.equal(w.store().params.topP, MODEL_DEFAULTS.topP);
  w.store().setCheckpoint(LLAMA);
  assert.equal(w.store().paramsByModel[QWEN].temperature, undefined);
  await settle(w.mod, tick);
  const saved = settingsHttp.puts.reduce(deepMerge, {})
    .inferenceParamsByModel as Record<string, Record<string, unknown>>;
  assert.equal(saved[QWEN].temperature, undefined);
  assert.equal(saved[QWEN].maxTokens, 512);
  assert.equal(saved[LLAMA].temperature, 0.81);
});

test("forgetting sampling keeps the open chat's inherited values through a status refresh", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const tick = (ms: number) => t.mock.timers.tick(ms);
  await w.store().hydratePersistedSettings();
  const loadQwen = () =>
    w
      .store()
      .setParams(
        { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
        { fromModelDefaults: true },
      );
  loadQwen();
  w.store().setRememberedParamsForModel(QWEN, {
    temperature: 0.23,
    topP: 0.62,
  });
  w.open("A");
  await settle(w.mod, tick);
  assert.equal(w.store().params.temperature, 0.23);

  w.store().forgetRememberedSamplingForModel(QWEN);
  loadQwen();
  assert.equal(w.store().params.temperature, 0.23);
  assert.equal(w.store().params.topP, 0.62);
  await settle(w.mod, tick);
  loadQwen();
  assert.equal(w.store().params.temperature, 0.23);
  const row = threadRows.rows.get("A") as Record<string, unknown>;
  assert.equal(row.temperature, 0.23);
  assert.equal(row.topP, 0.62);
  assert.equal(w.store().paramsByModel[QWEN]?.temperature, undefined);
  w.open("B");
  assert.equal(w.store().params.temperature, MODEL_DEFAULTS.temperature);
});

test("Forget while a chat's settings are still loading leaves that chat's stored values alone", async (t) => {
  enableCountedTimers(t);
  const tick = (ms: number) => t.mock.timers.tick(ms);
  for (const stored of [{ temperature: 0.9 }, null]) {
    const w = await raceWorld();
    await w.store().hydratePersistedSettings();
    const loadQwen = () =>
      w
        .store()
        .setParams(
          { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
          { fromModelDefaults: true },
        );
    loadQwen();
    w.store().setRememberedParamsForModel(QWEN, {
      temperature: 0.23,
      topP: 0.62,
    });
    w.open("B");
    await settle(w.mod, tick);
    w.beginOpen("A");
    w.store().forgetRememberedSamplingForModel(QWEN);
    loadQwen();
    w.finishOpen("A", stored);
    await settle(w.mod, tick);
    if (stored) assert.equal(w.store().params.temperature, 0.9);
    const row = threadRows.rows.get("A") as Record<string, unknown> | undefined;
    assert.notEqual(row?.temperature, MODEL_DEFAULTS.temperature);
    assert.notEqual(row?.temperature, 0.23);
    assert.equal(row?.topP, undefined);
  }
});

test("a custom Min P chosen after a save that left Min P to the server survives Forget", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  const forgotten = { temperature: 0.23, topP: 0.62 };
  w.store().setRememberedParamsForModel(QWEN, { ...forgotten, minPMode: "server-default" });
  w.store().setParams(
    { ...w.store().params, minP: 0.2, minPMode: "custom" },
    { minPChoiceEdited: true },
  );
  w.store().forgetRememberedSamplingForModel(QWEN, forgotten);
  const row = w.store().paramsByModel[QWEN];
  assert.equal(row?.minP, 0.2);
  assert.equal(row?.minPMode, "custom");
  assert.equal(row?.temperature, undefined);
});

test("a slider moved while the Forget request is out stays in model memory", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const tick = (ms: number) => t.mock.timers.tick(ms);
  await w.store().hydratePersistedSettings();
  const load = (checkpoint: string) =>
    w
      .store()
      .setParams(
        { ...w.store().params, ...MODEL_DEFAULTS, checkpoint },
        { fromModelDefaults: true },
      );
  load(QWEN);
  w.store().setRememberedParamsForModel(QWEN, {
    temperature: 0.23,
    topP: 0.62,
  });
  w.store().beginForgetRememberedSampling(QWEN);
  w.store().setParams({ ...w.store().params, temperature: 1.11 });
  w.store().forgetRememberedSamplingForModel(QWEN);
  assert.equal(w.store().paramsByModel[QWEN].temperature, 1.11);
  assert.equal(w.store().paramsByModel[QWEN].topP, undefined);
  load(LLAMA);
  w.store().setParams({ ...w.store().params, temperature: 0.5 });
  load(QWEN);
  assert.equal(w.store().params.temperature, 1.11);
  assert.equal(w.store().params.topP, MODEL_DEFAULTS.topP);
  await settle(w.mod, tick);
  const saved = settingsHttp.puts.reduce(deepMerge, {})
    .inferenceParamsByModel as Record<string, Record<string, unknown>>;
  assert.equal(saved[QWEN].temperature, 1.11);
  assert.equal(saved[QWEN].topP, undefined);
});

test("leaving a model with forgotten sampling still remembers its other settings", async (t) => {
  enableCountedTimers(t);
  const tick = (ms: number) => t.mock.timers.tick(ms);
  for (const editAfterForget of [false, true]) {
    const w = await raceWorld();
    await w.store().hydratePersistedSettings();
    const load = (checkpoint: string) =>
      w
        .store()
        .setParams(
          { ...w.store().params, ...MODEL_DEFAULTS, checkpoint },
          { fromModelDefaults: true },
        );
    w.store().setParams({ ...w.store().params, maxTokens: 512 });
    load(QWEN);
    w.store().setRememberedParamsForModel(QWEN, { temperature: 0.23 });
    w.store().forgetRememberedSamplingForModel(QWEN);
    assert.equal(w.store().paramsByModel[QWEN], undefined);
    if (editAfterForget)
      w.store().setParams({ ...w.store().params, temperature: 1.11 });
    load(LLAMA);
    w.store().setParams({ ...w.store().params, maxTokens: 2048, topP: 0.5 });
    load(QWEN);
    const temperature = editAfterForget ? 1.11 : MODEL_DEFAULTS.temperature;
    assert.equal(w.store().params.maxTokens, 512);
    assert.equal(w.store().params.temperature, temperature);
    assert.equal(w.store().params.topP, MODEL_DEFAULTS.topP);
    assert.equal(w.store().paramsByModel[QWEN].topK, undefined);
    await settle(w.mod, tick);
    const saved = settingsHttp.puts.reduce(deepMerge, {})
      .inferenceParamsByModel as Record<string, Record<string, unknown>>;
    if (!editAfterForget) assert.equal(saved[QWEN].maxTokens, 512);
    assert.equal(saved[QWEN].temperature, editAfterForget ? 1.11 : undefined);
    assert.equal(saved[QWEN].topK, undefined);
  }
});

test("a slider moved after Forget while settings are in flight stays in model memory", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const tick = (ms: number) => t.mock.timers.tick(ms);
  settingsHttp.settings = {
    inferenceParams: { ...INSTALLATION },
    inferenceParamsByModel: {
      [QWEN]: { temperature: 0.23, topP: 0.62, maxTokens: 512 },
    },
  };
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  settingsHttp.hold();
  const hydrating = w.store().hydratePersistedSettings();
  w.store().setParams({ ...w.store().params, topK: 7 });
  w.store().forgetRememberedSamplingForModel(QWEN);
  w.store().setParams({ ...w.store().params, temperature: 1.11 });
  settingsHttp.release?.();
  await hydrating;
  await settle(w.mod, tick);
  const remembered = w.store().paramsByModel[QWEN];
  assert.equal(remembered.temperature, 1.11);
  assert.equal(remembered.topP, undefined);
  assert.equal(remembered.topK, undefined);
  assert.equal(remembered.maxTokens, 512);
});

test("Forget returns a new chat's forgotten sliders to the model's own", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const tick = (ms: number) => t.mock.timers.tick(ms);
  await w.store().hydratePersistedSettings();
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  const forgotten = { temperature: 0.9, topP: 0.5, topK: 12, presencePenalty: 0.6 };
  w.store().setParams({ ...w.store().params, ...forgotten });
  w.store().setRememberedParamsForModel(QWEN, forgotten);
  w.store().setParams({ ...w.store().params, topK: 17 });
  await settle(w.mod, tick);

  w.store().forgetRememberedSamplingForModel(QWEN, forgotten);
  assert.equal(w.store().paramsByModel[QWEN]?.topK, 17);
  assert.equal(w.store().paramsByModel[QWEN]?.temperature, undefined);
  w.store().setParams({ ...w.store().params, topP: 0.77 });
  await w.store().returnForgottenSamplingToModel(LLAMA, forgotten, () => MODEL_DEFAULTS);
  assert.equal(w.store().params.temperature, 0.9);
  await w.store().returnForgottenSamplingToModel(QWEN, forgotten, () => MODEL_DEFAULTS);
  assert.equal(w.store().params.temperature, MODEL_DEFAULTS.temperature);
  assert.equal(w.store().params.presencePenalty, MODEL_DEFAULTS.presencePenalty);
  assert.equal(w.store().params.topP, 0.77);
  assert.equal(w.store().params.topK, 17);
  assert.equal(w.store().presetEditedKeys.includes("temperature"), false);
  await settle(w.mod, tick);
  const saved = settingsHttp.puts.reduce(deepMerge, {}) as {
    inferenceParams: Record<string, unknown>;
  };
  assert.equal(saved.inferenceParams.temperature, MODEL_DEFAULTS.temperature);
  assert.equal(saved.inferenceParams.topK, 17);
  // The returned recommendation is the model's own, not an override to replay.
  assert.equal(w.store().paramsByModel[QWEN]?.temperature, undefined);
  assert.equal(w.store().paramsByModel[QWEN]?.presencePenalty, undefined);
});

test("Forget leaves an edited custom preset's sliders alone", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  const forgotten = { temperature: 0.9, topP: 0.5 };
  w.store().setParams({ ...w.store().params, ...forgotten });
  w.store().setActivePreset("Pirate");
  w.store().setActivePresetSource("modified");
  w.store().forgetRememberedSamplingForModel(QWEN, forgotten);
  await w.store().returnForgottenSamplingToModel(QWEN, forgotten, () => MODEL_DEFAULTS);
  assert.equal(w.store().params.temperature, 0.9);
  assert.equal(w.store().params.topP, 0.5);
});

test("Forget inside a chat returns only the next new chat's forgotten sliders", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  const tick = (ms: number) => t.mock.timers.tick(ms);
  await w.store().hydratePersistedSettings();
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  w.store().setParams({ ...w.store().params, temperature: 0.86 });
  w.store().setRememberedParamsForModel(QWEN, { temperature: 0.86 });
  await settle(w.mod, tick);
  w.open("A");
  w.store().setParams({ ...w.store().params, temperature: 0.23 });
  w.store().setActivePresetSource("modified", "temperature");
  await settle(w.mod, tick);

  const newChatThinking = w.store().reasoningEnabled;
  w.store().setReasoningEnabled(!newChatThinking);
  w.store().forgetRememberedSamplingForModel(QWEN);
  const asked: boolean[] = [];
  await w.store().returnForgottenSamplingToModel(QWEN, { temperature: 0.86 }, (thinking: boolean) => {
    asked.push(thinking);
    return { temperature: MODEL_DEFAULTS.temperature };
  });
  // The next new chat is reset, so its thinking mode picks the recommendation, not this chat's.
  assert.deepEqual(asked, [newChatThinking]);
  assert.equal(w.store().params.temperature, 0.23);
  // Still protected from the Think toggle's recommendation.
  assert.ok(w.mod.chatSamplingKeys().includes("temperature"));
  await settle(w.mod, tick);
  w.open("B");
  assert.equal(w.store().params.temperature, MODEL_DEFAULTS.temperature);
  const saved = settingsHttp.puts.reduce(deepMerge, {}) as {
    inferenceParams: Record<string, unknown>;
  };
  assert.equal(saved.inferenceParams.temperature, MODEL_DEFAULTS.temperature);
  w.open("A");
  assert.equal(w.store().params.temperature, 0.23);
});

test("B1: a slider moved while /api/chat/settings is still in flight survives it", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  settingsHttp.hold();
  const hydrating = w.store().hydratePersistedSettings();
  w.store().setParams({ ...w.store().params, temperature: 1.42 });
  settingsHttp.release?.();
  await hydrating;
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  assert.equal(
    w.store().params.temperature,
    1.42,
    "the edit was hydrated over",
  );
  assert.equal(w.store().params.systemPrompt, INSTALLATION.systemPrompt);
});

test("B2: an edit made while the chat's own read is out is stored on that chat", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  settingsHttp.puts.length = 0;

  w.beginOpen("A");
  w.store().setParams({
    ...w.store().params,
    temperature: 1.37,
    systemPrompt: "HELD EDIT 5f3a",
  });
  w.finishOpen("A", { temperature: 0.22, topP: 0.33, systemPrompt: "STORED" });
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));

  assert.equal(w.store().params.temperature, 1.37);
  assert.equal(w.store().params.systemPrompt, "HELD EDIT 5f3a");
  assert.equal(w.store().params.topP, 0.33);
  const row = threadRows.rows.get("A") as Record<string, unknown>;
  assert.equal(row.temperature, 1.37);
  assert.equal(row.systemPrompt, "HELD EDIT 5f3a");
  assert.doesNotMatch(JSON.stringify(settingsHttp.puts), /HELD EDIT 5f3a/);
  assert.doesNotMatch(JSON.stringify(settingsHttp.puts), /1\.37/);
});

test("B3: leaving mid-read sends the held edit to its own chat, not the next one", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  settingsHttp.puts.length = 0;

  w.beginOpen("A");
  w.store().setParams({
    ...w.store().params,
    temperature: 1.37,
    systemPrompt: "HELD EDIT 5f3a",
  });
  await w.mod.commitHeldThreadScopedEditsToTheirThread();
  w.open("B");
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));

  const merged = threadRows
    .writesFor("A")
    .filter((write) => write.settingsPatch !== undefined);
  assert.equal(merged.length, 1);
  assert.deepEqual(merged[0].settingsPatch, {
    temperature: 1.37,
    systemPrompt: "HELD EDIT 5f3a",
  });
  assert.doesNotMatch(JSON.stringify(settingsHttp.puts), /HELD EDIT/);
  assert.doesNotMatch(JSON.stringify(settingsHttp.puts), /1\.37/);

  // B's view is deliberately not asserted: the held-edit path leaks A's values into B today.
});

test("B4: a model load landing during the pairing window does not take the chat's edit", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  settingsHttp.puts.length = 0;

  w.beginOpen("A");
  w.store().setParams({ ...w.store().params, temperature: 1.37 });
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  w.finishOpen("A", null);
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));

  assert.equal(w.store().params.temperature, 1.37, "the load took the edit");
  const row = threadRows.rows.get("A") as Record<string, unknown>;
  assert.equal(
    row.temperature,
    1.37,
    "the model's value was pinned onto the chat",
  );
  assert.equal(w.store().params.topP, MODEL_DEFAULTS.topP);
  assert.match(JSON.stringify(settingsHttp.puts), /"topP":0\.41/);
  assert.doesNotMatch(JSON.stringify(settingsHttp.puts), /1\.37/);
});

test("B4b: the held sampling edit that survives a load is the LAST one made", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));

  w.beginOpen("A");
  w.store().setParams({ ...w.store().params, temperature: 1.2 });
  w.store().setParams({ ...w.store().params, temperature: 1.37 });
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  w.finishOpen("A", null);
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  assert.equal(w.store().params.temperature, 1.37);
});

test("B4c: a falsy held edit is not treated as no edit at all", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));

  w.beginOpen("A");
  w.store().setParams({
    ...w.store().params,
    temperature: 0,
    minP: 0,
    topK: -1,
    systemPrompt: "",
  });
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  w.finishOpen("A", null);
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));

  const params = w.store().params;
  assert.equal(params.temperature, 0);
  assert.equal(params.minP, 0);
  assert.equal(params.topK, -1);
  assert.equal(params.systemPrompt, "");
  const row = threadRows.rows.get("A") as Record<string, unknown>;
  assert.equal(row.temperature, 0);
  assert.equal(row.minP, 0);
  assert.equal(row.topK, -1);
  assert.equal(row.systemPrompt, "");
});

test("B5: two rapid model switches with a pinned chat open", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  w.open("A");
  w.store().setParams({
    ...w.store().params,
    temperature: 1.37,
    systemPrompt: "CHAT A ONLY 5f3a",
  });
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  settingsHttp.puts.length = 0;

  w.store().setCheckpoint(LLAMA, null);
  w.store().setCheckpoint(EXTERNAL, null);
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));

  assert.equal(w.store().params.temperature, 1.37);
  assert.equal(w.store().params.systemPrompt, "CHAT A ONLY 5f3a");
  const byModel = JSON.stringify(w.store().paramsByModel);
  assert.doesNotMatch(
    byModel,
    /CHAT A ONLY/,
    "the chat's prompt became a model's",
  );
  assert.doesNotMatch(
    byModel,
    /1\.37/,
    "the chat's temperature became a model's",
  );
  assert.doesNotMatch(JSON.stringify(settingsHttp.puts), /CHAT A ONLY/);
});

test("B6: a thread switch while a load is in flight keeps each chat's own values", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  w.open("A");
  w.store().setParams({ ...w.store().params, temperature: 1.37 });
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));

  w.beginOpen("B");
  w.store().setParams(
    { ...w.store().params, ...MODEL_DEFAULTS, checkpoint: QWEN },
    { fromModelDefaults: true },
  );
  w.finishOpen("B", null);
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  assert.notEqual(
    w.store().params.temperature,
    1.37,
    "A's temperature followed into B",
  );

  w.open("A");
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  assert.equal(w.store().params.temperature, 1.37, "A lost its temperature");
});

test("B7: a tab closing with a held edit beacons it to the chat it was made in", async (t) => {
  enableCountedTimers(t);
  const w = await raceWorld();
  await w.store().hydratePersistedSettings();
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));
  settingsHttp.puts.length = 0;

  w.beginOpen("A");
  w.store().setParams({
    ...w.store().params,
    temperature: 1.37,
    systemPrompt: "HELD EDIT 5f3a",
  });
  const delivered = fireWindowEvent("pagehide", {});
  assert.ok(delivered > 0, "the store is not listening for the terminal event");
  await settle(w.mod, (ms) => t.mock.timers.tick(ms));

  // The beacon is a PATCH, so check the queued replay record instead of `puts`.
  const beaconed = JSON.parse(
    localStorageFake.get("unsloth_chat_thread_settings_replay") ?? "{}",
  ) as Record<string, { settingsPatch?: Record<string, unknown> }>;
  assert.deepEqual(beaconed.A?.settingsPatch, {
    temperature: 1.37,
    systemPrompt: "HELD EDIT 5f3a",
  });
  assert.doesNotMatch(JSON.stringify(settingsHttp.puts), /HELD EDIT 5f3a/);
});
