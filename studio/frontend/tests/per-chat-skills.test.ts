// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

// skills-api.ts opens a BroadcastChannel when available; disable it in Node so tests exit cleanly.
(globalThis as { BroadcastChannel?: unknown }).BroadcastChannel = undefined;
const { store: storageData } = installLocalStorageFake();
storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./per-chat-skills-resolver.mjs", import.meta.url);

const { settingsHttp, skillsServer } = await import(
  "./helpers/store-stubs/skills-settings-http.ts"
);
const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const { sanitizeThreadScopedSettings, withRunThreadScopedSettings } = await import(
  "../src/features/chat/utils/thread-scoped-settings.ts"
);
const { snapshotQueuedChatRunSettings } = await import(
  "../src/features/chat/utils/queued-chat-run-settings.ts"
);

const STORE_URL = new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url).href;
const SWITCH_URL = new URL("../src/features/chat/stores/skills-switch-store.ts", import.meta.url).href;
const API_URL = new URL("../src/features/chat/api/skills-api.ts", import.meta.url).href;

type RuntimeMod = typeof import("../src/features/chat/stores/chat-runtime-store.ts");
type SwitchMod = typeof import("../src/features/chat/stores/skills-switch-store.ts");
type SkillsApiMod = typeof import("../src/features/chat/api/skills-api.ts");

const BASE_DISK_SKILLS = [
  { name: "alpha", description: "Alpha skill", source: "agents" as const, valid: true, shadowed: false },
  { name: "beta", description: "Beta skill", source: "claude" as const, valid: true, shadowed: false },
  { name: "bundled-gamma", description: "Gamma skill", source: "bundled" as const, valid: true, shadowed: false },
];

let previousRuntime: RuntimeMod | null = null;

async function settleWrites(runtime?: RuntimeMod | null): Promise<void> {
  if (runtime) {
    await runtime.flushPendingChatSettings();
    await runtime.awaitStartedThreadScopedSettingsWrites();
  }
  await new Promise((resolve) => setTimeout(resolve, 650));
  if (runtime) {
    await runtime.awaitStartedThreadScopedSettingsWrites();
  }
}

async function boot(scenario: string) {
  if (previousRuntime) {
    await settleWrites(previousRuntime);
  }
  const [runtime, sw, skillsApi] = await Promise.all([
    import(`${STORE_URL}?scenario=${scenario}`) as Promise<RuntimeMod>,
    import(`${SWITCH_URL}?scenario=${scenario}`) as Promise<SwitchMod>,
    import(`${API_URL}?scenario=${scenario}`) as Promise<SkillsApiMod>,
  ]);
  await runtime.useChatRuntimeStore.getState().hydratePersistedSettings();
  await skillsApi.listSkills(true);
  previousRuntime = runtime;
  return { runtime, sw, skillsApi, state: () => runtime.useChatRuntimeStore.getState() };
}

async function openThread(
  app: Awaited<ReturnType<typeof boot>>,
  threadId: string | null,
): Promise<void> {
  app.state().setActiveThreadId(threadId);
  if (threadId === null) {
    app.state().applyThreadScopedSettings(null, null);
    return;
  }
  app.state().applyThreadScopedSettings(null, null);
  app.runtime.beginThreadScopedPairing(threadId);
  await app.runtime.awaitThreadScopedSettingsWrite(threadId);
  const raw = threadRows.rows.get(threadId) ?? null;
  app.state().applyThreadScopedSettings(threadId, raw ? sanitizeThreadScopedSettings(raw) : null);
}

function enabledMap(skillsApi: SkillsApiMod): Record<string, boolean> {
  return Object.fromEntries(skillsApi.getSkillsSnapshot().skills.map((s) => [s.name, s.enabled]));
}

test("saved chats isolate master switch and skill toggles without mutating globals and restore on switch and reload", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  settingsHttp.settings = {};
  skillsServer.reset(BASE_DISK_SKILLS);

  threadRows.rows.set("chat-a", { skillsOn: true, skillOverrides: { alpha: true, beta: true, "bundled-gamma": false } });
  threadRows.rows.set("chat-b", { skillsOn: true, skillOverrides: { beta: false } });
  threadRows.rows.set("chat-legacy", { toolsEnabled: true });

  const app = await boot("per-chat-isolation");
  const initialLocalStorageSwitch = storageData.get("unsloth_chat_skills_on");
  const writesBefore = skillsServer.globalWrites;

  await openThread(app, "chat-a");
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: true, beta: true, "bundled-gamma": false });

  await app.skillsApi.setSkillEnabled("alpha", false);
  await app.skillsApi.setSkillEnabled("bundled-gamma", true);
  app.sw.useSkillsSwitchStore.getState().setOn(false);

  assert.equal(skillsServer.globalWrites, writesBefore);
  assert.equal(skillsServer.overrides.size, 0);
  assert.equal(storageData.get("unsloth_chat_skills_on"), initialLocalStorageSwitch);
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: false, beta: true, "bundled-gamma": true });
  assert.equal(app.sw.useSkillsSwitchStore.getState().on, false);

  await openThread(app, "chat-b");
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: true, beta: false, "bundled-gamma": false });
  assert.equal(app.sw.useSkillsSwitchStore.getState().on, true);

  await openThread(app, "chat-legacy");
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: true, beta: true, "bundled-gamma": false });
  assert.equal(app.sw.useSkillsSwitchStore.getState().on, null);

  await openThread(app, "chat-a");
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: false, beta: true, "bundled-gamma": true });
  await app.skillsApi.listSkills(true);
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: false, beta: true, "bundled-gamma": true });

  await settleWrites(app.runtime);

  const reloaded = await boot("per-chat-isolation-reload");
  assert.equal(reloaded.sw.useSkillsSwitchStore.getState().on, null);
  assert.deepEqual(enabledMap(reloaded.skillsApi), { alpha: true, beta: true, "bundled-gamma": false });

  await openThread(reloaded, "chat-a");
  assert.equal(reloaded.sw.useSkillsSwitchStore.getState().on, false);
  assert.deepEqual(enabledMap(reloaded.skillsApi), { alpha: false, beta: true, "bundled-gamma": true });

  await openThread(reloaded, "chat-b");
  assert.equal(reloaded.sw.useSkillsSwitchStore.getState().on, true);
  assert.deepEqual(enabledMap(reloaded.skillsApi), { alpha: true, beta: false, "bundled-gamma": false });
});

test("unticking the last skill pins Skills on for the active chat, and Reset to defaults clears overrides cleanly", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  skillsServer.reset(BASE_DISK_SKILLS);
  threadRows.rows.set("chat-pin", {
    skillsOn: null,
    skillOverrides: { alpha: true, beta: false, "bundled-gamma": false },
  });

  const app = await boot("per-chat-pin-reset");
  await openThread(app, "chat-pin");
  assert.equal(app.sw.useSkillsSwitchStore.getState().on, null);

  // Pins skillsOn=true for this chat instead of hiding the Skills pill or touching globals.
  await app.skillsApi.setSkillEnabled("alpha", false);
  assert.equal(app.sw.useSkillsSwitchStore.getState().on, true);
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: false, beta: false, "bundled-gamma": false });
  assert.equal(skillsServer.globalWrites, 0);
  assert.equal(storageData.get("unsloth_chat_skills_on"), undefined);

  await app.skillsApi.setAllSkillsEnabled(null);
  assert.equal(app.sw.useSkillsSwitchStore.getState().on, null);
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: true, beta: true, "bundled-gamma": false });
  await settleWrites(app.runtime);
  assert.deepEqual(threadRows.rows.get("chat-pin")?.skillOverrides, {});
  assert.equal(threadRows.rows.get("chat-pin")?.skillsOn, null);
  assert.equal(skillsServer.globalWrites, 0);
});

test("unsent new-chat drafts (null and live draft id) never leak into saved chats and capture initial skills on first send", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  skillsServer.reset(BASE_DISK_SKILLS);
  threadRows.rows.set("existing-saved", {
    skillsOn: true,
    skillOverrides: { alpha: true, beta: true, "bundled-gamma": false },
  });

  const app = await boot("draft-skills-flow");
  let currentDraftId: string | null = "__LOCALID_draft_1";
  const unregisterDraft = app.runtime.registerDraftThreadIdSource(() => currentDraftId);
  try {
    app.state().setActiveThreadId("__LOCALID_draft_1");
    app.state().applyThreadScopedSettings(null, null);

    await app.skillsApi.setSkillEnabled("alpha", false);
    app.sw.useSkillsSwitchStore.getState().setOn(false);
    assert.equal(threadRows.rows.has("__LOCALID_draft_1"), false);

    await openThread(app, "existing-saved");
    assert.equal(app.sw.useSkillsSwitchStore.getState().on, true);
    assert.deepEqual(enabledMap(app.skillsApi), { alpha: true, beta: true, "bundled-gamma": false });

    currentDraftId = "__LOCALID_draft_2";
    app.state().setActiveThreadId("__LOCALID_draft_2");
    app.state().applyThreadScopedSettings(null, null);
    await app.skillsApi.setSkillEnabled("alpha", false);
    await app.skillsApi.setSkillEnabled("bundled-gamma", true);
    app.sw.useSkillsSwitchStore.getState().setOn(true);

    currentDraftId = "__LOCALID_draft_3";
    app.state().setActiveThreadId("created-1");
    app.state().applyThreadScopedSettings("created-1", null);
    await settleWrites(app.runtime);

    assert.equal(threadRows.rows.get("created-1")?.skillsOn, true);
    assert.deepEqual(threadRows.rows.get("created-1")?.skillOverrides, {
      alpha: false,
      beta: true,
      "bundled-gamma": true,
    });

    app.state().setActiveThreadId(null);
    app.state().applyThreadScopedSettings(null, null);
    await app.skillsApi.setAllSkillsEnabled(false);
    await openThread(app, "created-1");
    assert.equal(app.sw.useSkillsSwitchStore.getState().on, true);
    assert.deepEqual(enabledMap(app.skillsApi), { alpha: false, beta: true, "bundled-gamma": true });
  } finally {
    unregisterDraft();
  }
});

test("pending pairing edits hold per-chat skill changes safely and queued runs retain their queued thread skills", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  skillsServer.reset(BASE_DISK_SKILLS);
  threadRows.rows.set("pairing-chat", {
    skillsOn: true,
    skillOverrides: { beta: false },
  });

  const app = await boot("pairing-and-queue");
  app.state().setActiveThreadId("pairing-chat");
  app.state().applyThreadScopedSettings(null, null);
  app.runtime.beginThreadScopedPairing("pairing-chat");

  await app.skillsApi.setSkillEnabled("alpha", false);
  assert.equal(skillsServer.globalWrites, 0);

  // The held alpha:false merges into the stored { beta: false }.
  app.state().applyThreadScopedSettings(
    "pairing-chat",
    sanitizeThreadScopedSettings(threadRows.rows.get("pairing-chat")!),
  );
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: false, beta: false, "bundled-gamma": false });
  await settleWrites(app.runtime);
  assert.deepEqual(threadRows.rows.get("pairing-chat")?.skillOverrides, {
    beta: false,
    alpha: false,
  });

  const queued = snapshotQueuedChatRunSettings(app.state());
  assert.deepEqual(queued.skillOverrides, { beta: false, alpha: false });
  assert.equal(queued.skillsOn, true);

  app.state().setActiveThreadId("other-chat");
  app.state().applyThreadScopedSettings("other-chat", {
    skillsOn: false,
    skillOverrides: { alpha: true },
  });
  assert.equal(app.sw.useSkillsSwitchStore.getState().on, false);
  assert.deepEqual(queued.skillOverrides, { beta: false, alpha: false });
  assert.equal(queued.skillsOn, true);
});

test("leaving a chat before its settings arrive keeps its other saved skill choices", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  skillsServer.reset(BASE_DISK_SKILLS);
  threadRows.rows.set("pairing-chat", { skillsOn: true, skillOverrides: { beta: false } });

  const app = await boot("pairing-leave");
  app.state().setActiveThreadId("pairing-chat");
  app.state().applyThreadScopedSettings(null, null);
  app.runtime.beginThreadScopedPairing("pairing-chat");
  await app.skillsApi.setSkillEnabled("alpha", false);

  app.state().setActiveThreadId("other-chat");
  await app.runtime.commitHeldThreadScopedEditsToTheirThread();
  await settleWrites(app.runtime);
  assert.deepEqual(threadRows.rows.get("pairing-chat")?.skillOverrides, { beta: false, alpha: false });
});

test("an installation-wide Enable all finishing after a saved chat opens leaves that chat's switch alone", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  skillsServer.reset(BASE_DISK_SKILLS);
  threadRows.rows.set("skills-off-chat", { skillsOn: false, skillOverrides: { alpha: false } });

  const app = await boot("draft-bulk-race");
  await openThread(app, null);
  let release!: () => void;
  skillsServer.holdBulkWrite = new Promise((resolve) => (release = resolve));
  const pending = app.skillsApi.setAllSkillsEnabled(true);
  await openThread(app, "skills-off-chat");
  release();
  await pending;
  await settleWrites(app.runtime);

  assert.equal(app.state().skillsOn, false, "the open chat keeps its own switch");
  assert.equal(threadRows.rows.get("skills-off-chat")?.skillsOn, false);
  assert.equal(app.sw.getGlobalSkillsOn(), true, "the installation default did change");
  assert.equal(enabledMap(app.skillsApi).alpha, false, "the chat's own override still shows");
});

test("a first send from a Full access New chat still saves the chat's starting skills", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  skillsServer.reset(BASE_DISK_SKILLS);

  const app = await boot("draft-full-access-skills");
  let currentDraftId: string | null = "__LOCALID_full_draft";
  const unregisterDraft = app.runtime.registerDraftThreadIdSource(() => currentDraftId);
  try {
    app.state().setActiveThreadId("__LOCALID_full_draft");
    app.state().applyThreadScopedSettings(null, null);
    app.sw.useSkillsSwitchStore.getState().setOn(false);
    app.state().setPermissionMode("full");
    assert.equal(app.state().permissionMode, "full");

    currentDraftId = "__LOCALID_next";
    app.state().adoptDefaultThreadRun("created-full");
    app.state().setActiveThreadId("created-full");
    await settleWrites(app.runtime);
    const row = threadRows.rows.get("created-full") ?? null;
    app.state().applyThreadScopedSettings("created-full", row && sanitizeThreadScopedSettings(row));
    await settleWrites(app.runtime);

    assert.equal(threadRows.rows.get("created-full")?.fullAccess, true);
    assert.equal(threadRows.rows.get("created-full")?.skillsOn, false, "starting Skills switch saved");
  } finally {
    unregisterDraft();
  }
});

test("non-queued preflight race preserves captured skillsOn and skillOverrides across switch and switch flips", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  skillsServer.reset(BASE_DISK_SKILLS);
  threadRows.rows.set("send-chat", {
    skillsOn: true,
    skillOverrides: { alpha: false, "bundled-gamma": true },
  });
  threadRows.rows.set("other-chat", {
    skillsOn: false,
    skillOverrides: { alpha: true, beta: false },
  });

  const app = await boot("non-queued-preflight-race");
  await openThread(app, "send-chat");
  const runtimeAtSend = app.state();
  assert.equal(runtimeAtSend.skillsOn, true);

  await openThread(app, "other-chat");
  assert.equal(app.sw.useSkillsSwitchStore.getState().on, false);
  assert.deepEqual(enabledMap(app.skillsApi), { alpha: true, beta: false, "bundled-gamma": false });

  const nonQueuedEffective = withRunThreadScopedSettings(app.state(), runtimeAtSend);
  assert.equal(nonQueuedEffective.skillsOn, true);
  assert.deepEqual(nonQueuedEffective.skillOverrides, { alpha: false, "bundled-gamma": true });
  const effectiveForSend = app.skillsApi.applyThreadSkillOverrides(
    app.skillsApi.getBaseSkills(),
    nonQueuedEffective.skillOverrides,
  );
  assert.deepEqual(
    Object.fromEntries(effectiveForSend.map((s) => [s.name, s.enabled])),
    { alpha: false, beta: true, "bundled-gamma": true },
  );
});

test("chat-adapter emits skills_enabled and skill_overrides across token counting and request payloads", () => {
  const adapter = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  const countExtrasStart = adapter.indexOf("export async function buildLocalTokenCountExtras");
  const countExtras = adapter.slice(countExtrasStart, adapter.indexOf("\n}\n", countExtrasStart));
  assert.equal(
    (countExtras.match(/perChatSkillsRequestFields\(/g) ?? []).length,
    3,
    "all 3 token-count return bodies carry per-chat skills fields",
  );
  assert.match(
    adapter,
    /const skillsRequestFields = perChatSkillsRequestFields\(\s*runtime\.skillsOn,\s*runtime\.skillOverrides,?\s*\);/,
  );
  assert.match(
    adapter,
    /useSkillsSwitchStore\.getState\(\)\.on !== runtime\.skillsOn \|\|\s*liveSkillsState\.skillOverrides !== runtime\.skillOverrides/,
  );
  assert.equal(
    (adapter.match(/\.\.\.skillsRequestFields,/g) ?? []).length,
    2,
    "external studio tool loop and local chat payload both carry skillsRequestFields",
  );
});

test("a skills edit held for a chat whose pairing is abandoned does not reach New Chat requests", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  settingsHttp.settings = {};
  skillsServer.reset(BASE_DISK_SKILLS);
  const app = await boot("abandoned-pairing-skills");
  app.state().setActiveThreadId("vanished");
  app.state().applyThreadScopedSettings(null, null);
  app.runtime.beginThreadScopedPairing("vanished");
  await app.skillsApi.setSkillEnabled("alpha", false);
  app.sw.useSkillsSwitchStore.getState().setOn(false);
  assert.equal(app.state().skillsOn, false, "the edit is held for the pairing chat");

  app.state().setActiveThreadId(null);
  app.state().applyThreadScopedSettings(null, null);
  assert.equal(app.state().skillsOn, app.sw.useSkillsSwitchStore.getState().globalOn);
  assert.deepEqual(app.state().skillOverrides, {});
});

test("reopening a chat waits for its held skill toggle to land before reading the row", async () => {
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  threadRows.reset();
  skillsServer.reset(BASE_DISK_SKILLS);
  threadRows.rows.set("pairing-reopen", { skillsOn: true, skillOverrides: { beta: false } });

  const app = await boot("pairing-reopen");
  app.state().setActiveThreadId("pairing-reopen");
  app.state().applyThreadScopedSettings(null, null);
  app.runtime.beginThreadScopedPairing("pairing-reopen");
  await app.skillsApi.setSkillEnabled("alpha", false);

  app.state().setActiveThreadId("other-chat");
  void app.runtime.commitHeldThreadScopedEditsToTheirThread();
  await app.runtime.awaitThreadScopedSettingsWrite("pairing-reopen");
  assert.deepEqual(threadRows.rows.get("pairing-reopen")?.skillOverrides, { beta: false, alpha: false });
});
