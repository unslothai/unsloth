// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Repro: saving a custom preset updates customPresets, but the global
// inferenceParams.systemPrompt (what new chats read) can be silently dropped
// when the save happens while a thread context is active.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";
import { mockElapsedTime } from "./helpers/mock-timer-drain.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { settingsHttp, deepMerge } = await import(
  "./helpers/store-stubs/settings-http.ts"
);
const { useChatRuntimeStore, flushPendingChatSettings } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const { applyPresetForProvider } = await import(
  "../src/features/chat/presets/preset-policy.ts"
);
const { DEFAULT_INFERENCE_PARAMS } = await import(
  "../src/features/chat/types/runtime.ts"
);

const elapse = mockElapsedTime();
const settled = () => elapse(600);

function stored(): Record<string, unknown> {
  const merged = settingsHttp.puts.reduce(
    (settings, put) => deepMerge(settings, put),
    settingsHttp.settings,
  );
  // The backend folds editCustomPresets into customPresets (studio_db._merge_settings_updates).
  const edits = merged.editCustomPresets as Record<string, { name: string } | null> | undefined;
  if (edits) {
    const kept = ((merged.customPresets as Array<{ name: string }>) ?? []).filter(
      (preset) => !(preset.name in edits),
    );
    merged.customPresets = [...kept, ...Object.values(edits).filter(Boolean)];
    // biome-ignore lint/performance/noDelete: mirroring the backend's fold of editCustomPresets
    delete merged.editCustomPresets;
    return merged;
  }
  return merged;
}

const CUSTOM = {
  name: "Fleet",
  params: {
    ...DEFAULT_INFERENCE_PARAMS,
    temperature: 0.7,
    systemPrompt: "# Tooling & Environment\n\n## User authority & destructive ops\n- never restart without asking",
    systemVariables: "user=celeste",
  },
};

function globalEntry(): Record<string, unknown> | undefined {
  return stored().inferenceParams as Record<string, unknown> | undefined;
}

test.before(async () => {
  settingsHttp.settings = {};
  await useChatRuntimeStore.getState().hydratePersistedSettings();
  assert.equal(useChatRuntimeStore.getState().settingsHydrated, true);
});

test("saving a preset while a thread is active persists the global systemPrompt", async () => {
  const store = useChatRuntimeStore.getState();
  // A thread context is open (the common case: the user is in a chat).
  store.setActiveThreadId("chat-1");
  store.applyThreadScopedSettings("chat-1", null);
  await settled();

  // The user edits the prompt via the settings editor (a plain setParams),
  // then saves. The plain edit must NOT write the global seed.
  store.setParams({ ...store.params, systemPrompt: CUSTOM.params.systemPrompt, systemVariables: CUSTOM.params.systemVariables });
  await settled();
  assert.equal(globalEntry()?.systemPrompt, undefined,
    "a plain in-thread edit must not write the global seed");
  assert.equal(globalEntry()?.systemVariables, undefined,
    "a plain in-thread edit must not write the global variables");

  // The save: full snapshot promoted, prompt AND variables together.
  store.setParams(applyPresetForProvider(store.params, CUSTOM as never, null), {
    fromPreset: true,
    pinsSampling: true,
    fromPresetSave: true,
  });
  store.setCustomPresets([CUSTOM as never]);
  store.setActivePreset(CUSTOM.name);
  store.setActivePresetSource("custom");
  await settled();
  await flushPendingChatSettings();
  await settled();

  const saved = stored();
  const presets = saved.customPresets as Array<{ name: string }> | undefined;
  assert.ok(
    presets?.some((preset) => preset.name === CUSTOM.name),
    "the preset itself was saved",
  );
  assert.equal(
    globalEntry()?.systemPrompt,
    CUSTOM.params.systemPrompt,
    "the global inferenceParams.systemPrompt must carry the saved prompt",
  );
  assert.equal(
    globalEntry()?.systemVariables,
    CUSTOM.params.systemVariables,
    "the global systemVariables must travel with the prompt (they are one unit: " +
      "variables feed the prompt's {{var}} interpolation)",
  );
});

// --- Negative tests: the gate must not over-propagate ---

function freshThread(id: string): void {
  const store = useChatRuntimeStore.getState();
  store.setActiveThreadId(id);
  store.applyThreadScopedSettings(id, null);
}

test("picking a preset does NOT write the global systemPrompt (gate scope)", async () => {
  settingsHttp.settings = {};
  settingsHttp.puts.length = 0;
  const store = useChatRuntimeStore.getState();
  freshThread("pick-chat");
  await settled();

  // A pick: fromPreset WITHOUT fromPresetSave must leave the global seed alone.
  store.setParams(applyPresetForProvider(store.params, CUSTOM as never, null), {
    minPChoiceEdited: true,
    fromPreset: true,
    pinsSampling: true,
  });
  await settled();
  await flushPendingChatSettings();
  await settled();

  assert.equal(
    useChatRuntimeStore.getState().params.systemPrompt,
    CUSTOM.params.systemPrompt,
    "the pick applied locally",
  );
  assert.equal(
    globalEntry()?.systemPrompt,
    undefined,
    "a pick applies locally; it must not redefine the new-chat default prompt",
  );
  assert.equal(
    globalEntry()?.systemVariables,
    undefined,
    "a pick must not propagate systemVariables either",
  );
});

test("saving a preset does NOT leak sampling to the global seed while a thread owns it", async () => {
  settingsHttp.settings = {};
  settingsHttp.puts.length = 0;
  const store = useChatRuntimeStore.getState();
  freshThread("sample-chat");
  await settled();

  store.setParams(applyPresetForProvider(store.params, CUSTOM as never, null), {
    fromPreset: true,
    pinsSampling: true,
    fromPresetSave: true,
  });
  await settled();
  await flushPendingChatSettings();
  await settled();

  assert.equal(
    useChatRuntimeStore.getState().params.temperature,
    CUSTOM.params.temperature,
    "the save applied the preset's sampling locally",
  );
  const entry = globalEntry();
  assert.equal(
    entry?.systemPrompt,
    CUSTOM.params.systemPrompt,
    "the prompt still propagates on an explicit save",
  );
  assert.equal(
    entry?.temperature,
    undefined,
    "sampling stays thread-owned: the save must not move temperature to the global seed",
  );
});

// Characterization test, NOT a safety negative: it pins the accepted behavior
// that an explicit save OVERWRITES a pre-existing global prompt with the
// thread's divergent snapshot prompt -- even when the user did not edit the
// prompt in this session. The global seed is seeded IN STORAGE (not just local
// params) so the overwrite is genuinely demonstrated: a write-only-if-empty
// implementation would fail the final assertion.
// Intent-gated promotion would need sticky UI state: in the real edit-then-save
// flow the prompt is committed by the plain editor edit before Save is clicked,
// so changedParams is empty for it at save time. A follow-up could add a
// touched-flag in the sheet.
test("CHARACTERIZATION: a save overwrites a pre-existing global prompt (accepted clobber)", async () => {
  // Seed the global seed IN STORAGE with a pre-existing prompt. This is the
  // "old default" a user would have. Reset puts so the merge starts clean.
  settingsHttp.settings = { inferenceParams: { systemPrompt: "original-global-prompt" } };
  settingsHttp.puts.length = 0;
  const store = useChatRuntimeStore.getState();
  freshThread("divergent-chat");
  await settled();

  // Pre-save phase 1: the global seed still holds the old prompt. This
  // assertion CAN fail (it reads real storage), unlike a setState-based check.
  assert.equal(
    globalEntry()?.systemPrompt,
    "original-global-prompt",
    "the pre-existing global prompt is present in storage before the save",
  );

  // Phase 2: the store's effective params (what the save reads) now hold a
  // divergent prompt; the user edits only sampling. The global seed in storage
  // must STILL hold the old prompt (divergence has not leaked). This is the
  // meaningful pre-save assertion — it reads real storage and can fail.
  const divergent = "thread-local persona";
  useChatRuntimeStore.setState({
    params: { ...useChatRuntimeStore.getState().params, systemPrompt: divergent, temperature: 0.42 },
  });
  await settled();
  assert.equal(
    globalEntry()?.systemPrompt,
    "original-global-prompt",
    "the divergent prompt must not have reached the global seed before the save",
  );

  // Save the current snapshot exactly as savePresetWithName does. No
  // minPChoiceEdited: production does not pass it on save.
  useChatRuntimeStore.getState().setParams(useChatRuntimeStore.getState().params, {
    fromPreset: true,
    pinsSampling: true,
    fromPresetSave: true,
  });
  await settled();
  await flushPendingChatSettings();
  await settled();

  // The clobber: the old global prompt is OVERWRITTEN by the divergent one.
  assert.equal(
    globalEntry()?.systemPrompt,
    divergent,
    "the accepted clobber: a save overwrites the pre-existing global prompt " +
      "with the thread's divergent snapshot prompt",
  );
  assert.equal(
    globalEntry()?.temperature,
    undefined,
    "sampling still does not propagate: only prompt+variables are carved out",
  );
});




// No-thread baseline: a save with no thread open already promotes the full
// snapshot today (persistPresetDefaults only filters while a thread captures
// sampling). This pins the convergence the accepted-clobber rationale rests on.
test("BASELINE: a save with no thread open promotes the full snapshot (pre-existing behavior)", async () => {
  // Drain pending writes from prior tests. The characterization test's flush
  // is a 400ms debounced timer; settle a wide window so it lands and drains
  // before we reset.
  await flushPendingChatSettings();
  await settled();
  await settled();
  await settled();
  settingsHttp.settings = {};
  settingsHttp.puts.length = 0;
  const store = useChatRuntimeStore.getState();
  store.setActiveThreadId(null);
  store.applyThreadScopedSettings(null, null);
  await settled();
  useChatRuntimeStore.setState({
    params: { ...DEFAULT_INFERENCE_PARAMS, checkpoint: store.params.checkpoint },
  });
  await settled();

  const prompt = "no-thread persona";
  store.setParams({ ...store.params, systemPrompt: prompt, temperature: 0.55 });
  await settled();
  store.setParams(store.params, {
    fromPreset: true,
    pinsSampling: true,
    fromPresetSave: true,
  });
  await settled();
  await flushPendingChatSettings();
  await settled();

  // Assert on the baseline's own put, not the merged global entry: a prior
  // test's debounced flush may land a stale put after our reset.
  const baselinePut = settingsHttp.puts.find(
    (put) => (put as { inferenceParams?: { systemPrompt?: string } }).inferenceParams?.systemPrompt === prompt,
  );
  assert.ok(baselinePut, "the no-thread save queued a put carrying the prompt");
  const params = (baselinePut as { inferenceParams: Record<string, unknown> }).inferenceParams;
  assert.equal(params.systemPrompt, prompt, "no-thread save promotes the prompt");
  assert.equal(
    params.temperature,
    0.55,
    "no-thread save ALSO promotes sampling — the asymmetry the clobber rationale rests on",
  );
});
