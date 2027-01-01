// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const slotHook = readSrc("features/audio/hooks/use-audio-model-slot.ts");
const chatAdapter = readSrc("features/chat/api/chat-adapter.ts");
const chatApi = readSrc("features/chat/api/chat-api.ts");
const audioPage = readSrc("features/audio/audio-page.tsx");
const audioApi = readSrc("features/audio/api.ts");
const chatRuntime = readSrc("features/chat/hooks/use-chat-model-runtime.ts");
const voiceTab = readSrc("features/settings/tabs/voice-tab.tsx");
const en = readSrc("i18n/locales/en.ts");

test("a speech load from Audio keeps the chat model loaded", () => {
  assert.match(
    slotHook,
    /const request: LoadModelRequest = \{[\s\S]*?alongside: true,[\s\S]*?const res = await loadModel\(request, \{[\s\S]*?runtime: "tts",/,
  );
  // Unload the replaced model just before /load: Always refuses it as a third.
  assert.match(
    slotHook,
    /audioModelToReplace\(statusRef\.current, loadId \|\| repoId, ggufVariant, ggufFilename\)[\s\S]*?const replacePrevious = previous\s*\? \(\) =>\s*unloadModel\(\{\s*model_path: audioSlotRoutingId\(previous\) \?\? previous,\s*\}\)[\s\S]*?const res = await loadModel\([\s\S]*?beforeRequest: replacePrevious,/,
  );
  assert.doesNotMatch(slotHook, /await unloadModel\(\{\s*model_path: audioSlotRoutingId\(previous\)/);
  assert.match(
    slotHook,
    /lastTtsLoadRequest\.current = \{\s*\.\.\.request,\s*gguf_variant: request\.gguf_variant \?\? res\.gguf_variant \?\? null,\s*\};[\s\S]*?\} catch \(error\) \{[\s\S]*?if \(\s*restore &&\s*pending\.requestStarted &&\s*isCurrent\(\) &&\s*shouldRestorePreviousModel\(error\)\s*\) \{[\s\S]*?pendingTtsLoad\.current = rollback;[\s\S]*?await loadModel\(restore\.request, \{\s*signal: rollback\.controller\.signal,[\s\S]*?\} finally \{/,
  );
  assert.match(
    slotHook,
    /restore = \{\s*label: audioModelLabel\(previous\),\s*request: audioRestoreRequest\(\s*statusRef\.current,\s*audioSlotRoutingId\(previous\) \?\? previous,\s*lastTtsLoadRequest\.current,/,
  );
  assert.match(slotHook, /lastTtsLoadVariant\.current,\s*\),\s*\};/);
  assert.match(slotHook, /lastTtsLoadVariant\.current = res\.gguf_variant \?\? ggufVariant \?\? null;/);
  assert.match(slotHook, /selectedSpeaker\.current =\s*res\.is_audio && res\.gguf_variant \? `\$\{loadedId\}:\$\{res\.gguf_variant\}` : loadedId;/);
  assert.equal(slotHook.match(/^\s*(?:pending|queued)\.ggufVariant,$/gm)?.length, 3);
  assert.equal(slotHook.match(/^\s*ggufVariant(?:: meta\.ggufVariant)?,$/gm)?.length, 6);
  assert.equal(slotHook.match(/^\s*meta\.ggufVariant,$/gm)?.length, 2);
  // A refused unload must stop the switch, or the busy old model keeps answering.
  assert.match(
    slotHook,
    /const replacePrevious = previous\s*\? \(\) =>\s*unloadModel\(\{\s*model_path: audioSlotRoutingId\(previous\) \?\? previous,\s*\}\)\s*: undefined;/,
  );
  assert.match(
    chatApi,
    /if \(!preparedToken\.proceed\)[\s\S]*?if \(options\?\.signal\?\.aborted\)[\s\S]*?await options\?\.beforeRequest\?\.\(\);\s*if \(options\?\.active && !options\.active\(\)\) throw new Error\("Model selection account changed\."\);\s*options\?\.onRequestStart\?\.\(\);/,
  );
  assert.match(
    slotHook,
    /const keepsChat = useChatRuntimeStore\.getState\(\)\.keepModelsLoaded;\s*const stopDecision = keepsChat\s*\? \{\s*proceed: true,\s*forceCancelActive: false,/,
  );
  assert.match(
    slotHook,
    /if \(!keepsChat\) \{\s*cancelPreStreamRunReservations\(stopDecision\.preStreamRunTokens\);\s*requestLocalPromptQueueStop\(stopDecision\.promptQueueThreadIds\);\s*\}/,
  );
  assert.match(
    slotHook,
    /const slotModel = audioSlotRoutingId\(activeModel\);[\s\S]*?const target = slotModel \?\? \(shown && audioEjectId\(shown\)\) \?\? activeModel;\s*const slotEject =\s*slotModel !== null \|\| \(statusRef\.current\?\.serving\?\.length \?\? 0\) > 1;/,
  );
  assert.match(
    slotHook,
    /if \(slotEject\) \{\s*requestScopedLocalPromptQueueStop\(stopDecision\.promptQueueThreadIds\);\s*\} else \{\s*cancelPreStreamRunReservations\(stopDecision\.preStreamRunTokens\);\s*requestLocalPromptQueueStop\(stopDecision\.promptQueueThreadIds\);\s*\}\s*await unloadModel\(\{\s*model_path: target,[\s\S]*?if \(!slotEject\) requestLocalPromptQueueStop\(\);/,
  );
  assert.match(slotHook, /const stopDecision = slotEject\s*\? await confirmStopRunningChatsIfNeeded\(\s*"Unloading this model",\s*"unloadOne",\s*target,/);
  assert.match(slotHook, /const evicted = evictedSlotsFrom\(res\);/);
  assert.match(slotHook, /resyncEvicted\(evicted, "audio"\);/);
});

test("under Off, the speech load says it unloads the chat model and offers to keep both", () => {
  assert.match(
    slotHook,
    /const replacesChat =\s*!useChatRuntimeStore\.getState\(\)\.keepModelsLoaded &&/,
  );
  assert.match(
    slotHook,
    /"Keep multiple models loaded is Off, so this unloads the chat model\."/,
  );
  assert.match(
    slotHook,
    // Owner only: a managed account cannot save the installation's mode.
    /action:\s*replacesChat && isAccountOwner\(\)\s*\? \{ label: "Keep both loaded", onClick: \(\) => void keepBothLoaded\(\) \}/,
  );
  assert.match(slotHook, /updateMultiModelMode\(\s*"fit",/);
});

test("the chat model's automatic loads keep the speech model loaded", () => {
  const loads =
    chatAdapter.match(
      /const loadResp = await loadModel\(\{[\s\S]*?\}\)/g,
    ) ?? [];
  assert.equal(loads.length, 2);
  for (const load of loads) assert.match(load, /alongside: true\b/);
  assert.equal(chatAdapter.match(/reportEvicted\(loadResp\);/g)?.length, 2);
  assert.match(
    chatAdapter,
    /toastEvicted\(slots\);\s*resyncEvicted\(slots, "chat"\);/,
  );
});

test("Keep multiple models loaded is read from every status, not only after Settings", () => {
  assert.match(
    chatRuntime,
    /syncKeepModelsLoaded\(statusRes\.multi_model_mode\);/,
  );
  assert.match(audioPage, /syncKeepModelsLoaded\(next\.multi_model_mode\);/);
});

test("the Audio page shows and runs its own speech model, not the chat model", () => {
  assert.match(
    audioPage,
    /const view = await describeAudioSlot\(\s*next,\s*\(model\) =>\s*getInferenceStatus\(undefined, model\),\s*selectedSpeaker\.current,\s*\);[\s\S]*?setAudioSlotModel\(view\.slotModel, view\.slotLabel, view\.status\.model_ref \?\? null\);\s*storyModelIs\(view\.status\.active_model \?\? null\);\s*setStatus\(view\.status\);/,
  );
  // Requests naming no model reach the active one, here the chat model.
  assert.match(
    audioApi,
    /return audioSlotModel \? \{ \.\.\.body, model: audioSlotModel \} : body;/,
  );
  assert.match(
    audioApi,
    /withAudioSlotModel\(\{\s*messages: \[\{ role: "user", content: text \}\],/,
  );
  assert.match(
    audioApi,
    /JSON\.stringify\(withAudioSlotModel\(buildAudioRunBody\(request\)\)\)/,
  );
});

test("Settings shows the loaded speech model and, under Off, how to keep both", () => {
  assert.match(
    voiceTab,
    /loadedTtsModel\s*\? t\("settings\.voice\.readAloud\.modelLoaded", \{\s*model: audioModelLabel\(loadedTtsModel\),/,
  );
  assert.match(
    voiceTab,
    /\{multiModelMode === "off" && isOwner \? \(\s*<SettingsRow\s*label=\{t\("settings\.voice\.readAloud\.keepBothLabel"\)\}/,
  );
  assert.match(voiceTab, /await updateMultiModelMode\(\s*"fit",/);
  assert.match(en, /modelLoaded: "\{model\} is loaded",/);
  assert.match(en, /keepBothAction: "Keep both loaded",/);
});

test("read-aloud and memory copy is clear in every language", () => {
  assert.match(en, /engineStudio: "Unsloth model",/);
  assert.match(
    en,
    /multiModelDescription: "Loading a chat, speech, image or video model unloads the other ones\.",/,
  );
  assert.match(
    en,
    /multiModelHint: "Covers chat, speech, image and video models\./,
  );
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  for (const file of readdirSync(dir)) {
    const locale = readSrc(`i18n/locales/${file}`);
    assert.doesNotMatch(
      locale,
      /replaces the chat model|load one in Speak/i,
      file,
    );
    const readAloud = locale.slice(locale.indexOf("readAloud: {"));
    const block = readAloud.slice(0, readAloud.indexOf("\n      },"));
    for (const key of [
      "modelLoaded",
      "keepBothLabel",
      "keepBothDescription",
      "keepBothAction",
    ]) {
      assert.match(block, new RegExp(`\\b${key}:`), `${file} ${key}`);
    }
    assert.match(block, /modelLoaded:[^\n]*\{model\}/, file);
    // Never "Studio" alone or "Unsloth Studio": Desktop shows these strings too.
    const engine = block.match(/engineStudio: "([^"]*)"/)?.[1] ?? "";
    assert.match(engine, /Unsloth/, file);
    assert.doesNotMatch(engine, /Studio/, file);
  }
});
