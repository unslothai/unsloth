// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const LOADED = readSrc("features/loaded-models/loaded-models-api.ts");

test("deep research runs on the selected quant's copy", () => {
  const call = ADAPTER.slice(ADAPTER.indexOf("buildResearchInferenceRequest({"));
  assert.match(
    call.slice(0, 400),
    /checkpoint: pinnedCheckpoint\(\s*servedCheckpoint\(\s*runtime\.loadedModels,\s*selectedCheckpoint,\s*runtime\.activeGgufVariant,\s*\),\s*runtime\.activeGgufVariant,\s*\)/,
  );
});

test("the loaded panel scopes the active row's stop check to its quant", () => {
  const eject = LOADED.slice(LOADED.indexOf("async function ejectChatRow("));
  assert.match(
    eject.slice(0, 400),
    /confirmStopRunningChatsIfNeeded\(\s*"Unloading this model",\s*"unloadOne",\s*entry\.label \?\? entry\.name,\s*\)/,
  );
});

const MONITOR = readSrc("features/api-monitor/api-monitor-page.tsx");
const RUNTIME = readSrc("features/chat/hooks/use-chat-model-runtime.ts");

test("the API monitor marks the primary's own quant active, not the first copy of its repo", () => {
  const served = MONITOR.slice(MONITOR.indexOf("function servedModels("));
  assert.match(served, /const \{ id: activeId, ggufVariant: activeQuant \} = monitorSelection\(/);
  assert.match(served, /ggufVariantsMatch\(model\.quant, activeQuant\)/);
});

test("the API monitor lists a local primary once, under the monitor's name, not its path", () => {
  const served = MONITOR.slice(MONITOR.indexOf("function servedModels("));
  // By checkpoint only when no row carries the monitor's id, so a kept slot never outranks it.
  assert.match(served, /const named = loaded\.some\(byId\)\s*\?\s*byId/);
  assert.match(served, /checkpointNamesMonitor\(model\.checkpoint \?\? model\.id, activeId\)/);
  assert.match(served, /name: byPath\s*\?\s*activeModel/);
  assert.match(served, /id: byPath \? activeId : monitorSelection\(model\.id\)\.id,/);
  const overlay = readSrc("features/api-monitor/api-monitor-overlay.tsx");
  // Only the entry `active` names: Chat's resident can be a kept slot.
  assert.match(
    overlay,
    /modelIdsMatch\(publicModelId\(model\.checkpoint \?\? model\.id\), activeId\) &&\s*modelIdsMatch\(model\.checkpoint \?\? model\.id, residentCheckpoint\)/,
  );
});

test("the API page's Run settings open on the live config Chat holds for the monitor's model", () => {
  const controls = readSrc("features/api-monitor/components/api-model-load-controls.tsx");
  assert.match(
    controls,
    /activeModelCheckpoint:\s*runtimeIsResident && runtimeCheckpoint === residentCheckpoint\s*\?\s*runtimeCheckpoint\s*:\s*null,/,
  );
  const picker = readSrc("components/assistant-ui/composer-model-picker/composer-model-picker.tsx");
  // Either id: a Hub row matches the public id, the Run settings target Chat's path.
  assert.match(picker, /\[checkpoint, source\?\.activeModelCheckpoint\]\.some\(/);
});

test("adopting a model loaded elsewhere drops the previous file grant", () => {
  // Run settings would otherwise reload the granted file instead of the adopted model.
  // Keyed on the name alone: the post-load read of a file pick brings its first quant.
  assert.match(
    RUNTIME,
    /if \(checkpointId !== selectedCheckpoint\) \{\s*useChatRuntimeStore\.setState\(\{\s*activeNativePathToken: null,\s*activeNativePathExpiresAtMs: null,/,
  );
  const hub = readSrc("features/hub/hub-page.tsx");
  assert.match(
    hub,
    /setCheckpoint: \(checkpointId, ggufVariant\) => \{[^}]*if \(checkpointId !== store\.params\.checkpoint\) \{\s*useChatRuntimeStore\.setState\(\{\s*activeNativePathToken: null,/,
  );
});

test("a settings reload checks the chats of the quant it reloads", () => {
  assert.match(
    RUNTIME,
    /touchesOnlySelected\s*\?\s*servedCheckpoint\(loadedNow, modelId, ggufVariant\)/,
  );
});

const CONTROLS = readSrc("features/api-monitor/components/api-model-load-controls.tsx");

test("the API picker shares Chat's live settings only for the same quant", () => {
  const resident = CONTROLS.slice(CONTROLS.indexOf("const runtimeIsResident ="));
  assert.match(
    resident.slice(0, 400),
    /!\(runtimeVariant && activeGgufVariant\) \|\|\s*ggufVariantsMatch\(runtimeVariant, activeGgufVariant\)/,
  );
});

const TRANSLATE = readSrc("features/translate/translate-runner.ts");

test("translate in Chat-model mode runs on the selected quant's copy", () => {
  const fn = TRANSLATE.slice(TRANSLATE.indexOf("async function chatModel("));
  assert.match(fn, /useChatModel: modelId === CHAT_TRANSLATE_MODEL/);
  assert.match(fn, /servedCheckpoint\(loadedModels, picked, activeGgufVariant\)/);
  assert.match(fn, /getInferenceStatus\(signal, served \|\| undefined\)/);
  assert.match(fn, /const pinned = pinnedCheckpoint\(served, activeGgufVariant\);/);
  assert.match(fn, /return pinned !== picked \? pinned : status\.active_model;/);
});

test("the Hub's resident status read names the selected quant", () => {
  const hub = readSrc("features/hub/hub-page.tsx");
  assert.match(hub, /servedCheckpoint\(loadedModels, selected, activeGgufVariant\)/);
});

test("API examples name the selected quant when two of its repo are loaded", () => {
  const examples = readSrc("features/settings/components/usage-examples.tsx");
  assert.match(
    examples,
    /sameBase\.find\(\s*\(m\) =>\s*ggufVariant && m\.quant\?\.toLowerCase\(\) === ggufVariant\.toLowerCase\(\),?\s*\) \?\? sameBase\[0\]/,
  );
});
