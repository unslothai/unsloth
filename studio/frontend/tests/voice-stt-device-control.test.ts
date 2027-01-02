// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const voiceTab = readSrc("features/settings/tabs/voice-tab.tsx");
const adapter = readSrc("features/chat/adapters/studio-model-dictation-adapter.ts");
const voiceStore = readSrc("features/settings/stores/voice-settings-store.ts");
const sttDeviceApi = readSrc("features/settings/api/stt-device.ts");
const root = readSrc("app/routes/__root.tsx");

test("changing the dictation device releases only this tab's model", () => {
  // Unscoped unload can drop a model this tab never owned.
  assert.match(
    voiceTab,
    /void unloadSttModel\(sttEngineFor\(sttModel\), sttModel, \{\s*wait: false,\s*\}\)/,
  );
});

test("switching device never kills a transcription being decoded", () => {
  // The default drains 30s, then releases, dropping the recording.
  assert.match(voiceTab, /wait: false/);
  assert.match(adapter, /if \(options\?\.wait === false\) params\.set\("wait", "false"\)/);
});

test("the unload API still takes the engine and model that scoping needs", () => {
  assert.match(
    adapter,
    /export function unloadSttModel\(\s*engine\?: SttEngine,\s*model\?: string,\s*options\?: \{ wait\?: boolean \},\s*\)/,
  );
  assert.match(adapter, /if \(model\) params\.set\("model", model\)/);
});

test("the device preference travels with every load and transcribe", () => {
  assert.match(adapter, /device: resolvedDevice/);
  assert.match(
    adapter,
    /params\.set\("device", options\.device \?\? settings\.sttDevice\)/,
  );
});

test("Load into is synced to the server for cold API STT loads", () => {
  assert.match(sttDeviceApi, /\/api\/settings\/stt-device/);
  assert.match(sttDeviceApi, /from "@\/features\/auth\/api"/);
  assert.match(sttDeviceApi, /pending = pending\s*\.then\(/);
  assert.match(
    voiceStore,
    /set\(\{ sttDevice \}\);\s*\/\/[^\n]*\n\s*syncSttDevicePreference\(sttDevice\)/,
  );
  assert.doesNotMatch(voiceStore, /onRehydrateStorage/);
  assert.match(
    root,
    /function SttDeviceSyncMount[\s\S]*?hasSettledAuthSession\(\)[\s\S]*?if \(!settled\) return;[\s\S]*?reconcileSttDevicePreference\(/,
  );
  assert.match(root, /useVoiceSettingsStore\.setState\(\{ sttDevice \}\)/);
  assert.match(
    sttDeviceApi,
    /if \(state\.saved\) \{\s*adopt\([\s\S]*?else if \(local !== "auto"\) \{\s*syncSttDevicePreference\(local[,)]/,
  );
  assert.match(root, /<SttDeviceSyncMount \/>/);
});

test("the GPU can be chosen by hand, and Auto says when the chat model keeps it", () => {
  assert.match(voiceTab, /<SelectItem value="gpu" data-testid="stt-device-gpu">/);
  assert.match(voiceTab, /setSttYieldedGpu\(engineStatus\.yielded_gpu === true\)/);
  assert.match(
    voiceTab,
    /sttYieldedGpu && sttPhase === "ready"\s*\? `\$\{t\("settings\.voice\.dictation\.sttDeviceBesideChat"\)\}\$\{\s*SLOW_ON_CPU\.test\(sttModel\)/,
  );
  const slow = new RegExp(voiceTab.match(/SLOW_ON_CPU = \/(.+)\/i;/)![1], "i");
  for (const id of ["large-v3-turbo", "large-v3", "openai/whisper-medium", "unslothai/whisper-large-v3-GGUF"]) {
    assert.ok(slow.test(id), id);
  }
  for (const id of ["small", "tiny", "openai/whisper-small", "audio-cpp/audio.cpp-gguf/Parakeet-TDT-0.6B-v3-GGUF", "qwen3-asr-0.6b"]) {
    assert.ok(!slow.test(id), id);
  }
  // A choice saved on the server must not fall back to Auto here.
  assert.match(voiceStore, /value === "cpu" \|\| value === "gpu" \? value : DEFAULT_STT_DEVICE/);
  assert.match(sttDeviceApi, /adopt\(state\.device\)/);
});
