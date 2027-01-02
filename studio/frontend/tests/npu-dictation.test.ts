// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  resolveSttResidency,
  sttDownloadedArtifacts,
} from "../src/features/audio/audio-page-policy.ts";
import { NPU_STT_MODEL, npuSttModels } from "../src/features/audio/npu-speech.ts";
import {
  isAudioSttEngine,
  isKnownSttArtifactRepoId,
  sttEngineForRepoId,
  sttRepoIdForSidecarKey,
  sttSidecarKeyFor,
} from "../src/features/audio/stt-artifacts.ts";
import {
  STT_PICKER_MODELS,
  sttModelName,
  sttModelSize,
  sttPickerModels,
} from "../src/features/settings/stores/stt-model-catalog.ts";
import { readSrc } from "./helpers/kit.ts";

const on = { npu: { available: true, models: [NPU_STT_MODEL] } };

test("the NPU model is offered only while the backend can run it", () => {
  assert.deepEqual(npuSttModels({}), []);
  assert.deepEqual(npuSttModels({ npu: { available: false, models: [NPU_STT_MODEL] } }), []);
  assert.deepEqual(sttPickerModels([], npuSttModels({})), STT_PICKER_MODELS);
  assert.deepEqual(sttPickerModels([], npuSttModels(on)), [NPU_STT_MODEL, ...STT_PICKER_MODELS]);
  assert.equal((STT_PICKER_MODELS as readonly string[]).includes(NPU_STT_MODEL), false);
});

test("it is told apart from llama.cpp's build of the same model", () => {
  assert.equal(sttEngineForRepoId(NPU_STT_MODEL), "npu");
  assert.equal(sttEngineForRepoId("unslothai/Qwen3-ASR-1.7B-GGUF"), "mtmd");
  assert.notEqual(sttModelName(NPU_STT_MODEL), sttModelName("qwen3-asr-1.7b"));
  assert.equal(sttModelSize(NPU_STT_MODEL), "3.9 GB");
  assert.ok(isAudioSttEngine("npu"));
  assert.ok(isKnownSttArtifactRepoId(NPU_STT_MODEL));
  assert.equal(sttRepoIdForSidecarKey(sttSidecarKeyFor(NPU_STT_MODEL), "npu"), NPU_STT_MODEL);
});

test("the Transcribe page sees it downloaded and loaded", () => {
  const status = { npu: { downloaded_models: [NPU_STT_MODEL], loaded_model: NPU_STT_MODEL } };
  assert.deepEqual(sttDownloadedArtifacts(status, sttRepoIdForSidecarKey), [
    { repoId: NPU_STT_MODEL, sidecarKey: NPU_STT_MODEL, engine: "npu" },
  ]);
  assert.deepEqual(resolveSttResidency(status, null, false), {
    model: NPU_STT_MODEL,
    engine: "npu",
  });
});

test("the GPU or CPU choice is hidden for a model that only runs on the NPU", () => {
  const voiceTab = readSrc("features/settings/tabs/voice-tab.tsx");
  assert.match(
    voiceTab,
    /modelSttSupported && !isNpuSttModel\(sttModel\) \? \(\s*<SettingsRow\s*label=\{t\("settings\.voice\.dictation\.sttDeviceLabel"\)/,
  );
});
