// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  audioSamplingControlsApply,
  describeAudioSlot,
  isTtsAudioType,
  nativeAudioInstructionsKind,
} from "../src/features/audio/audio-page-policy.ts";
import {
  NPU_TTS_AUDIO_TYPE,
  npuTtsDownloaded,
  npuTtsForDownload,
  npuTtsModelFor,
  npuTtsRows,
} from "../src/features/audio/npu-speech.ts";
import { readSrc } from "./helpers/kit.ts";

const CUSTOM = "FastFlowLM/Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2";
const BASE = "FastFlowLM/Qwen3-TTS-12Hz-1.7B-Base-NPU2";
const listing = [
  { id: CUSTOM, downloaded: true },
  { id: BASE, downloaded: false },
];

test("each page offers its own NPU model, and none without the NPU", () => {
  const ids = (tool: string) => npuTtsRows(listing, tool).map(({ id }) => id);
  assert.deepEqual(ids("speak"), [CUSTOM]);
  assert.deepEqual(ids("clone"), [BASE]);
  assert.deepEqual(ids("music"), []);
  assert.deepEqual(npuTtsRows([], "speak"), []);
  assert.deepEqual(npuTtsRows(undefined, "speak"), []);
});

test("a model is found by its repo id and by its download", () => {
  assert.equal(npuTtsModelFor(CUSTOM.toLowerCase())?.tool, "speak");
  assert.equal(npuTtsModelFor("audio-cpp/Qwen3-TTS-12Hz-0.6B-Base-GGUF"), null);
  assert.equal(npuTtsModelFor(null), null);
  assert.equal(npuTtsForDownload("qwen3-tts-1.7b-base-FLM")?.id, BASE);
  assert.equal(npuTtsDownloaded(listing, CUSTOM), true);
  assert.equal(npuTtsDownloaded(listing, BASE), false);
  assert.equal(npuTtsDownloaded(undefined, CUSTOM), false);
});

test("the page treats it as speech that takes a style and its own sampling options", () => {
  assert.equal(isTtsAudioType(NPU_TTS_AUDIO_TYPE), true);
  assert.equal(nativeAudioInstructionsKind(NPU_TTS_AUDIO_TYPE), "voice");
  assert.equal(audioSamplingControlsApply(NPU_TTS_AUDIO_TYPE), false);
});

test("the Audio page finds it beside the chat model", async () => {
  const chat = {
    active_model: "npu/qwen3-0.6b-FLM",
    model_identifier: "npu/qwen3-0.6b-FLM",
    serving: ["npu/qwen3-0.6b-FLM", CUSTOM],
    serving_checkpoints: ["npu/qwen3-0.6b-FLM", CUSTOM],
  };
  const own = { ...chat, active_model: CUSTOM, model_identifier: CUSTOM, is_audio: true };
  const slot = await describeAudioSlot(
    chat as never,
    async (model) => (model === CUSTOM ? own : chat) as never,
  );
  assert.equal(slot.slotModel, CUSTOM);
  assert.equal(slot.status.active_model, CUSTOM);
});

test("loading it never asks to stop, or says it unloads, the chat", () => {
  const slot = readSrc("features/audio/hooks/use-audio-model-slot.ts");
  assert.match(slot, /const keepsChat = onNpu \|\| useChatRuntimeStore\.getState\(\)\.keepModelsLoaded;/);
  const loader = readSrc("features/chat/voice/speech-model-loader.ts");
  assert.match(loader, /const replacesChat = !onNpu && /);
});
