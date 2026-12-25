// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as voiceModels from "../src/features/chat/voice/voice-models.ts";

const {
  VOICE_CHAT_MODEL_VOICE,
  VOICE_DEFAULT_TTS_MODEL,
  chatModelCannotSpeakKey,
  isLfmSpeechGguf,
  lfmGgufLoadNotice,
} = voiceModels;

test("LFM3 Audio and Omni GGUFs are told apart from the safetensors models that speak", () => {
  assert.equal(isLfmSpeechGguf("LiquidAI/LFM3-Audio-2B-GGUF"), true);
  assert.equal(isLfmSpeechGguf("unsloth/LFM3-Omni-2B-GGUF"), true);
  assert.equal(isLfmSpeechGguf("C:\\models\\LFM3-Audio-2B-GGUF\\LFM3-Audio-2B-Q8_0.gguf"), true);
  assert.equal(isLfmSpeechGguf("LiquidAI/LFM3-Audio-2B"), false);
  assert.equal(isLfmSpeechGguf("LiquidAI/LFM3-1.7B-GGUF"), false);
  assert.equal(isLfmSpeechGguf(VOICE_DEFAULT_TTS_MODEL), false);
  assert.equal(chatModelCannotSpeakKey("LiquidAI/LFM3-Audio-2B-GGUF"), "voicePanel.lfmGgufCannotSpeak");
  assert.equal(chatModelCannotSpeakKey("unsloth/Qwen3-4B-GGUF"), "voicePanel.chatModelCannotSpeak");
});

test("a chat load of the LFM3-Audio GGUF says audio.cpp made it a voice", () => {
  const base = {
    id: "LiquidAI/LFM3-Audio-2B-GGUF",
    speaks: false,
    audioType: "audiocpp_tts",
    voiceModeOn: false,
    selectedVoiceModelId: VOICE_DEFAULT_TTS_MODEL,
  };
  assert.equal(lfmGgufLoadNotice(base), true);
  // An Omni GGUF on llama.cpp chats fine: only voice use needs the notice.
  const omni = { ...base, id: "unsloth/LFM3-Omni-2B-GGUF", audioType: null };
  assert.equal(lfmGgufLoadNotice(omni), false);
  assert.equal(lfmGgufLoadNotice({ ...omni, voiceModeOn: true }), true);
  assert.equal(lfmGgufLoadNotice({ ...omni, selectedVoiceModelId: VOICE_CHAT_MODEL_VOICE }), true);
  assert.equal(lfmGgufLoadNotice({ ...base, speaks: true }), false);
  assert.equal(lfmGgufLoadNotice({ ...base, id: "LiquidAI/LFM3-Audio-2B" }), false);
});

test("picking the chat model's voice on an LFM3 GGUF fails with the GGUF message", async () => {
  const slot = loadWithStubs<typeof import("../src/features/chat/voice/voice-slot.ts")>(
    new URL("../src/features/chat/voice/voice-slot.ts", import.meta.url),
    {
      "@/features/chat/api/chat-api": {
        getInferenceStatus: async () => ({ speaks: false, model_identifier: "LiquidAI/LFM3-Audio-2B-GGUF" }),
        loadModel: async () => ({}),
        unloadModel: async () => ({}),
      },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => ({ params: { checkpoint: "LiquidAI/LFM3-Audio-2B-GGUF" } }) },
      },
      "@/features/hub/stores/hf-token-store": { getHfToken: () => null, hfApiToken: () => null },
      "@/i18n": { translate: (key: string) => key },
      "./voice-models": voiceModels,
    },
  );
  await assert.rejects(slot.loadVoice(VOICE_CHAT_MODEL_VOICE), /voicePanel\.lfmGgufCannotSpeak/);
});
