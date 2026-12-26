// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  connectionSpeechModels,
  firstVoice,
  OPENAI_FALLBACK_SPEECH_MODELS,
  speechModelAbout,
  speechModelOrder,
} from "../src/features/audio/speak-connection-models.ts";
import { readSrc } from "./helpers/kit.ts";

function modelIds(...args: Parameters<typeof connectionSpeechModels>): string[] {
  return connectionSpeechModels(...args).map(({ id }) => id);
}

const beforeShutdown = Date.UTC(2032, 4, 10, 23, 59);
const shutdown = Date.UTC(2032, 4, 11);
const realtimeModel = "gpt-realtime-2.1-mini";
const liveCatalog = [
  { id: realtimeModel, max_speed: 1.5 },
  { id: "tts-1", max_speed: 4, shutdown_date: "2032-05-11" },
];

test("a server without the default voice begins with its own first voice", () => {
  const voices = (...ids: string[]) => ids.map((id) => ({ id }));
  assert.equal(firstVoice(voices("af_heart", "am_adam")), "af_heart");
  assert.equal(firstVoice(voices("ash", "alloy")), "alloy");
  assert.equal(firstVoice([]), "alloy");
});

test("a direct OpenAI connection uses its live catalog and the catalog's shutdown date", () => {
  const connection = { providerType: "openai", models: ["gpt-5.5", "gpt-4o-mini-tts"] };
  assert.deepEqual(connectionSpeechModels(connection, liveCatalog, beforeShutdown), liveCatalog);
  assert.deepEqual(modelIds(connection, liveCatalog, shutdown), [realtimeModel]);
  assert.deepEqual(modelIds(connection, [], beforeShutdown), []);
});

test("the built-in OpenAI speech models drop the retired ones after their shutdown date", () => {
  const connection = { providerType: "openai", models: [] };
  assert.deepEqual(
    modelIds(connection, OPENAI_FALLBACK_SPEECH_MODELS, Date.UTC(2027, 0, 5, 23, 59)),
    [realtimeModel, "gpt-4o-mini-tts", "tts-1", "tts-1-hd"],
  );
  assert.deepEqual(
    modelIds(connection, OPENAI_FALLBACK_SPEECH_MODELS, Date.UTC(2027, 0, 6)),
    [realtimeModel],
  );
});

test("a self-hosted connection offers the models it lists; hosted chat providers none", () => {
  assert.deepEqual(
    modelIds({ providerType: "custom", models: ["kokoro"] }),
    ["kokoro"],
  );
  assert.deepEqual(
    modelIds({
      providerType: "custom",
      models: [
        "speaches-ai/Kokoro-82M-v1.0-ONNX",
        "Systran/faster-whisper-tiny",
        "nvidia/parakeet-tdt-0.6b-v3",
        "Qwen/Qwen3-ASR-0.6B",
      ],
    }),
    ["speaches-ai/Kokoro-82M-v1.0-ONNX"],
  );
  assert.deepEqual(
    modelIds({
      providerType: "mistral",
      models: ["mistral-large"],
    }),
    [],
  );
});

test("an OpenAI-typed Azure connection offers its deployment names", () => {
  assert.deepEqual(
    modelIds({
      providerType: "openai",
      baseUrl: "https://studio.openai.azure.com/openai/v1",
      models: ["speech-prod"],
    }),
    ["speech-prod"],
  );
  assert.deepEqual(
    modelIds(
      {
        providerType: "openai",
        baseUrl: "https://api.openai.com/v1",
        models: ["gpt-5.5"],
      },
      liveCatalog,
      shutdown,
    ),
    [realtimeModel],
  );
});

test("a connection offers only the models that look like speech models", () => {
  assert.deepEqual(
    modelIds({
      providerType: "ollama",
      models: ["qwen3:8b", "llama3.2:3b"],
    }),
    [],
  );
  assert.deepEqual(
    modelIds({
      providerType: "custom",
      baseUrl: "https://openrouter.ai/api/v1",
      models: ["qwen3:8b", "gpt-4o", "kokoro"],
    }),
    ["kokoro"],
  );
  assert.deepEqual(
    modelIds({
      providerType: "openai",
      baseUrl: "https://openrouter.ai/api/v1",
      models: [
        "openai/gpt-4o",
        "meta-llama/llama-3.3-70b-instruct",
        "media-7b",
      ],
    }),
    [],
  );
  assert.deepEqual(
    modelIds({
      providerType: "vllm",
      models: ["hexgrad/Kokoro-82M", "Qwen/Qwen3-8B"],
    }),
    ["hexgrad/Kokoro-82M"],
  );
  assert.deepEqual(
    modelIds({
      providerType: "custom",
      models: [
        "canopylabs/orpheus-3b-0.1-ft",
        "nari-labs/Dia-1.6B",
        "sesame/csm-1b",
        "suno/bark-small",
        "SWivid/F5-TTS",
        "coqui/XTTS-v2",
        "claudia-7b",
      ],
    }),
    [
      "canopylabs/orpheus-3b-0.1-ft",
      "nari-labs/Dia-1.6B",
      "sesame/csm-1b",
      "suno/bark-small",
      "SWivid/F5-TTS",
      "coqui/XTTS-v2",
    ],
  );
});

test("an owner-shared OpenAI connection offers only the speech models the owner allowed", () => {
  const shared = {
    providerType: "openai",
    models: ["gpt-5.5", "tts-1"],
    sharedByOwner: true,
  };
  assert.deepEqual(modelIds(shared, liveCatalog, beforeShutdown), ["tts-1"]);
  assert.deepEqual(modelIds(shared, liveCatalog, shutdown), []);
  assert.deepEqual(
    modelIds({ ...shared, models: [...shared.models, realtimeModel] }, liveCatalog, shutdown),
    [realtimeModel],
  );
});

test("a Remote Unsloth connection offers the speech models it serves (#23595)", () => {
  assert.deepEqual(
    modelIds({
      providerType: "unsloth_studio",
      models: ["Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF", "Piper-TTS-GGUF", "unsloth/Qwen3-0.6B-GGUF"],
    }),
    ["Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF", "Piper-TTS-GGUF"],
  );
});

test("OpenAI voice models say what they are for and when they end", () => {
  assert.equal(speechModelOrder("gpt-realtime-2.1-mini"), 0);
  assert.equal(speechModelOrder("kokoro"), undefined);
  assert.match(speechModelAbout({ id: "tts-1", max_speed: 4, shutdown_date: "2027-01-06" }) ?? "", /drafts\. Ends .*2027/);
  assert.equal(speechModelAbout({ id: "kokoro", max_speed: 4 }), undefined);
});

test("Speak says that the connection may charge, not whose account pays", () => {
  const page = readSrc("features/audio/pages/speak-page.tsx").replace(/\s+/g, " ");
  assert.doesNotMatch(page, /your account/);
  assert.match(page, /Your text goes there, and it may charge for each clip\./);
});
