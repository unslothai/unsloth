// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Read aloud on the Unsloth model engine speaks with the loaded speech model (named, so one kept
// beside the chat model answers), in a saved Audio voice, and keeps clips out of Speak's history.

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";

import * as speechText from "../src/features/chat/voice/speech-text.ts";
import * as ttsChunkPlan from "../src/features/chat/voice/tts-chunk-plan.ts";
import * as paddedReply from "../src/lib/padded-reply.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

import * as modelCatalog from "../src/features/settings/api/openai-model-catalog.ts";
import * as formatError from "../src/lib/format-fastapi-error.ts";
import { readSrc } from "./helpers/kit.ts";

type Adapter = {
  generateStudioTtsAudio: (
    text: string,
    signal?: AbortSignal,
    voiceId?: string,
    speechModel?: { path: string; variant?: string; automatic: boolean },
    voiceMode?: { model: string; voiceId: string },
  ) => Promise<string>;
  requestReplySpeech: (text: string, model: string, signal: AbortSignal) => Promise<string>;
};

type Reply = { status: number; body: unknown };

const KOKORO = "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF";
const CLONER = "audio-cpp/audio.cpp-gguf/PocketTTS-GGUF";

// Not the real ceiling, so a copy of the number in the adapter fails the body check.
const MAX_TOKENS = 1234;

/** The adapter with the voice setting faked and a fetch that logs each body. */
function load(
  voiceId: string,
  reply: Reply = { status: 200, body: { audio: { data: "UklGRg==" } } },
  // GET /api/inference/loaded-models: the listing, or an Error for a failed request.
  models: unknown = { data: [] },
  builtin: {
    voices?: Record<string, string>;
    lastModel?: string;
    loadedAs?: string;
    pickedDuringLoad?: string;
  } = {},
) {
  const listed: string[] = [];
  const posted: Record<string, unknown>[] = [];
  const setVoiceIds: string[] = [];
  const lastModels: string[] = [];
  const warnings: string[] = [];
  let settingsReads = 0;
  const adapter = loadWithStubs<Adapter>(
    new URL(
      "../src/features/chat/adapters/studio-speech-synthesis-adapter.ts",
      import.meta.url,
    ),
    {
      "@/features/auth": {
        authFetch: async (input: string, init?: { body?: string; headers?: HeadersInit }) => {
          if (!init?.body) {
            listed.push(input);
            if (input !== "/api/inference/loaded-models") {
              throw new Error(`unexpected listing ${input}`);
            }
            if (models instanceof Error) throw models;
            return { ok: true, status: 200, json: async () => models };
          }
          posted.push(JSON.parse(init?.body ?? "{}"));
          assert.equal(new Headers(init.headers).get("X-Unsloth-Padded-Reply"), "1");
          return new Response(`  ${JSON.stringify(reply.body)}`, { status: reply.status });
        },
      },
      "../../settings/api/openai-model-catalog": modelCatalog,
      "@/lib/format-fastapi-error": formatError,
      "@/lib/padded-reply": paddedReply,
      "../search-images/search-images": {
        stripSearchImageTokens: (text: string) => text,
      },
      "../voice/speech-text": speechText,
      "../voice/linux-system-voice": { canProbeLinuxVoice: () => false },
      "../voice/speech-routing": { routeSpeech: () => null, speechIsAutomatic: () => false },
      "../voice/read-aloud-selection": { takeReadSelection: () => null },
      "../voice/speech-model-loader": { ensureSpeechModel: async () => builtin.loadedAs ?? "", SpeechModelNotLoadedError: class extends Error {} },
      "../voice/tts-chunk-plan": ttsChunkPlan,
      "../utils/speech-text": {
        markdownToSpeechText: (text: string) => text,
      },
      "../stores/external-providers-store": {
        useExternalProvidersStore: { getState: () => ({}) },
      },
      "../api/providers-api": { encryptProviderApiKey: async () => "" },
      "../external-providers": { getExternalProviderApiKey: () => "" },
      "@/features/settings/stores/voice-settings-store": {
        useVoiceSettingsStore: {
          getState: () => ({
            ttsStudioVoiceId:
              settingsReads++ > 0 && builtin.pickedDuringLoad !== undefined
                ? builtin.pickedDuringLoad
                : voiceId,
            setTtsStudioVoiceId: (value: string) => setVoiceIds.push(value),
            ttsStudioBuiltinVoices: builtin.voices ?? {},
            ttsStudioLastModel: builtin.lastModel ?? "",
            setTtsStudioLastModel: (value: string) => lastModels.push(value),
          }),
        },
      },
      "@/lib/toast": {
        toast: {
          error: () => {},
          warning: (message: string) => warnings.push(message),
        },
      },
      "@/features/audio/audio-workspace-constants": {
        TTS_MAX_TOKENS: MAX_TOKENS,
      },
    },
  );
  return { adapter, listed, posted, setVoiceIds, warnings, lastModels };
}

test("read aloud keeps its clip out of history and speaks in the model's voice by default", async () => {
  const { adapter, posted } = load("");
  assert.equal(
    await adapter.generateStudioTtsAudio("hello"),
    "data:audio/wav;base64,UklGRg==",
  );
  assert.deepEqual(posted, [
    {
      messages: [{ role: "user", content: "hello" }],
      stream: false,
      persist: false,
      max_tokens: MAX_TOKENS,
    },
  ]);
});

test("read aloud reports a failure that arrives after the padded reply started", async () => {
  const { adapter } = load("", {
    status: 200,
    body: { _deferred_error: { status_code: 500, detail: "the speech engine stopped" } },
  });
  await assert.rejects(adapter.generateStudioTtsAudio("hello"), /the speech engine stopped/);
});

test("a chat reply is read by the model that wrote it, even with a saved voice only a cloner can use", async () => {
  const signal = new AbortController().signal;
  const { adapter, listed, posted } = load("8f2c", undefined, undefined, { voices: { [KOKORO.toLowerCase()]: "af_heart" } });
  assert.equal(await adapter.requestReplySpeech("hello", KOKORO, signal), "UklGRg==");
  assert.deepEqual(listed, []);
  assert.deepEqual(posted, [
    {
      messages: [{ role: "user", content: "hello" }],
      stream: false,
      persist: false,
      max_tokens: MAX_TOKENS,
      model: KOKORO,
      voice: "af_heart",
    },
  ]);
  const refused = load("", { status: 400, body: { detail: "No model loaded." } });
  await assert.rejects(refused.adapter.requestReplySpeech("hello", KOKORO, signal), /HTTP 400/);
  const late = load("", { status: 200, body: { _deferred_error: { status_code: 500, detail: "stopped" } } });
  await assert.rejects(late.adapter.requestReplySpeech("hello", KOKORO, signal), /HTTP 500/);
});

test("read aloud warns only when the speech stops before the end of the reply", async () => {
  const spoken = async (finishReason: string, automatic: boolean) => {
    const { adapter, warnings } = load("", {
      status: 200,
      body: {
        audio: { data: "UklGRg==" },
        choices: [{ finish_reason: finishReason }],
      },
    });
    if (automatic) {
      await adapter.requestReplySpeech("a reply", KOKORO, new AbortController().signal);
      return warnings;
    }
    assert.equal(
      await adapter.generateStudioTtsAudio("a reply"),
      "data:audio/wav;base64,UklGRg==",
    );
    return warnings;
  };
  for (const automatic of [false, true]) {
    const cut = await spoken("length", automatic);
    assert.equal(cut.length, 1);
    assert.match(cut[0], /before the end of the reply/);
    assert.deepEqual(await spoken("stop", automatic), []);
  }
});

test("a clip cut at the length limit in voice mode is not called read aloud", async () => {
  const { adapter, warnings } = load("", {
    status: 200,
    body: { audio: { data: "UklGRg==" }, choices: [{ finish_reason: "length" }] },
  });
  await adapter.generateStudioTtsAudio("a sentence", undefined, undefined, undefined, { model: KOKORO, voiceId: "" });
  assert.equal(warnings.length, 1);
  assert.doesNotMatch(warnings[0], /read aloud/i);
});

test("read aloud sends the saved voice chosen in Settings", async () => {
  const { adapter, posted } = load("8f2c");
  await adapter.generateStudioTtsAudio("hello");
  assert.equal(posted[0].voice_id, "8f2c");
  assert.equal(posted[0].persist, false);
});

test("voice mode names its own voice model and saved voice, not read aloud's", async () => {
  const { adapter, posted } = load("8f2c");
  await adapter.generateStudioTtsAudio("hi", undefined, undefined, undefined, {
    model: "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
    voiceId: "",
  });
  assert.equal(posted[0].model, "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF");
  assert.equal("voice_id" in posted[0], false);
  await adapter.generateStudioTtsAudio("hi", undefined, undefined, undefined, {
    model: "audio-cpp/audio.cpp-gguf/PocketTTS-GGUF",
    voiceId: "77aa",
  });
  assert.equal(posted[1].voice_id, "77aa");
});

test("voice mode takes neither read aloud's built-in speaker nor its last model", async () => {
  const { adapter, posted, lastModels } = load("", undefined, undefined, {
    voices: { [KOKORO.toLowerCase()]: "af_heart" },
  });
  await adapter.generateStudioTtsAudio("hi", undefined, undefined, undefined, { model: KOKORO, voiceId: "" });
  assert.equal("voice" in posted[0], false);
  assert.deepEqual(lastModels, []);
});

test("voice mode leaves read aloud's saved voice alone when its own is gone", async () => {
  const { adapter, setVoiceIds } = load("8f2c", {
    status: 404,
    body: { detail: "That saved voice no longer exists." },
  });
  await assert.rejects(
    adapter.generateStudioTtsAudio("hello", undefined, undefined, undefined, { model: "m", voiceId: "77aa" }),
  );
  assert.deepEqual(setVoiceIds, []);
});

test("a deleted saved voice goes back to the model's own voice", async () => {
  const { adapter, setVoiceIds } = load("8f2c", {
    status: 404,
    body: { detail: "That saved voice no longer exists." },
  });
  await assert.rejects(
    adapter.generateStudioTtsAudio("hello"),
    /no longer exists.*model's own voice/,
  );
  assert.deepEqual(setVoiceIds, [""]);
});

test("a 404 that is not about the voice keeps the choice", async () => {
  const { adapter, setVoiceIds } = load("8f2c", {
    status: 404,
    body: { detail: "Model not found" },
  });
  await assert.rejects(
    adapter.generateStudioTtsAudio("hello"),
    /Model not found/,
  );
  assert.deepEqual(setVoiceIds, []);
});

test("a model that cannot clone says how to fix it, and keeps the choice", async () => {
  const { adapter, setVoiceIds } = load("8f2c", {
    status: 400,
    body: { detail: "Load a model that can clone a voice." },
  });
  await assert.rejects(
    adapter.generateStudioTtsAudio("hello"),
    /can't use saved voices.*Settings → Voice/,
  );
  assert.deepEqual(setVoiceIds, []);
});

test("no model loaded points at Audio instead of a model name", async () => {
  const { adapter } = load("", {
    status: 400,
    body: { detail: "No model loaded." },
  });
  await assert.rejects(
    adapter.generateStudioTtsAudio("hello"),
    /^Error: No Unsloth speech model is loaded\. Open Audio › Text to Speech/,
  );
});

test("read aloud names the loaded speech model, so one beside the chat model answers", async () => {
  const { adapter, posted } = load("", undefined, {
    data: [
      { id: "unsloth/Qwen3-1.7B-GGUF", loaded: true, task: "text-generation" },
      {
        id: "music",
        loaded: true,
        task: "text-to-speech",
        audio_workflows: ["music"],
      },
      {
        id: "on-disk",
        loaded: false,
        task: "text-to-speech",
        audio_workflows: ["speak"],
      },
      {
        id: KOKORO,
        loaded: true,
        task: "text-to-speech",
        audio_workflows: ["speak"],
      },
    ],
  });
  await adapter.generateStudioTtsAudio("hello");
  assert.equal(posted[0].model, KOKORO);
});

test("read aloud lists only loaded models, never the full catalog", async () => {
  const { adapter, listed, posted } = load("", undefined, {
    data: [
      {
        id: KOKORO,
        loaded: true,
        task: "text-to-speech",
        audio_workflows: ["speak"],
      },
    ],
  });
  await adapter.generateStudioTtsAudio("hello");
  assert.deepEqual(listed, ["/api/inference/loaded-models"]);
  assert.equal(posted[0].model, KOKORO);
});

test("a saved voice prefers a loaded model that can clone", async () => {
  const { adapter, posted } = load("8f2c", undefined, {
    data: [
      {
        id: KOKORO,
        loaded: true,
        task: "text-to-speech",
        audio_workflows: ["speak"],
      },
      {
        id: CLONER,
        loaded: true,
        task: "text-to-speech",
        audio_workflows: ["speak", "clone"],
      },
    ],
  });
  await adapter.generateStudioTtsAudio("hello");
  assert.equal(posted[0].model, CLONER);
  assert.equal(posted[0].voice_id, "8f2c");
});

test("no listing or no loaded speech model leaves the request on the active model", async () => {
  for (const models of [
    new Error("offline"),
    { data: [] },
    { detail: "nope" },
  ]) {
    const { adapter, posted } = load("", undefined, models);
    await adapter.generateStudioTtsAudio("hello");
    assert.equal("model" in posted[0], false);
  }
});

test("a named speech model that was unloaded says to load it again", async () => {
  // The server nests this refusal ({detail: {error: {message}}}); a plain string read showed
  // "[object Object]".
  const { adapter } = load(
    "",
    {
      status: 404,
      body: {
        detail: {
          error: {
            message: `The model '${KOKORO}' is downloaded but not loaded, and 'Switch model by request' is off.`,
            type: "invalid_request_error",
          },
        },
      },
    },
    {
      data: [
        {
          id: KOKORO,
          loaded: true,
          task: "text-to-speech",
          audio_workflows: ["speak"],
        },
      ],
    },
  );
  await assert.rejects(
    adapter.generateStudioTtsAudio("hello"),
    /^Error: The Unsloth speech model for read aloud is no longer loaded\. Load it again in Audio › Text to Speech/,
  );
});

test("read-aloud errors name the Text to Speech page, not Speak", () => {
  const source = readSrc(
    "features/chat/adapters/studio-speech-synthesis-adapter.ts",
  );
  assert.doesNotMatch(source, /load one in Speak|in Audio, or/);
});

test("the voice setting persists and Settings lists saved voices for the studio engine", () => {
  const store = readSrc("features/settings/stores/voice-settings-store.ts");
  assert.match(
    store,
    /ttsStudioVoiceId: asString\(saved\?\.ttsStudioVoiceId, ""\),/,
  );
  const tab = readSrc("features/settings/tabs/voice-tab.tsx");
  assert.match(
    tab,
    /if \(effectiveTtsEngine === "studio"\) \{\s*void useAudioVoicesStore\.getState\(\)\.refresh\(\);/,
  );
  // A voice deleted on the Audio page is cleared once the list is known.
  assert.match(
    tab,
    /if \(!ttsStudioVoiceId \|\| !savedVoicesListed \|\| hasSelectedStudioVoice\) \{[\s\S]*?\.confirmGone\(ttsStudioVoiceId\)[\s\S]*?if \(gone && !cancelled\) setTtsStudioVoiceId\(""\);/,
  );
  assert.match(
    tab,
    /studioVoiceDefault[\s\S]*?builtinVoices\.map\([\s\S]*?savedVoices\.map\(/,
  );
  // The stored choice stays visible while the list is loading or failed to load.
  assert.match(
    tab,
    /\{ttsStudioVoiceId && !hasSelectedStudioVoice \? \(\s*<SelectItem value=\{`saved:\$\{ttsStudioVoiceId\}`\}>\s*\{t\("settings\.voice\.readAloud\.studioVoiceSaved"\)\}/,
  );
});

test("no read-aloud copy names a model the user may not have", () => {
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  for (const file of readdirSync(dir)) {
    assert.doesNotMatch(readSrc(`i18n/locales/${file}`), /Orpheus/, file);
  }
  assert.doesNotMatch(
    readSrc("features/chat/adapters/studio-speech-synthesis-adapter.ts"),
    /Orpheus/,
  );
});

test("a saved voice can read aloud with a loaded clone-only model", async () => {
  const { adapter, posted } = load("8f2c", undefined, {
    data: [
      {
        id: CLONER,
        loaded: true,
        task: "text-to-speech",
        audio_workflows: ["clone"],
      },
    ],
  });
  await adapter.generateStudioTtsAudio("hello");
  assert.equal(posted[0].model, CLONER);
});

const QWEN = "unsloth/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF";
const speaking = (id: string) => ({
  data: [{ id, loaded: true, task: "text-to-speech", audio_workflows: ["speak"] }],
});

test("read aloud speaks the built-in speaker chosen for the loaded model", async () => {
  const { adapter, posted, lastModels } = load("", undefined, speaking(`${QWEN}:Q8_0`), {
    voices: { [modelCatalog.speechModelKey(QWEN)]: "ryan" },
  });
  await adapter.generateStudioTtsAudio("hello");
  assert.equal(posted[0].voice, "ryan");
  assert.equal(posted[0].model, `${QWEN}:Q8_0`);
  assert.deepEqual(lastModels, [`${QWEN}:Q8_0`]);
});

test("a speaker chosen for another model is not sent", async () => {
  const { adapter, posted } = load("", undefined, speaking(KOKORO), {
    voices: { [modelCatalog.speechModelKey(QWEN)]: "ryan" },
  });
  await adapter.generateStudioTtsAudio("hello");
  assert.equal("voice" in posted[0], false);
});

test("a saved voice wins over a built-in speaker", async () => {
  const { adapter, posted } = load("8f2c", undefined, speaking(QWEN), {
    voices: { [modelCatalog.speechModelKey(QWEN)]: "ryan" },
  });
  await adapter.generateStudioTtsAudio("hello");
  assert.equal(posted[0].voice_id, "8f2c");
  assert.equal("voice" in posted[0], false);
});

test("a saved voice picked while the model loads keeps the built-in speaker out", async () => {
  const { adapter, posted } = load("", undefined, speaking(QWEN), {
    voices: { [modelCatalog.speechModelKey(QWEN)]: "ryan" },
    pickedDuringLoad: "8f2c",
  });
  await adapter.generateStudioTtsAudio("hello");
  assert.equal("voice" in posted[0], false);
});

test("after an idle unload the last named model keeps its speaker", async () => {
  const { adapter, posted, lastModels } = load("", undefined, { data: [] }, {
    voices: { [modelCatalog.speechModelKey(QWEN)]: "ryan" },
    lastModel: QWEN,
  });
  await adapter.generateStudioTtsAudio("hello");
  assert.equal("model" in posted[0], false);
  assert.equal(posted[0].voice, "ryan");
  assert.deepEqual(lastModels, []);
});

test("one key per speech model, whatever pin, case or trailing slash names it", () => {
  const key = modelCatalog.speechModelKey;
  assert.equal(key("Org/Model-GGUF:Q8_0"), key("org/model-gguf"));
  assert.equal(key("org/model-gguf:UD-Q4_K_XL"), "org/model-gguf");
  assert.equal(key(" org/model-gguf:BF16/ "), "org/model-gguf");
  assert.equal(key("org/model-gguf/"), "org/model-gguf");
  assert.equal(key("org/model-gguf:MXFP4_MOE"), "org/model-gguf");
  assert.equal(key("org/model-gguf:PTQ1_0"), "org/model-gguf");
  assert.equal(key("org/model-gguf:IQ2_XXS"), "org/model-gguf");
  assert.equal(key("ollama/llama3:latest"), "ollama/llama3:latest");
  assert.equal(key(""), "");
  assert.equal(modelCatalog.builtinVoiceFor({ "org/model-gguf": "ryan" }, "Org/Model-GGUF:Q8_0"), "ryan");
  assert.equal(modelCatalog.builtinVoiceFor(undefined, "org/model-gguf"), "");
});

test("the loaded-models listing carries each TTS model's built-in speakers", () => {
  const [model] = modelCatalog.audioModelsFromCatalog({
    data: [{ id: QWEN, loaded: true, task: "text-to-speech", audio_voices: ["vivian", "ryan", 3, ""], audio_family: "qwen3_tts" }],
  });
  assert.deepEqual(model.voices, ["vivian", "ryan"]);
  assert.equal(model.family, "qwen3_tts");
  const [plain] = modelCatalog.audioModelsFromCatalog(speaking(KOKORO));
  assert.equal("voices" in plain, false);
  assert.equal("family" in plain, false);
});

test("a character's model finds its speaker by its own path, and leaves the last model alone", async () => {
  const { adapter, posted, lastModels } = load("", undefined, { data: [] }, {
    voices: { [modelCatalog.speechModelKey(QWEN)]: "ryan" },
    lastModel: KOKORO,
    loadedAs: "/abs/path/qwen3-tts.gguf",
  });
  await adapter.generateStudioTtsAudio("hello", undefined, undefined, {
    path: QWEN,
    automatic: false,
  });
  assert.equal(posted[0].model, "/abs/path/qwen3-tts.gguf");
  assert.equal(posted[0].voice, "ryan");
  assert.deepEqual(lastModels, []);
});

test("a character's model named by a local path finds its speaker by the loaded public id", async () => {
  const { adapter, posted } = load(
    "",
    undefined,
    { data: [{ id: QWEN, loaded: true, task: "text-to-speech", audio_workflows: ["speak"] }] },
    { voices: { [modelCatalog.speechModelKey(QWEN)]: "ryan" }, loadedAs: "/cache/snapshots/abc" },
  );
  await adapter.generateStudioTtsAudio("hello", undefined, undefined, {
    path: "/cache/snapshots/abc",
    automatic: false,
  });
  assert.equal(posted[0].voice, "ryan");
});

test("a character's speaker fallback sends nothing when it cannot tell which loaded model is its own", async () => {
  const OTHER = "org/orpheus-other-GGUF";
  const speaking = (id: string) => ({ id, loaded: true, task: "text-to-speech", audio_workflows: ["speak"] });
  const voices = { [modelCatalog.speechModelKey(QWEN)]: "ryan" };
  const two = load("", undefined, { data: [speaking(QWEN), speaking(OTHER)] }, { voices, loadedAs: "/cache/snapshots/b" });
  await two.adapter.generateStudioTtsAudio("hello", undefined, undefined, { path: "/cache/snapshots/b", automatic: false });
  assert.equal("voice" in two.posted[0], false);

  const named = load("", undefined, { data: [speaking(QWEN), speaking(OTHER)] }, { voices, loadedAs: OTHER });
  await named.adapter.generateStudioTtsAudio("hello", undefined, undefined, { path: OTHER, automatic: false });
  assert.equal("voice" in named.posted[0], false);
  assert.deepEqual(named.listed, []);
});

function pickStore() {
  const calls: unknown[][] = [];
  return {
    calls,
    store: {
      setTtsStudioVoiceId: (value: string) => calls.push(["saved", value]),
      setTtsStudioBuiltinVoice: (model: string, voice: string, family?: string | null) =>
        calls.push(["builtin", model, voice, family]),
    },
  };
}

test("a pick sets the saved voice and the model's built-in speaker", () => {
  for (const [value, expected] of [
    ["builtin:am_adam", [["saved", ""], ["builtin", KOKORO, "am_adam", "kokoro_tts"]]],
    ["model", [["saved", ""], ["builtin", KOKORO, "", "kokoro_tts"]]],
    ["saved:8f2c", [["saved", "8f2c"]]],
  ] as const) {
    const { calls, store } = pickStore();
    modelCatalog.applyStudioVoicePick(value, { model: KOKORO, family: "kokoro_tts" }, store);
    assert.deepEqual(calls, expected, value);
  }
});

test("with no speech model loaded, a pick is stored under the last model read aloud used", () => {
  const target = modelCatalog.builtinVoiceTarget([], QWEN);
  assert.deepEqual(target, { model: QWEN, voices: [], family: null });
  const { calls, store } = pickStore();
  modelCatalog.applyStudioVoicePick("builtin:ryan", target, store);
  assert.deepEqual(calls, [["saved", ""], ["builtin", QWEN, "ryan", null]]);
  const { calls: none, store: noStore } = pickStore();
  modelCatalog.applyStudioVoicePick("builtin:ryan", modelCatalog.builtinVoiceTarget([], ""), noStore);
  assert.deepEqual(none, [["saved", ""]]);
});

test("the speaking model's speakers and family are listed, not a clone-only model's", () => {
  const target = modelCatalog.builtinVoiceTarget(
    modelCatalog.audioModelsFromCatalog({
      data: [
        { id: CLONER, loaded: true, task: "text-to-speech", audio_workflows: ["clone"], audio_voices: ["a", "b"] },
        { id: KOKORO, loaded: true, task: "text-to-speech", audio_workflows: ["speak"], audio_voices: ["af_heart", "am_adam"], audio_family: "kokoro_tts" },
      ],
    }),
    QWEN,
  );
  assert.deepEqual(target, { model: KOKORO, voices: ["af_heart", "am_adam"], family: "kokoro_tts" });
});

test("the picker value: a saved voice wins, then the built-in, else the model's own", () => {
  assert.equal(modelCatalog.studioVoiceValue("8f2c", "ryan"), "saved:8f2c");
  assert.equal(modelCatalog.studioVoiceValue("", "ryan"), "builtin:ryan");
  assert.equal(modelCatalog.studioVoiceValue("", ""), "model");
});

test("voice mode takes neither read aloud's built-in speaker nor its last model", async () => {
  const { adapter, posted, lastModels } = load("", undefined, undefined, {
    voices: { [KOKORO.toLowerCase()]: "af_heart" },
  });
  await adapter.generateStudioTtsAudio("hi", undefined, undefined, undefined, { model: KOKORO, voiceId: "" });
  assert.equal("voice" in posted[0], false);
  assert.deepEqual(lastModels, []);
});
