// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { chatModelReadsAloud } from "../src/features/audio/audio-page-policy.ts";
import { blankDraft, hasVoice, toSavePayload } from "../src/features/characters/draft.ts";
import { narrationText, speakerOfSpokenText, spokenReply } from "../src/features/characters/voice.ts";
import {
  registerSpeechRouter,
  routeSpeech,
  setThreadAutoRead,
  speakAutomatically,
  speechIsAutomatic,
  threadAutoReads,
} from "../src/features/chat/voice/speech-routing.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import type { Character } from "../src/features/characters/types.ts";

const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

const reply = '*She tips her hat.* "Welcome aboard." *A gull cries overhead.* “Mind the rigging.”';

test("narration reads everything, skips *actions*, or keeps only quoted speech", () => {
  assert.equal(narrationText(reply, "all"), reply);
  assert.equal(narrationText(reply, "skipActions"), '"Welcome aboard." “Mind the rigging.”');
  assert.equal(narrationText(reply, "dialogue"), "Welcome aboard. Mind the rigging.");
  assert.equal(narrationText("*nods* Sure thing.", "dialogue"), "Sure thing.");
  assert.equal(narrationText("**Bold** move.", "skipActions"), "move.");
});

const character = (id: string, name: string, voice?: Character["voice"]) => ({ id, name, voice }) as Character;
const mira = character("mira", "Mira", { studioVoiceId: "v1", rate: 1.2 });
const kip = character("kip", "Kip");
const msg = (text: string, roleplay?: Record<string, unknown>, role = "assistant") => ({
  role,
  content: [{ type: "text", text }],
  metadata: roleplay ? { custom: { roleplay } } : {},
});

test("the speaker of read-aloud text is the stamped speaker, the turn before, or the only character", () => {
  const characters = { mira, kip };
  const messages = [
    msg("Hi", undefined, "user"),
    msg("Mira: Hello there.", { kind: "reply", speakerId: "mira", speakerName: "Mira" }),
    msg("", { kind: "turn", speakerId: "kip" }, "user"),
    msg("Hey!"),
  ];
  assert.equal(speakerOfSpokenText(messages, "Mira: Hello there.", [mira, kip], characters), mira);
  assert.equal(speakerOfSpokenText(messages, "Hey!", [mira, kip], characters), kip);
  assert.equal(speakerOfSpokenText([msg("Alone.")], "Alone.", [mira], characters), mira);
  assert.equal(speakerOfSpokenText(messages, "not in this chat", [mira, kip], characters), null);
  assert.equal(spokenReply("Mira: Hello there.", mira, "all"), "Hello there.");
});

test("a routed chat picks the voice; unregistering hands read aloud back to Settings", () => {
  const off = registerSpeechRouter((text) => (text === "x" ? { text: "y", voice: { providerVoice: "nova" } } : null));
  assert.deepEqual(routeSpeech("x"), { text: "y", voice: { providerVoice: "nova" } });
  assert.equal(routeSpeech("other"), null);
  off();
  assert.equal(routeSpeech("x"), null);
  const stop = setThreadAutoRead("t1");
  assert.equal(threadAutoReads(null, "t1"), true);
  const other = setThreadAutoRead("t1");
  stop();
  stop();
  assert.equal(threadAutoReads("t1"), true);
  other();
  assert.equal(threadAutoReads("t1"), false);
});

test("identical lines in two chats use the requesting chat's voice", () => {
  const off = ["A", "B"].map((id) => registerSpeechRouter(
    (text) => ({ text, voice: { studioVoiceId: id } }), id,
  ));
  try {
    for (const id of ["B", "A"]) assert.equal(routeSpeech("Hello!", id)?.voice?.studioVoiceId, id);
    assert.equal(routeSpeech("Hello!"), null);
  } finally {
    off.forEach((remove) => remove());
  }
});

test("an all-default voice is cleared on save instead of stored", () => {
  assert.equal(hasVoice(null), false);
  assert.equal(hasVoice({ providerVoice: "  " }), false);
  assert.equal(hasVoice({ rate: 0.9 }), true);
  assert.equal(hasVoice({ engine: "studio" }), true);
  assert.equal(hasVoice({ studioModel: "org/Some-TTS" }), true);
  assert.equal(hasVoice({ providerId: "conn" }), true);
  assert.equal(hasVoice({ providerModel: "kokoro" }), true);
  assert.equal(hasVoice({ providerInstructions: "Warm." }), true);
  assert.equal(hasVoice({ providerInstructions: "  " }), false);
  const empty = toSavePayload({ ...blankDraft(), name: "A" });
  assert.ok(empty.clear.includes("voice") && !("voice" in empty.fields));
  const voiced = toSavePayload({ ...blankDraft(), name: "A", voice: { systemVoiceURI: "x" } });
  assert.deepEqual(voiced.fields.voice, { systemVoiceURI: "x" });
  assert.ok(!voiced.clear.includes("voice"));
});

test("read aloud honours a per-message voice, and character chats register one", () => {
  const adapter = read("features/chat/adapters/studio-speech-synthesis-adapter.ts");
  assert.match(adapter, /const routed = routeSpeech\(spokenText, this\.threadId\?\.\(\)\);/);
  assert.match(adapter, /const ttsEngine = voice\?\.engine \?\? useVoiceSettingsStore\.getState\(\)\.ttsEngine;/);
  assert.match(
    adapter,
    /generateStudioTtsAudio\(chunk, signal, voice\?\.studioVoiceId, voice\?\.studioModel \? \{ path: voice\.studioModel, variant: voice\.studioModelVariant, automatic \} : undefined\)/,
  );
  assert.match(adapter, /generateCustomTtsAudio\(chunk, signal, voice\?\.providerVoice, voice\)/);
  assert.match(adapter, /const inheritsVoice = !ownConnection && model === settings\.ttsProviderModel\.trim\(\);/);
  assert.match(adapter, /\(inheritsVoice \? settings\.ttsProviderVoice\.trim\(\) : ""\)/);
  assert.match(adapter, /createConfiguredUtterance\(spoken, lang, voice\)/);
  // A character's missing voice must not wipe the Settings voice.
  assert.match(adapter, /if \(characterVoice\) \{\s*return new Error/);
  assert.match(read("features/characters/chat/character-stage.tsx"), /<CharacterVoiceController \/>/);
  assert.match(read("components/assistant-ui/auto-read-aloud.tsx"), /threadAutoReads\(/);
});

test("a character's speed and pitch keep an explicit 1.00 and show the Settings value when unset", () => {
  const editor = read("features/characters/components/editor/voice-editor.tsx");
  assert.match(editor, /value=\{\[current\.rate \?\? settingsRate\]\}/);
  assert.match(editor, /onValueChange=\{\(\[value\]\) => update\(\{ rate: value \}\)\}/);
  assert.match(editor, /onValueChange=\{\(\[value\]\) => update\(\{ pitch: value \}\)\}/);
  assert.match(editor, /update\(\{ rate: undefined \}\)/);
  assert.doesNotMatch(editor, /Math\.abs\(value - 1\)/);
});

test("a voice sample is saved with its transcript, so models that need one can speak it", () => {
  const editor = read("features/characters/components/editor/voice-editor.tsx");
  assert.match(editor, /const transcript = await transcribeSample\(input\.id\)\.catch\(\(\) => ""\);/);
  assert.match(editor, /transcript: transcript \|\| null,/);
  assert.match(editor, /purpose: "reference",/);
});

test("a group round waits for the reply being read aloud before the next character starts", () => {
  const round = read("features/characters/chat/group-round-controller.tsx");
  assert.match(round, /const narrated = useVoiceSettingsStore\.getState\(\)\.autoReadAloud \|\| threadAutoReads\(threadId\);/);
  assert.match(round, /if \(speaking \|\| \(!heard && Date\.now\(\) - startedAt < NARRATION_START_MS\)\)/);
});

type Loader = typeof import("../src/features/chat/voice/speech-model-loader.ts");

function loadLoader(loaded: string[], response: Record<string, unknown> = { is_audio: true }) {
  const loads: Record<string, unknown>[] = [];
  const toasts: string[] = [];
  const toast = {
    loading: (title: string) => (toasts.push(`loading:${title}`), "t1"),
    success: (title: string) => toasts.push(`success:${title}`),
    dismiss: () => {},
  };
  const persist = (init: unknown) => init;
  const create = () => (init: (set: (patch: unknown) => void) => Record<string, unknown>) => {
    let state: Record<string, unknown> = {};
    const set = (patch: unknown) => {
      state = { ...state, ...(typeof patch === "function" ? patch(state) : patch) };
    };
    state = init(set);
    return { getState: () => state };
  };
  const loader = loadWithStubs<Loader>(new URL("../src/features/chat/voice/speech-model-loader.ts", import.meta.url), {
    "@/features/audio/audio-page-policy": { chatModelReadsAloud },
    "@/features/audio/audio-workspace-constants": { AUDIO_DEVICE_KEY: "k", TTS_MAX_TOKENS: 8192, TTS_PROMPT_CONTEXT_RESERVE: 2048 },
    "@/features/audio/audio-workspace-utils": { audioModelLabel: (id: string) => id.split("/").pop() },
    "@/features/auth": {
      authFetch: async () => ({ ok: true, json: async () => ({ data: loaded.map((id) => ({ id, task: "text-to-speech", loaded: true })) }) }),
    },
    "@/features/hub/stores/hf-token-store": { getHfToken: () => "", hfApiToken: () => null },
    "@/lib/toast": { toast },
    zustand: { create },
    "zustand/middleware": { persist },
    "../../settings/api/openai-model-catalog": {
      audioModelsFromCatalog: (body: { data: { id: string; task: string; loaded: boolean }[] }) => body.data,
    },
    "../api/chat-api": {
      loadModel: async (request: Record<string, unknown>) => {
        loads.push(request);
        await new Promise((resolve) => setTimeout(resolve, 5));
        loaded.push(request.model_path as string);
        return { ...response, model: request.model_path };
      },
    },
    "../stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({ keepModelsLoaded: true }) } },
  });
  return { loader, loads, toasts };
}

test("character playback accepts a chat decoder only with a Speak workflow", async () => {
  const path = "org/LFM3-Omni";
  const chat = { is_audio: false, speaks: true, audio_type: "audio_vlm" };
  const { loader } = loadLoader([], { ...chat, audio_workflows: ["speak"] });
  assert.equal(await loader.ensureSpeechModel(path, undefined, { automatic: false }), path);
  const replyOnly = loadLoader([], chat);
  await assert.rejects(
    replyOnly.loader.ensureSpeechModel(path, undefined, { automatic: false }),
    /not a text-to-speech model/,
  );
});

test("a character's speech model loads on a play click, once, with a notice, and never on auto read", async () => {
  const path = "audio-cpp/audio.cpp-gguf/Piper-TTS-GGUF";
  const { loader, loads, toasts } = loadLoader([]);
  await assert.rejects(loader.ensureSpeechModel(path, undefined, { automatic: true }), loader.SpeechModelNotLoadedError);
  assert.equal(loads.length, 0);

  const [a, b] = await Promise.all([
    loader.ensureSpeechModel(path, undefined, { automatic: false }),
    loader.ensureSpeechModel(path, undefined, { automatic: false }),
  ]);
  assert.equal(a, path);
  assert.equal(b, path);
  assert.equal(loads.length, 1);
  assert.deepEqual(toasts, ["loading:Loading voice model Piper-TTS-GGUF…", "success:Piper-TTS-GGUF is ready"]);
  assert.equal(loads[0].alongside, true);

  assert.equal(await loader.ensureSpeechModel(path, undefined, { automatic: true }), path);
  assert.equal(loads.length, 1);
});

test("a speech model load replays the Audio page's last load of it, minus its one-time fields", async () => {
  const path = "org/Some-TTS-GGUF";
  const { loader, loads } = loadLoader([]);
  loader.useSpeechModelLoadsStore.getState().record({
    model_path: path,
    load_request_id: "old",
    force_cancel_active: true,
    hf_token: "secret",
    gguf_variant: "Q8_0",
    trust_remote_code: false,
    max_seq_length: 10240,
    load_in_4bit: false,
    is_lora: false,
  });
  await loader.ensureSpeechModel(path, "Q8_0", { automatic: false });
  assert.equal(loads[0].gguf_variant, "Q8_0");
  assert.equal(loads[0].max_seq_length, 10240);
  assert.equal(loads[0].hf_token, null);
  assert.notEqual(loads[0].load_request_id, "old");
  assert.equal(loads[0].force_cancel_active, undefined);
});

test("auto read marks only its own speak call as automatic", () => {
  const seen: boolean[] = [];
  speakAutomatically(() => seen.push(speechIsAutomatic()));
  seen.push(speechIsAutomatic());
  assert.deepEqual(seen, [true, false]);
  assert.match(
    read("components/assistant-ui/auto-read-aloud.tsx"),
    /speakAutomatically\(\(\) => thread\.message\(\{ id: decision\.messageId \}\)\.speak\(\)\);/,
  );
});

test("a GGUF speech model on CPU loads with no GPU layers", async () => {
  const store = globalThis as { localStorage?: unknown };
  store.localStorage = { getItem: (key: string) => (key === "k" ? "cpu" : null) };
  try {
    const { loader, loads } = loadLoader([]);
    await loader.ensureSpeechModel("audio-cpp/audio.cpp-gguf/Piper-TTS-GGUF", undefined, { automatic: false });
    await loader.ensureSpeechModel("org/Some-TTS", undefined, { automatic: false });
    assert.equal(loads[0].audio_device, "cpu");
    assert.equal(loads[0].gpu_layers, 0);
    assert.equal(loads[0].gpu_memory_mode, "manual");
    assert.equal(loads[1].gpu_layers, undefined);
  } finally {
    delete store.localStorage;
  }
});

test("the speech model row shows whether it is loaded, can unload it, and opens Audio's speech task", () => {
  const editor = read("features/characters/components/editor/voice-editor.tsx");
  assert.match(editor, /unloadSpeechModel\(residentModel\)/);
  assert.match(editor, /navigate\(\{ to: "\/audio", search: \{ task: "text-to-speech" \} \}\)/);
  // Only the Load now button loads; picking and showing the state never do.
  assert.equal(editor.match(/ensureSpeechModel\(/g)?.length, 1);
  assert.match(editor, /const loadNow = \(\) => \{[\s\S]*?ensureSpeechModel\(current\.studioModel, current\.studioModelVariant, \{ automatic: false \}\)/);
  assert.match(editor, /t\("characters\.voice\.loadsOnPlay"/);
});

test("a voice sample saved after other edits keeps those edits", () => {
  const editor = read("features/characters/components/editor/voice-editor.tsx");
  assert.match(editor, /const next: CharacterVoice = \{ \.\.\.latestVoice\.current, \.\.\.patch \};/);
  assert.match(editor, /latestVoice\.current = current;/);
});

test("the character editor picks its own connection, speech model, voice and style (#23595)", () => {
  const editor = read("features/characters/components/editor/voice-editor.tsx");
  assert.match(editor, /custom: "characters\.voice\.connection"/);
  assert.match(editor, /<ConnectionVoiceFields voice=\{current\} update=\{update\} \/>/);
  assert.match(editor, /<ConnectionVoicePicker/);
  assert.match(editor, /update\(\{ providerInstructions: event\.target\.value \}\)/);
  const fields = read("features/characters/components/editor/connection-voice-fields.tsx");
  assert.match(fields, /providerModel: undefined, providerVoice: undefined/);
});
