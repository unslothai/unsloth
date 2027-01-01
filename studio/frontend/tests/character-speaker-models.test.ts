// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
installLocalStorageFake();

const speakerModel = await import("../src/features/characters/speaker-model.ts");
const { routeSpeakerModel } = speakerModel;
const noticeSwitch = await import("../src/features/chat/components/chat-model-notice-switch.ts");
const externalProviders = await import("../src/features/chat/external-providers.ts");
const audioUtils = await import("../src/lib/audio-utils.ts");
const modelIdentity = await import("../src/features/hub/lib/model-identity.ts");
const { buildExternalModelId } = externalProviders;
const { providerSupportsBuiltinWebFetch } = await import("../src/features/chat/provider-capabilities.ts");

type Status = Record<string, unknown>;
const toastCalls: { kind: string; title: string }[] = [];
let statuses: { byModel: Record<string, Status>; primary: Status } = { byModel: {}, primary: {} };
const loads: Record<string, unknown>[] = [];
const statusReads: (string | undefined)[] = [];
async function getInferenceStatus(_signal: AbortSignal, model?: string) {
  statusReads.push(model);
  return (model && statuses.byModel[model]) || statuses.primary;
}
let onLoad: (request: Record<string, unknown>) => void = () => {
  throw new Error("not on disk");
};

const { restoreDisplacedChatModel, speakerModelRun } = loadWithStubs<typeof import("../src/features/characters/speaker-model-run.ts")>(
  new URL("../src/features/characters/speaker-model-run.ts", import.meta.url),
  {
    "@/features/chat/api/chat-api": {
      getInferenceStatus,
      loadModel: async (request: Record<string, unknown>, options: { runtime?: string }) => {
        loads.push({ ...request, runtime: options.runtime });
        onLoad(request);
        return {};
      },
      unloadModel: async () => undefined,
    },
    "@/features/chat/components/chat-model-notice-switch": noticeSwitch,
    "@/features/chat/external-providers": externalProviders,
    "@/features/chat/lib/apply-inference-status-to-store": {
      reasoningCapsFromLoad: () => ({}),
      resolveInferenceCheckpointId: (status: Status) => status.model_identifier ?? null,
    },
    "@/features/chat/lib/speech-only-status": { isSpeechOnlyStatus: () => false },
    "@/features/chat/lib/displaced-chat-model": await import("../src/features/chat/lib/displaced-chat-model.ts"),
    "@/features/chat/stores/chat-runtime-store": { resolvePreserveThinkingOnLoad: () => false },
    "@/features/chat/types/api": { isMultimodalResponse: () => false },
    "@/features/chat/utils/chat-title": {
      resolveExternalRouting: (id: string) => ({ kind: id.includes("conn-off") ? "off" : "external" }),
    },
    "@/features/chat/utils/queued-model-capabilities": await import("../src/features/chat/utils/queued-model-capabilities.ts"),
    "@/features/hub/lib/model-identity": modelIdentity,
    "@/features/hub/stores/hf-token-store": { useHfTokenStore: { getState: () => ({ token: "" }) } },
    "@/lib/navigation-nonce": { createNavigationNonce: () => "nonce-1" },
    "@/features/model-picker/model-config/per-model-config": {
      loadedContextFields: (status: Status) => ({
        loadedContextLength: status.context_length ?? null,
        loadedIsGguf: status.is_gguf ?? null,
        loadedIsMlx: null,
      }),
    },
    "@/i18n": {
      getLocale: () => "en",
      translate: (key: string, params?: Record<string, string>) => `${key} ${JSON.stringify(params ?? {})}`,
    },
    "@/lib/toast": {
      toast: { info: (title: string) => toastCalls.push({ kind: "info", title }) },
    },
    "./speaker-model": speakerModel,
  },
);

const QWEN = "unsloth/Qwen3-0.6B-GGUF";
const GEMMA = "unsloth/gemma-3-270m-it-GGUF";
const loaded = [
  { id: QWEN, checkpoint: QWEN, quant: "Q4_K_M" },
  { id: GEMMA, checkpoint: GEMMA, quant: "Q8_0" },
];
const context = (overrides = {}) => ({
  chatCheckpoint: QWEN,
  chatVariant: "Q4_K_M",
  loadedModels: loaded,
  externalAvailable: () => true,
  ...overrides,
});

function serveStatus(byModel: Record<string, Status>, primary: Status) {
  statuses = { byModel, primary };
}

const primaryStatus = {
  active_model: QWEN,
  model_identifier: QWEN,
  gguf_variant: "Q4_K_M",
  is_gguf: true,
  loading: [],
  loaded: [QWEN, GEMMA],
  serving: [QWEN, GEMMA],
  serving_checkpoints: [QWEN, GEMMA],
  serving_quants: ["Q4_K_M", "Q8_0"],
  supports_tools: true,
};
const gemmaStatus = {
  ...primaryStatus,
  active_model: GEMMA,
  model_identifier: GEMMA,
  gguf_variant: "Q8_0",
  supports_tools: false,
  supports_reasoning: false,
  context_length: 4096,
};

function turnOf(
  models: Record<string, { id: string; variant?: string } | null>,
  speakerId: string,
  assistants: Record<string, { preferredModel?: string }> = {},
) {
  return {
    scene: { threadId: "t1", personaId: null, settings: {}, cast: [] },
    cast: Object.entries(models).map(([id, model]) => ({ id, name: id.toUpperCase(), model, assistant: assistants[id] ?? null })),
    persona: { id: null, name: "You", description: "", hasAvatar: false, avatarRev: 0 },
    speaker: { speakerId },
  } as never;
}

function chatRuntime() {
  return {
    params: { checkpoint: QWEN, temperature: 0.7 },
    mmprojFallbackReason: "projector_startup_failure",
    loadedVisionDisabledByUser: true,
    activeGgufVariant: "Q4_K_M",
    supportsTools: true,
    models: [],
    loadedModels: [],
  } as never;
}

test("an explicit match uses the speaker's model without displacing the chat", async () => {
  const model = { id: buildExternalModelId("conn-1", "gpt") };
  const runtime = Object.assign(chatRuntime(), { params: { checkpoint: model.id } });
  for (const id of ["mira", "otto"]) {
    const run = await speakerModelRun(turnOf({ mira: model, otto: null }, id), runtime, new AbortController().signal);
    assert.equal(Boolean(run.matchedAssignment), id === "mira");
    assert.equal(run.chatModel, undefined);
  }
});

test("each group turn runs on the speaker's own loaded model and the chat keeps its pick", async () => {
  serveStatus({ [GEMMA]: gemmaStatus }, primaryStatus);
  const signal = new AbortController().signal;
  const run = await speakerModelRun(turnOf({ mira: { id: GEMMA, variant: "Q8_0" }, otto: null }, "mira"), chatRuntime(), signal);
  assert.equal(run.runtime.params.checkpoint, GEMMA);
  assert.equal(run.runtime.activeGgufVariant, "Q8_0");
  assert.equal(run.runtime.supportsTools, false);
  assert.equal(run.runtime.loadedContextLength, 4096);
  // The image gate reads the serving model's vision state, not the chat model's.
  assert.equal(run.runtime.mmprojFallbackReason, null);
  assert.equal(run.runtime.loadedVisionDisabledByUser, false);
  assert.deepEqual(run.chatModel, { checkpoint: QWEN, variant: "Q4_K_M" });
  assert.deepEqual(run.meta, { model: "gemma-3-270m-it-GGUF (Q8_0)" });
  assert.equal(run.served, GEMMA);

  // Two quants of one repo loaded: the confirmed quant-qualified slot name is what the request sends.
  serveStatus(
    { [`${GEMMA}:Q8_0`]: gemmaStatus },
    {
      ...primaryStatus,
      serving: [QWEN, GEMMA, GEMMA],
      serving_checkpoints: [QWEN, `${GEMMA}:Q4_K_M`, `${GEMMA}:Q8_0`],
      serving_quants: ["Q4_K_M", "Q4_K_M", "Q8_0"],
    },
  );
  const twin = await speakerModelRun(turnOf({ mira: { id: GEMMA, variant: "Q8_0" } }, "mira"), chatRuntime(), signal);
  assert.equal(twin.served, `${GEMMA}:Q8_0`);
  assert.equal(twin.runtime.params.checkpoint, GEMMA);
});

test("a speaker model that is not loaded is loaded beside the chat's model and answers", async () => {
  const onlyQwen = { ...primaryStatus, serving: [QWEN], serving_checkpoints: [QWEN], serving_quants: ["Q4_K_M"] };
  serveStatus({}, onlyQwen);
  loads.length = 0;
  onLoad = () => serveStatus({ [GEMMA]: gemmaStatus }, primaryStatus);
  const signal = new AbortController().signal;
  const run = await speakerModelRun(turnOf({ mira: { id: GEMMA, variant: "Q8_0" }, otto: null }, "mira"), chatRuntime(), signal);
  assert.equal(loads.length, 1);
  assert.equal(loads[0].model_path, GEMMA);
  assert.equal(loads[0].gguf_variant, "Q8_0");
  assert.equal(loads[0].alongside, true);
  assert.equal(loads[0].use_saved_settings, true);
  for (const field of ["max_seq_length", "load_in_4bit", "is_lora"]) assert.equal(field in loads[0], false, field);
  assert.equal(loads[0].runtime, "character");
  assert.equal(run.runtime.params.checkpoint, GEMMA);
  assert.equal(run.served, GEMMA);
  assert.deepEqual(run.meta, { model: "gemma-3-270m-it-GGUF (Q8_0)" });

  assert.deepEqual(routeSpeakerModel({ id: GEMMA, variant: "Q4_K_M" }, context()), { kind: "load" });
});

test("a speaker model that cannot be loaded falls back to the chat's model with one notice", async () => {
  serveStatus({}, { ...primaryStatus, serving: [QWEN], serving_checkpoints: [QWEN], serving_quants: ["Q4_K_M"] });
  onLoad = () => {
    throw new Error("not on disk");
  };
  const signal = new AbortController().signal;
  const before = toastCalls.length;
  const runtime = chatRuntime();
  const turn = turnOf({ mira: { id: GEMMA, variant: "Q8_0" }, otto: null }, "mira");
  const run = await speakerModelRun(turn, runtime, signal);
  assert.equal(run.runtime, runtime);
  assert.equal(run.chatModel, undefined);
  assert.deepEqual(run.meta, { model: "Qwen3-0.6B-GGUF (Q4_K_M)", modelFallback: true });
  const { failed } = speakerModel.useFailedSpeakerModels.getState();
  assert.deepEqual([...failed], [`${GEMMA}:Q8_0`]);
  onLoad = () => serveStatus({ [GEMMA]: gemmaStatus }, primaryStatus);
  await speakerModelRun(turn, runtime, signal);
  assert.equal(speakerModel.useFailedSpeakerModels.getState().failed.size, 0);
  serveStatus({}, { ...primaryStatus, serving: [QWEN], serving_checkpoints: [QWEN], serving_quants: ["Q4_K_M"] });
  onLoad = () => {
    throw new Error("not on disk");
  };
  assert.equal(toastCalls.length, before + 1);
  await speakerModelRun(turn, runtime, signal);
  assert.equal(toastCalls.length, before + 1);

  loads.length = 0;
  const connection = buildExternalModelId("conn-1", "llama-3.1-8b");
  assert.deepEqual(routeSpeakerModel({ id: connection }, context({ externalAvailable: () => false })), {
    kind: "fallback",
  });
});

test("the picker's value round-trips saved models: local quants, paths, connections and the chat's model", () => {
  const { speakerModelValue, speakerModelFromValue } = speakerModel;
  const connection = buildExternalModelId("conn-1", "gpt-6.1");
  for (const model of [
    { id: GEMMA, variant: "Q8_0" },
    { id: QWEN },
    { id: connection },
    { id: "/Users/me/models/my-model.gguf", variant: "Q4_K_M" },
    { id: "C:\\models\\my-model.gguf" },
  ]) {
    assert.deepEqual(speakerModelFromValue(speakerModelValue(model)), model);
  }
  assert.equal(speakerModelValue(null), null);
  assert.equal(speakerModelValue({ id: "" }), null);
  assert.equal(speakerModelFromValue(null), null);
});

test("an assistant's preferred model answers when loaded; a card's hint never loads, routes to a connection or exports a path", async () => {
  const signal = new AbortController().signal;
  serveStatus({}, { ...primaryStatus, serving: [QWEN], serving_checkpoints: [QWEN], serving_quants: ["Q4_K_M"] });
  loads.length = 0;
  const hinted = chatRuntime();
  assert.equal((await speakerModelRun(turnOf({ tutor: null }, "tutor", { tutor: { preferredModel: GEMMA } }), hinted, signal)).runtime, hinted);
  assert.equal(loads.length, 0);
  serveStatus({ [GEMMA]: gemmaStatus }, primaryStatus);
  const loaded = await speakerModelRun(turnOf({ tutor: null }, "tutor", { tutor: { preferredModel: GEMMA } }), chatRuntime(), signal);
  assert.equal(loaded.runtime.params.checkpoint, GEMMA);

  const runtime = chatRuntime();
  const imported = await speakerModelRun(
    turnOf({ tutor: null }, "tutor", { tutor: { preferredModel: buildExternalModelId("conn-1", "gpt") } }),
    runtime,
    signal,
  );
  assert.equal(imported.runtime, runtime);
  assert.equal(speakerModel.preferredModelOf({ id: "/Users/me/models/my-model.gguf" }), undefined);
});

test("both editors pick with the composer's model picker, and an assistant's model sits right under its instructions", async () => {
  const { readFileSync } = await import("node:fs");
  const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
  const editor = read("features/characters/components/editor/speaker-model-editor.tsx");
  assert.match(editor, /<TaskModelPicker value=\{speakerModelValue\(model\)\} onChange=\{pick\} placeholder=\{t\("composerModelPicker\.chip\.selectModel"\)\} align="start" \/>/);
  assert.match(read("features/characters/pages/assistant-settings-page.tsx"), /<SpeakerModelEditor\b/);
  const page = read("features/characters/pages/character-editor-page.tsx");
  const instructions = page.indexOf('id="character-description"');
  const model = page.indexOf("{assistant ? modelSection : null}");
  assert.ok(instructions > 0 && model > instructions && model < page.indexOf('id="assistant-summary"'));
  assert.match(page, /\{assistant \? null : modelSection\}/);
});

test("a turn on the chat's model loads it back once a pinned model displaced it, pinned cast or not", async () => {
  const onlyQwen = { ...primaryStatus, serving: [QWEN], serving_checkpoints: [QWEN], serving_quants: ["Q4_K_M"] };
  const onlyGemma = { ...gemmaStatus, serving: [GEMMA], serving_checkpoints: [GEMMA], serving_quants: ["Q8_0"] };
  const signal = new AbortController().signal;
  const runtime = chatRuntime();
  const displace = async () => {
    serveStatus({}, onlyQwen);
    onLoad = () => serveStatus({ [GEMMA]: onlyGemma }, onlyGemma);
    await speakerModelRun(turnOf({ mira: { id: GEMMA, variant: "Q8_0" }, otto: null }, "mira"), chatRuntime(), signal);
    onLoad = () => serveStatus({ [GEMMA]: gemmaStatus }, primaryStatus);
    loads.length = 0;
  };

  await displace();
  const mark = await import("../src/features/chat/lib/displaced-chat-model.ts");
  assert.equal(mark.isDisplacedChatSelection(QWEN, "Q4_K_M"), true);
  assert.equal((await speakerModelRun(turnOf({ mira: { id: GEMMA, variant: "Q8_0" }, otto: null }, "otto"), runtime, signal)).runtime, runtime);
  assert.deepEqual(loads.map((load) => [load.model_path, load.gguf_variant]), [[QWEN, "Q4_K_M"]]);
  assert.equal(mark.displacedChatModel(), null);
  loads.length = 0;
  await speakerModelRun(turnOf({ mira: { id: GEMMA, variant: "Q8_0" }, otto: null }, "otto"), runtime, signal);
  assert.equal(loads.length, 0);

  await displace();
  const offConnection = { id: buildExternalModelId("conn-off", "gpt") };
  const fallback = await speakerModelRun(turnOf({ mira: { id: GEMMA, variant: "Q8_0" }, otto: offConnection }, "otto"), runtime, signal);
  assert.equal(fallback.meta?.modelFallback, true);
  assert.deepEqual(loads.map((load) => load.model_path), [QWEN]);

  await displace();
  await speakerModelRun(turnOf({ mira: null, otto: null }, "otto"), runtime, signal);
  assert.deepEqual(loads.map((load) => load.model_path), [QWEN]);

  serveStatus({}, onlyQwen);
  loads.length = 0;
  let attempts = 0;
  onLoad = () => {
    attempts += 1;
    if (attempts === 1) {
      serveStatus({}, { ...onlyQwen, serving: [], serving_checkpoints: [], serving_quants: [] });
      throw new Error("out of memory");
    }
    serveStatus({}, onlyQwen);
  };
  const failed = await speakerModelRun(turnOf({ mira: { id: GEMMA, variant: "Q8_0" }, otto: null }, "mira"), runtime, signal);
  assert.equal(failed.meta?.modelFallback, true);
  assert.deepEqual(loads.map((load) => load.model_path), [GEMMA, QWEN]);

  await displace();
  await restoreDisplacedChatModel(QWEN, "Q4_K_M", signal);
  assert.deepEqual(loads.map((load) => load.model_path), [QWEN]);
  const adapter = readFileSync(new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url), "utf8");
  assert.match(adapter, /speakerServedModel = speaking\.served;\s*\} else if \(!options\.pairId\) \{\s*await restoreDisplacedChatModel\(/);
});

test("a speaker's own model keeps what its status says about hearing and replaying clips", async () => {
  const status = { ...gemmaStatus, has_audio_input: true, chat_audio: true };
  serveStatus({ [GEMMA]: status }, primaryStatus);
  const turn = turnOf({ a: { id: GEMMA, variant: "Q8_0" } }, "a");
  const { runtime } = await speakerModelRun(turn, chatRuntime(), new AbortController().signal);
  const row = runtime.models.find((model) => model.id === GEMMA);
  assert.equal(row?.hasAudioInput, true);
  assert.equal(row?.chatAudio, true);
});

test("a 1:1 chat's composer names the model that answers, not the chat's pick", () => {
  const cloudA = buildExternalModelId("conn-1", "mistral-large");
  const cloudB = buildExternalModelId("conn-2", "gpt");
  const { ownAnsweringModel } = loadWithStubs<typeof import("../src/features/characters/answering-model.ts")>(
    new URL("../src/features/characters/answering-model.ts", import.meta.url),
    {
      "@/features/chat/utils/chat-title": {
        resolveExternalRouting: (id: string) => ({ kind: id === cloudA ? "external" : "unavailable" }),
      },
      "./prompt/round": {},
      "./speaker-model": speakerModel,
      "./store": {},
    },
  );
  const chatOn = (checkpoint: string, loadedModels = loaded) => ({ params: { checkpoint }, activeGgufVariant: "Q4_K_M", loadedModels });
  const answers = (model: { id: string; variant?: string } | null, chatCheckpoint: string, preferredModel?: string) =>
    ownAnsweringModel({ model, assistant: { emoji: "", starters: [], preferredModel } }, chatOn(chatCheckpoint));

  for (const chat of [QWEN, cloudB, ""]) assert.deepEqual(answers({ id: cloudA }, chat), { id: cloudA });
  assert.equal(answers({ id: cloudA }, cloudA), null);
  assert.equal(answers({ id: cloudB }, QWEN), null);
  assert.equal(answers(null, cloudB), null);
  for (const variant of ["Q8_0", "Q4_K_M"]) {
    assert.deepEqual(answers({ id: GEMMA, variant }, cloudB), { id: GEMMA, variant });
  }
  assert.equal(answers(null, cloudB, "org/not-loaded"), null);

  const unloadable = { model: { id: GEMMA, variant: "Q8_0" }, assistant: null };
  const failed = new Set([`${GEMMA}:Q8_0`]);
  assert.equal(ownAnsweringModel(unloadable, chatOn(QWEN, []), failed), null);
  assert.deepEqual(ownAnsweringModel(unloadable, chatOn(QWEN), failed), unloadable.model);
});

test("a chat whose character has its own model leaves the attachment check to the send", async () => {
  const cast = {
    own: { id: "own", model: { id: "org/hears" }, assistant: null },
    chat: { id: "chat", model: { id: QWEN, variant: "Q4_K_M" }, assistant: null },
    plain: { id: "plain", model: null, assistant: null },
    hint: { id: "hint", model: null, assistant: { preferredModel: "org/hears" } },
  };
  const scenes = Object.fromEntries(
    Object.keys(cast).map((id) => [id, { threadId: id, cast: [{ characterId: id, position: 0 }] }]),
  );
  const { characterModelAnswers } = loadWithStubs<typeof import("../src/features/characters/answering-model.ts")>(
    new URL("../src/features/characters/answering-model.ts", import.meta.url),
    {
      "@/features/chat/utils/chat-title": { resolveExternalRouting: () => ({ kind: "off" }) },
      "./prompt/round": await import("../src/features/characters/prompt/round.ts"),
      "./speaker-model": speakerModel,
      "./store": { useCharactersStore: { getState: () => ({ scenes, characters: cast }) } },
    },
  );
  const errors: string[] = [];
  const attach = (activeThreadId: string | null) => {
    const state = {
      activeThreadId,
      activeGgufVariant: "Q4_K_M",
      loadedModels: [],
      modelLoading: false,
      models: [{ id: QWEN, name: "Qwen", hasAudioInput: false }],
      params: { checkpoint: QWEN },
      pendingAudioBase64: null,
    };
    const { AudioAttachmentAdapter } = loadWithStubs<typeof import("../src/features/chat/audio-attachment-adapter.ts")>(
      new URL("../src/features/chat/audio-attachment-adapter.ts", import.meta.url),
      {
        "@/features/characters/answering-model": { characterModelAnswers },
        "@/i18n": { translate: (key: string) => key },
        "@/lib/audio-utils": audioUtils,
        "./utils/recording-transcript": { recordingTranscriptTarget: () => null },
        sonner: { toast: { error: (message: string) => errors.push(message) } },
        "./adapters/mic-clip-state": { micClipRecording: () => false },
        "./lib/external-model-label": { externalModelLabel: () => null },
        "./stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => state } },
      },
    );
    return new AudioAttachmentAdapter(() => "main").add({ file: new File(["clip"], "hi.wav", { type: "audio/wav" }) });
  };
  assert.equal((await attach("own")).name, "hi.wav");
  for (const thread of ["chat", "plain", "hint", null]) {
    await assert.rejects(attach(thread), /Qwen cannot accept audio/, String(thread));
  }
  assert.equal(errors.length, 4);
});

test("a new assistant chat says whether the answering model needs Search to open links", async () => {
  const providers = ["anthropic", "claude_agent", "ollama", "openrouter", "custom"].map((providerType) => ({ id: providerType, providerType }));
  const [claude, ...others] = providers.map(({ id }) => buildExternalModelId(id, "m"));
  const gone = buildExternalModelId("gone", "m");
  const cast: Record<string, object> = {
    plain: { model: null, assistant: {} },
    ownClaude: { model: { id: claude }, assistant: {} },
    ownOllama: { model: { id: others[1] }, assistant: {} },
    ownGone: { model: { id: gone }, assistant: {} },
    ownLocal: { model: { id: GEMMA }, assistant: {} },
    hint: { model: null, assistant: { preferredModel: GEMMA } },
  };
  const characters = Object.fromEntries(
    Object.entries(cast).map(([id, c]) => [id, { id, name: id, firstMes: "", alternateGreetings: [], chatCount: 0, ...c }]),
  );
  const store = { characters, personas: [], personasStatus: "ready", upsert() {}, setScene() {} };
  const useCharactersStore = { getState: () => store };
  const answeringModel = loadWithStubs<object>(new URL("../src/features/characters/answering-model.ts", import.meta.url), {
    "@/features/chat/utils/chat-title": { resolveExternalRouting: (id: string) => ({ kind: id === gone ? "off" : "external" }) },
    "./prompt/round": {},
    "./speaker-model": speakerModel,
    "./store": { useCharactersStore },
  });
  let checkpoint = "";
  let modelId = "";
  const sent: boolean[] = [];
  const known: Record<string, unknown> = {
    "@/features/chat/external-providers": externalProviders,
    "@/features/chat/stores/chat-runtime-store": {
      useChatRuntimeStore: { getState: () => ({ params: { checkpoint }, activeGgufVariant: null, loadedModels: [], newChatModel: { modelId, ggufVariant: null } }) },
    },
    "@/features/chat/provider-capabilities": { providerSupportsBuiltinWebFetch },
    "@/features/chat/stores/external-providers-store": { useExternalProvidersStore: { getState: () => ({ providers }) } },
    "./answering-model": answeringModel,
    "./api": {
      createCharacterChat: async (input: { searchOpensLinks: boolean }) => (sent.push(input.searchOpensLinks), {}),
    },
    "./persona": { resolvePersona: () => ({ id: null, name: "" }) },
    "./store": { useCharactersStore },
  };
  const { startCharacterChat } = loadWithStubs<typeof import("../src/features/characters/actions.ts")>(
    new URL("../src/features/characters/actions.ts", import.meta.url),
    new Proxy(known, { has: () => true, get: (_t, name: string) => known[name] ?? new Proxy({}, { get: () => () => ({}) }) }),
  );
  const needsSearch = async (newChatModel: string, openChatModel: string) => {
    modelId = newChatModel;
    checkpoint = openChatModel;
    sent.length = 0;
    for (const id of Object.keys(cast)) await startCharacterChat([id]);
    return Object.fromEntries(Object.keys(cast).map((id, i) => [id, sent[i]]));
  };
  // The open chat can be a saved one on another model; "" while the default model is still loading.
  for (const open of ["", QWEN, claude, ...others]) {
    for (const selected of ["", QWEN, ...others]) {
      assert.deepEqual(await needsSearch(selected, open), { plain: true, ownClaude: false, ownOllama: true, ownGone: true, ownLocal: true, hint: true });
    }
    assert.deepEqual(await needsSearch(claude, open), { plain: false, ownClaude: false, ownOllama: true, ownGone: false, ownLocal: true, hint: false });
  }
});

test("a speaker's own model thinks as the chat chose, not as the chat's model allows", async () => {
  const signal = new AbortController().signal;
  const kimi = buildExternalModelId("kimi", "kimi-k2.6");
  const ollama = buildExternalModelId("ollama", "m");
  const chat = { ...(chatRuntime() as object), params: { checkpoint: kimi }, toolsEnabled: true, reasoningEnabled: false } as never;
  serveStatus({ [GEMMA]: { ...gemmaStatus, supports_reasoning: true } }, primaryStatus);
  for (const id of [GEMMA, ollama]) {
    const { runtime } = await speakerModelRun(turnOf({ mira: { id } }, "mira"), chat, signal, true);
    assert.deepEqual([runtime.params.checkpoint, runtime.toolsEnabled, runtime.reasoningEnabled], [id, true, true]);
    assert.equal((await speakerModelRun(turnOf({ mira: { id } }, "mira"), chat, signal, false)).runtime.reasoningEnabled, false);
  }
  for (const own of [null, { id: kimi }]) {
    assert.equal((await speakerModelRun(turnOf({ mira: own }, "mira"), chat, signal, true)).runtime.reasoningEnabled, false);
  }
});

const CLOUD = buildExternalModelId("conn-1", "gpt");
const OTHER_CLOUD = buildExternalModelId("conn-2", "mistral-large");
let openTurn: unknown = null;
let picked: { checkpoint: string; variant: string | null } = { checkpoint: CLOUD, variant: null };
const rewrites: Record<string, unknown>[] = [];
const onlyQwen = { ...primaryStatus, serving: [QWEN], serving_checkpoints: [QWEN], serving_quants: ["Q4_K_M"] };
const { ownAnsweringModel } = loadWithStubs<typeof import("../src/features/characters/answering-model.ts")>(
  new URL("../src/features/characters/answering-model.ts", import.meta.url),
  {
    "@/features/chat/utils/chat-title": {
      resolveExternalRouting: (id: string) => ({ kind: id.includes("conn-off") ? "unavailable" : "external" }),
    },
    "./prompt/round": {},
    "./speaker-model": speakerModel,
    "./store": {},
  },
);
const { enhancePrompt } = loadWithStubs<typeof import("../src/features/chat/prompt-enhance.ts")>(
  new URL("../src/features/chat/prompt-enhance.ts", import.meta.url),
  {
    "@/features/characters/answering-model": { ownAnsweringModel },
    "@/features/characters/chat-runtime": {
      resolveCharacterTurn: async ({ threadId }: { threadId?: string }) => (threadId ? openTurn : null),
    },
    "@/features/characters/speaker-model-run": { restoreDisplacedChatModel, speakerModelRun },
    "@/features/hub/lib/model-identity": modelIdentity,
    "@/i18n": { getLocale: () => "en", translate: (key: string, { name }: { name: string }) => `${key} ${name}` },
    zustand: await import("zustand"),
    "zustand/middleware": await import("zustand/middleware"),
    "../../lib/sync-across-windows.ts": { syncAcrossWindows: () => {} },
    "./api/chat-api": {
      getInferenceStatus,
      streamChatCompletions: async function* (request: Record<string, unknown>) {
        rewrites.push(request);
        yield { choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] };
      },
    },
    "./external-providers": externalProviders,
    "./utils/enhance-max-tokens": { enhanceMaxTokens: () => 100 },
    "./stores/chat-runtime-store": {
      useChatRuntimeStore: {
        getState: () => ({
          ...(chatRuntime() as object),
          activeThreadId: "t1",
          params: { checkpoint: picked.checkpoint },
          activeGgufVariant: picked.variant,
        }),
      },
    },
    "./utils/chat-title": { buildShortRequest: async (model: string) => ({ model }) },
    "./utils/pasted-text": await import("../src/features/chat/utils/pasted-text.ts"),
  },
);

async function rewrittenBy(
  turn: unknown,
  pick: string,
  signal = new AbortController().signal,
  threadId?: null,
): Promise<unknown> {
  openTurn = turn;
  picked = { checkpoint: pick, variant: pick === QWEN ? "Q4_K_M" : null };
  rewrites.length = 0;
  await enhancePrompt("draft", "Improve", signal, () => {}, { threadId });
  return rewrites[0]?.model;
}

test("Enhance prompt and commit messages use the model the composer names in a 1:1 chat", async () => {
  const diary = turnOf({ diary: { id: GEMMA, variant: "Q8_0" } }, "diary");
  serveStatus({ [GEMMA]: gemmaStatus }, primaryStatus);
  for (const pick of [CLOUD, QWEN]) {
    statusReads.length = 0;
    assert.equal(await rewrittenBy(diary, pick), `${GEMMA}:Q8_0`);
    assert.deepEqual(statusReads, [undefined, GEMMA]);
  }
  const writer = turnOf({ writer: { id: OTHER_CLOUD } }, "writer");
  assert.equal(await rewrittenBy(writer, QWEN), OTHER_CLOUD);
  assert.equal(await rewrittenBy(writer, QWEN, undefined, null), `${QWEN}:Q4_K_M`);

  const hinted = turnOf({ tutor: null }, "tutor", { tutor: { preferredModel: GEMMA } });
  assert.equal(await rewrittenBy(hinted, CLOUD), `${GEMMA}:Q8_0`);
  serveStatus({}, onlyQwen);
  assert.equal(await rewrittenBy(hinted, CLOUD), CLOUD);

  const group = turnOf({ diary: { id: GEMMA, variant: "Q8_0" }, otto: null }, "diary");
  const offline = turnOf({ writer: { id: buildExternalModelId("conn-off", "gpt") } }, "writer");
  for (const turn of [null, turnOf({ plain: null }, "plain"), group, offline]) {
    assert.equal(await rewrittenBy(turn, CLOUD), CLOUD);
    assert.equal(await rewrittenBy(turn, QWEN), `${QWEN}:Q4_K_M`);
  }
});

test("a rewrite loads the character's local model, and stops rather than reach a connection without it", async () => {
  const diary = turnOf({ diary: { id: GEMMA, variant: "Q8_0" } }, "diary");
  const gemmaOnly = { ...gemmaStatus, serving: [GEMMA], serving_checkpoints: [GEMMA], serving_quants: ["Q8_0"] };
  serveStatus({}, onlyQwen);
  loads.length = 0;
  onLoad = () => serveStatus({ [GEMMA]: gemmaOnly }, gemmaOnly);
  assert.equal(await rewrittenBy(diary, QWEN), `${GEMMA}:Q8_0`);
  assert.deepEqual(loads.map((load) => load.model_path), [GEMMA]);
  onLoad = () => serveStatus({}, onlyQwen);
  assert.equal(await rewrittenBy(null, QWEN), `${QWEN}:Q4_K_M`);
  assert.deepEqual(loads.map((load) => load.model_path), [GEMMA, QWEN]);

  onLoad = () => {
    throw new Error("out of memory");
  };
  const toasts = toastCalls.length;
  for (let press = 0; press < 2; press += 1) {
    await assert.rejects(rewrittenBy(diary, CLOUD), /characters\.speakerModel\.fallbackTitle DIARY/);
    assert.equal(rewrites.length, 0);
  }
  assert.equal(await rewrittenBy(diary, QWEN), `${QWEN}:Q4_K_M`);
  assert.equal(toastCalls.length, toasts);

  const cancelled = new AbortController();
  onLoad = () => {
    cancelled.abort();
    throw new Error("cancelled");
  };
  await assert.rejects(rewrittenBy(diary, CLOUD, cancelled.signal), { name: "AbortError" });
  assert.equal(rewrites.length, 0);
});
