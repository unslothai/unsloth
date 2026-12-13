// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Each group member can answer with a model of its own: a loaded local model or a connection model.
// Nothing is ever loaded for it; an unavailable one falls back to the chat's model with one notice.

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, readSrc, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
installLocalStorageFake();

const speakerModel = await import("../src/features/characters/speaker-model.ts");
const { routeSpeakerModel, speakerModelOptions, speakerModelKey, speakerModelOf, preferredModelOf } = speakerModel;
const noticeSwitch = await import("../src/features/chat/components/chat-model-notice-switch.ts");
const externalProviders = await import("../src/features/chat/external-providers.ts");
const modelIdentity = await import("../src/features/hub/lib/model-identity.ts");
const { buildExternalModelId } = externalProviders;
const { blankDraft, draftOf, toSavePayload } = await import("../src/features/characters/draft.ts");
const { roleplayMetaOf } = await import("../src/features/characters/meta.ts");

type Status = Record<string, unknown>;
const toastCalls: { kind: string; title: string }[] = [];
let statuses: { byModel: Record<string, Status>; primary: Status } = { byModel: {}, primary: {} };
const statusRequests: (string | undefined)[] = [];
let connectionOn = true;

const { speakerModelRun } = loadWithStubs<typeof import("../src/features/characters/speaker-model-run.ts")>(
  new URL("../src/features/characters/speaker-model-run.ts", import.meta.url),
  {
    "@/features/chat/api/chat-api": {
      getInferenceStatus: async (_signal: AbortSignal, model?: string) => {
        statusRequests.push(model);
        return (model && statuses.byModel[model]) || statuses.primary;
      },
    },
    "@/features/chat/components/chat-model-notice-switch": noticeSwitch,
    "@/features/chat/external-providers": externalProviders,
    "@/features/chat/lib/apply-inference-status-to-store": {
      reasoningCapsFromLoad: () => ({}),
      resolveInferenceCheckpointId: (status: Status) => status.model_identifier ?? null,
    },
    "@/features/chat/lib/speech-only-status": { isSpeechOnlyStatus: () => false },
    "@/features/chat/stores/chat-runtime-store": { resolvePreserveThinkingOnLoad: () => false },
    "@/features/chat/types/api": { isMultimodalResponse: () => false },
    "@/features/chat/utils/chat-title": {
      resolveExternalRouting: () => ({ kind: connectionOn ? "external" : "unavailable" }),
    },
    "@/features/chat/utils/queued-model-capabilities": { mergeQueuedModelCapabilities: (models: unknown) => models },
    "@/features/hub/lib/model-identity": modelIdentity,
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

test("a speaker's model routes to its loaded slot, the chat's model, or falls back; never a load", () => {
  assert.deepEqual(routeSpeakerModel(null, context()), { kind: "chat" });
  assert.deepEqual(routeSpeakerModel({ id: GEMMA, variant: "Q8_0" }, context()), {
    kind: "local",
    checkpoint: GEMMA,
    variant: "Q8_0",
  });
  // No quant picked: any loaded quant of the repo answers.
  assert.deepEqual(routeSpeakerModel({ id: GEMMA }, context()), { kind: "local", checkpoint: GEMMA, variant: "Q8_0" });
  assert.deepEqual(routeSpeakerModel({ id: QWEN, variant: "Q4_K_M" }, context()), { kind: "chat" });
  // Another quant of a loaded repo is a different load.
  assert.deepEqual(routeSpeakerModel({ id: GEMMA, variant: "Q4_K_M" }, context()), { kind: "fallback" });
  assert.deepEqual(routeSpeakerModel({ id: "unsloth/Llama-3.2-1B-GGUF" }, context()), { kind: "fallback" });

  const connection = buildExternalModelId("conn-1", "llama-3.1-8b");
  assert.deepEqual(routeSpeakerModel({ id: connection }, context()), { kind: "external", checkpoint: connection });
  assert.deepEqual(routeSpeakerModel({ id: connection }, context({ externalAvailable: () => false })), {
    kind: "fallback",
  });
  assert.deepEqual(routeSpeakerModel({ id: connection }, context({ chatCheckpoint: connection })), { kind: "chat" });
  // A local speaker in a chat on a connection still goes to its loaded slot.
  assert.deepEqual(routeSpeakerModel({ id: GEMMA }, context({ chatCheckpoint: connection, chatVariant: null })), {
    kind: "local",
    checkpoint: GEMMA,
    variant: "Q8_0",
  });
});

test("the editor offers each loaded model with its quant, then each connection's models", () => {
  const options = speakerModelOptions(
    [
      { checkpoint: QWEN, quant: "Q4_K_M" },
      { checkpoint: `${GEMMA}:Q8_0`, quant: "Q8_0" },
      { checkpoint: QWEN, quant: "Q4_K_M" },
    ],
    [{ id: "conn-1", name: "My llama-server", models: ["alice", "bob"] }],
    new Map([[QWEN, "Qwen3 0.6B"]]),
  );
  assert.deepEqual(
    options.map((option) => [option.group, option.label, option.value]),
    [
      ["loaded", "Qwen3 0.6B (Q4_K_M)", { id: QWEN, variant: "Q4_K_M" }],
      ["loaded", "gemma-3-270m-it-GGUF (Q8_0)", { id: GEMMA, variant: "Q8_0" }],
      ["connection", "alice · My llama-server", { id: buildExternalModelId("conn-1", "alice") }],
      ["connection", "bob · My llama-server", { id: buildExternalModelId("conn-1", "bob") }],
    ],
  );
  assert.notEqual(speakerModelKey({ id: QWEN, variant: "Q4_K_M" }), speakerModelKey({ id: QWEN, variant: "Q8_0" }));
});

test("the model saves with the character and an unset one is cleared", () => {
  const set = toSavePayload({ ...blankDraft(), name: "Mira", model: { id: GEMMA, variant: "Q8_0" } });
  assert.deepEqual(set.fields.model, { id: GEMMA, variant: "Q8_0" });
  assert.ok(!set.clear.includes("model"));
  const unset = toSavePayload({ ...blankDraft(), name: "Mira" });
  assert.equal("model" in unset.fields, false);
  assert.ok(unset.clear.includes("model"));
  const character = { ...blankDraft(), id: "c", extensions: {}, model: { id: GEMMA } } as never;
  assert.deepEqual(draftOf(character).model, { id: GEMMA });
});

test("a reply keeps the model it was stamped with", () => {
  const meta = roleplayMetaOf({
    metadata: { custom: { roleplay: { kind: "reply", speakerId: "a", speakerName: "A", model: "Gemma", modelFallback: true } } },
  });
  assert.deepEqual(meta, { kind: "reply", speakerId: "a", speakerName: "A", model: "Gemma", modelFallback: true });
  const plain = roleplayMetaOf({ metadata: { roleplay: { kind: "reply", speakerId: "a", speakerName: "A", model: 3 } } });
  assert.deepEqual(plain, { kind: "reply", speakerId: "a", speakerName: "A" });
});

function serveStatus(byModel: Record<string, Status>, primary: Status) {
  statuses = { byModel, primary };
  statusRequests.length = 0;
  return statusRequests;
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

test("each group turn runs on the speaker's own loaded model and the chat keeps its pick", async () => {
  const requests = serveStatus({ [GEMMA]: gemmaStatus }, primaryStatus);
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
  assert.ok(requests.includes(GEMMA));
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

  // A member without a model of its own speaks with the chat's model, labelled so the mix shows.
  const otto = await speakerModelRun(turnOf({ mira: { id: GEMMA }, otto: null }, "otto"), chatRuntime(), signal);
  assert.equal(otto.runtime.params.checkpoint, QWEN);
  assert.equal(otto.chatModel, undefined);
  assert.deepEqual(otto.meta, { model: "Qwen3-0.6B-GGUF (Q4_K_M)" });

  // Nobody has a model of their own: the run is untouched and nothing is stamped.
  const runtime = chatRuntime();
  const plain = await speakerModelRun(turnOf({ mira: null, otto: null }, "mira"), runtime, signal);
  assert.equal(plain.runtime, runtime);
  assert.equal(plain.meta, undefined);
});

test("an unavailable speaker model falls back to the chat's model with one notice", async () => {
  serveStatus({}, { ...primaryStatus, serving: [QWEN], serving_checkpoints: [QWEN], serving_quants: ["Q4_K_M"] });
  const signal = new AbortController().signal;
  const before = toastCalls.length;
  const runtime = chatRuntime();
  const turn = turnOf({ mira: { id: GEMMA, variant: "Q8_0" }, otto: null }, "mira");
  const run = await speakerModelRun(turn, runtime, signal);
  assert.equal(run.runtime, runtime);
  assert.equal(run.chatModel, undefined);
  assert.deepEqual(run.meta, { model: "Qwen3-0.6B-GGUF (Q4_K_M)", modelFallback: true });
  assert.equal(toastCalls.length, before + 1);
  assert.equal(toastCalls.at(-1)?.kind, "info");
  assert.match(toastCalls.at(-1)?.title ?? "", /MIRA/);
  await speakerModelRun(turn, runtime, signal);
  assert.equal(toastCalls.length, before + 1);

  // A connection that is switched off falls back the same way; one that is on takes the turn.
  const connection = buildExternalModelId("conn-9", "alice");
  connectionOn = false;
  const off = await speakerModelRun(turnOf({ mira: { id: connection } }, "mira"), runtime, signal);
  assert.equal(off.meta?.modelFallback, true);
  connectionOn = true;
  const on = await speakerModelRun(turnOf({ mira: { id: connection } }, "mira"), runtime, signal);
  assert.equal(on.runtime.params.checkpoint, connection);
  assert.equal(on.meta?.modelFallback, undefined);
});

test("the adapter picks the speaker before reading the model, and builds the prompt for that same speaker", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const turnAt = adapter.indexOf("const characterTurn = await resolveCharacterTurn(");
  const paramsAt = adapter.indexOf("const { params } = runtime;", turnAt);
  assert.ok(turnAt > 0 && paramsAt > turnAt);
  assert.match(adapter.slice(turnAt, paramsAt), /speakerModelRun\(characterTurn, runtime, abortSignal\)/);
  assert.match(adapter, /model:\s*speakerServedModel \?\?\s*servedCheckpoint\(/);
  assert.match(adapter, /prepareCharacterRun\(\{[\s\S]{0,200}turn: characterTurn,\s*model: speakerModelMeta,/);
  // The chat's own pick is what reopening it offers, not the speaker's model.
  assert.match(adapter, /speakerChatModel\?\.checkpoint \?\? modelId/);
});

test("an assistant's own model wins, else its preferred model; a pick writes the portable preferred id", () => {
  assert.deepEqual(speakerModelOf({ model: { id: GEMMA }, assistant: { emoji: "", starters: [], preferredModel: QWEN } }), {
    model: { id: GEMMA },
    preferred: false,
  });
  assert.deepEqual(speakerModelOf({ model: null, assistant: { emoji: "", starters: [], preferredModel: `${GEMMA}:Q8_0` } }), {
    model: { id: GEMMA, variant: "Q8_0" },
    preferred: true,
  });
  assert.deepEqual(speakerModelOf({ model: null, assistant: { emoji: "", starters: [], preferredModel: " " } }), null);
  assert.equal(speakerModelOf({ model: null, assistant: null }), null);
  assert.equal(preferredModelOf({ id: GEMMA, variant: "Q8_0" }), `${GEMMA}:Q8_0`);
  assert.equal(preferredModelOf({ id: buildExternalModelId("conn-1", "alice") }), undefined);
  assert.equal(preferredModelOf(null), undefined);
});

test("an assistant's preferred model answers when loaded, and a miss stays quiet", async () => {
  const signal = new AbortController().signal;
  serveStatus({ [GEMMA]: gemmaStatus }, primaryStatus);
  const loaded = await speakerModelRun(turnOf({ tutor: null }, "tutor", { tutor: { preferredModel: GEMMA } }), chatRuntime(), signal);
  assert.equal(loaded.runtime.params.checkpoint, GEMMA);
  assert.equal(loaded.meta?.model, "gemma-3-270m-it-GGUF");

  serveStatus({}, { ...primaryStatus, serving: [QWEN], serving_checkpoints: [QWEN], serving_quants: ["Q4_K_M"] });
  const before = toastCalls.length;
  const runtime = chatRuntime();
  const missed = await speakerModelRun(turnOf({ tutor: null }, "tutor", { tutor: { preferredModel: GEMMA } }), runtime, signal);
  assert.equal(missed.runtime, runtime);
  assert.equal(missed.meta, undefined);
  assert.equal(toastCalls.length, before);
});

test("assistants edit their model in the one Model section, and the composer only suggests a model not loaded at all", () => {
  const editor = readSrc("features/characters/pages/character-editor-page.tsx");
  const section = editor.slice(editor.indexOf("<SpeakerModelEditor"), editor.indexOf("</EditorSection>", editor.indexOf("<SpeakerModelEditor")));
  assert.match(section, /model=\{speakerModelOf\(draft\)\?\.model\}/);
  assert.match(section, /if \(assistant\) set\("assistant", \{ \.\.\.assistant, preferredModel: preferredModelOf\(model\) \}\)/);
  assert.doesNotMatch(readSrc("features/characters/components/editor/assistant-defaults-editor.tsx"), /assistant-preferred-model/);
  const bar = readSrc("features/characters/chat/speaker-bar.tsx");
  assert.match(bar, /!chatModelIsResident\(wanted, checkpoint, variant \?\? null\) && !chatModelLoadedTarget\(wanted, loadedModels\)/);
});
