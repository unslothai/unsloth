// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Each group member can answer with a model of its own: a loaded local model or a connection model.
// Nothing is ever loaded for it; an unavailable one falls back to the chat's model with one notice.

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
installLocalStorageFake();

const speakerModel = await import("../src/features/characters/speaker-model.ts");
const { routeSpeakerModel } = speakerModel;
const noticeSwitch = await import("../src/features/chat/components/chat-model-notice-switch.ts");
const externalProviders = await import("../src/features/chat/external-providers.ts");
const modelIdentity = await import("../src/features/hub/lib/model-identity.ts");
const { buildExternalModelId } = externalProviders;

type Status = Record<string, unknown>;
const toastCalls: { kind: string; title: string }[] = [];
let statuses: { byModel: Record<string, Status>; primary: Status } = { byModel: {}, primary: {} };

const { speakerModelRun } = loadWithStubs<typeof import("../src/features/characters/speaker-model-run.ts")>(
  new URL("../src/features/characters/speaker-model-run.ts", import.meta.url),
  {
    "@/features/chat/api/chat-api": {
      getInferenceStatus: async (_signal: AbortSignal, model?: string) => {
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
      resolveExternalRouting: () => ({ kind: "external" }),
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

test("a speaker's model routes to its loaded slot or falls back; never a load", () => {
  assert.deepEqual(routeSpeakerModel({ id: GEMMA, variant: "Q8_0" }, context()), {
    kind: "local",
    checkpoint: GEMMA,
    variant: "Q8_0",
  });
  // Another quant of a loaded repo is a different load.
  assert.deepEqual(routeSpeakerModel({ id: GEMMA, variant: "Q4_K_M" }, context()), { kind: "fallback" });
  const connection = buildExternalModelId("conn-1", "llama-3.1-8b");
  assert.deepEqual(routeSpeakerModel({ id: connection }, context()), { kind: "external", checkpoint: connection });
  assert.deepEqual(routeSpeakerModel({ id: connection }, context({ externalAvailable: () => false })), {
    kind: "fallback",
  });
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
  await speakerModelRun(turn, runtime, signal);
  assert.equal(toastCalls.length, before + 1);
});

test("an assistant's preferred model answers when loaded, and a miss stays quiet", async () => {
  const signal = new AbortController().signal;
  serveStatus({ [GEMMA]: gemmaStatus }, primaryStatus);
  const loaded = await speakerModelRun(turnOf({ tutor: null }, "tutor", { tutor: { preferredModel: GEMMA } }), chatRuntime(), signal);
  assert.equal(loaded.runtime.params.checkpoint, GEMMA);

  serveStatus({}, { ...primaryStatus, serving: [QWEN], serving_checkpoints: [QWEN], serving_quants: ["Q4_K_M"] });
  const before = toastCalls.length;
  const runtime = chatRuntime();
  const missed = await speakerModelRun(turnOf({ tutor: null }, "tutor", { tutor: { preferredModel: GEMMA } }), runtime, signal);
  assert.equal(missed.runtime, runtime);
  assert.equal(missed.meta, undefined);
  assert.equal(toastCalls.length, before);

  // A card's hint never routes to a connection, and a pick never exports an install's path.
  const imported = await speakerModelRun(
    turnOf({ tutor: null }, "tutor", { tutor: { preferredModel: buildExternalModelId("conn-1", "gpt") } }),
    runtime,
    signal,
  );
  assert.equal(imported.runtime, runtime);
  assert.equal(speakerModel.preferredModelOf({ id: "/Users/me/models/my-model.gguf" }), undefined);
  assert.equal(speakerModel.preferredModelOf({ id: GEMMA, variant: "Q8_0" }), `${GEMMA}:Q8_0`);
});
