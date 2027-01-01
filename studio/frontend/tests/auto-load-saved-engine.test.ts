// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

registerBundlerResolver();

const engines = await import("../src/lib/managed-engine.ts");
const launch = await import("../src/features/chat/lib/engine-launch-fields.ts");
const { llamaServerLoadFields } = await import(
  "../src/features/chat/lib/load-request.ts"
);

const source = readSrc("features/chat/api/chat-adapter.ts");
const tree = ts.createSourceFile("a.ts", source, ts.ScriptTarget.Latest, true);
let declaration: ts.FunctionDeclaration | undefined;
const visit = (node: ts.Node): void => {
  if (ts.isFunctionDeclaration(node) && node.name?.text === "loadAutoLoadCandidate") {
    declaration = node;
  }
  ts.forEachChild(node, visit);
};
visit(tree);
assert.ok(declaration, "loadAutoLoadCandidate is no longer defined");
const { outputText } = ts.transpileModule(declaration.getText(tree), {
  compilerOptions: { target: ts.ScriptTarget.ES2022 },
});

type Request = Record<string, unknown>;
const STOP = new Error("stopped at the load request");
let probes = 0;
const mlxChecks: unknown[] = [];

async function requestFor(
  candidate: { id: string; loadId?: string; kind: "gguf" | "model"; ggufVariant: string | null },
  saved: Record<string, unknown>,
  lastMode = "auto",
): Promise<Request> {
  let sent: Request | undefined;
  probes = 0;
  mlxChecks.length = 0;
  const config = { customContextLength: null, selectedGpuIds: null, ...saved };
  const scope: Record<string, unknown> = {
    ...engines,
    ...launch,
    llamaServerLoadFields,
    autoLoadCancelled: false,
    loadAttempts: 0,
    validateFailures: 0,
    MAX_AUTO_LOAD_ATTEMPTS: 3,
    MAX_AUTO_VALIDATE_FAILURES: 12,
    GPU_LAYERS_AUTO: -1,
    hfToken: null,
    trustRemoteCode: false,
    specSettings: { speculativeType: "auto", specDraftNMax: null },
    useChatRuntimeStore: { getState: () => ({ gpuMemoryMode: lastMode }) },
    usePlatformStore: { getState: () => ({}) },
    failureLabelFor: () => candidate.id,
    resolveInitialConfig: () => ({ config }),
    resolvePickConfig: async () => config,
    resolveLoadMaxSeqLength: () => 0,
    resolveFitMaxSeqLength: () => 0,
    isServedByMlx: (...args: unknown[]) => {
      mlxChecks.push(args[4]);
      return false;
    },
    ensureGpuDeviceCache: async () => {},
    prepareHfTokenForUse: async () => ({ proceed: true, token: null }),
    fetchGgufStagedMetadata: async () => {
      probes += 1;
      return { isDiffusion: false, diffusionUnknown: false };
    },
    loadManagedLlamaFlags: async () => null,
    fetchLoadExtraArgs: async () => ({ explicit: false, tokens: [] }),
    reconcilePersistedGpuIds: (ids: number[] | null) => ids,
    reconcileTensorSplit: () => null,
    resolveSpeculativeType: () => "auto",
    openChatTokens: () => 651,
    canAutoLoadRecordingFailures: async (_label: string, request: Request) => {
      sent = request;
      return true;
    },
    options: undefined,
    retainedContextPin: () => null,
    noteLoadFailure: () => {},
    loadModel: async () => {
      throw STOP;
    },
    skippedAutoLoadCandidates: new Set<string>(),
    autoLoadCandidateKey: () => "",
  };
  const run = new Function(
    ...Object.keys(scope),
    `${outputText}\nreturn loadAutoLoadCandidate;`,
  )(...Object.values(scope)) as (candidate: unknown) => Promise<boolean>;
  await assert.rejects(run({ maxSeqLength: 0, successLabel: "", ...candidate }), STOP);
  assert.ok(sent, "no request was built");
  return sent;
}

const QWEN4 = {
  id: "unsloth/Qwen4-35B-A3B-GGUF",
  loadId: "/other/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/abc",
  kind: "gguf",
  ggufVariant: "UD-Q4_K_XL",
} as const;
const CHECKPOINT = { id: "org/model-FP8", kind: "model", ggufVariant: null } as const;

test("a GGUF saved for Strata auto-loads on Strata with its launch settings", async () => {
  const request = await requestFor(QWEN4, {
    engine: "strata",
    engineMtp: "on",
    engineParallelRequests: 2,
    engramPrecision: "q8_0",
    chatTemplateOverride: "{{ custom }}",
  });
  assert.equal(request.engine, "strata");
  assert.equal(request.strata_local_only, true);
  assert.equal(request.engine_mtp, "on");
  assert.equal(request.engine_parallel_requests, 2);
  assert.equal(request.load_in_4bit, false);
  assert.equal(request.chat_template_override, null);
  assert.equal("engram_precision" in request, false);
  // Strata refuses its catalog builds by path.
  assert.equal(request.model_path, QWEN4.id);
});

test("a GPU pick saved for Strata reaches it without the check that needs llama-server", async () => {
  const strata = await requestFor(QWEN4, { engine: "strata", selectedGpuIds: [1] });
  assert.deepEqual(strata.gpu_ids, [1]);
  assert.equal(probes, 0);
  await requestFor(QWEN4, { engine: "auto", selectedGpuIds: [1] });
  assert.equal(probes, 1);
});

test("a checkpoint saved for vLLM auto-loads on vLLM with its precision and GPUs", async () => {
  const request = await requestFor(CHECKPOINT, {
    engine: "vllm",
    enginePrecision: "fp8",
    engineParallelism: "pipeline",
    engineSeed: 7,
    engineGpuMemoryUtilization: 0.5,
    selectedGpuIds: [0, 1],
  });
  assert.equal(request.engine, "vllm");
  // On a Mac, "auto" here would size and tune the load as MLX.
  assert.deepEqual(mlxChecks, ["vllm", "vllm", "vllm"]);
  assert.equal(request.engine_precision, "fp8");
  assert.equal(request.engine_parallelism, "pipeline");
  assert.equal(request.engine_seed, 7);
  assert.equal(request.engine_gpu_memory_utilization, 0.5);
  assert.deepEqual(request.gpu_ids, [0, 1]);
  assert.equal(request.load_in_4bit, false);
});

test("a model saved for the default engine keeps its load path, 4-bit choice and template", async () => {
  const gguf = await requestFor(QWEN4, { engine: "auto", chatTemplateOverride: "{{ custom }}" });
  assert.equal(gguf.engine, "auto");
  assert.equal(gguf.model_path, QWEN4.loadId);
  assert.equal(gguf.load_in_4bit, true);
  assert.equal(gguf.chat_template_override, "{{ custom }}");
  const checkpoint = await requestFor(CHECKPOINT, { loadIn4bit: false, selectedGpuIds: [1] });
  assert.equal(checkpoint.engine, "auto");
  assert.equal(checkpoint.load_in_4bit, false);
  assert.equal("gpu_ids" in checkpoint, false);
});

test("a GGUF never auto-loads on vLLM or SGLang, which cannot read it", async () => {
  for (const engine of ["vllm", "sglang"]) {
    assert.equal((await requestFor(QWEN4, { engine })).engine, "auto");
  }
});

test("an auto-load follows the model's own GPU memory mode, not the last model's Manual", async () => {
  assert.equal((await requestFor(QWEN4, {}, "manual")).gpu_memory_mode, "auto");
  const own = await requestFor(QWEN4, { gpuMemoryMode: "manual", gpuLayers: 20 });
  assert.equal(own.gpu_memory_mode, "manual");
});

test("only a GGUF load names the tokens of the open chat", async () => {
  assert.equal((await requestFor(QWEN4, {})).open_chat_tokens, 651);
  assert.equal((await requestFor(CHECKPOINT, {})).open_chat_tokens, undefined);
});
