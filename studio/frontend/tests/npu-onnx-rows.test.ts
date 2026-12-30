// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as NpuApi from "../src/features/npu/api.ts";
import * as runtimeVersions from "../src/features/npu/runtime-versions.ts";
import * as displayName from "../src/features/npu/display-name.ts";
import * as formatFastApiError from "../src/lib/format-fastapi-error.ts";
import * as searchMatch from "../src/lib/search-match.ts";
import * as sseJsonEvents from "../src/lib/sse-json-events.ts";
import { enText } from "./helpers/en-text.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const api = loadWithStubs<typeof NpuApi>(
  new URL("../src/features/npu/api.ts", import.meta.url),
  {
    "@/features/auth/api": { authFetch: async () => new Response("{}") },
    "@/lib/format-fastapi-error": formatFastApiError,
    "./display-name": displayName,
    "@/lib/search-match": searchMatch,
    "@/lib/sse-json-events": sseJsonEvents,
    "@/i18n": { translate: enText },
    "./runtime-versions": runtimeVersions,
  },
);

function model(overrides: Partial<NpuApi.NpuModel>): NpuApi.NpuModel {
  return {
    id: "qwen3-0.6b-FLM",
    model_path: "lemonade:qwen3-0.6b-FLM",
    checkpoint: "qwen3:0.6b",
    size_gb: 0.66,
    downloaded: false,
    labels: ["chat"],
    supports_vision: false,
    supports_reasoning: false,
    supports_tools: false,
    max_context_length: null,
    resume_percent: null,
    ...overrides,
  };
}

const hybrid = model({
  id: "Qwen3-4B-Hybrid",
  model_path: "lemonade:Qwen3-4B-Hybrid",
  checkpoint: "amd/Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid",
  hf_repo: "amd/Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid",
  size_gb: 5.17,
  recipe: "ryzenai-llm",
  execution: "hybrid",
});

test("an ONNX hybrid model says it runs on the NPU and the iGPU", () => {
  assert.equal(api.isNpuOnnxModel(hybrid), true);
  assert.equal(api.npuEngineLabel(hybrid), "NPU + iGPU (ONNX)");
  assert.deepEqual(api.npuRowDetails(hybrid), ["NPU + iGPU (ONNX)", "5.2 GB"]);
});

test("an ONNX NPU-only model and a FastFlowLM model keep NPU", () => {
  const npuOnly = { ...hybrid, execution: "npu" as const };
  assert.equal(api.npuEngineLabel(npuOnly), "NPU (ONNX)");
  // Servers from before this field send no recipe: FastFlowLM, as always.
  const flm = model({});
  assert.equal(api.isNpuOnnxModel(flm), false);
  assert.equal(api.npuEngineLabel(flm), "NPU");
  assert.equal(api.npuRowDetails(flm)[0], "NPU");
});

test("searching for hybrid or the amd repo finds the ONNX model", () => {
  const rows = [model({}), hybrid];
  assert.deepEqual(
    api.npuRowsFor(rows, { onDevice: false, query: "hybrid" }).map((m) => m.id),
    ["Qwen3-4B-Hybrid"],
  );
  assert.deepEqual(
    api.npuRowsFor(rows, { onDevice: false, query: "amd qwen3" }).map((m) => m.id),
    ["Qwen3-4B-Hybrid"],
  );
});
