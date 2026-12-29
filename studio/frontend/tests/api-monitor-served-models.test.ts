// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ApiMonitorResponse } from "../src/features/chat/types/api.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { servedModelNames } = await import(
  "../src/features/api-monitor/served-models.ts"
);

const LOCAL = "/models/Local-F16.gguf";

function response(overrides: Partial<ApiMonitorResponse>): ApiMonitorResponse {
  // biome-ignore lint/style/useNamingConvention: API schema
  return { status: "ready", active_requests: 0, entries: [], ...overrides };
}

test("the popup names models kept beside the primary before /status has loaded", () => {
  const api = response({
    active_model: "org/A-GGUF:Q4_K_M",
    additional_models: [{ model: "org/B-GGUF:F16" }],
  });
  const names = ["org/A-GGUF:Q4_K_M", "org/B-GGUF:F16"];
  assert.deepEqual(servedModelNames(api, [], null), names);
  const status = [
    { id: "org/A-GGUF", quant: "Q4_K_M" },
    { id: "org/b-gguf", quant: "F16" },
  ];
  assert.deepEqual(servedModelNames(api, status, "org/A-GGUF"), names);
});

test("a local file is not listed again by its path, a model only /status knows is added", () => {
  const status = [{ id: LOCAL, checkpoint: LOCAL }, { id: "amd/Npu" }];
  const primary = { active_model: "Local-F16:F16", additional_models: [] };
  const kept = {
    active_model: null,
    additional_models: [{ model: "Local-F16:F16" }],
  };
  for (const loaded of [primary, kept]) {
    assert.deepEqual(servedModelNames(response(loaded), status, null), [
      "Local-F16:F16",
      "amd/Npu",
    ]);
  }
});

test("an older backend drops only the resident's own path", () => {
  const api = response({ active_model: "Local-F16:F16" });
  const status = [{ id: LOCAL, checkpoint: LOCAL }];
  assert.deepEqual(servedModelNames(api, status, LOCAL), ["Local-F16:F16"]);
  assert.deepEqual(servedModelNames(api, status, null), ["Local-F16:F16", LOCAL]);
  assert.deepEqual(servedModelNames(null, status, null), [LOCAL]);
});
