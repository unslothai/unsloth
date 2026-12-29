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

test("the popup names every loaded model once, a local file not again by its path", () => {
  const path = "/models/Local-F16.gguf";
  const api = {
    active_model: "org/A-GGUF:Q4_K_M",
    additional_models: [{ model: "Local-F16:F16" }],
  } as ApiMonitorResponse;
  const status = [
    { id: "org/A-GGUF", quant: "Q4_K_M" },
    { id: path, checkpoint: path },
    { id: "amd/Npu" },
  ];
  assert.deepEqual(servedModelNames(api, status, null), [
    "org/A-GGUF:Q4_K_M",
    "Local-F16:F16",
    "amd/Npu",
  ]);
});
