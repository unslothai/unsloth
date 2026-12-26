// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { controlnetFitNote } from "../src/features/images/lib/controlnet-note.ts";

test("the Qwen-Image ControlNet says so when the loaded model is 2512", () => {
  const newer = { repo_id: "unsloth/Qwen-Image-2512-GGUF", base_repo: null, gguf_filename: "qwen-image-2512-Q4_K_M.gguf" };
  assert.match(controlnetFitNote("qwen-union", newer) ?? "", /little effect on Qwen-Image-2512/);
  assert.match(controlnetFitNote("qwen-union", { base_repo: "Qwen/Qwen-Image-2512" }) ?? "", /2512/);
  assert.equal(controlnetFitNote("qwen-union", { repo_id: "unsloth/Qwen-Image-GGUF", gguf_filename: "qwen-image-Q4_K_M.gguf" }), null);
  assert.equal(controlnetFitNote("my-own", newer), null);
  assert.equal(controlnetFitNote("qwen-union", null), null);
});
