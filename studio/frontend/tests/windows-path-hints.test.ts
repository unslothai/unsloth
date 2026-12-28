// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { buildRelativeSaveDirectory } from "../src/features/export/lib/save-directory.ts";
import { loraAdapterPathPlaceholder } from "../src/features/model-picker/model-config/lora-adapter-args.ts";

import { readSrc } from "./helpers/kit.ts";

test("a checkpoint export folder is joined with the server's separator", () => {
  const run = "unsloth_Qwen3-0.6B__project-t0179-qwen3-lora_1796584404";
  assert.equal(
    buildRelativeSaveDirectory("lora", "checkpoint", "Qwen3-0.6B", run, run, "\\"),
    `${run}\\${run}-adapter`,
  );
  assert.equal(
    buildRelativeSaveDirectory("merged", "checkpoint", "Qwen3-0.6B", run, "checkpoint-30"),
    `${run}/checkpoint-30-merged`,
  );
});

test("the Export page passes the Windows separator on a Windows server", () => {
  const src = readSrc("features/export/export-page.tsx");
  assert.match(src, /isWindowsHost \? "\\\\" : "\/"/);
  assert.match(src, /const isWindowsHost = deviceType === "windows";/);
});

test("the LoRA adapter path placeholder follows the server's path style", () => {
  assert.equal(loraAdapterPathPlaceholder("windows"), "C:\\path\\to\\adapter-lora.gguf");
  assert.equal(loraAdapterPathPlaceholder("linux"), "/path/to/adapter-lora.gguf");
  assert.equal(loraAdapterPathPlaceholder("mac"), "/path/to/adapter-lora.gguf");
  const src = readSrc("features/model-picker/components/model-config-page.tsx");
  // The field says "Path to LoRA"; the server's path style is its tooltip.
  assert.match(src, /title=\{loraAdapterPathPlaceholder\(deviceType\)\}/);
  assert.doesNotMatch(src, /placeholder="\/path\/to\/adapter-lora\.gguf"/);
});
