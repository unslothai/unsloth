// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { detectCapabilities } = await import(
  "../src/features/hub/lib/model-capabilities.ts"
);

const HUB = path.join(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
  "src/features/hub",
);
const read = (relative: string) =>
  readFileSync(path.join(HUB, relative), "utf8");

test("every chat model converses, so the Hub shows no Conversational pill", () => {
  // Still detected: Run eligibility tells a conversational embedding-named model from an embedder.
  const keys = detectCapabilities(
    ["conversational", "text-generation-inference", "chat"],
    "image-text-to-text",
    "unsloth/Qwen4-35B-A3B-GGUF",
  ).map((capability) => capability.key);
  assert.ok(keys.includes("conversational"));
  assert.match(
    read("catalog/model-inspector.tsx"),
    /\(model\?\.capabilities \?\? \[\]\)\.filter\(\s*\(capability\) => capability\.key !== "conversational",/,
  );
  assert.match(
    read("catalog/model-card.tsx"),
    /row\.capabilities\.find\(\(capability\) => capability\.key !== "conversational"\)/,
  );
});

test("the inspector reads reasoning from the chat template, falling back to the base model", () => {
  const inspector = read("catalog/model-inspector.tsx");
  const hook = read("hooks/use-template-reasoning.ts");
  assert.match(
    inspector,
    /useTemplateReasoning\(\s*reasoningProbeId,\s*isDataset \? null : \(model\?\.baseModelHubId \?\? null\),/,
  );
  assert.match(inspector, /templateReasoning === false && \(/);
  assert.match(inspector, /No reasoning/);
  assert.match(hook, /if \(value !== null\) break;/);
});

test("task pills carry a task icon and sizes a hard drive", () => {
  const inspector = read("catalog/model-inspector.tsx");
  assert.match(inspector, /"image-text-to-text": ScanImageIcon/);
  assert.match(
    inspector,
    /icon=\{TASK_ICONS\[model\.pipelineTag \?\? ""\] \?\? CubeIcon\}/,
  );
  for (const file of [
    "catalog/models-catalog-rows.tsx",
    "catalog/npu-model-detail.tsx",
    "catalog/model-inspector.tsx",
  ]) {
    const source = read(file);
    assert.doesNotMatch(source, /\bPackageIcon\b/, file);
    assert.match(source, /\bHardDriveIcon\b/, file);
  }
  // The Cache count is not a size, and the SSD pill beside it already shows the drive.
  const header = read("catalog/models-header.tsx");
  assert.doesNotMatch(header, /\bPackageIcon\b|\bHardDriveIcon\b/);
  assert.match(header, /icon=\{CloudDownloadIcon\}\s*label="Cache"/);
});
