// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { resolveExportTab } from "../src/features/export/constants.ts";

import { readSrcAsync } from "./helpers/kit.ts";

test("the Q4NX tab falls back to LLM without an NPU", () => {
  assert.equal(resolveExportTab("q4nx", false), "llm");
  assert.equal(resolveExportTab("q4nx", true), "q4nx");
  assert.equal(resolveExportTab("diffusion-lora", false), "diffusion-lora");
  assert.equal(resolveExportTab("llm", true), "llm");
});

test("the Export page puts each flow behind its own tab", async () => {
  const page = await readSrcAsync("features/export/export-page.tsx");
  for (const tab of ["llm", "diffusion-lora", "q4nx"]) {
    assert.match(page, new RegExp(`<TabsTrigger value="${tab}"`));
    // Panels stay mounted so a running export survives a tab switch.
    assert.match(
      page,
      new RegExp(
        `<TabsContent value="${tab}" forceMount className=\\{TAB_PANEL\\}>`,
      ),
    );
  }
  assert.equal(page.match(/<ImageLoraExportCard /g)?.length, 1);
  assert.equal(page.match(/<Q4nxConvertCard /g)?.length, 1);
  assert.match(page, /preselectImageLora \? "diffusion-lora" : "llm"/);
  assert.match(
    page,
    /appliedRunRef\.current = preselectRun;\s*setExportTab\("llm"\);/,
  );
});

test("the Export page names AMD NPUs only when one is detected", async () => {
  const page = await readSrcAsync("features/export/export-page.tsx");
  const npuMentions = page.match(/convert GGUFs for AMD NPUs/g) ?? [];
  assert.equal(npuMentions.length, 1);
  assert.match(
    page,
    /\{hasNpu\s*\?\s*"Export models and adapters for deployment, or convert GGUFs for AMD NPUs"/,
  );
});

test("picked GGUF quants outlive a look at another export method and count for GGUF only", async () => {
  const page = await readSrcAsync("features/export/export-page.tsx");
  const counted = page.match(/const quantLevels = (.+);/)?.[1];
  assert.ok(counted, "the picked quants are not told apart from the ones that count");
  const quantLevels = new Function("exportMethod", "pickedQuants", "NO_QUANTS", `return ${counted}`);
  const picked = ["Q4_K_M", "Q8_0"];
  assert.deepEqual(quantLevels("gguf", picked, []), picked);
  for (const method of ["merged", "lora", null])
    assert.deepEqual(quantLevels(method, picked, []), []);
  assert.doesNotMatch(page, /setQuantLevels\(\[\]\)/, "another method dropped the picked quants");
});
