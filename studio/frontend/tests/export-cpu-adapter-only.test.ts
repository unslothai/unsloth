// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A CPU-only host that trains on the CPU backend exports LoRA adapters (LoRA Only, or GGUF's LoRA
// adapter target for llama.cpp); merged and full-model GGUF stay disabled there.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const page = readFileSync(
  new URL("../src/features/export/export-page.tsx", import.meta.url),
  "utf8",
);
const hook = readFileSync(
  new URL("../src/hooks/use-hardware-info.ts", import.meta.url),
  "utf8",
);

test("the hardware hook reads adapter_export_supported, false when absent", () => {
  assert.match(hook, /adapterExportSupported: data\?\.adapter_export_supported === true/);
  assert.match(hook, /adapterExportSupported: false,/);
});

test("an adapter-only host keeps LoRA Only and GGUF, and disables only Merged", () => {
  assert.match(
    page,
    /const adapterExportOnly =\s*exportUnsupported && hardware\.adapterExportSupported;/,
  );
  assert.match(
    page,
    /disabledMethods=\{\s*adapterExportOnly &&\s*effectiveIsAdapter &&\s*!isDecision\s*\? \["merged"\]/,
  );
});

test("GGUF is pinned to the LoRA adapter target and Full model is disabled there", () => {
  assert.match(page, /const ggufTarget = adapterExportOnly \? "lora" : chosenGgufTarget;/);
  assert.match(page, /disabled=\{adapterExportOnly\}\s*onClick=\{\(\) => setGgufTarget\("model"\)\}/);
});

test("only an adapter export may start on an adapter-only host", () => {
  assert.match(
    page,
    /const exportBlocked =\s*exportUnsupported &&\s*!\(adapterExportOnly && \(exportMethod === "lora" \|\| ggufAsLora\)\);/,
  );
  assert.match(page, /!exportBlocked &&/);
  assert.match(page, /if \(exportBlocked\) return;/);
  assert.doesNotMatch(page, /if \(exportUnsupported\) return;/);
});

test("the adapter-only notice is not the destructive Export unavailable banner", () => {
  assert.match(page, /<AlertTitle>Adapter export only<\/AlertTitle>/);
  assert.match(page, /\{exportUnsupported && !adapterExportOnly && \(\s*<Alert variant="destructive">/);
});
