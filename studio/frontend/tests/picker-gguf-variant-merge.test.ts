// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { GgufVariantDetail } from "../src/features/chat";
import { mergePickerGgufVariants } from "../src/features/model-picker/components/model-selector/gguf-discovery.ts";

// Local "Q8_0" and Hub "kokoro-82m/Q8_0" describe one file, so the picker shows one downloaded row.
const variant = (quant: string, filename: string, downloaded: boolean, display_label: string | null = null) =>
  ({ quant, filename, downloaded, display_label, size_bytes: 189550976 }) as GgufVariantDetail;

test("one file stays one row when local and Hub quant keys differ", () => {
  const local = [
    variant("Q8_0", "Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf", true),
    variant("Q4_K_M", "local-only.gguf", true),
  ];
  const remote = [
    variant("kokoro-82m/Q8_0", "Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf", true, "Q8_0 · kokoro-82m"),
    variant("kokoro-82m/BF16", "Kokoro-82M-GGUF/kokoro-82m-bf16.gguf", false, "BF16 · kokoro-82m"),
    variant("", "", false),
  ];
  const rows = mergePickerGgufVariants(local, remote);
  assert.equal(rows.length, 4);
  const q8 = rows.find((v) => v.filename.endsWith("q8_0.gguf"));
  assert.equal(q8?.quant, "Q8_0");
  assert.equal(q8?.downloaded, true);
  assert.equal(q8?.display_label, "Q8_0 · kokoro-82m");
  assert.ok(rows.some((v) => v.quant === "Q4_K_M"));
  assert.ok(rows.some((v) => v.quant === "kokoro-82m/BF16"));
});
