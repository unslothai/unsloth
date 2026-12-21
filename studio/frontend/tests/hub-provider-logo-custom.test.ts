// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  matchProviderLogo,
  resolveCustomModelLogo,
} from "../src/features/hub/lib/provider-logos.ts";

test("custom OpenAI-compatible model IDs resolve case-insensitively to maker logos", () => {
  assert.equal(resolveCustomModelLogo("mistral-5-nano")?.id, "mistralai");
  assert.equal(resolveCustomModelLogo("mistral-5-nano-chat")?.id, "mistralai");
  assert.equal(
    resolveCustomModelLogo("mistral-5-nano-reasoner")?.id,
    "mistralai",
  );
  assert.equal(resolveCustomModelLogo("qwen2.5-72b-instruct")?.id, "qwen");
  assert.equal(resolveCustomModelLogo("Qwen/qwen3-32b")?.id, "qwen");
  assert.equal(resolveCustomModelLogo("deepseek-r1")?.id, "deepseek-ai");
  assert.equal(resolveCustomModelLogo("llama-3.3-70b")?.id, "meta-llama");
});

test("unknown custom model IDs return null so the provider fallback stays intact", () => {
  assert.equal(resolveCustomModelLogo("my-local-model"), null);
  assert.equal(resolveCustomModelLogo(""), null);
  assert.equal(resolveCustomModelLogo(null), null);
});

test("Hub matchProviderLogo remains case-sensitive for lowercase prefixes", () => {
  assert.equal(matchProviderLogo("muse-glimmer-30b-gguf"), null);
});
