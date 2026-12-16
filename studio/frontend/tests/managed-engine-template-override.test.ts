// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
const managed = await import("../src/lib/managed-engine.ts");
const { DEFAULT_PER_MODEL_CONFIG } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const { residentRuntimeMatchesConfig } = await import(
  "../src/features/chat/lib/resident-config-match.ts"
);

const standing = {
  speculativeType: "auto",
  gpuMemoryMode: "auto" as const,
  gpuLayers: -1,
  nCpuMoe: 0,
  reconcileGpuIds: (ids: number[] | null) => ids,
  resolveContextLength: (value: number | null) => value ?? 0,
  parallelSlots: 1,
  splitRatio: null,
  normalizeSpeculative: (value: string | null | undefined) => value ?? null,
};

test("a saved GGUF template is not sent to a managed engine", () => {
  const pick = (managed as Record<string, unknown>).templateOverrideForEngine as
    | ((engine: unknown, override: string | null) => string | null)
    | undefined;
  assert.equal(typeof pick, "function");
  assert.equal(pick!("strata", "{{ x }}"), null);
  assert.equal(pick!("tabbyapi", "{{ x }}"), null);
  assert.equal(pick!("auto", "{{ x }}"), "{{ x }}");
  assert.equal(pick!(undefined, "{{ x }}"), "{{ x }}");
});

test("the primary and compare loads route the template through the engine", () => {
  assert.match(
    readSrc("features/chat/hooks/use-chat-model-runtime.ts"),
    /chat_template_override: templateOverrideForEngine\(\s*engineForModel\(loadEngineFields\.engine, isGguf\),\s*effectiveChatTemplateOverride,/,
  );
  assert.match(
    readSrc("features/chat/shared-composer.tsx"),
    /chat_template_override: templateOverrideForEngine\(\s*paneEngineFields\.engine,\s*effectiveChatTemplateOverride,/,
  );
});

test("a GGUF resident on a managed engine adopts despite a saved template", () => {
  const config = { ...DEFAULT_PER_MODEL_CONFIG, engine: "strata", chatTemplateOverride: "{{ x }}" };
  const status = { engine: "strata", is_gguf: true, chat_template_override: null };
  assert.equal(residentRuntimeMatchesConfig(status, config, standing), true);
  const llama = { ...config, engine: "auto" };
  assert.equal(
    residentRuntimeMatchesConfig({ ...status, engine: "auto" }, llama, standing),
    false,
  );
});
