// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** null is Auto (the loader may step f16 to q8_0); "f16" is a user choice the loader must keep. */

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { normalizePerModelConfig } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const { normalizePresetLoadConfig } = await import(
  "../src/features/chat/presets/preset-load-config.ts"
);
const { residentRuntimeMatchesConfig } = await import(
  "../src/features/chat/lib/resident-config-match.ts"
);

const CONFIG_PAGE = readSrc(
  "features/model-picker/components/model-config-page.tsx",
);

test("a saved f16 KV cache type stays f16 instead of collapsing to Auto", () => {
  assert.equal(normalizePerModelConfig({ kvCacheDtype: "f16" }).kvCacheDtype, "f16");
  assert.equal(normalizePerModelConfig({ kvCacheDtype: null }).kvCacheDtype, null);
  assert.equal(normalizePerModelConfig({ kvCacheDtype: "q8_0" }).kvCacheDtype, "q8_0");
  assert.equal(normalizePerModelConfig({ kvCacheDtype: "fp8" }).kvCacheDtype, null);
  assert.equal(
    normalizePerModelConfig({ speculativeType: "dspark", specDraftCacheDtype: "f16" })
      .specDraftCacheDtype,
    "f16",
  );
});

test("a preset keeps an f16 KV cache type", () => {
  const preset = normalizePresetLoadConfig({ kvCacheDtype: "f16", specDraftCacheDtype: "f16" });
  assert.equal(preset?.kvCacheDtype, "f16");
  assert.equal(preset?.specDraftCacheDtype, "f16");
});

test("the resident check tells a pinned f16 load from an Auto load", () => {
  const standing = {
    speculativeType: "auto",
    gpuMemoryMode: "auto" as const,
    gpuLayers: -1,
    nCpuMoe: 0,
    reconcileGpuIds: (ids: number[] | null) => ids,
    resolveContextLength: (ctx: number | null) => ctx ?? 0,
    parallelSlots: 1,
    splitRatio: null,
    normalizeSpeculative: (v: string | null | undefined) => v ?? null,
  };
  const blank = {
    customContextLength: null,
    maxSeqLength: null,
    kvCacheDtype: null,
    mlxKvQuant: null,
    speculativeType: null,
    specDraftNMax: null,
    nParallel: null,
    nBatch: null,
    nUbatch: null,
    reasoningBudget: -1,
    reasoningBudgetMessage: "",
    tensorParallel: false,
    disableVision: false,
    chatTemplateOverride: null,
  };
  const pinned = { ...blank, kvCacheDtype: "f16" };
  const auto = blank;
  assert.equal(residentRuntimeMatchesConfig({ cache_type_kv: "f16" }, pinned, standing), true);
  // An Auto load (stepped or not) reports cache_type_kv null; f16 asks for a reload that pins it.
  assert.equal(residentRuntimeMatchesConfig({ cache_type_kv: null }, pinned, standing), false);
  assert.equal(residentRuntimeMatchesConfig({ cache_type_kv: null }, auto, standing), true);
});

test("the KV Cache Dtype dropdowns store null only for Auto", () => {
  assert.doesNotMatch(CONFIG_PAGE, /v === KV_CACHE_DTYPE_DEFAULT \? null/);
  assert.match(CONFIG_PAGE, /kvCacheDtype: v === KV_CACHE_DTYPE_AUTO \? null : v/);
  assert.match(CONFIG_PAGE, /specDraftCacheDtype: v === KV_CACHE_DTYPE_AUTO \? null : v/);
  assert.equal(CONFIG_PAGE.match(/<SelectItem value="f16">f16<\/SelectItem>/g)?.length, 2);
});
