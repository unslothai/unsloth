// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { DEFAULT_INFERENCE_PARAMS } = await import(
  "../src/features/chat/types/runtime.ts"
);
const { EMPTY_PRESET_LOAD_CONFIG } = await import(
  "../src/features/chat/presets/preset-load-config.ts"
);
const {
  PRESET_EXPORT_VERSION,
  mergeImportedPresets,
  parseImportedPresets,
  presetExportFilename,
  serializePresetForClipboard,
  serializePresetsForExport,
  toExportedPreset,
} = await import("../src/features/chat/presets/preset-io.ts");

const SAMPLE_PRESET = {
  name: "Coding",
  params: {
    ...DEFAULT_INFERENCE_PARAMS,
    checkpoint: "unsloth/Qwen3.6-35B-A3B-GGUF",
    temperature: 0.25,
    topP: 0.85,
    topK: 30,
    minP: 0.05,
    minPMode: "custom" as const,
    repetitionPenalty: 1.05,
    presencePenalty: 0.4,
    maxTokens: 4096,
    systemPrompt: "Be concise.",
    systemVariables: '{"lang":"ts"}',
    seed: 42,
  },
  loadConfig: {
    ...EMPTY_PRESET_LOAD_CONFIG,
    customContextLength: 32768,
    kvCacheDtype: "q8_0",
    nParallel: 2,
  },
};

test("toExportedPreset strips checkpoint and preserves preset params and loadConfig", () => {
  const exported = toExportedPreset(SAMPLE_PRESET);
  assert.equal(exported.name, "Coding");
  assert.equal("checkpoint" in exported.params, false);
  assert.equal(exported.params.temperature, 0.25);
  assert.equal(exported.params.minPMode, "custom");
  assert.equal(exported.params.systemPrompt, "Be concise.");
  assert.equal(exported.params.systemVariables, '{"lang":"ts"}');
  assert.equal(exported.params.seed, 42);
  assert.equal(exported.loadConfig?.customContextLength, 32768);
  assert.equal(exported.loadConfig?.kvCacheDtype, "q8_0");
  assert.equal(exported.loadConfig?.nParallel, 2);
});

test("single-preset clipboard JSON round-trips through parseImportedPresets", () => {
  const raw = serializePresetForClipboard(SAMPLE_PRESET);
  const parsed = parseImportedPresets(raw);
  assert.equal(parsed.ok, true);
  if (!parsed.ok) return;
  assert.equal(parsed.presets.length, 1);
  const [restored] = parsed.presets;
  assert.equal(restored?.name, "Coding");
  assert.equal(restored?.params.temperature, 0.25);
  assert.equal(restored?.params.checkpoint, "");
  assert.equal(restored?.params.seed, 42);
  assert.equal(restored?.loadConfig?.customContextLength, 32768);
  assert.equal(restored?.loadConfig?.kvCacheDtype, "q8_0");
});

test("bundle export includes version and multiple presets and round-trips", () => {
  const second = {
    name: "Creative",
    params: { ...DEFAULT_INFERENCE_PARAMS, temperature: 1.1, topP: 0.98 },
  };
  const raw = serializePresetsForExport([SAMPLE_PRESET, second]);
  const bundle = JSON.parse(raw) as { version: number; presets: unknown[] };
  assert.equal(bundle.version, PRESET_EXPORT_VERSION);
  assert.equal(bundle.presets.length, 2);

  const parsed = parseImportedPresets(raw);
  assert.equal(parsed.ok, true);
  if (!parsed.ok) return;
  assert.deepEqual(
    parsed.presets.map((p) => p.name),
    ["Coding", "Creative"],
  );
  assert.equal(parsed.presets[1]?.params.temperature, 1.1);
  assert.equal(parsed.presets[1]?.loadConfig, undefined);
});

test("parseImportedPresets accepts bare arrays and normalizes legacy minP and invalid fields", () => {
  const raw = JSON.stringify([
    {
      name: "  Legacy Preset  ",
      params: {
        temperature: 0.5,
        minP: 0.08,
        seed: -10,
        unknownField: "ignored",
        checkpoint: "should-be-stripped",
      },
      loadConfig: {
        nParallel: 999,
        kvCacheDtype: "invalid_dtype",
        customContextLength: 16384,
      },
    },
  ]);
  const parsed = parseImportedPresets(raw);
  assert.equal(parsed.ok, true);
  if (!parsed.ok) return;
  const [preset] = parsed.presets;
  assert.equal(preset?.name, "Legacy Preset");
  assert.equal(preset?.params.minP, 0.08);
  assert.equal(preset?.params.minPMode, "custom");
  assert.equal(preset?.params.seed, null);
  assert.equal(preset?.params.checkpoint, "");
  assert.equal("unknownField" in (preset?.params ?? {}), false);
  assert.equal(preset?.loadConfig?.customContextLength, 16384);
  assert.equal(preset?.loadConfig?.kvCacheDtype, null);
});

test("parseImportedPresets rejects invalid, empty, unsupported, or non-preset JSON", () => {
  for (const bad of [
    "",
    "   ",
    "{not json",
    "42",
    '"hello"',
    "[]",
    JSON.stringify({ version: 99, presets: [] }),
    JSON.stringify({ version: 1, presets: "not-array" }),
    JSON.stringify({ name: "   ", params: { temperature: 0.7 } }),
    JSON.stringify({ name: "No settings", params: { unknownOnly: true } }),
    JSON.stringify({ name: "Non-preset only", params: { fastMode: true, maxSeqLength: 8192 } }),
  ]) {
    const parsed = parseImportedPresets(bad);
    assert.equal(parsed.ok, false, `expected failure for ${bad}`);
  }
});

test("parseImportedPresets clamps out-of-range sampling params and strips non-preset-owned fields", () => {
  const lowParsed = parseImportedPresets(
    JSON.stringify({
      name: "Low Clamped",
      params: {
        temperature: -1,
        topP: -0.5,
        topK: -5,
        minP: -0.2,
        repetitionPenalty: 0.2,
        presencePenalty: -2,
        maxTokens: 0,
        fastMode: true,
        maxSeqLength: 16384,
      },
    }),
  );
  assert.equal(lowParsed.ok, true);
  if (!lowParsed.ok) return;
  assert.equal(lowParsed.presets.length, 1);
  assert.deepEqual(lowParsed.presets[0].params, {
    ...DEFAULT_INFERENCE_PARAMS,
    temperature: 0,
    topP: 0,
    topK: 0,
    minP: 0,
    minPMode: "custom",
    repetitionPenalty: 1,
    presencePenalty: 0,
    maxTokens: 64,
  });

  const highParsed = parseImportedPresets(
    JSON.stringify({
      name: "High Clamped",
      params: {
        temperature: 9,
        topP: 2,
        topK: 250,
        minP: 1.5,
        repetitionPenalty: 5,
        presencePenalty: 4,
        maxTokens: 99_999_999,
      },
    }),
  );
  assert.equal(highParsed.ok, true);
  if (!highParsed.ok) return;
  assert.deepEqual(highParsed.presets[0].params, {
    ...DEFAULT_INFERENCE_PARAMS,
    temperature: 2,
    topP: 1,
    topK: 100,
    minP: 1,
    minPMode: "custom",
    repetitionPenalty: 2,
    presencePenalty: 2,
    maxTokens: 1_048_576,
  });

  const roundParsed = parseImportedPresets(
    JSON.stringify({
      name: "Rounded Integers",
      params: {
        topK: 19.6,
        maxTokens: 512.4,
      },
    }),
  );
  assert.equal(roundParsed.ok, true);
  if (!roundParsed.ok) return;
  assert.deepEqual(roundParsed.presets[0].params, {
    ...DEFAULT_INFERENCE_PARAMS,
    topK: 20,
    maxTokens: 512,
  });

  const negTokensParsed = parseImportedPresets(
    JSON.stringify({
      name: "Negative Max Tokens",
      params: {
        maxTokens: -100,
      },
    }),
  );
  assert.equal(negTokensParsed.ok, true);
  if (!negTokensParsed.ok) return;
  assert.deepEqual(negTokensParsed.presets[0].params, {
    ...DEFAULT_INFERENCE_PARAMS,
    maxTokens: 64,
  });
});

test("mergeImportedPresets preserves existing object references and deduplicates names", () => {
  const existing = [
    SAMPLE_PRESET,
    { name: "Coding 2", params: { ...DEFAULT_INFERENCE_PARAMS } },
  ];
  const imported = [
    { name: "Default", params: { ...DEFAULT_INFERENCE_PARAMS, temperature: 0.9 } },
    { name: "Coding", params: { ...DEFAULT_INFERENCE_PARAMS, temperature: 0.1 } },
    { name: "Fresh", params: { ...DEFAULT_INFERENCE_PARAMS, temperature: 0.4 } },
  ];
  const { merged, added } = mergeImportedPresets(existing, imported);
  assert.equal(merged[0], existing[0]);
  assert.equal(merged[1], existing[1]);
  assert.deepEqual(
    added.map((p) => p.name),
    ["Default 1", "Coding 3", "Fresh"],
  );
  assert.deepEqual(
    merged.map((p) => p.name),
    ["Coding", "Coding 2", "Default 1", "Coding 3", "Fresh"],
  );
});

test("presetExportFilename builds safe filenames", () => {
  assert.equal(presetExportFilename(), "unsloth-presets.json");
  assert.equal(presetExportFilename("  "), "unsloth-presets.json");
  assert.equal(
    presetExportFilename("Qwen/Coding: Fast v2!"),
    "unsloth-preset-qwen-coding-fast-v2.json",
  );
});

test("chat-settings-sheet wires preset copy, import, and export actions", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.match(sheet, /Copy preset JSON/);
  assert.match(sheet, /Export current preset/);
  assert.match(sheet, /Export all custom presets/);
  assert.match(sheet, /Import from file/);
  assert.match(sheet, /Paste preset JSON/);
  assert.match(sheet, /<ImportPresetDialog/);
});
