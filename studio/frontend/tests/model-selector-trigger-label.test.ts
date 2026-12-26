// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Local inventory names have real slashes, so the lora first-segment strip must not apply.

import assert from "node:assert/strict";
import test from "node:test";

import { enText } from "./helpers/en-text.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { chatLocalModelOptions } = await import(
  "../src/features/chat/local-model-options.ts"
);

const { exportVariantLabels, loraOptionLabel } = await import(
  "../src/features/model-picker/components/model-selector/row-meta.ts"
);

function localRow(over: Record<string, unknown> = {}) {
  return {
    id: "/models/demo",
    // biome-ignore lint/style/useNamingConvention: API schema
    display_name: "demo",
    path: "/models/demo",
    source: "models_dir",
    ...over,
  } as never;
}

test("a training or exported run is still named by its run prefix", () => {
  assert.equal(
    loraOptionLabel({ name: "foo_123/foo", source: "training" }),
    "foo_123",
  );
  assert.equal(
    loraOptionLabel({ name: "foo_123/foo", source: "exported" }),
    "foo_123",
  );
  assert.equal(
    loraOptionLabel({ name: "foo_123", source: "training" }),
    "foo_123",
  );
});

test("a run's LoRA, merged and checkpoint exports are told apart by their folder", () => {
  const run = "smol_project-demo_1796914299";
  const exported = (id: string, name: string) => ({
    id,
    name,
    source: "exported" as const,
  });
  const options = [
    exported("/e/ckpt", `${run} / checkpoint-30-merged`),
    exported("/e/merged", `${run} / ${run}-merged`),
    exported("/e/adapter", `${run} / ${run}-adapter`),
    exported("/e/gguf", `${run} / ${run}_gguf`),
    exported("/e/same", `${run} / ${run}`),
    exported("/e/solo", "other_run / other_run-adapter"),
    exported("/e/flat", "flat-export"),
    { id: "/o/run", name: run, source: "training" as const },
    { id: "/m/a", name: "someuser/mymodel:latest", source: "local" as const },
    { id: "/m/b", name: "someuser/mymodel:q8", source: "local" as const },
  ];
  assert.deepEqual(
    [...exportVariantLabels(options)],
    [
      ["/e/ckpt", "checkpoint-30-merged"],
      ["/e/merged", "merged"],
      ["/e/adapter", "adapter"],
      ["/e/gguf", "gguf"],
      ["/e/same", run],
    ],
  );
  assert.deepEqual(
    [...new Set(options.slice(0, 5).map(loraOptionLabel))],
    [run],
  );
  assert.equal(exportVariantLabels(options.slice(5)).size, 0);
});

test("the composer picker shows the export tag on its rows, its chip and its Delete text", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /variant: exportVariants\.get\(lora\.id\),/);
  assert.match(picker, /\{row\.variant \? \(\s*<span[^>]*>\s*\{row\.variant\}/);
  assert.match(
    picker,
    /\{chipVariant \? \(\s*<span[^>]*composer-model-chip-detail/,
  );
  assert.match(picker, /const chipVariant = ownModel \? \(ownModel\.variant \?\? ownRow\?\.variant\) : chosenVariant;/);
  assert.equal(
    enText("composerModelPicker.dialogs.deleted", { model: "Run · Q4_K_M" }),
    "Deleted Run · Q4_K_M",
  );
  assert.match(
    picker,
    /successMessage: t\("composerModelPicker\.dialogs\.deleted", \{ model: rowName\(row\) \}\),/,
  );
  const page = readSrc(
    "features/model-picker/components/model-config-page.tsx",
  );
  assert.match(
    page,
    /<span className="truncate">\{target\.nameTag\.name\}<\/span>\s*<span className="[^"]*shrink-0[^"]*">\s*\{target\.nameTag\.tag\}/,
  );
});

test("an LM Studio pick shows the model folder, not the publisher", () => {
  const options = chatLocalModelOptions([
    localRow({
      id: "N:\\AI Models\\Qwen\\Qwen3.6-40B-Deck-Opus",
      source: "lmstudio",
      // biome-ignore lint/style/useNamingConvention: API schema
      model_id: "Qwen/Qwen3.6-40B-Deck-Opus",
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "Qwen3.6-40B-Deck-Opus",
    }),
  ]);
  const option = options[0];
  assert.ok(option);
  assert.equal(loraOptionLabel(option), "Qwen3.6-40B-Deck-Opus");
});

test("an Ollama pick keeps the slashes in its repo name", () => {
  const options = chatLocalModelOptions([
    localRow({
      id: "ollama-manifest:%2Fhome%2Fu%2F.ollama%2Fmanifests%2Fhf.co%2Funsloth",
      source: "ollama",
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "gguf",
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M (qwen3 Q4_K_M)",
    }),
  ]);
  const option = options[0];
  assert.ok(option);
  assert.equal(
    loraOptionLabel(option),
    "hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M (qwen3 Q4_K_M)",
  );

  const namespaced = chatLocalModelOptions([
    localRow({
      id: "ollama-manifest:%2Fhome%2Fu%2F.ollama%2Fmanifests%2Fsomeuser",
      source: "ollama",
      // biome-ignore lint/style/useNamingConvention: API schema
      model_format: "gguf",
      // biome-ignore lint/style/useNamingConvention: API schema
      display_name: "someuser/mymodel:latest",
    }),
  ])[0];
  assert.ok(namespaced);
  assert.equal(loraOptionLabel(namespaced), "someuser/mymodel:latest");
});

test("the trigger's suffix keeps the space in its ' - ' separator", () => {
  const selector = readSrc(
    "features/model-picker/components/model-selector.tsx",
  );
  // Blockified flex items drop leading space; the separator gets its own whitespace-pre span.
  assert.match(
    selector,
    /\{subtitle \? <span className="whitespace-pre"> - <\/span> : null\}\s*\{currentModel\.descriptionSuffix\}/,
  );
  assert.doesNotMatch(selector, /\{subtitle \? " - " : ""\}/);
});

test("an audio page's loaded quant names the trigger only for the model it belongs to", () => {
  const selector = readSrc(
    "features/model-picker/components/model-selector.tsx",
  );
  assert.match(
    selector,
    /const triggerGgufVariant =\s*loadedGgufVariantOverride !== undefined\s*\? selected &&\s*loadedModelIdOverride &&\s*selected\.toLowerCase\(\) === loadedModelIdOverride\.toLowerCase\(\)\s*\? loadedGgufVariantOverride\s*: null\s*: activeGgufVariant;/,
  );
  // Only task pages use this picker now, and their quants are GGUF.
  assert.match(selector, /const desc = `GGUF · \$\{triggerGgufVariant\}`;/);
});
