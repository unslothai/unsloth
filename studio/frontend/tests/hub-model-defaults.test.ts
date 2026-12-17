// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const SRC = path.join(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
  "src",
);
const read = (relative: string) =>
  readFileSync(path.join(SRC, relative), "utf8");

test("the Hub gear mounts the shared Run settings panel, keyed per model and quant", () => {
  const hubPage = read("features/hub/hub-page.tsx");
  const panel = read(
    "features/model-picker/components/model-defaults-panel.tsx",
  );

  // Hub sources never name the config page: the model picker owns it (hub-runtime-boundary).
  assert.match(hubPage, /<ModelDefaultsPanel\s/);
  assert.match(
    hubPage,
    /createHubModelConfigHandoff\(\{\s*requestId: createModelConfigHandoffRequestId\(\),\s*model: selectedModel,\s*selection,/,
  );
  assert.match(
    hubPage,
    /adoptLegacyConfigKey\(request\.id, loadId, ggufVariant\)/,
  );
  assert.match(
    hubPage,
    /defaultConfig\.modelId !== selectedModel\?\.id[\s\S]*?setDefaultConfig\(null\)/,
  );
  assert.match(
    hubPage,
    /const handleCloseDetail = useCallback\(\(\) => \{[\s\S]*?setDefaultConfig\(null\);/,
  );

  assert.match(
    panel,
    /modelConfigTarget\(request\.id, request\.meta, request\.displayName\)/,
  );
  assert.match(
    panel,
    /modelConfigInstanceKey\(\s*target\.configId \?\? target\.id,\s*target\.ggufVariant,/,
  );
  assert.match(panel, /saveOnly=\{true\}/);
});

test("save-only Run settings drop Load and make Save the primary action", () => {
  const page = read("features/model-picker/components/model-config-page.tsx");
  assert.match(page, /\{!\(pleTable \|\| saveOnly\) && \(\s*<Button/);
  assert.match(page, /variant=\{saveOnly \? "dark" : "outline"\}/);
});

test("the gear sits beside Run for chat models only", () => {
  const inspector = read("features/hub/catalog/model-inspector.tsx");
  const card = read("features/hub/catalog/download-card.tsx");
  const safetensors = read(
    "features/hub/catalog/safetensors-download-card.tsx",
  );

  assert.match(
    inspector,
    /const configureAction =\s*runAction && !runsOnMediaRuntime \? onConfigure : undefined;/,
  );
  assert.match(
    inspector,
    /const precisionConfigureAction = precisionRunAction \? onConfigure : undefined;/,
  );
  assert.match(card, /\{onConfigure && \(\s*<ModelConfigureActionButton/);
  assert.match(card, /aria-label="Edit default config"/);
  assert.match(
    safetensors,
    /onConfigure=\{checkpoint \? undefined : onConfigure\}/,
  );
});

test("the panel's Prompt and generation section writes Chat's own per-model memories", () => {
  const panel = read(
    "features/model-picker/components/model-defaults-panel.tsx",
  );
  const generation = read(
    "features/model-picker/components/model-generation-defaults.tsx",
  );
  const footer = read("features/chat/components/sampling-footer.tsx");

  assert.match(
    panel,
    /modelId=\{target\.configId \?\? target\.id\}\s*checkpointIds=\{checkpointIds\}/,
  );
  assert.match(generation, /await writeSavedSampling\(modelId, nextSampling\)/);
  assert.match(footer, /from "\.\.\/api\/model-sampling-defaults-api"/);
  // Chat keys its memory by the exact checkpoint: the repo id, or the snapshot path it loaded.
  assert.match(
    panel,
    /\[\.\.\.new Set\(\[target\.configId \?\? target\.id, target\.id\]\)\]/,
  );
  assert.match(
    generation,
    /for \(const id of checkpointIds\) \{\s*setRememberedParamsForModel\(id, patch\);/,
  );
  assert.match(
    generation,
    /if \(prompt !== null\) \{?\s*patch\.systemPrompt = prompt;/,
  );
  assert.match(generation, /\? REMEMBERED_MAX_TOKENS_MAX/);
  assert.match(generation, /seed <= MAX_SAMPLING_SEED \? seed : "invalid"/);
});

test("the Hub opens Advanced, and a row menu opens the config through the inspector's card", () => {
  const panel = read(
    "features/model-picker/components/model-defaults-panel.tsx",
  );
  const rows = read("features/hub/catalog/models-catalog-rows.tsx");
  const hubPage = read("features/hub/hub-page.tsx");
  const gguf = read("features/hub/catalog/gguf-download-card.tsx");

  assert.match(panel, /focusField="advanced"/);
  assert.match(rows, /label: "Edit default config"/);
  // Media models load on their own page, which has no config panel to open.
  assert.match(rows, /!row\.companionPrefetch &&\s*(?:\/\/[^\n]*\n\s*)?isChatGgufTask\(row\.pipelineTag\)/);
  assert.match(rows, /items=\{configureItems\}/);
  assert.match(
    hubPage,
    /handleSelect\(rowId\);\s*setConfigureIntent\(\{ rowId, nonce: Date\.now\(\) \}\);/,
  );
  assert.match(
    hubPage,
    /setDefaultConfig\(\{ modelId: selectedModel\.id, request \}\);\s*setConfigureIntent\(null\);/,
  );
  assert.match(
    gguf,
    /useConfigureIntent\(\s*configureIntent,\s*showRunAction && onConfigure && selected/,
  );
});

test("a failed read of saved sampling keeps the section locked instead of saving over it", () => {
  const generation = read(
    "features/model-picker/components/model-generation-defaults.tsx",
  );
  // The PUT replaces the whole entry: a failed read must not save as "none saved".
  assert.match(
    generation,
    /\.catch\(\(\) => \{\s*if \(!controller\.signal\.aborted\) \{?\s*setReadFailed\(true\);/,
  );
  assert.doesNotMatch(
    generation,
    /\.catch\(\(\) => \{\s*if \(!controller\.signal\.aborted\) \{?\s*setSaved\(null\)/,
  );
  assert.match(
    generation,
    /if \(!loaded \|\| typedSeed === "invalid" \|\| !dirty\) \{?\s*return;?/,
  );
  assert.match(generation, /\}, \[modelId, checkpointIds, readAttempt\]\);/);
});

test("resetting Hub sampling hands a model loaded in Chat its recommendation back", () => {
  const generation = read(
    "features/model-picker/components/model-generation-defaults.tsx",
  );
  assert.match(
    generation,
    /checkpointIds\.find\(\(id\) => statusServesModel\(read\.status, id\)\)/,
  );
  assert.match(
    generation,
    /\.returnForgottenSamplingToModel\(\s*live,\s*forgotten,\s*read\.recommendFor,?\s*\)/,
  );
});

test("the panel shows each model's own defaults and leaves Chat's live Min P numeric", () => {
  const panel = read("features/model-picker/components/model-generation-defaults.tsx");
  // A partial alias entry must not hide another alias's prompt or seed.
  assert.match(panel, /Object\.assign\(\{\}, \.\.\.\[\.\.\.present\]\.reverse\(\)\)/);
  // Unset sliders show the model's recommendation, not the global defaults.
  assert.match(panel, /sampling\[key\] \?\? saved\?\.\[key\] \?\? recommended\[key\]/);
  assert.match(panel, /read\.recommendFor\(useChatRuntimeStore\.getState\(\)\.reasoningEnabled\)/);
  // Only the edited model's own status: an unloaded model's read falls back to the resident one.
  assert.match(panel, /!checkpointIds\.some\(\(id\) => statusServesModel\(read\.status, id\)\)\s*\)\s*return;\s*const next = read\.recommendFor/);
  // Auto clears the mode, never the live slider value.
  assert.match(panel, /delete patch\.minP;\s*patch\.minPMode = "server-default";/);
  assert.doesNotMatch(panel, /patch\.minP = undefined/);
});

test("a row's Edit default config reaches the precision card of a folders-only MLX repo", () => {
  const section = read("features/hub/catalog/download-section.tsx");
  const mlx = read("features/hub/catalog/mlx-precision-card.tsx");
  assert.match(section, /configureIntent=\{foldersOnly \? configureIntent : undefined\}/);
  assert.match(mlx, /useConfigureIntent\(\s*configureIntent,/);
});
