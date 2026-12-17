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
  // Another model closes it, as does Back to Hub.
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
  // An image checkpoint file loads on the Images page, which has no Run settings.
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

  // Keyed as Chat keys a load: the pick id without its quant.
  assert.match(
    panel,
    /<ModelGenerationDefaults modelId=\{target\.configId \?\? target\.id\} \/>/,
  );
  // Sampling goes to the server defaults the chat footer saves, so API requests get it too.
  assert.match(generation, /await writeSavedSampling\(modelId, nextSampling\)/);
  assert.match(footer, /from "\.\.\/api\/model-sampling-defaults-api"/);
  // Prompt, cap and seed go to Chat's per-model params, touched fields only.
  assert.match(generation, /setRememberedParamsForModel\(modelId, patch\)/);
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

  // A focus reveal opens Advanced for this visit without flipping the saved switch.
  assert.match(panel, /focusField="advanced"/);
  assert.match(rows, /label: "Edit default config"/);
  assert.match(rows, /items=\{configureItems\}/);
  // Selected first, then the card fires its gear for the quant it shows; opening clears the intent.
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
  // The server's PUT replaces the whole entry: treating a failed read as "none saved" would null
  // every saved field the user did not touch on the next Save.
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
  assert.match(generation, /\}, \[modelId, readAttempt\]\);/);
});

test("resetting Hub sampling hands a model loaded in Chat its recommendation back", () => {
  const generation = read(
    "features/model-picker/components/model-generation-defaults.tsx",
  );
  // Forgetting the memory alone leaves the live sliders on the reset values.
  assert.match(generation, /statusServesModel\(read\.status, modelId\)/);
  assert.match(
    generation,
    /\.returnForgottenSamplingToModel\(\s*modelId,\s*forgotten,\s*read\.recommendFor,?\s*\)/,
  );
});
