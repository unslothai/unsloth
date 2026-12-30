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
  // The Hub panel and the picker share Run settings' Sampling section.
  const panel = read(
    "features/model-picker/components/model-config-page.tsx",
  );
  const generation = read(
    "features/model-picker/components/model-generation-defaults.tsx",
  );
  const footer = read("features/chat/components/sampling-footer.tsx");

  assert.match(
    panel,
    /modelId=\{target\.configId \?\? target\.id\}\s*checkpointIds=\{samplingCheckpointIds\}/,
  );
  assert.match(generation, /await writeSavedSampling\(modelId, nextSampling\)/);
  assert.match(footer, /from "\.\.\/api\/model-sampling-defaults-api"/);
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
  assert.match(generation, /\}, \[modelId, checkpointIds, variant, readAttempt\]\);/);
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
  assert.match(panel, /sampling\[key\] \?\? saved\?\.\[key\] \?\? recommended\[key\]/);
  // The resident model's status, or else the edited model's own config: never another model's numbers.
  assert.match(
    panel,
    /checkpointIds\.some\(\(id\) => statusServesModel\(read\.status, id\)\) &&\s*\(!variant \|\|\s*\(read\.status\.gguf_variant \?\? ""\)\.toLowerCase\(\) === variant\.toLowerCase\(\)\)\s*\? read\.recommendFor\(reasoningEnabled\)\s*: fetchTemplateReasoningSupport\(/,
  );
  const api = read("features/chat/api/recommended-sampling.ts");
  // The load path's resolution (family defaults), not the training config's inference block.
  assert.match(api, /new URLSearchParams\(\{ model: modelId, recommended: "true" \}\)/);
  assert.match(api, /authFetch\(`\/api\/inference\/sampling-defaults\?\$\{query\}`/);
  // The thinking table only for a model whose template reasons, and the quant reaches both resolvers.
  assert.match(api, /model\.supportsReasoning === true\s*\? qwenThinking\(modelId, model\.reasoningEnabled, model\.variant\)/);
  assert.match(api, /if \(model\.variant\) query\.set\("variant", model\.variant\);/);
  assert.match(panel, /fetchTemplateReasoningSupport\(modelId, null, controller\.signal\)/);
  assert.match(panel, /\{ reasoningEnabled, supportsReasoning, variant \}/);
  assert.match(read("features/model-picker/components/model-config-page.tsx"), /checkpointIds=\{samplingCheckpointIds\}\s*variant=\{target\.ggufVariant\}/);
  assert.match(panel, /delete patch\.minP;\s*patch\.minPMode = "server-default";/);
  assert.doesNotMatch(panel, /patch\.minP = undefined/);
});

test("a row's Edit default config reaches the precision card of a folders-only MLX repo", () => {
  const section = read("features/hub/catalog/download-section.tsx");
  const mlx = read("features/hub/catalog/mlx-precision-card.tsx");
  assert.match(section, /configureIntent=\{foldersOnly \? configureIntent : undefined\}/);
  assert.match(mlx, /useConfigureIntent\(\s*configureIntent,/);
});

test("with per-model memory off, the panel says Chat restores none of it", () => {
  const panel = read("features/model-picker/components/model-generation-defaults.tsx");
  assert.doesNotMatch(panel, /Sampling\s+still applies\./);
  assert.match(panel, /t\("modelConfigPage\.samplingDefaults\.rememberOff", \{ setting: t\("settings\.chat\.rememberParamsPerModel"\) \}\)/);
  assert.match(
    read("i18n/locales/en.ts"),
    /rememberOff: "\{setting\} is off in Settings, so Chat does not restore these when the model loads\. Saved sampling still applies to API requests that leave it out\.",/,
  );
});

test("Run settings shows the model's Sampling defaults, open in the Hub and closed in the picker", () => {
  const page = read("features/model-picker/components/model-config-page.tsx");
  assert.match(page, /const \[samplingExpanded, setSamplingExpanded\] = useState\(saveOnly\);/);
  assert.match(
    page,
    /\{!classifiedIsDiffusion && !target\.meta\.audioType && \([\s\S]*?label=\{t\("runSettings\.sections\.sampling"\)\}[\s\S]*?\{samplingMounted && \(\s*<div hidden=\{!samplingExpanded\}>\s*<ModelGenerationDefaults/,
  );
  // One copy: the Hub shows the page's section instead of its own.
  assert.doesNotMatch(read("features/model-picker/components/model-defaults-panel.tsx"), /ModelGenerationDefaults/);
});

test("Run settings has one Save: the page's Save and Load also save the Sampling section", () => {
  const page = read("features/model-picker/components/model-config-page.tsx");
  const section = read("features/model-picker/components/model-generation-defaults.tsx");
  assert.match(page, /registerSave=\{registerSamplingSave\}\s*onDirtyChange=\{setSamplingDirty\}/);
  assert.match(page, /const onSaveClick = \(\) => \{\s*void saveSampling\(\);\s*if \(!canSave\) return;/);
  // Load waits for the Sampling write, including one Save already started.
  assert.match(page, /const draft = commitDraft\(\);\s*const load = \(\) => \{\s*const \{ effectiveRuntimeConfig, effectiveMaxSeqLengthValue \} = draft;/);
  assert.match(page, /if \(samplingWrite\.current\) return samplingWrite\.current;/);
  assert.match(page, /if \(samplingDirty \|\| samplingWrite\.current\) \{[^}]*setBudgetSettling\(true\);\s*void saveSampling\(\)\.finally\(\(\) => \{\s*setBudgetSettling\(false\);\s*load\(\);/);
  assert.match(page, /!\(canSave \|\| samplingDirty\)/);
  assert.match(page, /const saveStatusKey: TranslationKey \| null = !naming && samplingDirty\s*\? "modelConfigPage\.saveStatus\.unsaved"/);
  // Closing the section hides it but keeps its edits for that Save.
  assert.match(page, /if \(open\) setSamplingMounted\(true\);/);
  assert.match(section, /\{registerSave \? null : \(\s*<Button/);
  assert.match(section, /return \(\) => registerSave\(null\);/);
});
