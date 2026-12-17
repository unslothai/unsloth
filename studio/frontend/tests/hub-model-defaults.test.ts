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
