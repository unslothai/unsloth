// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

import type { DrafterCapability } from "../src/features/training/types/api.ts";
import type { TrainingConfigState } from "../src/features/training/types/config.ts";

registerBundlerResolver();
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { TRAINING_CONFIG_PERSISTENCE_VERSION, migrateTrainingConfig } =
  await import(
    "../src/features/training/stores/training-config-persistence.ts"
  );
const { parseYamlConfig, serializeConfigToYaml } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { drafterStateFrom, isDrafterStrategy } = await import(
  "../src/features/training/lib/drafter-config.ts"
);

const MODEL = "unsloth/Qwen3-1.7B";

function capability(patch: Partial<DrafterCapability> = {}): DrafterCapability {
  return {
    model_name: MODEL,
    has_native_mtp: false,
    strategy: "eagle3",
    supported: true,
    reason: null,
    vllm: true,
    llama_cpp: true,
    dspark: true,
    dspark_reason: null,
    ...patch,
  };
}

function config(patch: Partial<TrainingConfigState> = {}): TrainingConfigState {
  return {
    ...initialTrainingConfigState,
    modelType: "text",
    selectedModel: MODEL,
    datasetSource: "huggingface",
    dataset: "unsloth/test",
    drafterEnabled: true,
    drafterCapability: capability(),
    ...patch,
  };
}

test("dspark is a drafter strategy the request, YAML and saved state carry", () => {
  assert.equal(isDrafterStrategy("dspark"), true);
  const payload = buildTrainingStartPayload(
    config({ drafterStrategy: "dspark" }),
    null,
  );
  assert.equal(payload.drafter?.strategy, "dspark");
  const yaml = serializeConfigToYaml(
    config({ drafterStrategy: "dspark" }),
    false,
  );
  assert.equal(
    drafterStateFrom(parseYamlConfig(yaml).training?.drafter).drafterStrategy,
    "dspark",
  );
  const migrated = migrateTrainingConfig(
    { drafterEnabled: true, drafterStrategy: "dspark" },
    TRAINING_CONFIG_PERSISTENCE_VERSION,
  ) as unknown as TrainingConfigState;
  assert.equal(migrated.drafterStrategy, "dspark");
});

test("Auto stays the default strategy", () => {
  assert.equal(initialTrainingConfigState.drafterStrategy, "auto");
  assert.equal(
    buildTrainingStartPayload(config(), null).drafter?.strategy,
    "auto",
  );
});

test("the drafter section offers DSpark only where the backend says it trains", () => {
  const src = readSrc("features/studio/sections/drafter-section.tsx");
  assert.match(src, /capability\?\.dspark === true/);
  assert.match(
    src,
    /showStrategy = supported && \(dsparkAvailable \|\| dsparkChosen\)/,
  );
  assert.match(
    src,
    /<SelectItem value="dspark" disabled=\{!dsparkAvailable\}>/,
  );
  assert.match(src, /t\("studio\.params\.drafterStrategyDspark"\)/);
  assert.match(src, /t\("studio\.params\.drafterDspark"\)/);
});

test("an export that carried a DSpark drafter is reported", () => {
  const store = readSrc("features/export/stores/export-runtime-store.ts");
  assert.match(store, /strategy === "dspark"/);
  const panel = readSrc("features/export/components/export-run-panel.tsx");
  assert.match(panel, /drafter\.strategy === "dspark"/);
});

test("every locale names the DSpark picker", () => {
  const en = readSrc("i18n/locales/en.ts");
  for (const key of [
    "drafterDspark",
    "drafterStrategy",
    "drafterStrategyAuto",
    "drafterStrategyDspark",
  ]) {
    assert.match(en, new RegExp(`\\b${key}: `));
  }
});
