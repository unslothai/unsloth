// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  installLocalStorageFake,
  readSrc,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { useTrainingConfigStore } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { deriveTrainingReadiness } = await import(
  "../src/features/training/hooks/use-training-readiness.ts"
);
const { rlStartMissing } = await import(
  "../src/features/training/lib/rl-roles.ts"
);

function readyConfig(trainingObjective: "sft" | "grpo" | "dpo") {
  return {
    ...useTrainingConfigStore.getState(),
    selectedModel: "unsloth/Qwen2.5-1.5B-Instruct",
    modelType: "text" as const,
    datasetSource: "huggingface" as const,
    dataset: "yahma/alpaca-cleaned",
    trainingObjective,
  };
}

test("GRPO without the answer a reward compares to, and DPO without rejected, keep Start off", () => {
  const grpoMissing = rlStartMissing("grpo", ["question", "text"], {}, ["answer"]);
  assert.deepEqual(grpoMissing, ["answer"]);
  const dpoMissing = rlStartMissing("dpo", ["question", "answer"], {}, []);
  assert.deepEqual(dpoMissing, ["chosen", "rejected"]);

  for (const [objective, missing] of [
    ["grpo", grpoMissing],
    ["dpo", dpoMissing],
  ] as const) {
    const readiness = deriveTrainingReadiness(
      readyConfig(objective),
      "cuda",
      true,
      missing,
    );
    assert.equal(readiness.isReady, false, objective);
    assert.deepEqual(readiness.rlMissing, missing);
  }
  // Same config with nothing missing is Ready, and SFT ignores a stale RL list.
  assert.equal(
    deriveTrainingReadiness(readyConfig("grpo"), "cuda", true, []).isReady,
    true,
  );
  assert.equal(
    deriveTrainingReadiness(readyConfig("sft"), "cuda", true, ["answer"]).isReady,
    true,
  );
});

test("RL on S3 data keeps Start off, as the backend refuses it", () => {
  const s3 = {
    ...readyConfig("grpo"),
    datasetSource: "s3" as const,
    s3Config: { bucket: "b", region: "us-east-1", useIamRole: true },
  };
  const readiness = deriveTrainingReadiness(s3, "cuda", true, null);
  assert.equal(readiness.isReady, false);
  assert.equal(readiness.configValidation.errorKey, "rl.dataset.s3Unsupported");
  assert.notEqual(
    deriveTrainingReadiness({ ...s3, trainingObjective: "sft" }, "cuda", true, null)
      .configValidation.errorKey,
    "rl.dataset.s3Unsupported",
  );
});

test("the GRPO preflight stops when the reward library can't be read", () => {
  const src = readSrc("features/training/lib/start-fresh-training-run.ts");
  assert.doesNotMatch(src, /listRewards\(\)\.catch\(/);
  assert.match(src, /attempt\.cancel\(translate\("rl\.rewards\.loadError"/);
  // A selected reward that is gone, shadowed or invalid also stops it.
  // A valid Python reward is usable too; only the compare_to check is rules-only.
  assert.match(src, /selected\.has\(r\.name\) && !r\.shadowed && r\.valid,\n/);
  assert.match(src, /\.filter\(\(r\) => r\.kind === "rule"\)\s*\.map\(\(r\) => r\.rule\?\.compare_to\)/);
  assert.match(src, /translate\("rl\.rewards\.unavailable"/);
});

test("on a Mac a stored RL objective keeps Start off until it is SFT", () => {
  const readiness = deriveTrainingReadiness(readyConfig("grpo"), "mac", true, []);
  assert.equal(readiness.configValidation.errorKey, "rl.objective.macLocked");
  assert.notEqual(
    deriveTrainingReadiness(readyConfig("sft"), "mac", true, []).configValidation.errorKey,
    "rl.objective.macLocked",
  );
  const src = readSrc("features/studio/sections/rl/objective-select.tsx");
  assert.match(src, /if \(isMac && stored !== "sft"\) setObjective\("sft"\)/);
});

test("the reward picker is off at the backend's 16-reward limit and says why", () => {
  const src = readSrc("features/studio/sections/rl/rewards-section.tsx");
  assert.match(src, /disabled=\{addable\.length === 0 \|\| atLimit\}/);
  assert.match(src, /t\("rl\.rewards\.atLimit", \{ max: MAX_GRPO_REWARDS \}\)/);
  assert.doesNotMatch(src, /slice\(0, (16|MAX_GRPO_REWARDS)\)/);
});

test("a format warm-up below its context floor keeps Start off with the reason", () => {
  // The backend answers 422 to warm-up steps under a 2048 context, so Start says so first.
  const warm = {
    ...readyConfig("grpo"),
    grpoReasoningFormat: true,
    grpoFormatWarmupSteps: 100,
    contextLength: 1024,
  };
  const blocked = deriveTrainingReadiness(warm, "cuda", true, []);
  assert.equal(blocked.isReady, false);
  assert.equal(blocked.configValidation.errorKey, "rl.prompt.warmupContextStart");
  for (const fixed of [
    { ...warm, contextLength: 2048 },
    { ...warm, grpoFormatWarmupSteps: 0 },
    { ...warm, grpoReasoningFormat: false, grpoFormatWarmupSteps: 0 },
  ]) {
    assert.equal(deriveTrainingReadiness(fixed, "cuda", true, []).isReady, true);
  }
});

test("a warm-up whose prompt cap leaves its answers too little room keeps Start off", () => {
  const warm = { ...readyConfig("grpo"), grpoReasoningFormat: true, grpoFormatWarmupSteps: 20, contextLength: 2048 };
  for (const rlMaxPromptLength of [1025, 1536]) {
    const r = deriveTrainingReadiness({ ...warm, rlMaxPromptLength }, "cuda", true, []);
    assert.equal(r.configValidation.errorKey, "rl.prompt.warmupPromptStart");
  }
  for (const fixed of [
    { ...warm, rlMaxPromptLength: 1024 },
    { ...warm, rlMaxPromptLength: null },
    { ...warm, rlMaxPromptLength: 1536, contextLength: 4096 },
    { ...warm, rlMaxPromptLength: 1536, grpoFormatWarmupSteps: 0 },
  ]) {
    assert.equal(deriveTrainingReadiness(fixed, "cuda", true, []).isReady, true);
  }
});
