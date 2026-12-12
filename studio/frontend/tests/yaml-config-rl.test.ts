// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { parseYamlRlSettings, serializeConfigToYaml } =
  await import("../src/features/training/lib/yaml-config.ts");
const { DEFAULT_HYPERPARAMS, DEFAULT_RL_SETTINGS } =
  await import("../src/config/training.ts");

const base = { ...DEFAULT_HYPERPARAMS, ...DEFAULT_RL_SETTINGS };

test("an SFT config writes no rl section and reads back as SFT", () => {
  const text = serializeConfigToYaml(base as never, false);
  assert.ok(!text.includes("rl:"));
  assert.deepEqual(parseYamlRlSettings(text), { trainingObjective: "sft" });
});

test("a model that forces SFT exports no rl section", () => {
  for (const forced of [
    { modelType: "embeddings", trainingObjective: "grpo" },
    { isVisionModel: true, trainingObjective: "dpo" },
  ]) {
    const text = serializeConfigToYaml({ ...base, ...forced } as never, false);
    assert.equal(parseYamlRlSettings(text).trainingObjective, "sft");
  }
});

test("GRPO settings round-trip through the YAML file", () => {
  const state = {
    ...base,
    trainingObjective: "grpo",
    rlBeta: 0.04,
    grpoVariant: "gspo",
    grpoNumGenerations: 8,
    grpoMaxCompletionLength: 200,
    grpoTemperature: 0.9,
    grpoEpsilonHigh: 0.28,
    grpoReasoningFormat: true,
    grpoFormatWarmupSteps: 100,
    grpoMaskTruncatedCompletions: true,
    grpoPythonRewardIsolation: "required",
    grpoEnableThinking: false,
    grpoSystemPrompt: "Answer in <answer> tags.",
    grpoRewards: [{ name: "exact-answer", weight: 2 }],
  };
  const rl = parseYamlRlSettings(serializeConfigToYaml(state as never, false));
  assert.deepEqual(rl, {
    trainingObjective: "grpo",
    rlBeta: 0.04,
    rlMaxPromptLength: null,
    grpoVariant: "gspo",
    grpoNumGenerations: 8,
    grpoMaxCompletionLength: 200,
    grpoTemperature: 0.9,
    grpoEpsilonHigh: 0.28,
    grpoReasoningFormat: true,
    grpoFormatWarmupSteps: 100,
    grpoMaskTruncatedCompletions: true,
    grpoPythonRewardIsolation: "required",
    grpoEnableThinking: false,
    grpoSystemPrompt: "Answer in <answer> tags.",
    grpoRewards: [{ name: "exact-answer", weight: 2 }],
  });
});

test("an imported file can raise Python reward isolation but never lower it", () => {
  const imported = (isolation: string) =>
    parseYamlRlSettings(
      serializeConfigToYaml(
        {
          ...base,
          trainingObjective: "grpo",
          grpoPythonRewardIsolation: isolation,
        } as never,
        false,
      ),
    );
  // The import is merged over the current settings, as config-actions does.
  const apply = (current: string, isolation: string) => {
    const { trainingObjective: _objective, ...rl } = imported(isolation);
    return { grpoPythonRewardIsolation: current, ...rl }
      .grpoPythonRewardIsolation;
  };
  assert.equal(apply("required", "auto"), "required");
  assert.equal(apply("auto", "auto"), "auto");
  assert.equal(apply("auto", "required"), "required");
  assert.equal(imported("auto").grpoPythonRewardIsolation, undefined);
});

test("DPO writes only the preference settings", () => {
  const text = serializeConfigToYaml(
    { ...base, trainingObjective: "dpo", rlBeta: 0.2 } as never,
    false,
  );
  assert.ok(!text.includes("num_generations"));
  assert.deepEqual(parseYamlRlSettings(text), {
    trainingObjective: "dpo",
    rlBeta: 0.2,
    rlMaxPromptLength: null,
  });
});

test("an unknown objective or wrong-typed fields don't get applied", () => {
  assert.deepEqual(parseYamlRlSettings("rl:\n  objective: ppo\n"), {
    trainingObjective: "sft",
  });
  assert.deepEqual(
    parseYamlRlSettings(
      "rl:\n  objective: grpo\n  variant: nope\n  num_generations: lots\n  rewards: [{weight: 1}, {name: x}]\n",
    ),
    { trainingObjective: "grpo", grpoRewards: [{ name: "x", weight: 1 }] },
  );
});

test("fractional generation counts and token limits are dropped", () => {
  const out = parseYamlRlSettings(
    "rl:\n  objective: grpo\n  num_generations: 2.5\n  max_prompt_length: 100.5\n  max_completion_length: 64.2\n",
  );
  assert.equal(out.grpoNumGenerations, undefined);
  assert.equal(out.rlMaxPromptLength, undefined);
  assert.equal(out.grpoMaxCompletionLength, undefined);
  assert.equal(
    parseYamlRlSettings("rl:\n  objective: grpo\n  num_generations: 6\n")
      .grpoNumGenerations,
    6,
  );
});

test("a GRPO YAML with the reasoning format and no warm-up count gets the notebooks' 100", () => {
  const yaml = (extra: string, context = 2048) =>
    `training:\n  max_seq_length: ${context}\nrl:\n  objective: grpo\n  reasoning_format: true\n${extra}`;
  assert.equal(parseYamlRlSettings(yaml("")).grpoFormatWarmupSteps, 100);
  assert.equal(
    parseYamlRlSettings(yaml("  format_warmup_steps: 0\n"))
      .grpoFormatWarmupSteps,
    0,
  );
  assert.equal(
    parseYamlRlSettings(yaml("  format_warmup_steps: 30\n"))
      .grpoFormatWarmupSteps,
    30,
  );
  // Below the warm-up's context floor, or with the format off, the count stays unset.
  assert.equal(
    parseYamlRlSettings(yaml("", 1024)).grpoFormatWarmupSteps,
    undefined,
  );
  assert.equal(
    parseYamlRlSettings("rl:\n  objective: grpo\n  reasoning_format: false\n")
      .grpoFormatWarmupSteps,
    undefined,
  );
});

test("a YAML that names the reasoning format but not its prompt or rewards gets that format's", () => {
  const on = parseYamlRlSettings(
    "rl:\n  objective: grpo\n  reasoning_format: true\n",
  );
  assert.match(on.grpoSystemPrompt ?? "", /<start_working_out>/);
  assert.deepEqual(
    on.grpoRewards?.map((r) => r.name),
    ["solution-format", "solution-numeric"],
  );
  const off = parseYamlRlSettings(
    "rl:\n  objective: grpo\n  reasoning_format: false\n",
  );
  assert.match(off.grpoSystemPrompt ?? "", /<reasoning>/);
  assert.deepEqual(
    off.grpoRewards?.map((r) => r.name),
    ["strict-xml-format", "exact-answer"],
  );
  // What the file does say wins.
  const own = parseYamlRlSettings(
    "rl:\n  objective: grpo\n  reasoning_format: true\n  system_prompt: mine\n  rewards:\n    - name: exact-answer\n",
  );
  assert.equal(own.grpoSystemPrompt, "mine");
  assert.deepEqual(own.grpoRewards, [{ name: "exact-answer", weight: 1 }]);
  // No format key: nothing changes.
  const none = parseYamlRlSettings("rl:\n  objective: grpo\n");
  assert.equal(none.grpoSystemPrompt, undefined);
  assert.equal(none.grpoRewards, undefined);
});

test("a reasoning-format YAML with no context takes the warm-up default from the store's", () => {
  const text = "rl:\n  objective: grpo\n  reasoning_format: true\n";
  assert.equal(parseYamlRlSettings(text, 1024).grpoFormatWarmupSteps, undefined);
  assert.equal(parseYamlRlSettings(text, 4096).grpoFormatWarmupSteps, 100);
  assert.equal(parseYamlRlSettings(text).grpoFormatWarmupSteps, undefined);
  // The file's own context wins over the store's.
  assert.equal(
    parseYamlRlSettings(`training:\n  max_seq_length: 2048\n${text}`, 1024)
      .grpoFormatWarmupSteps,
    100,
  );
});

test("an imported warm-up count outside the backend's range is dropped", () => {
  const yaml = (steps: string) =>
    `training:\n  max_seq_length: 2048\nrl:\n  objective: grpo\n  reasoning_format: true\n  format_warmup_steps: ${steps}\n`;
  for (const bad of ["-5", "2.5", "5000"]) {
    // Dropped, so the reasoning format's default applies instead.
    assert.equal(
      parseYamlRlSettings(yaml(bad)).grpoFormatWarmupSteps,
      100,
      bad,
    );
  }
  assert.equal(parseYamlRlSettings(yaml("1000")).grpoFormatWarmupSteps, 1000);
});
