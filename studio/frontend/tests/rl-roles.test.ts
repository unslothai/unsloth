// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const {
  RL_IGNORE,
  effectiveTrainingObjective,
  joinedPromptColumns,
  missingRlRoles,
  resolveRlMapping,
  rowWithReference,
  tryItReferenceColumn,
  withAddedRewards,
  withSavedReward,
  withoutDeletedReward,
  syncRlMapping,
} = await import("../src/features/training/lib/rl-roles.ts");

test("vision-language models run SFT instead of DPO or ORPO, and keep GRPO", () => {
  const vision = { modelType: "vision", isVisionModel: true };
  assert.equal(
    effectiveTrainingObjective({ ...vision, trainingObjective: "dpo" }),
    "sft",
  );
  assert.equal(
    effectiveTrainingObjective({ ...vision, trainingObjective: "orpo" }),
    "sft",
  );
  assert.equal(
    effectiveTrainingObjective({ ...vision, trainingObjective: "grpo" }),
    "grpo",
  );
  assert.equal(
    effectiveTrainingObjective({ modelType: "text", trainingObjective: "dpo" }),
    "dpo",
  );
});

test("the GRPO and preference methods set their own objective", () => {
  for (const trainingMethod of ["cpt", "grpo", "preference"] as const) {
    assert.equal(
      effectiveTrainingObjective({
        modelType: "text",
        trainingMethod,
        trainingObjective: "grpo",
      }),
      "sft",
    );
  }
});

test("GSM8K columns auto-map for GRPO", () => {
  assert.deepEqual(resolveRlMapping("grpo", ["question", "answer"], {}), {
    question: "prompt",
    answer: "answer",
  });
  assert.deepEqual(missingRlRoles("grpo", ["question", "answer"], {}), []);
  assert.deepEqual(missingRlRoles("dpo", ["chosen", "rejected"], {}), []);
  assert.deepEqual(missingRlRoles("orpo", ["chosen", "text"], {}), ["rejected"]);
  assert.deepEqual(missingRlRoles("grpo", ["text"], {}), ["prompt"]);
});

test("a GRPO mapping carried over to DPO drops the answer role and reports chosen/rejected", () => {
  const mapping = { question: "prompt", answer: "answer" };
  assert.deepEqual(resolveRlMapping("dpo", ["question", "answer"], mapping), {
    question: "prompt",
  });
  assert.deepEqual(missingRlRoles("dpo", ["question", "answer"], mapping), [
    "chosen",
    "rejected",
  ]);
});

test("explicit roles win over name matching, and a stale column is ignored", () => {
  const mapping = { good: "chosen", bad: "rejected", gone: "prompt" };
  assert.deepEqual(
    resolveRlMapping("orpo", ["prompt", "chosen", "good", "bad"], mapping),
    { good: "chosen", bad: "rejected", prompt: "prompt" },
  );
});

test("GRPO reward reference columns must come from the dataset", async () => {
  const { missingRewardColumns } = await import(
    "../src/features/training/lib/rl-roles.ts"
  );
  assert.deepEqual(missingRewardColumns(["answer"], ["question"], {}), [
    "answer",
  ]);
  assert.deepEqual(
    missingRewardColumns(["answer"], ["question", "solution"], {}),
    [],
  );
  assert.deepEqual(
    missingRewardColumns(["answer"], ["question", "gold"], { gold: "answer" }),
    [],
  );
  assert.deepEqual(
    missingRewardColumns(["unit", "answer"], ["question", "answer"], {}),
    ["unit"],
  );
});

test("preview and objective selector show the objective the run will use", async () => {
  const { readFileSync } = await import("node:fs");
  const read = (p: string) =>
    readFileSync(
      new URL(`../src/features/studio/${p}`, import.meta.url),
      "utf8",
    );
  assert.match(
    read("wizard/run-preview-card.tsx"),
    /trainingObjective: effectiveTrainingObjective\(s\)/,
  );
  assert.match(
    read("sections/rl/objective-select.tsx"),
    /const objective = rlLocked \? "sft" : selected;/,
  );
});

test("a start whose detected modality rules out RL cancels instead of training SFT", async () => {
  const { readFileSync } = await import("node:fs");
  const src = readFileSync(
    new URL(
      "../src/features/training/lib/start-fresh-training-run.ts",
      import.meta.url,
    ),
    "utf8",
  );
  const detect = src.indexOf(
    "if (!applyDetectedDatasetModality(attempt, isImage, isAudio))",
  );
  const before = src.lastIndexOf(
    "const requestedObjective = effectiveTrainingObjective(attempt.config);",
    detect,
  );
  const cancel = src.indexOf(
    'return attempt.cancel(translate("rl.objective.modelLocked"));',
    detect,
  );
  assert.ok(before > 0 && before < detect, "objective read before detection");
  assert.ok(cancel > detect, "cancel after detection");
  assert.ok(
    cancel < src.indexOf("prepareSelectedDataset(attempt, hfToken)", detect),
  );
});

test("an RL start on S3 data stops before the column check is skipped", async () => {
  const { readFileSync } = await import("node:fs");
  const src = readFileSync(
    new URL(
      "../src/features/training/lib/start-fresh-training-run.ts",
      import.meta.url,
    ),
    "utf8",
  );
  const fn = src.indexOf("async function prepareSelectedDataset(");
  const cancel = src.indexOf(
    'return attempt.cancel(translate("rl.dataset.s3Unsupported"));',
    fn,
  );
  const skip = src.indexOf("if (!datasetName) {", fn);
  assert.ok(fn > 0 && cancel > fn, "S3 RL start is cancelled");
  assert.ok(skip > cancel, "before an empty dataset name skips the checks");
});

test("switching DPO to GRPO and back keeps manual preference columns", () => {
  const columns = ["q", "good", "bad", "chosen", "rejected", "answer"];
  const dpo = { q: "prompt", good: "chosen", bad: "rejected" };
  const grpo = syncRlMapping("grpo", columns, dpo);
  assert.deepEqual(resolveRlMapping("grpo", columns, grpo), {
    q: "prompt",
    answer: "answer",
  });
  const back = syncRlMapping("dpo", columns, grpo);
  assert.deepEqual(resolveRlMapping("dpo", columns, back), {
    q: "prompt",
    good: "chosen",
    bad: "rejected",
  });
  assert.equal(back.answer, "answer");
});

test("a column set to Ignore is never auto-mapped back to its role", () => {
  const columns = ["question", "answer", "system"];
  const mapping = { system: RL_IGNORE };
  assert.deepEqual(resolveRlMapping("grpo", columns, mapping), {
    question: "prompt",
    answer: "answer",
  });
  assert.equal(syncRlMapping("grpo", columns, mapping).system, RL_IGNORE);
});

test("auto-mapping prefers the higher-priority alias over column order", () => {
  const mapping = resolveRlMapping(
    "dpo",
    ["input", "instruction", "chosen", "rejected"],
    {},
  );
  assert.equal(mapping.instruction, "prompt");
  assert.equal(mapping.input, undefined);
});

test("Try it's edited reference replaces each raw compare_to cell", () => {
  const row = { question: "q", solution: "42", gold: "7" };
  assert.equal(rowWithReference(row, null, ["gold"]), row);
  assert.deepEqual(rowWithReference(row, "9", ["gold", "answer", "missing", undefined]), {
    question: "q",
    solution: "42",
    gold: "9",
  });
});

test("adding rewards stops at the limit and never drops what is already selected", () => {
  const sel = (n: number) => Array.from({ length: n }, (_, i) => ({ name: `r${i}`, weight: 2 }));
  assert.deepEqual(withAddedRewards(sel(1), ["a", "r0", "a"], 16), [
    ...sel(1),
    { name: "a", weight: 1 },
  ]);
  assert.deepEqual(withAddedRewards(sel(15), ["a", "b"], 16), [...sel(15), { name: "a", weight: 1 }]);
  assert.deepEqual(withAddedRewards(sel(18), ["a"], 16), sel(18));
});

test("Try it shows the column the first selected reward compares against", () => {
  const row = { question: "q", solution: "42", gold: "7" };
  assert.equal(tryItReferenceColumn(["gold", "answer"], "solution", row), "gold");
  assert.equal(tryItReferenceColumn(["answer", "gold"], "solution", row), "solution");
  assert.equal(tryItReferenceColumn([undefined], "solution", row), "solution");
  assert.equal(tryItReferenceColumn(["gold"], undefined, null), undefined);
  assert.equal(tryItReferenceColumn(["missing"], "solution", row), "solution");
});

test("deleting a user reward keeps it selected when a bundled one of that name remains", () => {
  const selected = [
    { name: "exact-answer", weight: 2 },
    { name: "mine", weight: 1 },
  ];
  const library = [
    { name: "exact-answer", source: "user" },
    { name: "mine", source: "user" },
    { name: "exact-answer", source: "bundled" },
  ];
  assert.deepEqual(withoutDeletedReward(selected, "exact-answer", library), selected);
  assert.deepEqual(withoutDeletedReward(selected, "mine", library), [
    { name: "exact-answer", weight: 2 },
  ]);
});

test("Try it fills an editor draft's untrimmed compare_to column", () => {
  const row = { question: "q", total: "1" };
  assert.deepEqual(rowWithReference(row, "72", [" total "]), { question: "q", total: "72" });
});

test("a saved copy of a selected reward takes its place and weight", () => {
  const selected = [
    { name: "exact-answer", weight: 2 },
    { name: "format", weight: 1 },
  ];
  assert.deepEqual(withSavedReward(selected, "exact-answer", "exact-answer-copy", 16), [
    { name: "exact-answer-copy", weight: 2 },
    { name: "format", weight: 1 },
  ]);
  // Not selected, or a new reward: added at weight 1. Saved in place: unchanged.
  assert.deepEqual(withSavedReward(selected, "other", "other-copy", 16).at(-1), {
    name: "other-copy",
    weight: 1,
  });
  assert.equal(withSavedReward(selected, undefined, "new", 16).length, 3);
  assert.deepEqual(withSavedReward(selected, "format", "format", 16), selected);
});

test("the passage and options a question comes with are shown as part of the prompt", () => {
  const race = { article: "a", question: "q", options: ["x", "y"], answer: "A" };
  const joined = (
    row: Record<string, unknown>,
    mapping: Record<string, string> = {},
    compareTo: string[] = ["answer"],
    objective: "grpo" | "dpo" = "grpo",
  ) => joinedPromptColumns(objective, Object.keys(row), mapping, compareTo, row);
  assert.deepEqual(joined(race), { before: ["article"], after: ["options"] });
  assert.deepEqual(joined(race, { article: RL_IGNORE, options: RL_IGNORE }), {
    before: [],
    after: [],
  });
  const squad = { context: "c", question: "q", answers: { text: ["x"] } };
  assert.deepEqual(joined(squad).before, ["context"]);
  assert.deepEqual(joined(squad, {}, ["context"]).before, []);
  const alpaca = { instruction: "i", input: "x", chosen: "c", rejected: "r" };
  assert.deepEqual(joined(alpaca, {}, [], "dpo").after, ["input"]);
  const titled = { Instruction: "i", Input: "x", Output: "o" };
  assert.deepEqual(joined(titled, {}, ["answer"]).after, ["Input"]);
  assert.deepEqual(joined(titled, { Input: RL_IGNORE }, ["answer"]).after, []);
  assert.deepEqual(joined({ instruction: "i", input: "42" }, {}, ["input"]).after, []);
});
