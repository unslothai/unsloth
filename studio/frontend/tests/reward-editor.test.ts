// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import yaml from "js-yaml";
import type { RewardRecord } from "../src/features/training/api/rewards-api.ts";
import type { DraftRule } from "../src/features/training/lib/reward-editor.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const {
  NORMALIZERS,
  copyRewardName,
  defaultRewardRule,
  keyListText,
  normalizeRewardName,
  parseKeyList,
  rewardDraftMarkdown,
  withJsonType,
} = await import("../src/features/training/lib/reward-editor.ts");
const { canEditReward, RULE_TYPES } = await import(
  "../src/features/training/lib/reward-summary.ts"
);

function record(
  name: string,
  rule: DraftRule | null,
  source: "user" | "bundled" = "user",
): RewardRecord {
  return {
    name,
    rule,
    source,
    kind: "rule",
    description: "",
    valid: true,
    shadowed: false,
    error: null,
  };
}

test("a draft round-trips through YAML with typed numbers, Unicode and multiline text", () => {
  const rule = {
    type: "numeric",
    compare_to: "target",
    extract: { regex: "([0-9.,]+)" },
    bands: [
      { within: "0", score: "3" },
      { within: "0.1", score: 1.5 },
    ],
    else: "-1",
    missing: "-2.5",
  } as DraftRule;
  const description = "Line one: # note\nשלום\n---\nkind: python";
  const [head, body] = yaml.loadAll(
    rewardDraftMarkdown({ name: " Test-Reward ", description, rule }),
  );
  assert.deepEqual(head, { name: "test-reward", kind: "rule", description });
  assert.deepEqual(body, {
    ...rule,
    bands: [
      { within: 0, score: 3 },
      { within: 0.1, score: 1.5 },
    ],
    else: -1,
    missing: -2.5,
  });
});

test("unparseable numbers reach the backend as typed, so its validation names the field", () => {
  const rule = {
    type: "length",
    max_chars: "",
    score: { under: "x", over: -1 },
  };
  const [, body] = yaml.loadAll(
    rewardDraftMarkdown({
      name: "n",
      description: "",
      rule: rule as DraftRule,
    }),
  );
  assert.deepEqual(body, rule);
});

test("every rule type has a default, and bundled presets seed theirs", () => {
  for (const type of RULE_TYPES) {
    assert.equal(defaultRewardRule(type, []).type, type);
  }
  const preset = { type: "exact_match", compare_to: "answer", normalize: [] };
  const bundled = record("exact-answer", preset as DraftRule, "bundled");
  const seeded = defaultRewardRule("exact_match", [bundled]);
  assert.deepEqual(seeded, preset);
  assert.notEqual(seeded, preset, "the preset is copied, not shared");
  const fallback = defaultRewardRule("exact_match", [
    { ...bundled, source: "user" },
  ]);
  assert.deepEqual(fallback.normalize, ["strip"]);
});

test("copies get a free name within the 64 character limit", () => {
  const long = "a".repeat(64);
  const library = [record(`${long.slice(0, 52)}-copy`, null)];
  const name = copyRewardName(long, library);
  assert.equal(name, `${long.slice(0, 52)}-copy-2`);
  assert.ok(normalizeRewardName(name));
});

test("names follow the backend rule", () => {
  assert.equal(normalizeRewardName(" My-Reward "), "my-reward");
  for (const bad of ["", "-lead", "under_score", "a".repeat(65), "sp ace"]) {
    assert.equal(normalizeRewardName(bad), null, bad);
  }
});

test("only valid, active rule rewards of a known type open in the editor", () => {
  const ok = record("x", { type: "regex" } as DraftRule);
  assert.equal(canEditReward(ok), true);
  assert.equal(canEditReward({ ...ok, valid: false }), false);
  assert.equal(canEditReward({ ...ok, shadowed: true }), false);
  assert.equal(canEditReward({ ...ok, kind: "python" }), false);
  assert.equal(canEditReward({ ...ok, rule: { type: "custom" } }), false);
  assert.equal(canEditReward(undefined), false);
});

test("required keys keep the typed separator while the list is being written", () => {
  let text = "";
  let keys: string[] = [];
  for (const typed of "answer, reasoning") {
    text = keyListText(text, keys) + typed;
    keys = parseKeyList(text);
  }
  assert.deepEqual(keys, ["answer", "reasoning"]);
  assert.equal(keyListText("answer,", ["answer"]), "answer,");
  assert.equal(keyListText("answer", ["question"]), "question");
});

test("the editor offers every normalizer the evaluator accepts", () => {
  const backend = readFileSync(
    new URL("../../backend/core/training/rewards.py", import.meta.url),
    "utf8",
  );
  const listed = /^NORMALIZERS = \(([^)]*)\)/m.exec(backend)?.[1] ?? "";
  // A step missing here still runs when a rule has it, but cannot be seen or unticked.
  assert.deepEqual([...NORMALIZERS], [...listed.matchAll(/"([a-z_]+)"/g)].map((m) => m[1]));
});

test("compare_to is saved trimmed, as the backend validates it", () => {
  const rule = { type: "exact_match", compare_to: " answer " } as DraftRule;
  const [, body] = yaml.loadAll(
    rewardDraftMarkdown({ name: "t", description: "", rule }),
  );
  assert.equal((body as DraftRule).compare_to, "answer");
});

test("the compare_to field keeps what is typed, and with no row every column shows the tested reference", () => {
  const dialog = readFileSync(
    new URL("../src/features/studio/sections/rl/reward-editor-dialog.tsx", import.meta.url),
    "utf8",
  );
  // Bound to the raw value: a trimmed binding eats the space in "gold answer" as it is typed.
  assert.match(dialog, /value=\{String\(rule\.compare_to\)\}/);
  const section = readFileSync(
    new URL("../src/features/studio/sections/rl/rewards-section.tsx", import.meta.url),
    "utf8",
  );
  assert.match(section, /if \(referenceEdit !== null \|\| !previewRow\) return reference;/);
  // With a row, each reward shows its own column; "answer" is the mapped answer role's cell.
  assert.match(section, /const source = column === "answer" \? answerColumn : column;/);
});

test("a dirty draft hides the editor's corner close button, like the Escape and outside-click guards", () => {
  const dialog = readFileSync(
    new URL("../src/features/studio/sections/rl/reward-editor-dialog.tsx", import.meta.url),
    "utf8",
  );
  assert.match(dialog, /showCloseButton=\{!dirty\}/);
  assert.match(dialog, /onEscapeKeyDown=\{guard\}/);
});

test("a preview result is only returned for the inputs it was scored with", () => {
  const hook = readFileSync(
    new URL("../src/features/training/hooks/use-reward-preview.ts", import.meta.url),
    "utf8",
  );
  assert.match(hook, /setState\(\{ key, result, error: null \}\)/);
  assert.match(hook, /empty \|\| state\.key !== key/);
});

test("saving or importing into the run never drops rewards already selected", () => {
  const section = readFileSync(
    new URL("../src/features/studio/sections/rl/rewards-section.tsx", import.meta.url),
    "utf8",
  );
  assert.match(section, /setRewards\(withAddedRewards\(current, names, MAX_GRPO_REWARDS\)\)/);
  assert.doesNotMatch(section, /\.slice\(0, MAX_GRPO_REWARDS\)/);
});

test("the reward editor scores a loaded row raw, as training reads a structured cell", () => {
  const dialog = readFileSync(
    new URL("../src/features/studio/sections/rl/reward-editor-dialog.tsx", import.meta.url),
    "utf8",
  );
  // A dict cell is str()-ed in training; JSON text from the editor would not match it.
  assert.match(dialog, /reference: row \? referenceEdit : reference \|\| null,/);
  assert.match(dialog, /row: row && rowWithReference\(row, referenceEdit, \[column\]\)/);
  const section = readFileSync(
    new URL("../src/features/studio/sections/rl/rewards-section.tsx", import.meta.url),
    "utf8",
  );
  assert.match(section, /row=\{previewRow\}\s+mapping=\{mapping\}/);
});

test("a JSON schema keeps its required keys through a switch to array and back", () => {
  const object = { type: "object", required: ["a", "b"] };
  const array = withJsonType(object, "array");
  const draft = (schema: typeof object) => ({
    name: "json",
    description: "",
    rule: { type: "json_schema", schema, score: { match: 1, miss: 0 } } as DraftRule,
  });
  const saved = (schema: typeof object) =>
    (yaml.load(rewardDraftMarkdown(draft(schema)).split("---\n")[2]) as {
      schema: unknown;
    }).schema;
  assert.deepEqual(saved(array), { type: "array", required: [] });
  assert.deepEqual(saved(withJsonType(array, "object")), object);
});
