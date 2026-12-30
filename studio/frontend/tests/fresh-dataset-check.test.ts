// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  datasetCheckWarning,
  readsOwnColumns,
  shouldUseVisionDatasetCheck,
} from "../src/features/training/lib/fresh-dataset-check.ts";

test("fresh start retries an unclassified image dataset with vision detection", () => {
  const failedBackgroundCheck = {
    datasetCheckFailed: true,
    isDatasetImage: null,
    isVisionModel: true,
  };

  assert.equal(shouldUseVisionDatasetCheck(failedBackgroundCheck), false);
  assert.equal(shouldUseVisionDatasetCheck(failedBackgroundCheck, true), true);
});

test("fresh start does not use vision detection for a text-only model", () => {
  assert.equal(
    shouldUseVisionDatasetCheck(
      { isDatasetImage: null, isVisionModel: false },
      true,
    ),
    false,
  );
});

test("only supervised methods ask for chat roles of the dataset columns", () => {
  assert.deepEqual(
    ["preference", "grpo", "qlora", "lora", "full"].map(readsOwnColumns),
    [true, true, false, false, false],
  );
});

test("the preview shows the warning of the method that will train", () => {
  const data = { warning: "roles", grpo_warning: "options" };
  const state = {
    modelType: "text",
    trainingMethod: "lora",
    grpoPromptColumn: "",
    grpoAnswerColumn: "",
    isRawFormat: false,
  };
  const shown = (patch: object) =>
    datasetCheckWarning(data, { ...state, ...patch });

  assert.equal(shown({}), "roles");
  assert.equal(shown({ isRawFormat: true }), null);
  assert.equal(shown({ trainingMethod: "preference" }), null);
  assert.equal(shown({ trainingMethod: "grpo" }), "options");
  assert.equal(
    shown({ trainingMethod: "grpo", grpoPromptColumn: "question" }),
    null,
  );
  assert.equal(
    shown({ trainingMethod: "grpo", grpoAnswerColumn: "reply" }),
    null,
  );
  assert.equal(
    shown({ trainingMethod: "grpo", modelType: "decision" }),
    null,
  );
});
