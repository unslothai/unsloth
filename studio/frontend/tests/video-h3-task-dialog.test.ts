// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const source = readSrc("features/video/video-page.tsx");

test("only a whole model of one's own skips the plan, so a cached hub pick and a file of one's own still get one", () => {
  // A curated artifact on disk is still source "hub"; H3 repos can be half downloaded.
  assert.match(
    source,
    /if \(source !== "hub" && \(source !== "local" \|\| opts\.kind === "pipeline"\)\) \{\s*return handleLoadRef\.current\(repoId, opts, advanced\);/,
  );
  assert.equal(source.match(/void loadOrStage\(dir, opts, meta\.source, token\)/g)?.length, 2);
  assert.doesNotMatch(source, /handleLoad\(dir,/);
  assert.doesNotMatch(source, /if \(isDownloaded !== false\) return handleLoadRef\.current/);
  const choose = source.slice(
    source.indexOf("const chooseH3Task = useCallback("),
    source.indexOf("const cancelH3TaskChoice = useCallback("),
  );
  assert.match(choose, /loadOrStage\(/);
  assert.match(choose, /h3Task: task/);
  assert.doesNotMatch(choose, /handleLoadRef\.current\(/);
});

test("an on-device copy of the pipeline reaches the same dialog", () => {
  const predicate = source.slice(
    source.indexOf("function isH3PipelinePick("),
    source.indexOf("// What a pick optimistically replaced"),
  );
  assert.match(predicate, /split\("\/"\)\.at\(-1\)/);
  assert.match(predicate, /familyOverride\?\.trim\(\)\.toLowerCase\(\) === "minimax-h3"/);
  assert.match(predicate, /H3_BF16_REPO\.split\("\/"\)\[1\]\.toLowerCase\(\)/);
  assert.equal(
    source.split('isH3PipelinePick(id, "pipeline", nextFamilyOverride)').length - 1,
    1,
    "the local-pipeline branch must intercept an H3 pick exactly once",
  );
});

test("hiding the page cancels the pending pick rather than dropping it", () => {
  const hide = source.slice(
    source.indexOf("// A hidden page owns nothing"),
    source.indexOf("// A diffusion model picked from the chat picker"),
  );
  assert.match(hide, /abandonPick\(\)/);
  assert.match(hide, /setPendingH3Load\(\(pending\) => \{/);
  assert.match(hide, /if \(pending\) abandonPick\(\);/);
});

test("a file whose name leaves the mode open asks with the same dialog, after its plan and before its load", () => {
  const plan = source.slice(source.indexOf("const planLoad = useCallback("), source.indexOf("const loadOrStage = useCallback("));
  const ask = plan.indexOf("if (plan.h3_task_open && !plan.incompatible_reason) {");
  assert.ok(ask > plan.indexOf("if (thrown) throw thrown;"), "a refused plan is shown, not asked about");
  assert.ok(ask < plan.indexOf("setPlannedPrecisionOptions({"));
  assert.match(
    plan.slice(ask),
    /^if \([^)]*\) \{\s*pickToast\.dismiss\(pickToastId\);\s*setPendingH3Load\(\{ repoId, opts, source, token, familyOverrideRequired \}\);\s*return true;/,
  );
  // The answer goes back through the plan, which then finds nothing left to ask.
  assert.match(plan, /h3_task: opts\.h3Task,/);
});
