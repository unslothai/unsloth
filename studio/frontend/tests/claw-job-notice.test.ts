// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { isJobNotice, jobNotice, shownBefore } from "../src/features/claw/chat/job-notice.ts";

const from = (kind: string, text: string, job = "news", jobKind = "job") => ({
  role: "assistant",
  content: [{ type: "text", text }],
  metadata: { custom: { claw: { delivery: { kind, job, jobKind } } } },
});
const failed = from("alert", "Job news failed (timeout): No answer within 899 s.");
const paused = from("alert", "Job news failed 5 times in a row and was paused. /resume news to try again.");
const works = from("alert", "Job news is working again.");
const found = from("finding", "Two uploads.");

test("a job's trouble shows until the job has something newer", () => {
  assert.equal(jobNotice([failed], 0)?.state, "failed");
  assert.equal(jobNotice([failed, paused], 0), null);
  assert.equal(jobNotice([failed, paused], 1)?.state, "paused");
  assert.equal(jobNotice([failed, from("finding", "x", "other")], 0)?.state, "failed");
  assert.equal(jobNotice([failed, works], 0), null);
  assert.equal(jobNotice([works], 0), null);
});

test("results, and alerts that are not a job's, stay messages", () => {
  assert.equal(isJobNotice(found), false);
  assert.equal(isJobNotice(from("alert", "Research failed", "", "research")), false);
  assert.equal(shownBefore([found, failed, works, found], 3), found);
  assert.equal(shownBefore([failed, found], 1), undefined);
});
