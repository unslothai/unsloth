// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// An Engram table that is not on disk downloads through the download manager, like a fresh pick,
// instead of inside the load request where it has no Downloads entry or retry ladder.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  engramTableNeedsDownload,
  wantsDownloadManagerStaging,
} from "../src/features/chat/utils/model-download-staging.ts";

const REPO = "unsloth/Qwen4-35B-A3B-GGUF";
const resident = { id: REPO, ggufVariant: "UD-Q4_K_XL", isGguf: true, isDownloaded: true };
const variant = { engram_precision: "IQ4_NL", engram_ready: ["IQ4_NL"] };

test("a downloaded quant alone is never staged", () => {
  assert.equal(wantsDownloadManagerStaging(resident), false);
});

test("switching to a table that is not downloaded goes through the download manager", () => {
  assert.equal(engramTableNeedsDownload(resident, "Q8_0", variant), true);
  assert.equal(engramTableNeedsDownload(resident, "q8_0", variant), true);
});

test("a ready table, the quant's own table, or no choice loads directly", () => {
  assert.equal(
    engramTableNeedsDownload(resident, "Q8_0", { ...variant, engram_ready: ["IQ4_NL", "Q8_0"] }),
    false,
  );
  assert.equal(engramTableNeedsDownload(resident, "iq4_nl", variant), false);
  assert.equal(engramTableNeedsDownload(resident, null, variant), false);
});

test("an unlisted quant, a path, a native lease or an adapter is left to the load", () => {
  assert.equal(engramTableNeedsDownload(resident, "Q8_0", null), false);
  assert.equal(engramTableNeedsDownload(resident, "Q8_0", { engram_ready: [] }), false);
  assert.equal(
    engramTableNeedsDownload({ ...resident, id: "/models/q.gguf" }, "Q8_0", variant),
    false,
  );
  assert.equal(
    engramTableNeedsDownload({ ...resident, nativePathToken: "lease" }, "Q8_0", variant),
    false,
  );
  assert.equal(engramTableNeedsDownload({ ...resident, isLora: true }, "Q8_0", variant), false);
});

test("the chat stages a non-ready table and loads once that download completes", () => {
  const page = readFileSync(
    new URL("../src/features/chat/chat-page.tsx", import.meta.url),
    "utf8",
  );
  const stage = page.slice(page.indexOf("const stageOrLoad = useCallback"));
  const decision = stage.slice(0, stage.indexOf("if (store.modelLoading)"));
  assert.match(decision, /let wantManagerStaging = wantsDownloadManagerStaging\(selection\)/);
  assert.match(decision, /wantManagerStaging = await engramSwitchNeedsDownload\(selection\)/);
  // The completed download reloads without probing again, so a stale listing cannot loop it.
  assert.match(page, /stageOrLoad\(\{ \.\.\.pending\.selection, isDownloaded: true, engramStaged: true \}\)/);
  // The staged job names the table, so the manager fetches it instead of the quant's own.
  assert.match(page, /engramPrecision: stagedEngramPrecision\(pending\.selection\)/);
});

test("an adopt-only open never probes, and a pick superseded during the probe stops", () => {
  const page = readFileSync(
    new URL("../src/features/chat/chat-page.tsx", import.meta.url),
    "utf8",
  );
  const stage = page.slice(page.indexOf("const stageOrLoad = useCallback"));
  const decision = stage.slice(0, stage.indexOf("if (store.modelLoading)"));
  const guard = decision.slice(0, decision.indexOf("await engramSwitchNeedsDownload"));
  assert.match(guard, /!engramStaged && !selection\.adoptOnly/);
  const after = decision.slice(decision.indexOf("await engramSwitchNeedsDownload"));
  assert.match(after, /stagePickRef\.current !== stagePick/);
  assert.match(after, /readModelLoadEpochs\(\)\.intent !== intentBefore/);
  assert.match(after, /userPickCountRef\.current !== userPicksBefore/);
  // A reselect of the loaded model returns early but still counts as a pick.
  assert.match(page, /if \(!meta\?\.adoptOnly\) userPickCountRef\.current \+= 1;\s*if \(!value\) return;/);
  assert.match(after, /return;/);
});
