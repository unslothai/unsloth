// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A load can fetch a smaller projector or a drafter before the launch (#25055). The chat page must
// say so, and must not stop reading the progress because the previous model reads "ready".

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const runtime = readFileSync(
  new URL("../src/features/chat/hooks/use-chat-model-runtime.ts", import.meta.url),
  "utf8",
);

function between(start: string, end: string): string {
  const from = runtime.indexOf(start);
  assert.notEqual(from, -1, start);
  const to = runtime.indexOf(end, from);
  assert.notEqual(to, -1, end);
  return runtime.slice(from, to);
}

test("a ready reading does not end the polling of a load still under way", () => {
  const poll = between("const pollLoad = async", "const cacheMissDownloadStarted = async");
  const ready = poll.slice(poll.indexOf('prog.phase === "ready"'));
  assert.match(ready, /^prog\.phase === "ready"\) return;/);
  // Only the ended load stops it: the guard at the top of the poll and the load's own finally.
  assert.equal(poll.match(/clearInterval\(progressInterval\)/g)?.length, 1);
  const load = between("          await performLoad();\n          if (abortCtrl", "resetLoadingUiForRun(loadRun)");
  assert.match(load, /finally \{\s*if \(progressInterval\) clearInterval\(progressInterval\)/);
});

test("the toast says a projector or drafter is downloading, with or without a size", () => {
  const show = between("const showEngineDownload = (", "const pollEngineDownload = async");
  assert.match(show, /if \(prog\.bytes_total <= 0 && !file\) return false;/);
  assert.match(show, /`This load also needs \$\{file\}\.`/);
  assert.match(show, /"Downloading projector…"/);
  assert.match(show, /"Downloading drafter…"/);
});

test("the download bar does not stay up once the download has ended", () => {
  const poll = between("const pollLoad = async", "const cacheMissDownloadStarted = async");
  const ended = poll.indexOf('if (shownDownloadFile && prog?.phase !== "downloading") {');
  assert.notEqual(ended, -1);
  // Before the returns for "nothing to report" and for the previous model's "ready".
  assert.ok(ended < poll.indexOf("prog.phase == null"));
  assert.match(poll.slice(ended), /^[^}]*shownDownloadFile = null;\s*showStarting\("Download complete\./);
});
