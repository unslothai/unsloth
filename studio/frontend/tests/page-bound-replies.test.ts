// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  forgetPageBoundReply,
  stopRepliesWaitingOnThisPage,
  trackPageBoundReply,
} from "../src/features/chat/utils/page-bound-replies.ts";
import { readSrc } from "./helpers/kit.ts";

test("closing the page stops only the replies that wait for an answer from it", () => {
  const stopped: string[] = [];
  for (const run of ["asks", "writes", "ended"]) trackPageBoundReply(run, () => stopped.push(run));
  forgetPageBoundReply("ended");
  stopRepliesWaitingOnThisPage({ a: { runId: "asks" }, b: { runId: "ended" }, c: {}, d: { runId: "durable" } });
  assert.deepEqual(stopped, ["asks"]);
});

test("the chat stops them on a real close, not when the page may come back", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /"pagehide", \(event\) => \{[^}]*if \(!event\.persisted\) stopRepliesWaitingOnThisPage\(/);
  assert.match(adapter, /resumable: resumableLegacyStream\(cancelId\)/);
  assert.match(adapter, /releaseLiveGenerationRun\(cancelId\);\s*forgetPageBoundReply\(cancelId\);/);
});
