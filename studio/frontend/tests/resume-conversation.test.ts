// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  resumeNeedsCompaction,
  resumePrompt,
  withResumeToolReceipts,
  resumeAllowsModel,
  resumeSupportsCompaction,
} from "../src/features/chat/utils/resume-conversation.ts";

test("work resume rejects synthesis models, including a newly picked speech model", () => {
  assert.equal(
    resumeAllowsModel({ isAudio: true, hasAudioInput: false }),
    false,
  );
  assert.equal(resumeAllowsModel({ isAudio: true }), false);
  assert.equal(resumeAllowsModel({ isAudio: true, hasAudioInput: true }), true);
  assert.equal(resumeAllowsModel({ isAudio: false }), true);
  assert.equal(resumeAllowsModel(undefined), true);
});

test("resume compaction follows the supported backend and tool capabilities", () => {
  const plain = {
    external: false,
    supportsTools: true,
    resumableBackend: false,
    npu: false,
  };
  assert.equal(
    resumeSupportsCompaction(plain),
    false,
    "Transformers cannot compact",
  );
  assert.equal(
    resumeSupportsCompaction({ ...plain, resumableBackend: true }),
    true,
    "GGUF/MLX",
  );
  assert.equal(resumeSupportsCompaction({ ...plain, npu: true }), true);
  assert.equal(
    resumeSupportsCompaction({
      ...plain,
      resumableBackend: true,
      supportsTools: false,
    }),
    false,
  );
  assert.equal(
    resumeSupportsCompaction({
      ...plain,
      external: true,
      supportsTools: false,
    }),
    true,
    "cloud summary",
  );
});

test("resume context preview retains the prior assistant and its completed tools", () => {
  const completed = {
    role: "assistant",
    content: [{ type: "tool-call", toolName: "terminal", result: "done" }],
  };
  const messages = [completed, resumePrompt()];
  const recovered = withResumeToolReceipts(messages);
  assert.deepEqual(recovered[0], completed);
  assert.equal(recovered.at(-1)?.role, "user");
});

test("unrecorded tool outcomes are carried forward without mutating saved history", () => {
  const interrupted = {
    role: "assistant",
    content: [{ type: "tool-call", toolName: "mcp__blender__execute" }],
  };
  const recovered = withResumeToolReceipts([interrupted, resumePrompt()]);
  assert.match(
    String(Reflect.get(recovered[0].content[0], "result")),
    /outcome unknown/,
  );
  assert.equal("result" in interrupted.content[0], false);
  assert.deepEqual(withResumeToolReceipts([interrupted]), [interrupted]);
});

test("an empty interrupted assistant does not strand the original user request", () => {
  const recovered = withResumeToolReceipts([
    { role: "assistant", content: [] },
    resumePrompt(),
  ]);
  assert.ok(recovered[0].content.length);
});

test("a thought-only stop keeps its prompt even when the next model cannot replay reasoning", () => {
  const recovered = withResumeToolReceipts([
    {
      role: "assistant",
      content: [{ type: "reasoning", text: "An unfinished thought" }],
    },
    resumePrompt(),
  ]);
  assert.ok(recovered[0].content.some((part) => part.type === "text"));
  assert.equal(recovered[0].content[0].type, "reasoning");
});

test("context checks include room for output, bounded for oversized output settings", () => {
  assert.equal(resumeNeedsCompaction(7500, 8192, 1024), true);
  assert.equal(resumeNeedsCompaction(3000, 8192, 1024), false);
  assert.equal(resumeNeedsCompaction(3000, 8192, 100000), false);
  assert.equal(resumeNeedsCompaction(3000, 0, 1024), false);
});

test("internal work resume preserves missing tool receipts without appending a user message", () => {
  const history = [
    {
      role: "assistant",
      content: [{ type: "tool-call", toolName: "terminal" }],
    },
  ];
  const recovered = withResumeToolReceipts(history, true);
  assert.equal(recovered.length, 1);
  assert.equal(recovered[0].role, "assistant");
  assert.match(
    String(Reflect.get(recovered[0].content[0], "result")),
    /outcome unknown/,
  );
});
