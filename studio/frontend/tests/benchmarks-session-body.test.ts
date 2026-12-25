// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as ChatSession from "../src/features/benchmarks/api/chat-session.ts";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
let system = "Be brief.";
let project = "project:a";
const store = {
  models: [],
  loadedEngine: null,
  permissionMode: "full",
  params: { checkpoint: "m", seed: null },
};
const adapter = {
  buildLocalTokenCountHistory: async (history: { role: string }[]) => ({
    messages: [{ role: "system", content: system }, ...history.map((m) => ({ role: m.role }))],
    rolling: false,
  }),
  buildLocalTokenCountExtras: async () => ({ enable_tools: true, session_id: project, thread_id: "t" }),
  buildLocalTokenCountReasoning: () => ({ enable_thinking: true }),
};
const { createReplyRecorder, assistantMessage, snapshotChatTurn, sessionTurnFields, userMessage } = loadWithStubs<typeof ChatSession>(
  new URL("../src/features/benchmarks/api/chat-session.ts", import.meta.url),
  {
    "@/features/chat": {
      useChatRuntimeStore: { getState: () => store },
      ...(await import("../src/features/chat/utils/chat-generation-recovery.ts")),
      ...(await import("../src/features/chat/utils/generation-tool-recovery.ts")),
    },
    "@/features/chat/types/runtime": { modelReadsSamplingSeed: () => false },
    "@/features/chat/api/chat-adapter": adapter,
    "../lib/bench-math": math,
  },
);

const { sessionRequestBody } = math;

const replay = { messages: [{ role: "user", content: "hi" }], rolling: true };
const extras = { thread_id: "t1", max_tokens: 512, enable_tools: true, rolling_context: true };

test("a session body carries chat's fields but not the history's rolling flag or the thread", () => {
  const body = sessionRequestBody({
    replay,
    extras,
    reasoning: { enable_thinking: false },
    permissionMode: "ask",
    seed: 7,
  });
  assert.deepEqual(body, {
    messages: replay.messages,
    enable_tools: true,
    rolling_context: true,
    enable_thinking: false,
    confirm_tool_calls: true,
    seed: 7,
  });
});

test("permission and seed follow chat's rules", () => {
  const base = { replay, extras, reasoning: {}, seed: null };
  assert.equal(sessionRequestBody({ ...base, permissionMode: "full" }).confirm_tool_calls, false);
  for (const mode of ["auto", "off"]) {
    assert.equal("confirm_tool_calls" in sessionRequestBody({ ...base, permissionMode: mode }), false);
  }
  assert.equal("seed" in sessionRequestBody({ ...base, permissionMode: "auto" }), false);
});

test("a session reply is rebuilt by chat's own code, in the order it streamed", () => {
  const reply = createReplyRecorder();
  const say = (delta: Record<string, unknown>) => reply.add({ choices: [{ delta }] });
  const start = { type: "tool_start", tool_name: "python", tool_call_id: "call_0" };
  say({ reasoning_content: "Use python." });
  say({ content: "Let me " });
  say({ content: "check." });
  // A large call is announced before its arguments are known.
  reply.add({ ...start, arguments: {} });
  reply.add({ ...start, arguments: { code: "print(1)" } });
  reply.add({ type: "tool_end", tool_name: "python", tool_call_id: "call_0", result: "1" });
  say({ content: "Again." });
  // A later round can reuse the id.
  reply.add({ ...start, arguments: { code: "print(2)" } });
  reply.add({ type: "tool_end", tool_name: "python", tool_call_id: "call_0", result: "2" });
  say({ content: "It is 2." });

  type Part = { type: string; text?: string; args?: { code?: string }; result?: { text: string } };
  const parts = assistantMessage("a", reply.content()).content as unknown as Part[];
  assert.deepEqual(
    parts.map((p) => p.text ?? [p.args?.code, p.result?.text]),
    ["Use python.", "Let me check.", ["print(1)", "1"], "Again.", ["print(2)", "2"], "It is 2."],
  );
  assert.deepEqual(reply.toolNames(), ["python", "python"]);
});

test("thinking sent inline in the text is replayed as thinking", () => {
  const reply = createReplyRecorder();
  for (const content of ["<thi", "nk>Hm.</think>", "Yes."]) reply.add({ choices: [{ delta: { content } }] });
  assert.deepEqual(reply.content(), [
    { type: "reasoning", text: "Hm." },
    { type: "text", text: "Yes." },
  ]);
});

test("later turns keep the chat settings and system prompt the sweep started with", async () => {
  const snapshot = await snapshotChatTurn();
  system = "Another project's instructions.";
  project = "project:b";
  store.permissionMode = "ask";
  const fields = await sessionTurnFields(snapshot, [userMessage("u", "hi")], "run-1");
  assert.deepEqual(fields, {
    enable_tools: true,
    enable_thinking: true,
    confirm_tool_calls: false,
    session_id: "run-1",
    messages: [{ role: "system", content: "Be brief." }, { role: "user" }],
  });
});
