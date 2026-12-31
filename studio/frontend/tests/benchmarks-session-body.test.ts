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
  sandboxLevel: "low",
  bypassPermissions: true,
  params: { checkpoint: "m", seed: null },
};
const adapter = {
  buildLocalTokenCountHistory: async (history: { role: string }[]) => ({
    messages: [{ role: "system", content: system }, ...history.map((m) => ({ role: m.role }))],
    rolling: false,
  }),
  buildLocalTokenCountExtras: async (_id: unknown, _messages: unknown, _rolling: boolean, state: typeof store) => ({
    enable_tools: true,
    session_id: project,
    thread_id: "t",
    enabled_tools: state.permissionMode === "full" ? ["python", "web_search"] : ["web_search"],
    permission_mode: state.permissionMode,
    bypass_permissions: state.bypassPermissions,
    sandbox_level: state.sandboxLevel,
  }),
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
    policy: { permissionMode: "ask", sandboxLevel: "high" },
    seed: 7,
  });
  assert.deepEqual(body, {
    messages: replay.messages,
    enable_tools: true,
    rolling_context: true,
    enable_thinking: false,
    permission_mode: "ask",
    sandbox_level: "high",
    bypass_permissions: false,
    confirm_tool_calls: true,
    seed: 7,
  });
});

test("permission and seed follow chat's rules", () => {
  for (const mode of ["auto", "off"]) {
    const body = sessionRequestBody({
      replay,
      extras: { ...extras, permission_mode: mode, confirm_tool_calls: false, sandbox_level: "low" },
      reasoning: {},
      policy: { permissionMode: mode, sandboxLevel: "low" },
      seed: null,
    });
    assert.equal(body.permission_mode, mode);
    assert.equal(body.sandbox_level, "low");
    assert.equal(body.bypass_permissions, false);
    assert.equal("confirm_tool_calls" in body, false);
    assert.equal("seed" in body, false);
  }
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

test("synthetic turns keep the prompt but never inherit Full access or its implicit tools", async () => {
  const snapshot = await snapshotChatTurn();
  assert.equal(snapshot.features.permissionMode, "ask");
  assert.deepEqual(snapshot.features.tools, ["web_search"]);
  assert.equal(snapshot.fields.bypass_permissions, false);
  assert.equal(store.permissionMode, "full");
  assert.equal(store.bypassPermissions, true);
  system = "Another project's instructions.";
  project = "project:b";
  store.permissionMode = "ask";
  store.bypassPermissions = false;
  store.sandboxLevel = "high";
  const fields = await sessionTurnFields(snapshot, [userMessage("u", "hi")], "run-1");
  assert.deepEqual(fields, {
    enable_tools: true,
    enable_thinking: true,
    enabled_tools: ["web_search"],
    permission_mode: "ask",
    sandbox_level: "high",
    bypass_permissions: false,
    confirm_tool_calls: true,
    session_id: "run-1",
    messages: [{ role: "system", content: "Be brief." }, { role: "user" }],
  });
});

test("later turns respect a stricter live mode and cannot replay stale permission flags", async () => {
  Object.assign(store, { permissionMode: "off", bypassPermissions: false, sandboxLevel: "low" });
  const snapshot = await snapshotChatTurn();
  const turn = () => sessionTurnFields(snapshot, [userMessage("u", "hi")], "run-2");
  assert.equal((await turn()).permission_mode, "off");
  Object.assign(store, { permissionMode: "ask", sandboxLevel: "high" });
  const restricted = await turn();
  assert.equal(restricted.permission_mode, "ask");
  assert.equal(restricted.confirm_tool_calls, true);
  assert.equal(restricted.sandbox_level, "high");
  assert.equal(restricted.bypass_permissions, false);

  Object.assign(snapshot.fields, { permission_mode: "full", bypass_permissions: true, confirm_tool_calls: false });
  for (const mode of ["ask", "auto", "off", "full"]) {
    store.permissionMode = mode;
    const fields = await turn();
    assert.equal(fields.permission_mode, "ask");
    assert.equal(fields.bypass_permissions, false);
    assert.equal(fields.confirm_tool_calls, true);
  }
});
