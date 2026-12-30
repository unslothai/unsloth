// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type { useChatRuntimeStore } from "../src/features/chat/stores/chat-runtime-store";
import { hasChatFullAccess } from "../src/features/chat/utils/chat-full-access.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Runtime = ReturnType<typeof useChatRuntimeStore.getState>;
type Confirmation = Runtime["toolConfirmations"][string];

class ApprovalGone extends Error {}

function harness(overrides: Partial<Confirmation> = {}) {
  let epoch = 0;
  const requests: string[][] = [];
  const replies: { resolve: (ok: boolean) => void; reject: (error: Error) => void }[] = [];
  const runtime = {
    toolConfirmations: {
      call: {
        approvalId: "approval-a", sessionId: "project", autoAllowKey: "project:chat-a",
        threadId: "chat-a", toolName: "python", ...overrides,
      },
    } as Runtime["toolConfirmations"],
    alwaysAllowToolsBySession: new Map([
      ["project:chat-a", new Map([["python", ""], ["computer", ""], ["mcp__srv__whoami", "conn-a"]])],
    ]),
    chatFullAccessGrants: {} as Runtime["chatFullAccessGrants"],
    clearToolConfirmation: (id: string) => { delete runtime.toolConfirmations[id]; },
  };
  const { applyRememberedToolApproval } = loadWithStubs<{
    applyRememberedToolApproval: (toolCallId: string) => Promise<void>;
  }>(new URL("../src/features/chat/tool-approval.ts", import.meta.url), {
    "@/features/auth": { getAuthSessionEpoch: () => epoch },
    "@/features/computer-use/summary": { COMPUTER_USE_TOOL: "computer" },
    "./api/chat-api": {
      resolveToolConfirmation: (...args: string[]) => {
        requests.push(args);
        return new Promise<boolean>((resolve, reject) => replies.push({ resolve, reject }));
      },
      ToolApprovalGoneError: ApprovalGone,
    },
    "./stores/chat-runtime-store": {
      useChatRuntimeStore: {
        getState: () => runtime,
        setState: (update: (state: typeof runtime) => Partial<typeof runtime>) =>
          Object.assign(runtime, update(runtime)),
      },
    },
    "./utils/chat-full-access": { hasChatFullAccess },
  });
  return { runtime, apply: () => applyRememberedToolApproval("call"), requests, replies, switchAccount: () => { epoch++; } };
}

test("an existing chat-scoped grant sends one allow for the pending approval", async () => {
  const { apply, runtime, requests, replies } = harness();
  const pending = apply();
  assert.equal(runtime.toolConfirmations.call.rememberedApproval, "pending");
  await apply();
  assert.deepEqual(requests, [["project", "approval-a", "allow"]]);
  replies[0].resolve(true);
  await pending;
  assert.equal(runtime.toolConfirmations.call, undefined);
});

test("a different chat, unmatched tool, unscoped call, or consent-only tool stays parked", async () => {
  for (const overrides of [
    { threadId: "chat-b", autoAllowKey: "project:chat-b" },
    { threadId: "chat-b" },
    { threadId: "", autoAllowKey: "_default" },
    { toolName: "terminal" },
    { toolName: "computer" },
    { quoted: true },
    { paidPicture: { model: "GPT Image", provider: "OpenAI", limit: 10 } },
    { imageDisclosure: { size_bytes: 1, server: "remote", tool: "view", destination: "remote" } },
    { toolRule: "Ask before pushing upstream" },
  ]) {
    const { apply, requests, runtime } = harness(overrides);
    await apply();
    assert.deepEqual(requests, [], JSON.stringify(overrides));
    assert.equal(runtime.toolConfirmations.call.rememberedApproval, undefined);
  }
});

test("an app's grant answers only while the app keeps the connection it was given on", async () => {
  for (const [mcpConnection, expected] of [
    ["conn-a", [["project", "approval-a", "allow"]]],
    ["conn-b", []],
    [undefined, []],
  ] as const) {
    const { apply, requests } = harness({ toolName: "mcp__srv__whoami", mcpConnection });
    void apply();
    assert.deepEqual(requests, expected, String(mcpConnection));
  }
});

test("a chat Full Access grant keeps precedence over a remembered tool grant", async () => {
  const { apply, runtime, requests } = harness();
  runtime.chatFullAccessGrants = { run: { runId: "run", threadId: "chat-a", sessionId: "project" } };
  await apply();
  assert.deepEqual(requests, []);
});

test("failed automatic decisions stay parked without retrying", async () => {
  for (const error of [undefined, new Error("offline"), new ApprovalGone()]) {
    const { apply, runtime, requests, replies } = harness();
    const pending = apply();
    if (error) replies[0].reject(error);
    else replies[0].resolve(false);
    await pending;
    assert.equal(runtime.toolConfirmations.call.rememberedApproval, error instanceof ApprovalGone ? "gone" : "retry");
    await apply();
    assert.equal(requests.length, 1);
  }
});

test("an old response cannot clear a replacement approval or update another account", async () => {
  for (const replaced of [true, false]) {
    const { apply, runtime, replies, switchAccount } = harness();
    const pending = apply();
    if (replaced) {
      runtime.toolConfirmations.call = {
        ...runtime.toolConfirmations.call, approvalId: "approval-b", rememberedApproval: undefined,
      };
    } else switchAccount();
    const current = runtime.toolConfirmations.call;
    replies[0].resolve(true);
    await pending;
    assert.equal(runtime.toolConfirmations.call, current);
  }
});
