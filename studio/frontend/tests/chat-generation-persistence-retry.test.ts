// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { afterEach } from "node:test";

import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
registerBundlerResolver();
installLocalStorageFake();

const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
});

const {
  ChatGenerationApiError,
  createChatGenerationRun,
  isUserMessageNotPersistedError,
  USER_MESSAGE_NOT_PERSISTED_CODE,
  USER_MESSAGE_NOT_PERSISTED_MESSAGE,
} = await import("../src/features/chat/api/chat-generation-api.ts");

test("isUserMessageNotPersistedError matches structured, bare-string, and re-wrapped forms", () => {
  assert.equal(
    isUserMessageNotPersistedError(
      new ChatGenerationApiError("anything", 400, USER_MESSAGE_NOT_PERSISTED_CODE),
    ),
    true,
  );
  assert.equal(
    isUserMessageNotPersistedError(
      new ChatGenerationApiError(USER_MESSAGE_NOT_PERSISTED_MESSAGE, 400),
    ),
    true,
  );
  assert.equal(
    isUserMessageNotPersistedError(new Error(USER_MESSAGE_NOT_PERSISTED_MESSAGE)),
    true,
  );
  assert.equal(
    isUserMessageNotPersistedError(new ChatGenerationApiError("Credentials cannot be persisted", 400)),
    false,
  );
  assert.equal(
    isUserMessageNotPersistedError(
      new ChatGenerationApiError(USER_MESSAGE_NOT_PERSISTED_MESSAGE, 500),
    ),
    false,
  );
  assert.equal(
    isUserMessageNotPersistedError(
      new ChatGenerationApiError("userMessageId does not belong to this thread", 400),
    ),
    false,
  );
});

const input = {
  runId: "run-1",
  threadId: "thread-1",
  userMessageId: "user-1",
  assistantMessageId: "assistant-1",
  requestPayload: { model: "local", messages: [], stream: true, max_tokens: 8 },
};

const persisted = () =>
  new Response(
    JSON.stringify({
      detail: {
        code: "user_message_not_persisted",
        message: "userMessageId must identify a user message in the thread",
      },
    }),
    { status: 400, headers: { "Content-Type": "application/json" } },
  );

const accepted = () =>
  new Response(
    JSON.stringify({
      id: "run-1",
      threadId: "thread-1",
      userMessageId: "user-1",
      assistantMessageId: "assistant-1",
      requestHash: "hash",
      requestPayload: input.requestPayload,
      status: "queued",
      cancelRequested: false,
      createdAt: 1,
      updatedAt: 1,
    }),
    { status: 202, headers: { "Content-Type": "application/json" } },
  );

function stubFetch(responses: Response[]) {
  let calls = 0;
  globalThis.fetch = (async () => {
    const response = responses[Math.min(calls, responses.length - 1)];
    calls += 1;
    return response.clone();
  }) as typeof fetch;
  return () => calls;
}

test("createChatGenerationRun retries a user_message_not_persisted 400", async () => {
  const calls = stubFetch([persisted(), persisted(), accepted()]);
  const run = await createChatGenerationRun(input);
  assert.equal(run.id, "run-1");
  assert.equal(calls(), 3);
});

test("createChatGenerationRun retries the bare-string form (older backends)", async () => {
  const calls = stubFetch([
    new Response(
      JSON.stringify({
        detail: "userMessageId must identify a user message in the thread",
      }),
      { status: 400, headers: { "Content-Type": "application/json" } },
    ),
    accepted(),
  ]);
  const run = await createChatGenerationRun(input);
  assert.equal(run.id, "run-1");
  assert.equal(calls(), 2);
});

test("createChatGenerationRun gives up after two persistence retries", async () => {
  const calls = stubFetch([persisted(), persisted(), persisted(), accepted()]);
  await assert.rejects(() => createChatGenerationRun(input));
  assert.equal(calls(), 3);
});

test("createChatGenerationRun does not retry other 400s", async () => {
  const calls = stubFetch([
    new Response(JSON.stringify({ detail: "Credentials cannot be persisted" }), {
      status: 400,
      headers: { "Content-Type": "application/json" },
    }),
    accepted(),
  ]);
  await assert.rejects(() => createChatGenerationRun(input));
  assert.equal(calls(), 1);
});
