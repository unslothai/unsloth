// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";
import { skillLoadCardEvent } from "../src/features/chat/api/skill-load-event.ts";

type Module = {
  saveChatMessage: (
    message: Record<string, unknown>,
    options?: { allowGenerationEdit?: boolean; coalesce?: boolean },
  ) => Promise<unknown>;
  ChatMessageProtectedError: new (
    threadId: string,
    messageId: string,
    detail?: string,
  ) => Error & { threadId: string; messageId: string };
};

function jsonResponse(status: number, body: unknown, kind: string | null = "protected") {
  let reads = 0;
  return {
    status,
    ok: status >= 200 && status < 300,
    headers: { get: (name: string) => (name === "X-Unsloth-Conflict-Kind" ? kind : null) },
    get bodyReads() {
      return reads;
    },
    async json() {
      reads += 1;
      if (reads > 1) {
        throw new TypeError("Body has already been consumed.");
      }
      if (body === undefined) throw new SyntaxError("Unexpected end of JSON input");
      return body;
    },
  };
}

function harness(response: ReturnType<typeof jsonResponse>) {
  const requests: { url: string; init?: RequestInit }[] = [];
  const module = loadWithStubs<Module>(
    new URL("../src/features/chat/api/chat-api.ts", import.meta.url),
    {
      "./skill-load-event": { skillLoadCardEvent },
      "./thread-read-cache.ts": loadWithStubs(
        new URL("../src/features/chat/api/thread-read-cache.ts", import.meta.url),
        {},
      ),
      "@/lib/sse-framing": loadWithStubs(new URL("../src/lib/sse-framing.ts", import.meta.url), {}),
      "@/features/auth": {
        authFetch: async (url: string, init?: RequestInit) => {
          requests.push({ url, init });
          return response;
        },
      },
      "@/lib/format-fastapi-error": {
        formatApiErrorBody: (body: unknown) =>
          (body as { detail?: string } | null)?.detail ?? null,
      },
      "../types": {},
      "../types/api": {},
      "../utils/chat-history-revision": {
        notifyChatHistoryUpdated: () => {},
        isCoalescedHistoryEvent: () => false,
      },
      "../utils/openapi-support": { readAdvertisedPatchGuards: () => null },
      "../utils/load-warning-toast": { showLoadWarning: () => {} },
      "../lib/load-request": {},
      "./generation-length.ts": {},
      "./gguf-variants-request": {},
      "./message-delta-cache": {},
      "./padded-response": { assertCompletedPaddedBody: () => {} },
      "../utils/chat-edited-sampling-keys": { copyChatEditedSamplingKeys: () => {} },
      "@/features/hf-auth": { prepareHfTokenForUse: async () => undefined },
      "@/features/igpu-carveout": {
        dismissCarveoutAdviceForModel: () => {},
        showCarveoutAdvice: () => {},
      },
      "@/features/hub/lib/abort-signals": {
        disposableTimeoutSignal: () => ({ signal: new AbortController().signal, dispose: () => {} }),
      },
      "@/features/hub/lib/hub-token-header": { hubTokenHeader: () => ({}) },
      "@/features/hub/lib/network": { isHuggingFaceOffline: () => false },
      "@/features/native-intents/api": { consumeNativePathToken: () => undefined },
      "@/features/settings/low-disk-check": { checkDiskSpace: () => Promise.resolve() },
      "@/lib/model-lifecycle-events": {},
    },
  );
  return { module, requests };
}

const message = { id: "m1", threadId: "t1", role: "assistant", content: [], createdAt: 1 };

test("a 409 becomes the typed error, carrying the server's wording", async () => {
  const response = jsonResponse(409, {
    detail: "server-managed generation messages cannot be edited",
  });
  const { module } = harness(response);

  const error = await module
    .saveChatMessage(message)
    .then(() => null)
    .catch((e) => e);

  assert.ok(
    error instanceof module.ChatMessageProtectedError,
    "callers branch on the type, so instanceof must hold",
  );
  assert.equal(
    error.message,
    "server-managed generation messages cannot be edited",
    "a manual edit surfaces this to the user; it must not be replaced",
  );
  assert.equal(error.threadId, "t1");
  assert.equal(error.messageId, "m1");
});

test("the body is read exactly once", async () => {
  const response = jsonResponse(409, { detail: "nope" });
  const { module } = harness(response);
  await module.saveChatMessage(message).catch(() => {});
  assert.equal(response.bodyReads, 1);
});

test("a 409 with no usable body still produces a sensible message", async () => {
  const { module } = harness(jsonResponse(409, null));
  const error = await module.saveChatMessage(message).catch((e) => e);
  assert.ok(error instanceof module.ChatMessageProtectedError);
  assert.match(error.message, /server-managed/);
});

test("a 409 whose body is not JSON at all does not throw a parse error", async () => {
  const { module } = harness(jsonResponse(409, undefined));
  const error = await module.saveChatMessage(message).catch((e) => e);
  assert.ok(
    error instanceof module.ChatMessageProtectedError,
    "the conflict must survive an unparseable body",
  );
});

test("a thread-id collision is not treated as protection", async () => {
  const { module } = harness(
    jsonResponse(409, { detail: "Message id already belongs to another thread: m1" }, "thread-collision"),
  );
  const error = await module.saveChatMessage(message).catch((e) => e);

  assert.ok(error instanceof Error);
  assert.ok(
    !(error instanceof module.ChatMessageProtectedError),
    "the caller must see this one and handle it",
  );
});

test("a backend too old to send the header falls back to the plain error", async () => {
  const { module } = harness(jsonResponse(409, { detail: "conflict" }, null));
  const error = await module.saveChatMessage(message).catch((e) => e);

  assert.ok(error instanceof Error);
  assert.ok(!(error instanceof module.ChatMessageProtectedError));
});

test("other failures are untouched", async () => {
  const { module } = harness(jsonResponse(500, { detail: "boom" }));
  const error = await module.saveChatMessage(message).catch((e) => e);
  assert.ok(error instanceof Error);
  assert.ok(
    !(error instanceof module.ChatMessageProtectedError),
    "only 409 means the server owns the message",
  );
  assert.match(error.message, /boom/);
});

test("a success is returned unchanged", async () => {
  const saved = { ...message, content: [{ type: "text", text: "hi" }] };
  const { module, requests } = harness(jsonResponse(200, saved));
  assert.deepEqual(await module.saveChatMessage(message), saved);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].init?.method, "PUT");
});

test("the manual-edit query parameter is still sent", async () => {
  const { module, requests } = harness(jsonResponse(200, message));
  await module.saveChatMessage(message, { allowGenerationEdit: true });
  assert.match(requests[0].url, /allowGenerationEdit=true/);
});

test("the save is bounded, so a wedged request cannot stall the autosave chain", async () => {
  const { module, requests } = harness(jsonResponse(200, message));
  await module.saveChatMessage(message);
  assert.ok(requests[0].init?.signal instanceof AbortSignal);
});
