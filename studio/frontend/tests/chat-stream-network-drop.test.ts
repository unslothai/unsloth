// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { skillLoadCardEvent } from "../src/features/chat/api/skill-load-event.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

let nextResponse: (url: string) => Response = () => new Response(null, { status: 500 });
const fetched: { url: string; headers: Record<string, string> }[] = [];

const { streamChatCompletions, StreamInterruptedError: Interrupted } =
  loadWithStubs<{
    streamChatCompletions: (
      payload: unknown,
      signal: AbortSignal,
      loadedContextLength?: number | null,
      kvCacheHint?: boolean,
      options?: { resumable?: boolean },
    ) => AsyncGenerator<unknown>;
    StreamInterruptedError: new () => Error;
  }>(new URL("../src/features/chat/api/chat-api.ts", import.meta.url), {
    "./skill-load-event": { skillLoadCardEvent },
    "./thread-read-cache.ts": loadWithStubs(
      new URL("../src/features/chat/api/thread-read-cache.ts", import.meta.url),
      {},
    ),
    "@/features/auth": {
      authFetch: async (url: string, init?: { headers?: Record<string, string> }) => {
        fetched.push({ url, headers: init?.headers ?? {} });
        return nextResponse(url);
      },
    },
    "@/lib/format-fastapi-error": { formatApiErrorBody: () => null },
    "@/lib/sse-framing": loadWithStubs(new URL("../src/lib/sse-framing.ts", import.meta.url), {}),
    "../types": {},
    "../types/api": {},
    "../utils/chat-history-revision": {
      notifyChatHistoryUpdated: () => {},
      isCoalescedHistoryEvent: () => false,
    },
    "../utils/openapi-support": { readAdvertisedPatchGuards: () => null },
    "../utils/load-warning-toast": { showLoadWarning: () => {} },
    "../lib/load-request": {},
    "./generation-length.ts": {
      lengthStopCause: () => "unknown",
      windowEvidenceCount: () => null,
    },
    "./gguf-variants-request": {},
    "./padded-response": { assertCompletedPaddedBody: () => {} },
    "../utils/chat-edited-sampling-keys": { copyChatEditedSamplingKeys: () => {} },
    "@/features/hf-auth": { prepareHfTokenForUse: async () => undefined },
    "@/features/igpu-carveout": {
      dismissCarveoutAdviceForModel: () => {},
      showCarveoutAdvice: () => {},
    },
    "@/features/hub/lib/abort-signals": {
      disposableTimeoutSignal: () => ({
        signal: new AbortController().signal,
        dispose: () => {},
      }),
    },
    "@/features/hub/lib/hub-token-header": { hubTokenHeader: () => ({}) },
    "@/features/hub/lib/network": { isHuggingFaceOffline: () => false },
    "@/features/native-intents/api": {
      consumeNativePathToken: () => undefined,
    },
    "@/features/settings/low-disk-check": {
      checkDiskSpace: () => Promise.resolve(),
    },
    "@/lib/model-lifecycle-events": {},
  });

function droppingStream(error: unknown): ReadableStream<Uint8Array> {
  let sent = false;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (!sent) {
        sent = true;
        controller.enqueue(
          new TextEncoder().encode(
            'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
          ),
        );
        return;
      }
      controller.error(error);
    },
  });
}

async function drain(signal: AbortSignal) {
  const chunks: unknown[] = [];
  for await (const chunk of streamChatCompletions(
    { model: "m", messages: [], stream: true } as never,
    signal,
  )) {
    chunks.push(chunk);
  }
  return chunks;
}

test("a socket dropped mid-stream reads as an interruption, not a failed generation", async () => {
  nextResponse = () =>
    new Response(droppingStream(new TypeError("Load failed")), {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    });
  await assert.rejects(drain(new AbortController().signal), Interrupted);
});

test("other stream errors and a Stop keep their own error", async () => {
  nextResponse = () =>
    new Response(droppingStream(new RangeError("decoder")), {
      status: 200,
    });
  await assert.rejects(drain(new AbortController().signal), RangeError);

  const stop = new AbortController();
  stop.abort();
  nextResponse = () =>
    new Response(droppingStream(new TypeError("aborted")), {
      status: 200,
    });
  await assert.rejects(
    drain(stop.signal),
    (error: unknown) => !(error instanceof Interrupted),
  );
});

const sse = (text: string) =>
  new Response(new TextEncoder().encode(text), {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });

async function drainResumable() {
  fetched.length = 0;
  const content: string[] = [];
  for await (const chunk of streamChatCompletions(
    { model: "m", messages: [], stream: true } as never,
    new AbortController().signal,
    null,
    false,
    { resumable: true },
  )) {
    const delta = (chunk as { choices?: { delta?: { content?: string } }[] }).choices?.[0]?.delta;
    if (delta?.content) content.push(delta.content);
  }
  return content.join("");
}

const FIRST = 'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n';
const REST =
  'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n' +
  'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n';

test("a resumable stream reattaches after a drop and keeps the whole reply", async () => {
  nextResponse = (url) =>
    url.includes("/resume/")
      ? sse(REST)
      : new Response(droppingStream(new TypeError("Load failed")), { status: 200 });
  assert.equal(await drainResumable(), "Hello");
  const [post, resume] = fetched;
  const streamId = post.headers["X-Unsloth-Resumable-Stream"];
  assert.match(streamId, /^[0-9a-f]{32}$/);
  assert.equal(
    resume.url,
    `/v1/chat/completions/resume/${streamId}?offset=${new TextEncoder().encode(FIRST).byteLength}`,
  );
});

test("a proxy closing the stream cleanly also reattaches", async () => {
  nextResponse = (url) => (url.includes("/resume/") ? sse(REST) : sse(FIRST));
  assert.equal(await drainResumable(), "Hello");
});

test("a stream the server no longer has still reads as an interruption", async () => {
  nextResponse = (url) =>
    url.includes("/resume/")
      ? new Response(null, { status: 404 })
      : new Response(droppingStream(new TypeError("Load failed")), { status: 200 });
  await assert.rejects(drainResumable(), Interrupted);
});

test("a reattach that brings nothing new does not loop", async () => {
  nextResponse = (url) => (url.includes("/resume/") ? sse("") : sse(FIRST));
  await assert.rejects(drainResumable(), Interrupted);
  assert.equal(fetched.filter((f) => f.url.includes("/resume/")).length, 1);
});

test("a stream that is not resumable sends no stream id", async () => {
  fetched.length = 0;
  nextResponse = () => sse(FIRST + REST);
  await drain(new AbortController().signal);
  assert.equal(fetched[0].headers["X-Unsloth-Resumable-Stream"], undefined);
});
