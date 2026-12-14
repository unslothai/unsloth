// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { skillLoadCardEvent } from "../src/features/chat/api/skill-load-event.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

let nextResponse: (url: string, init?: { signal?: AbortSignal }) => Response | Promise<Response> =
  () => new Response(null, { status: 500 });
const fetched: {
  url: string;
  method?: string;
  headers: Record<string, string>;
  options?: { retryNetworkErrors?: boolean };
}[] = [];

const { streamChatCompletions, StreamInterruptedError: Interrupted } =
  loadWithStubs<{
    streamChatCompletions: (
      payload: unknown,
      signal: AbortSignal,
      loadedContextLength?: number | null,
      kvCacheHint?: boolean,
      options?: { resumable?: { id: string; stop: () => void } },
    ) => AsyncGenerator<unknown>;
    StreamInterruptedError: new () => Error;
  }>(new URL("../src/features/chat/api/chat-api.ts", import.meta.url), {
    "./skill-load-event": { skillLoadCardEvent },
    "./thread-read-cache.ts": loadWithStubs(
      new URL("../src/features/chat/api/thread-read-cache.ts", import.meta.url),
      {},
    ),
    "@/features/auth": {
      authFetch: async (
        url: string,
        init?: { headers?: Record<string, string>; signal?: AbortSignal; method?: string },
        options?: { retryNetworkErrors?: boolean },
      ) => {
        fetched.push({ url, method: init?.method, headers: init?.headers ?? {}, options });
        return nextResponse(url, init);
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
    { resumable: resumable() },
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
  assert.equal(post.headers["X-Unsloth-Resumable-Stream"], STREAM_ID);
  assert.equal(
    resume.url,
    `/v1/chat/completions/resume/${STREAM_ID}?offset=${new TextEncoder().encode(FIRST).byteLength}`,
  );
  // A quick tunnel holds a streamed GET until it closes.
  assert.equal(resume.method, "POST");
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

test("an empty resumed EOF retries until the server says the reply ended", async () => {
  let resumes = 0;
  nextResponse = (url) => {
    if (!url.includes("/resume/")) return sse(FIRST);
    resumes += 1;
    return resumes === 1 ? sse("") : new Response(null, { status: 404 });
  };
  await assert.rejects(drainResumable(), Interrupted);
  assert.equal(resumes, 2);
});

test("a stream that is not resumable sends no stream id", async () => {
  fetched.length = 0;
  nextResponse = () => sse(FIRST + REST);
  await drain(new AbortController().signal);
  assert.equal(fetched[0].headers["X-Unsloth-Resumable-Stream"], undefined);
});

const deletes: string[] = [];
const STREAM_ID = "0123456789abcdef0123456789abcdef";
const resumable = () => ({ id: STREAM_ID, stop: () => void deletes.push(STREAM_ID) });

function stallingStream(): ReadableStream<Uint8Array> {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(FIRST));
    },
  });
}

async function readOneThenAbort(isResumable: boolean, reason?: unknown) {
  fetched.length = 0;
  deletes.length = 0;
  nextResponse = () => new Response(stallingStream(), { status: 200 });
  const stop = new AbortController();
  const stream = streamChatCompletions(
    { model: "m", messages: [], stream: true } as never,
    stop.signal,
    null,
    false,
    isResumable ? { resumable: resumable() } : undefined,
  );
  await stream.next();
  stop.abort(reason);
  await stream.return(undefined);
  return fetched[0]?.headers["X-Unsloth-Resumable-Stream"];
}

test("Stop ends the server's generation for a resumable stream", async () => {
  assert.equal(await readOneThenAbort(true), STREAM_ID);
  assert.deepEqual(deletes, [STREAM_ID]);
});

test("a reader that gives up also ends the server's generation", async () => {
  fetched.length = 0;
  deletes.length = 0;
  nextResponse = () => new Response(stallingStream(), { status: 200 });
  const stream = streamChatCompletions(
    { model: "m", messages: [], stream: true } as never,
    new AbortController().signal,
    null,
    false,
    { resumable: resumable() },
  );
  await stream.next();
  await stream.return(undefined);
  assert.equal(deletes.length, 1);
});

test("an unmount that detaches, or a non-resumable stream, sends no stop", async () => {
  await readOneThenAbort(true, { detach: true });
  assert.deepEqual(deletes, []);
  await readOneThenAbort(false);
  assert.deepEqual(deletes, []);
});

test("a request whose response never arrived reattaches from the start", async () => {
  nextResponse = (url) => {
    if (url.includes("/resume/")) return sse(FIRST + REST);
    throw new TypeError("Load failed");
  };
  assert.equal(await drainResumable(), "Hello");
  assert.equal(fetched[1].url, `/v1/chat/completions/resume/${STREAM_ID}?offset=0`);
});

test("a resumable POST is never resent; a marked transport failure reattaches instead", async () => {
  nextResponse = (url) => {
    if (url.includes("/resume/")) return sse(FIRST + REST);
    throw Object.assign(new Error("The backend is not answering."), { unslothTransportFailure: true });
  };
  assert.equal(await drainResumable(), "Hello");
  assert.equal(fetched[0].options?.retryNetworkErrors, false);
  assert.equal(fetched[1].url, `/v1/chat/completions/resume/${STREAM_ID}?offset=0`);
});

test("resumed readers that keep failing back off instead of spinning", async () => {
  nextResponse = (url) =>
    url.includes("/resume/")
      ? new Response(droppingStream(new TypeError("Load failed")).pipeThrough(new TransformStream({
          transform() {
            throw new TypeError("Load failed");
          },
        })), { status: 200 })
      : new Response(droppingStream(new TypeError("Load failed")), { status: 200 });
  fetched.length = 0;
  const stop = new AbortController();
  const run = (async () => {
    for await (const _ of streamChatCompletions(
      { model: "m", messages: [], stream: true } as never,
      stop.signal,
      null,
      false,
      { resumable: resumable() },
    )) {
      // drain
    }
  })().catch(() => {});
  await new Promise((resolve) => setTimeout(resolve, 1200));
  stop.abort();
  await run;
  // 0 ms, then 500 ms, then 1000 ms of backoff: no more than three reattaches in 1.2 s.
  const resumes = fetched.filter((f) => f.url.includes("/resume/")).length;
  assert.ok(resumes >= 2 && resumes <= 3, `resumes=${resumes}`);
});

test("giving up on recovery still ends the server's generation", async (t) => {
  deletes.length = 0;
  nextResponse = (url) =>
    url.includes("/resume/") ? new Response(null, { status: 404 }) : sse(FIRST);
  await assert.rejects(drainResumable(), Interrupted);
  assert.deepEqual(deletes, [STREAM_ID]);

  deletes.length = 0;
  nextResponse = (url) => {
    if (url.includes("/resume/")) return new Response(null, { status: 404 });
    throw new TypeError("Load failed");
  };
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  await assert.rejects(withClock(t, drainResumable()));
  assert.deepEqual(deletes, [STREAM_ID]);
});

test("a lost POST still queued behind a model load is waited for, not given up", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  let resumes = 0;
  nextResponse = (url) => {
    if (!url.includes("/resume/")) throw new TypeError("Load failed");
    resumes += 1;
    return resumes < 3 ? new Response(null, { status: 404 }) : sse(FIRST + REST);
  };
  deletes.length = 0;
  assert.equal(await withClock(t, drainResumable()), "Hello");
  assert.equal(resumes, 3);
  assert.deepEqual(deletes, []);
});

test("a reattach request that stalls is abandoned at the recovery deadline", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  nextResponse = (url, init) => {
    if (!url.includes("/resume/")) throw new TypeError("Load failed");
    // Never answers, like a request stuck before its headers; only an abort ends it.
    return new Promise((_, reject) =>
      init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError"))),
    );
  };
  deletes.length = 0;
  await assert.rejects(withClock(t, drainResumable()));
  assert.deepEqual(deletes, [STREAM_ID]);
});

test("a cut after a tool round's finish_reason still reattaches for the rest of the turn", async () => {
  const toolRound = 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n';
  nextResponse = (url) => (url.includes("/resume/") ? sse(REST) : sse(FIRST + toolRound));
  deletes.length = 0;
  assert.equal(await drainResumable(), "Hello");
  assert.deepEqual(deletes, []);
});

test("a reattach the server can no longer replay fails the turn and stops it, even after a tool round", async () => {
  const toolRound = 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n';
  const evicted =
    '\n\ndata: {"error": {"message": "This reply got too far ahead of the connection to resume. Please retry."}}\n\n';
  nextResponse = (url) => (url.includes("/resume/") ? sse(evicted) : sse(FIRST + toolRound));
  deletes.length = 0;
  await assert.rejects(drainResumable(), /too far ahead/);
  assert.deepEqual(deletes, [STREAM_ID]);
});

test("a tool round cut while recovery never hears back fails the turn and stops it", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  const toolRound = 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n';
  nextResponse = (url) => {
    if (url.includes("/resume/")) throw new TypeError("Load failed");
    return sse(FIRST + toolRound);
  };
  deletes.length = 0;
  await assert.rejects(withClock(t, drainResumable()), Interrupted);
  assert.deepEqual(deletes, [STREAM_ID]);
});

test("a tool round whose stream expired before the reattach reads as interrupted, not finished", async () => {
  const toolRound = 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n';
  nextResponse = (url) =>
    url.includes("/resume/") ? new Response(null, { status: 404 }) : sse(FIRST + toolRound);
  deletes.length = 0;
  await assert.rejects(drainResumable(), Interrupted);
  assert.deepEqual(deletes, [STREAM_ID]);
});

test("a reply that ends on finish_reason without [DONE] completes once the server has nothing more", async () => {
  const last = 'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n';
  nextResponse = (url) =>
    url.includes("/resume/") ? new Response(null, { status: 204 }) : sse(FIRST + last);
  deletes.length = 0;
  assert.equal(await drainResumable(), "Hello");
  assert.deepEqual(deletes, []);
});

test("a reattach stuck refreshing its token still gives up at the recovery deadline", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  nextResponse = (url) => {
    if (!url.includes("/resume/")) throw new TypeError("Load failed");
    // A refresh inside authFetch that never settles and does not see the abort.
    return new Promise<Response>(() => {});
  };
  deletes.length = 0;
  await assert.rejects(withClock(t, drainResumable()));
  assert.deepEqual(deletes, [STREAM_ID]);
});

/** Advances mocked timers until `run` settles, so retry windows do not take real minutes. */
async function withClock<T>(t: { mock: { timers: { tick: (ms: number) => void } } }, run: Promise<T>) {
  let settled = false;
  run.then(
    () => (settled = true),
    () => (settled = true),
  );
  for (let i = 0; i < 1_000 && !settled; i++) {
    await new Promise((resolve) => setImmediate(resolve));
    t.mock.timers.tick(5_000);
  }
  assert.ok(settled, "still waiting long after the recovery window");
  return run;
}
