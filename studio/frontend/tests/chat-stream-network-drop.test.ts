// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

let nextResponse: (url: string, init?: { signal?: AbortSignal }) => Response | Promise<Response> =
  () => new Response(null, { status: 500 });
const fetched: {
  url: string;
  method?: string;
  headers: Record<string, string>;
  options?: { retryNetworkErrors?: boolean };
}[] = [];

type ChatApi = typeof import("../src/features/chat/api/chat-api.ts");

const {
  completeChat,
  getApiMonitor,
  getApiMonitorEntry,
  endingAtTokenLimit,
  streamChatCompletions,
  StreamInterruptedError: Interrupted,
} = loadWithStubs<ChatApi>(new URL("../src/features/chat/api/chat-api.ts", import.meta.url), {
    "./chat-generation-api": { normalizeChatGenerationChunkPayload: (frame: unknown) => frame },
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
  nextResponse = () => new Response(droppingStream(new TypeError("Load failed")), { status: 200 });
  await assert.rejects(drain(new AbortController().signal), Interrupted);
});

test("other stream errors and a Stop keep their own error", async () => {
  nextResponse = () => new Response(droppingStream(new RangeError("decoder")), { status: 200 });
  await assert.rejects(drain(new AbortController().signal), RangeError);
  const stop = new AbortController();
  stop.abort();
  nextResponse = () => new Response(droppingStream(new TypeError("aborted")), { status: 200 });
  await assert.rejects(drain(stop.signal), (error: unknown) => !(error instanceof Interrupted));
});

const sse = (text: string) => new Response(new TextEncoder().encode(text), { status: 200 });
const gone = () => new Response(null, { status: 404 });
const deletes: string[] = [];
const STREAM_ID = "0123456789abcdef0123456789abcdef";
const resumable = () => ({ id: STREAM_ID, stop: () => void deletes.push(STREAM_ID) });
const FIRST = 'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n';
const TOOL_ROUND = 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n';
const REST =
  'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n' +
  'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n';

test("a draft reuses the selected local model without asking for stream events", async () => {
  const payload = { model: "/cache/snapshots/abc:Q8_0", messages: [] };
  const signal = new AbortController().signal;
  for (const routing of [{}, { provider_id: "id" }, { provider_type: "custom" }, { external_model: "m" }]) {
    const expected = Object.keys(routing).length === 0 ? "1" : undefined;
    fetched.length = 0;
    nextResponse = () => sse("data: [DONE]\n\n");
    await streamChatCompletions({ ...payload, ...routing, stream: true }, signal).next();
    nextResponse = () => Response.json({ choices: [{ message: { content: "draft" } }] });
    assert.equal(await completeChat({ ...payload, ...routing }, { failure: "failed" }), "draft");
    const [stream, draft] = fetched;
    assert.equal(stream.headers["X-Unsloth-Chat-Model"], expected);
    assert.equal(stream.headers["X-Unsloth-Events"], "1");
    assert.equal(draft.headers["X-Unsloth-Chat-Model"], expected);
    assert.equal(draft.headers["X-Unsloth-Events"], undefined);
    assert.equal(draft.headers["X-Unsloth-Require-Text"], "1");
  }
});

test("a model selected outside Chat opts out even when requesting stream events", async () => {
  fetched.length = 0;
  nextResponse = () => sse("data: [DONE]\n\n");
  await streamChatCompletions(
    { model: "translator", messages: [], stream: true },
    new AbortController().signal,
    undefined,
    false,
    { useChatModel: false },
  ).next();
  assert.equal(fetched[0].headers["X-Unsloth-Chat-Model"], "0");
  assert.equal(fetched[0].headers["X-Unsloth-Events"], "1");
});

async function drainResumable() {
  fetched.length = 0;
  deletes.length = 0;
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

async function withClock<T>(t: { mock: { timers: { tick: (ms: number) => void } } }, run: Promise<T>) {
  let settled = false;
  run.then(() => (settled = true), () => (settled = true));
  for (let i = 0; i < 1_000 && !settled; i++) {
    await new Promise((resolve) => setImmediate(resolve));
    t.mock.timers.tick(5_000);
  }
  assert.ok(settled, "still waiting long after the recovery window");
  return run;
}

test("a dropped stream reattaches from its byte offset and keeps the whole reply", async () => {
  nextResponse = (url) =>
    url.includes("/resume/") ? sse(REST) : new Response(droppingStream(new TypeError("x")), { status: 200 });
  assert.equal(await drainResumable(), "Hello");
  const [post, resume] = fetched;
  assert.equal(post.headers["X-Unsloth-Resumable-Stream"], STREAM_ID);
  assert.equal(post.headers["X-Unsloth-Chat-Model"], "1");
  assert.equal(resume.headers["X-Unsloth-Chat-Model"], undefined);
  assert.equal(post.options?.retryNetworkErrors, false);
  assert.equal(resume.method, "POST");
  assert.equal(resume.url, `/v1/chat/completions/resume/${STREAM_ID}?offset=${FIRST.length}`);
  assert.deepEqual(deletes, []);
});

test("a clean close mid-reply, even after a tool round, reattaches", async () => {
  nextResponse = (url) => (url.includes("/resume/") ? sse(REST) : sse(FIRST + TOOL_ROUND));
  assert.equal(await drainResumable(), "Hello");
});

test("a reply the server no longer has reads as interrupted and is stopped", async () => {
  nextResponse = (url) => (url.includes("/resume/") ? gone() : sse(FIRST + TOOL_ROUND));
  await assert.rejects(drainResumable(), Interrupted);
  assert.deepEqual(deletes, [STREAM_ID]);
});

test("a reply ending on finish_reason without [DONE] completes once the server says it was read", async () => {
  const last = 'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n';
  nextResponse = (url) =>
    url.includes("/resume/") ? new Response(null, { status: 204 }) : sse(FIRST + last);
  assert.equal(await drainResumable(), "Hello");
  assert.deepEqual(deletes, []);
});

test("a lost POST reattaches from 0, waiting while it is still queued", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  let resumes = 0;
  nextResponse = (url) => {
    if (!url.includes("/resume/")) throw Object.assign(new Error("down"), { unslothTransportFailure: true });
    resumes += 1;
    return resumes < 3 ? gone() : sse(FIRST + REST);
  };
  assert.equal(await withClock(t, drainResumable()), "Hello");
  assert.equal(fetched[1].url, `/v1/chat/completions/resume/${STREAM_ID}?offset=0`);
  assert.deepEqual(deletes, []);
});

test("recovery that never hears back gives up, fails the turn and stops it", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  nextResponse = (url) => {
    if (url.includes("/resume/")) throw new TypeError("offline");
    return sse(FIRST + TOOL_ROUND);
  };
  await assert.rejects(withClock(t, drainResumable()), Interrupted);
  assert.deepEqual(deletes, [STREAM_ID]);
});

test("a proxy closing every reattach before any byte still gives up and stops the reply", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  nextResponse = (url) => (url.includes("/resume/") ? sse("") : sse(FIRST + TOOL_ROUND));
  await assert.rejects(withClock(t, drainResumable()), Interrupted);
  assert.deepEqual(deletes, [STREAM_ID]);
});

function stallingStream(): ReadableStream<Uint8Array> {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(FIRST));
    },
  });
}

async function readOneThenStop(options: { resumable?: boolean; reason?: unknown; abort?: boolean }) {
  fetched.length = 0;
  deletes.length = 0;
  nextResponse = () => new Response(stallingStream(), { status: 200 });
  const stop = new AbortController();
  const stream = streamChatCompletions(
    { model: "m", messages: [], stream: true } as never,
    stop.signal,
    null,
    false,
    options.resumable ? { resumable: resumable() } : undefined,
  );
  await stream.next();
  if (options.abort !== false) stop.abort(options.reason);
  await stream.return(undefined);
  return fetched[0]?.headers["X-Unsloth-Resumable-Stream"];
}

test("Stop, or a reader giving up, ends the server's generation", async () => {
  assert.equal(await readOneThenStop({ resumable: true }), STREAM_ID);
  assert.deepEqual(deletes, [STREAM_ID]);
  await readOneThenStop({ resumable: true, abort: false });
  assert.deepEqual(deletes, [STREAM_ID]);
});

test("an unmount that detaches, or a non-resumable stream, sends no stream id or stop", async () => {
  await readOneThenStop({ resumable: true, reason: { detach: true } });
  assert.deepEqual(deletes, []);
  assert.equal(await readOneThenStop({}), undefined);
  assert.deepEqual(deletes, []);
});

for (const [name, error, status, retryAfter] of [
  ["an HTTP 429", { message: "Slow down", code: "429", retry_after: "7" }, 429, "7"],
  ["an overloaded provider", { message: "Overloaded", code: "529" }, 529, undefined],
  // As the backend sends them: `code` stays 502, which the chat tool loop retries.
  [
    "OpenAI's limit in an open stream",
    { message: "Try again in 1.2s. (rate_limit_exceeded)", type: "provider_error", code: "502" },
    429,
    undefined,
  ],
  [
    "ChatGPT's limit",
    { message: "Unavailable.", type: "rate_limit_error", metadata: { retry_after: "7" } },
    429,
    "7",
  ],
  [
    "ChatGPT's limit in an open stream",
    { message: "ChatGPT Codex generation failed (rate_limit_exceeded).", type: "upstream_error" },
    429,
    undefined,
  ],
  [
    "ChatGPT's used-up plan",
    { message: "Unavailable.", type: "rate_limit_error", metadata: { terminal: true } },
    undefined,
    undefined,
  ],
  [
    "a used-up balance",
    { message: "Check your billing. (insufficient_quota)", code: "429" },
    undefined,
    undefined,
  ],
  ["any other failure", { message: "Bad gateway", code: "502" }, 502, undefined],
] as const) {
  test(`${name} keeps its message, status and Retry-After`, async () => {
    nextResponse = () => new Response(`data: ${JSON.stringify({ error })}\n\n`);
    const read = streamChatCompletions(
      { model: "m", messages: [], stream: true } as never,
      new AbortController().signal,
    ).next();
    await assert.rejects(read, (thrown: unknown) => {
      assert.ok(thrown instanceof Error);
      assert.equal(String(thrown), `Error: ${error.message}`);
      const { providerStatus, retryAfter: wait } = thrown as {
        providerStatus?: unknown;
        retryAfter?: unknown;
      };
      assert.equal(providerStatus, status);
      assert.equal(wait, retryAfter);
      return true;
    });
  });
}

test("a broken monitor poll rejects before the overlay merges it, then polling recovers", async () => {
  const valid = { status: "ready", active_requests: 0, entries: [{ id: "a", endpoint: "/v1/chat" }] };
  nextResponse = () => Response.json(valid);
  assert.deepEqual(await getApiMonitor(), valid);

  for (const body of ["", "null", '{"entries":[', "{}", '{"entries":null}', '{"entries":[null]}']) {
    nextResponse = () => new Response(body);
    await assert.rejects(getApiMonitor(), /Invalid API monitor response/);
  }

  const empty = { ...valid, entries: [] };
  nextResponse = () => Response.json(empty);
  assert.deepEqual(await getApiMonitor(), empty);
});

test("entries the server calls unchanged come from the last answer", async () => {
  const entries = [{ id: "a", endpoint: "/v1/chat" }];
  const rest = { status: "ready", active_requests: 0 };
  nextResponse = () =>
    Response.json({ ...rest, entries, entries_token: "t1", entries_unchanged: false });
  assert.deepEqual(await getApiMonitor(), { ...rest, entries });

  nextResponse = () =>
    Response.json({ ...rest, status: "idle", entries: [], entries_token: "t1", entries_unchanged: true });
  const second = await getApiMonitor(60, 5);
  assert.deepEqual(second, { ...rest, status: "idle", entries });
  assert.equal(fetched.at(-1)?.url, "/api/inference/monitor?window_seconds=60&since=5&known=t1");

  // Two at once: each answer is completed with the entries its own question named.
  const answers: ((body: object) => void)[] = [];
  nextResponse = () =>
    new Promise((resolve) => answers.push((body) => resolve(Response.json(body))));
  const early = getApiMonitor();
  const late = getApiMonitor();
  const other = [{ id: "b", endpoint: "/v1/chat" }];
  answers[1]({ ...rest, entries: other, entries_token: "t2", entries_unchanged: false });
  assert.deepEqual((await late).entries, other);
  answers[0]({ ...rest, entries: [], entries_token: "t1", entries_unchanged: true });
  assert.deepEqual((await early).entries, entries);

  // A server without tokens always sends the list.
  nextResponse = () => Response.json({ ...rest, entries: [] });
  assert.deepEqual((await getApiMonitor()).entries, []);
});

test("a broken monitor detail read rejects before the page caches it", async () => {
  for (const body of ["", "null", '{"id":"a","prom', "{}"]) {
    nextResponse = () => new Response(body);
    await assert.rejects(getApiMonitorEntry("a"), /Invalid API monitor entry/);
  }

  const valid = { id: "a", endpoint: "/v1/chat", prompt: "hi" };
  nextResponse = () => Response.json(valid);
  assert.deepEqual(await getApiMonitorEntry("a"), valid);
});

test("a refusal at the token limit ends a chat reply with a notice, any other 429 with an error", async () => {
  const read = async (response: Response, wrap = endingAtTokenLimit) => {
    nextResponse = () => response;
    const chunks: unknown[] = [];
    for await (const chunk of wrap(
      streamChatCompletions(
        {} as Parameters<typeof streamChatCompletions>[0],
        new AbortController().signal,
      ),
    )) {
      chunks.push(chunk);
    }
    return chunks;
  };
  const refusal = (code: string) =>
    JSON.stringify({ error: { message: "Too much", type: "rate_limit_error", code } });
  const before = (code: string, wrap?: typeof endingAtTokenLimit) =>
    read(new Response(refusal(code), { status: 429 }), wrap);
  const during = (code: string, wrap?: typeof endingAtTokenLimit) =>
    read(new Response(`data: ${refusal(code)}\n\ndata: [DONE]\n\n`), wrap);

  for (const refuse of [before, during]) {
    assert.deepEqual(await refuse("token_limit_reached"), [{ token_limit: true }]);
    await assert.rejects(refuse("rate_limit_exceeded"));
    await assert.rejects(refuse("token_limit_reached", (chunks) => chunks as never));
  }
});
