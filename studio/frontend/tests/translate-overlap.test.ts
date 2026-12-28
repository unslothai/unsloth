// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import * as detect from "../src/features/translate/detect-language.ts";
import * as names from "../src/features/translate/translate-names.ts";
import * as overlap from "../src/features/translate/translate-overlap.ts";
import type * as Runner from "../src/features/translate/translate-runner.ts";
import * as subtitles from "../src/features/translate/translate-subtitles.ts";
import * as text from "../src/features/translate/translate-text.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const DELAY = 15;
const CLOUD = { providerType: "openai", baseUrl: "https://api.openai.com/v1" };
const LLAMA = {
  providerType: "llama_cpp",
  baseUrl: "http://localhost:9931/v1",
};

type Call = {
  source: string;
  index: number;
  active: number;
  signal: AbortSignal;
};
type Reply = (call: Call) => string | Error | Promise<string | Error>;

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function refusal(status: number, retryAfter?: string): Error {
  return Object.assign(new Error(`refused ${status}`), {
    providerStatus: status,
    retryAfter,
  });
}

function setup(
  reply: Reply = ({ source }) => translated(source),
  provider: typeof CLOUD | null = CLOUD,
) {
  const calls: Call[] = [];
  const stats = { active: 0, most: 0 };
  const stream = async function* (
    request: { messages: { content: string }[] },
    signal: AbortSignal,
  ) {
    signal.throwIfAborted();
    stats.active += 1;
    stats.most = Math.max(stats.most, stats.active);
    const call = {
      source: request.messages[0].content,
      index: calls.length,
      active: stats.active,
      signal,
    };
    calls.push(call);
    try {
      const answer = await reply(call);
      if (answer instanceof Error) throw answer;
      await sleep(DELAY);
      signal.throwIfAborted();
      yield { choices: [{ delta: { content: answer.slice(0, 4) } }] };
      await sleep(1);
      signal.throwIfAborted();
      yield {
        choices: [
          { delta: { content: answer.slice(4) }, finish_reason: "stop" },
        ],
      };
    } finally {
      stats.active -= 1;
    }
  };
  const runner = loadWithStubs<typeof Runner>(
    new URL("../src/features/translate/translate-runner.ts", import.meta.url),
    {
      "@/features/chat/api/chat-api": { streamChatCompletions: stream },
      "@/features/chat/external-providers": {
        isExternalModelId: () => true,
        parseExternalModelId: () => null,
      },
      "@/features/chat/stores/chat-runtime-store": {},
      "@/features/chat/utils/chat-title": {
        buildShortRequest: async (model: string) => ({
          model,
          messages: [],
          stream: true,
        }),
        resolveExternalRouting: () =>
          provider ? { kind: "external", provider } : { kind: "local" },
      },
      "@/features/hf-auth": {},
      "@/features/hub/download-manager/constants": {},
      "@/features/hub/download-manager/download-manager-controller": {},
      "@/features/hub/lib/model-identity": {},
      "@/features/hub/stores/hf-token-store": {},
      "@/lib/navigation-nonce": {},
      "@/lib/translation-models": { isTranslationOnlyRepo: () => false },
      "./detect-language": detect,
      "./models": {
        CUSTOM_TRANSLATE_MODEL: "custom",
        dedicatedTranslateModel: () => null,
        translateModelSampling: () => null,
        translatePromptModel: () => "custom",
        translateMessages: (_id: string, source: string) => [
          { role: "user", content: source },
        ],
      },
      "./quant-on-disk": {},
      "./translate-names": names,
      "./translate-overlap": overlap,
      "./translate-subtitles": subtitles,
      "./translate-text": text,
    },
  );
  let models = 0;
  const run = (
    source: string,
    options: { keepNames?: boolean; signal?: AbortSignal; model?: string } = {},
  ) => {
    const outputs: string[] = [];
    const parts: number[] = [];
    models += 1;
    const done = runner.runTranslation({
      text: source,
      prompt: {
        sourceName: null,
        targetName: "German",
        mode: "automatic",
        tone: "default",
        keepNames: options.keepNames ?? false,
        sourceCode: "en",
      },
      modelId: "custom" as never,
      custom: {
        // Pace is kept per model, so each run gets its own id.
        id: options.model ?? `external::${Math.random()}::${models}`,
        name: "m",
      } as never,
      signal: options.signal ?? new AbortController().signal,
      onPhase: (phase) => {
        if (phase.kind === "translating") parts.push(phase.part);
      },
      onOutput: (output) => outputs.push(output),
    });
    return { done, outputs, parts };
  };
  return { run, calls, stats };
}

const translated = (source: string) =>
  source.replace(/[a-z]+/g, (word) => word.toUpperCase());

const paragraph = (index: number) =>
  `passage ${index} ${"some words to fill it. ".repeat(38)}`.trim();
const longText = (count: number) =>
  Array.from({ length: count }, (_, i) => paragraph(i)).join("\n\n");
const srt = (count: number) =>
  Array.from(
    { length: count },
    (_, i) =>
      `${i + 1}\n00:00:0${i % 10},000 --> 00:00:0${i % 10},900\n<i>line ${i}</i> ${"word ".repeat(20).trim()}`,
  ).join("\n\n");

const range = (count: number) => Array.from({ length: count }, (_, i) => i + 1);

for (const [kind, source] of [
  ["text", longText(9)],
  ["subtitles", srt(80)],
] as const) {
  test(`${kind}: a cloud model gets three parts at once, shown in order`, async () => {
    const one = setup(undefined, null);
    const local = one.run(source);
    const expected = (await local.done).output;
    assert.equal(one.stats.most, 1, "a local model still gets one at a time");

    const many = setup(async (call) => {
      await sleep(call.index % 2 ? DELAY * 2 : 0);
      return translated(call.source);
    });
    const cloud = many.run(source);
    const { output } = await cloud.done;
    assert.equal(output, expected);
    assert.equal(many.stats.most, 3);
    assert.deepEqual(
      many.calls.map((call) => call.source),
      one.calls.map((call) => call.source),
      "the same requests, each once",
    );
    assert.deepEqual(cloud.parts, local.parts);
    assert.deepEqual(cloud.parts, range(many.calls.length));
    assert.ok(cloud.outputs.length > many.calls.length - 1);
    const shown = local.outputs;
    for (const partial of cloud.outputs) assert.ok(shown.includes(partial));
    for (let i = 1; i < cloud.outputs.length; i++)
      assert.ok(cloud.outputs[i].length >= cloud.outputs[i - 1].length);
  });
}

test("the second part waits for the first one's text", async () => {
  const { run, calls, stats } = setup();
  const { done } = run(longText(4));
  await sleep(DELAY / 2);
  assert.equal(calls.length, 1);
  await done;
  assert.equal(calls.length, 4);
  assert.equal(calls[1].active, 2, "but not for its end");
  assert.equal(stats.most, 3);
});

test("kept names and servers that share one context window stay one at a time", async () => {
  const kept = setup();
  await kept.run(longText(5), { keepNames: true }).done;
  assert.equal(kept.stats.most, 1);
  const llama = setup(undefined, LLAMA);
  await llama.run(longText(5)).done;
  assert.equal(llama.stats.most, 1);

  const at = (providerType: string, baseUrl: string) =>
    overlap.translateOverlap({ providerType, baseUrl });
  assert.equal(at("vllm", "http://192.168.1.5:8000/v1"), 3);
  assert.equal(at("sglang", "http://localhost:30000/v1"), 3);
  assert.equal(at("custom", "https://llm.example.com/v1"), 3);
  assert.equal(at("anthropic", ""), 3);
  assert.equal(at("custom", "http://localhost:1234/v1"), 1);
  assert.equal(at("custom", "http://spark:8000/v1"), 1);
  assert.equal(at("custom", "https://10.0.0.2/v1"), 1);
  for (const type of ["ollama", "lemonade", "unsloth_studio", "claude_agent"])
    assert.equal(at(type, "https://studio.example.com/v1"), 1);
});

for (const status of [429, 529]) {
  test(`a ${status} beyond one request at a time does not fail the run`, async () => {
    const { run, calls } = setup((call) =>
      call.active > 1 ? refusal(status) : translated(call.source),
    );
    const source = longText(8);
    const { output } = await run(source).done;
    assert.equal(output, translated(source));
    const refused = calls.filter((call) => call.active > 1).length;
    assert.ok(refused >= 1 && refused <= 2, `${refused} refused`);
    assert.equal(calls.length, 8 + refused);
    assert.deepEqual(
      calls.slice(1 + refused).map((call) => call.source),
      calls
        .slice(1 + refused)
        .map((call) => call.source)
        .sort(),
      "the rest goes in order",
    );
  });
}

test("of two refused parts the earlier one goes again first", async () => {
  const { run, calls } = setup(async (call) => {
    if (call.index !== 1 && call.index !== 2) return translated(call.source);
    if (call.index === 1) await sleep(DELAY / 3);
    return refusal(503);
  });
  const source = longText(5);
  assert.equal((await run(source).done).output, translated(source));
  assert.deepEqual(
    calls.slice(3).map((call) => call.source),
    [1, 2, 3, 4].map(paragraph),
  );
});

test("a rate-limited request waits until one at a time would have sent it", async () => {
  const sent: number[] = [];
  let refusedAt = 0;
  const { run } = setup((call) => {
    sent.push(Date.now());
    if (call.index !== 6) return translated(call.source);
    refusedAt = Date.now();
    return refusal(429);
  });
  const source = longText(8);
  const { output } = await run(source).done;
  assert.equal(output, translated(source));
  assert.ok(sent[7] - sent[0] >= 6 * DELAY, `${sent[7] - sent[0]} ms`);
  assert.ok(sent[7] > refusedAt);
});

for (const [form, retryAfter, least] of [
  ["seconds", () => "0.3", 290],
  // Whole seconds only, so up to one less.
  ["a date", () => new Date(Date.now() + 1500).toUTCString(), 450],
] as const) {
  test(`a request turned away waits for a Retry-After given as ${form}`, async () => {
    const sent: number[] = [];
    const { run } = setup((call) => {
      sent.push(Date.now());
      return call.index === 1 ? refusal(503, retryAfter()) : translated(call.source);
    });
    const { output } = await run(longText(2)).done;
    assert.equal(output, translated(longText(2)));
    assert.ok(sent[2] - sent[1] >= least, `${sent[2] - sent[1]} ms`);
  });
}

test("a refused first request ends the run at once, as before", async () => {
  const { run, calls } = setup(() => refusal(429));
  await assert.rejects(run(longText(6)).done, /refused 429/);
  assert.equal(calls.length, 1);
});

test("a request refused again when alone ends the run with that error", async () => {
  const { run, calls } = setup((call) =>
    call.index === 0 ? translated(call.source) : refusal(429),
  );
  const { done, outputs, parts } = run(longText(6));
  await assert.rejects(done, /refused 429/);
  assert.equal(calls.length, 4);
  assert.equal(outputs.at(-1)?.trimEnd(), translated(paragraph(0)));
  assert.deepEqual(parts, [1, 2]);
});

test("an error shows every part before it, then ends the run", async () => {
  const { run, calls } = setup(async (call) => {
    if (call.source.startsWith("passage 3 ")) return new Error("bad request");
    await sleep(DELAY * 2);
    return translated(call.source);
  });
  const { done, outputs, parts } = run(longText(12));
  await assert.rejects(done, /bad request/);
  assert.equal(outputs.at(-1)?.trimEnd(), translated(longText(3)));
  assert.deepEqual(parts, [1, 2, 3, 4]);
  assert.ok(calls.length <= 6, `${calls.length} requests`);
  const later = calls.filter((call) => /^passage [4-9]/.test(call.source));
  assert.ok(later.every((call) => call.signal.aborted));
  const sent = calls.length;
  await sleep(DELAY * 3);
  assert.equal(calls.length, sent, "and sends nothing more");
});

test("Stop ends what is in flight and sends nothing more", async () => {
  const { run, calls } = setup();
  const stop = new AbortController();
  const { done, parts } = run(longText(12), { signal: stop.signal });
  while (calls.length < 5) await sleep(1);
  stop.abort();
  await assert.rejects(done, { name: "AbortError" });
  assert.ok(calls.at(-1)?.signal.aborted);
  const sent = calls.length;
  assert.ok(
    sent <= (parts.at(-1) ?? 0) + 2,
    "at most three from the shown one",
  );
  await sleep(DELAY * 3);
  assert.equal(calls.length, sent);
});

test("a run started right after Stop outlasts the stopped one's rate limit", async (t) => {
  let limited = false;
  // Stands still from Stop to the refusal, so a slow machine cannot use up the stopped run's time.
  const clock = t.mock.method(Date, "now");
  const { run, calls, stats } = setup((call) => {
    if (!limited) return translated(call.source);
    limited = false;
    clock.mock.restore();
    return refusal(429);
  });
  const model = "external::again::m";
  const stop = new AbortController();
  const first = run(longText(12), { signal: stop.signal, model });
  while (calls.length < 6) await sleep(1);
  const stoppedAt = Date.now();
  clock.mock.mockImplementation(() => stoppedAt);
  stop.abort();
  await assert.rejects(first.done, { name: "AbortError" });
  while (stats.active > 0) await sleep(1);
  limited = true;
  const second = await run(longText(3), { model }).done;
  assert.equal(second.output, translated(longText(3)));
  assert.equal(limited, false, "the second run was refused once");
});

test("a batch whose reply is not numbered goes again line by line, inside its turn", async () => {
  const reply: Reply = ({ source }) =>
    source.startsWith("1. ") && source.includes("line 1<")
      ? "not numbered"
      : translated(source);
  const one = setup(reply, null);
  const many = setup(reply);
  const source = srt(40);
  const expected = await one.run(source).done;
  assert.equal((await many.run(source).done).output, expected.output);
  assert.deepEqual(
    many.calls.map((call) => call.source).sort(),
    one.calls.map((call) => call.source).sort(),
  );
  assert.equal(many.stats.most, 3);
});
