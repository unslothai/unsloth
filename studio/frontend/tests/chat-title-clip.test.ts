// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";

registerBundlerResolver();
const { store } = installLocalStorageFake();
Object.assign((globalThis.window as { location: object }).location, {
  href: "http://localhost/",
});

const {
  answeringCheckpoint,
  buildExternalRoutingFields,
  buildTitleRequest,
  fallbackTitleFromUserText,
  isLegacyClippedTitle,
  normalizeTitle,
  planLegacyTitleRepairs,
  resolveExternalRouting,
  selectLegacyRepairPage,
  threadsAwaitingImport,
  threadsMissingMessages,
  titleCheckpoint,
  titleFromStream,
  toTitleCase,
} = await import("../src/features/chat/utils/chat-title.ts");
const { useExternalProvidersStore } = await import(
  "../src/features/chat/stores/external-providers-store.ts"
);
type MessageRecord = import("../src/features/chat/types.ts").MessageRecord;
type ThreadRecord = import("../src/features/chat/types.ts").ThreadRecord;
type Chunk = import("../src/features/chat/types/api.ts").OpenAIChatChunk;

const LONG =
  "Can you plot a Mandelbrot set and explain how the escape time algorithm works";

function thread(id: string, title: string): ThreadRecord {
  return { id, title, createdAt: 1, updatedAt: 1 } as ThreadRecord;
}

function userMessage(threadId: string, text: string): MessageRecord {
  return {
    id: `${threadId}-m1`,
    threadId,
    role: "user",
    content: [{ type: "text", text }],
    createdAt: 1,
  } as MessageRecord;
}

const UNPAIRED_SURROGATE =
  /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

test("a title the sidebar can clip keeps the whole first line", () => {
  assert.equal(fallbackTitleFromUserText(LONG), LONG);
  assert.equal(fallbackTitleFromUserText("  spaced   out  "), "spaced out");
  assert.equal(fallbackTitleFromUserText("first\nsecond"), "first");
  assert.equal(fallbackTitleFromUserText("   "), "New Chat");
});

test("only a pasted wall of text is cut, and with a real ellipsis", () => {
  const wall = "x".repeat(200);
  const title = fallbackTitleFromUserText(wall);
  assert.equal(title.length, 120);
  assert.ok(title.endsWith("…"));
  assert.ok(!title.includes("..."));
});

test("an emoji wall is capped by the same budget the input counts", () => {
  const title = fallbackTitleFromUserText("\u{1F600}".repeat(200));
  assert.ok(title.length <= 120);
  assert.equal(UNPAIRED_SURROGATE.test(title), false);
  assert.ok(title.endsWith("…"));
});

test("a line already inside the budget is stored whole", () => {
  const exact = "y".repeat(120);
  assert.equal(fallbackTitleFromUserText(exact), exact);
});

test("the cap never splits an emoji into a lone surrogate", () => {
  // A lone surrogate survives JSON.stringify but 500s the backend's SQLite bind.
  const line = "x".repeat(119) + "\u{1F600} tail";
  assert.equal(UNPAIRED_SURROGATE.test(line.slice(0, 120)), true);
  const title = fallbackTitleFromUserText(line);
  assert.equal(UNPAIRED_SURROGATE.test(title), false);
  assert.equal(title, "x".repeat(119) + "…");
  assert.equal(title.length, 120);
});

test("a lone surrogate is dropped even when the line is under the cap", () => {
  const line = "x".repeat(60) + "\uD83D";
  assert.ok(line.length <= 120);
  assert.equal(UNPAIRED_SURROGATE.test(line), true);
  const title = fallbackTitleFromUserText(line);
  assert.equal(UNPAIRED_SURROGATE.test(title), false);
  assert.equal(title, "x".repeat(60));
  assert.equal(fallbackTitleFromUserText("hi \uDE00"), "hi");
  assert.equal(fallbackTitleFromUserText("hi \u{1F600}"), "hi \u{1F600}");
});

test("a legacy title is recognised only against the text it was cut from", () => {
  const legacy = LONG.slice(0, 48) + "...";
  assert.equal(isLegacyClippedTitle(legacy, LONG), true);
  assert.equal(
    isLegacyClippedTitle(legacy, "a different first message"),
    false,
  );
  assert.equal(isLegacyClippedTitle("Wait for it...", LONG), false);
  assert.equal(isLegacyClippedTitle(LONG, LONG), false);
});

test("repair rewrites legacy rows and leaves every other row untouched", () => {
  const legacy = LONG.slice(0, 48) + "...";
  const threads = [
    thread("a", legacy),
    thread("b", "Mandelbrot escape time"),
    thread("c", legacy),
  ];
  const messages = new Map<string, MessageRecord[]>([
    ["a", [userMessage("a", LONG)]],
    ["b", [userMessage("b", LONG)]],
    ["c", []],
  ]);

  assert.deepEqual(planLegacyTitleRepairs(threads, messages), [
    { threadId: "a", previousTitle: legacy, openingMessageId: "a-m1", title: LONG },
  ]);
});

test("a drain advances even when a whole page failed and was unmarked", () => {
  const legacy = LONG.slice(0, 48) + "...";
  const threads = ["a", "b", "c", "d"].map((id) => thread(id, legacy));

  const first = selectLegacyRepairPage(threads, new Set(), 2);
  assert.deepEqual(
    first.candidates.map((t) => t.id),
    ["a", "b"],
  );
  const second = selectLegacyRepairPage(first.rest, new Set(), 2);
  assert.deepEqual(
    second.candidates.map((t) => t.id),
    ["c", "d"],
  );
  assert.equal(second.hasMore, false);
  assert.deepEqual(second.rest, []);
});

test("the opening message is the earliest one, not the first row returned", () => {
  const later: MessageRecord = {
    ...userMessage("a", "a later question entirely"),
    id: "a-m9",
    createdAt: 99,
  };
  const opening: MessageRecord = {
    ...userMessage("a", LONG),
    id: "a-m1",
    createdAt: 1,
  };
  const legacy = LONG.slice(0, 48) + "...";

  assert.deepEqual(
    planLegacyTitleRepairs(
      [thread("a", legacy)],
      new Map([["a", [later, opening]]]),
    ),
    [{ threadId: "a", previousTitle: legacy, openingMessageId: "a-m1", title: LONG }],
  );
});

test("two prompts sharing a timestamp break on id, as the backend does", () => {
  const legacy = LONG.slice(0, 48) + "...";
  const first: MessageRecord = { ...userMessage("a", LONG), id: "a-m1" };
  const second: MessageRecord = {
    ...userMessage("a", "a different question"),
    id: "a-m2",
  };

  for (const order of [
    [first, second],
    [second, first],
  ]) {
    assert.deepEqual(
      planLegacyTitleRepairs([thread("a", legacy)], new Map([["a", order]])),
      [
        {
          threadId: "a",
          previousTitle: legacy,
          openingMessageId: "a-m1",
          title: LONG,
        },
      ],
    );
  }
});

test("a page skips rows already tried and reports the leftovers", () => {
  const legacy = LONG.slice(0, 48) + "...";
  const threads = [
    thread("a", legacy),
    thread("b", "a plain title"),
    thread("c", legacy),
    thread("d", legacy),
  ];

  const first = selectLegacyRepairPage(threads, new Set(), 2);
  assert.deepEqual(
    first.candidates.map((t) => t.id),
    ["a", "c"],
  );
  assert.equal(first.hasMore, true);

  const second = selectLegacyRepairPage(threads, new Set(["a", "c"]), 2);
  assert.deepEqual(
    second.candidates.map((t) => t.id),
    ["d"],
  );
  assert.equal(second.hasMore, false);

  const done = selectLegacyRepairPage(threads, new Set(["a", "c", "d"]), 2);
  assert.deepEqual(done.candidates, []);
  assert.equal(done.hasMore, false);
});

test("a thread the backend has nothing for still gets a local read", () => {
  const messages = new Map<string, MessageRecord[]>([
    ["a", [userMessage("a", LONG)]],
    ["b", []],
  ]);
  assert.deepEqual(threadsMissingMessages(["a", "b", "c"], messages), [
    "b",
    "c",
  ]);
});



test("a chat with nothing stored is left for a later refresh", () => {
  const legacy = LONG.slice(0, 48) + "...";
  const candidates = [thread("a", legacy)];
  const messages = new Map<string, MessageRecord[]>();

  assert.deepEqual(planLegacyTitleRepairs(candidates, messages), []);
  assert.deepEqual(threadsMissingMessages(["a"], messages), ["a"]);

  messages.set("a", [userMessage("a", LONG)]);
  assert.deepEqual(threadsMissingMessages(["a"], messages), []);
  assert.deepEqual(planLegacyTitleRepairs(candidates, messages), [
    { threadId: "a", previousTitle: legacy, openingMessageId: "a-m1", title: LONG },
  ]);
});

test("a chat whose opening prompt is gone is decided, not retried forever", () => {
  const legacy = LONG.slice(0, 48) + "...";
  const candidates = [thread("a", legacy)];
  const messages = new Map<string, MessageRecord[]>([
    ["a", [{ ...userMessage("a", "a different question entirely"), id: "a-m9" }]],
  ]);

  assert.deepEqual(planLegacyTitleRepairs(candidates, messages), []);
  assert.deepEqual(threadsMissingMessages(["a"], messages), []);
  assert.deepEqual(
    selectLegacyRepairPage(candidates, new Set(["a"]), 100).candidates,
    [],
  );
});

test("an emptied chat is decided, one still importing is not", () => {
  const ids = ["emptied", "importing", "fine"];
  const messages = new Map<string, MessageRecord[]>([
    ["emptied", []],
    ["importing", []],
    ["fine", [userMessage("fine", LONG)]],
  ]);

  assert.deepEqual(threadsMissingMessages(ids, messages), [
    "emptied",
    "importing",
  ]);
  assert.deepEqual(
    threadsAwaitingImport(ids, messages, new Set(["emptied"])),
    ["importing"],
  );
  assert.deepEqual(threadsAwaitingImport(ids, messages, new Set()), [
    "emptied",
    "importing",
  ]);
});


function stageConnection(overrides: Record<string, unknown> = {}): void {
  const base = {
    id: "conn-1",
    providerType: "llama_cpp",
    name: "c",
    baseUrl: "http://127.0.0.1:8080/v1",
    models: ["m"],
    createdAt: 1,
    updatedAt: 1,
  };
  store.set(
    "unsloth_chat_external_providers",
    JSON.stringify([{ ...base, ...overrides }]),
  );
}

function deltas(text: string, finishReason: string | null = "stop"): Chunk[] {
  const parts = [...text].map((ch) => ({
    choices: [{ delta: { content: ch } }],
  }));
  return [...parts, { choices: [{ delta: {}, finish_reason: finishReason }] }];
}

async function* iterate(chunks: Chunk[]): AsyncGenerator<Chunk> {
  for (const chunk of chunks) {
    yield chunk;
  }
}
const title = (chunks: Chunk[]) => titleFromStream(iterate(chunks));

// Throwaway 1024-bit RSA public key; only the encrypt path is under test.
const PUBLIC_KEY_PEM = `-----BEGIN PUBLIC KEY-----
MIGfMA0GCSqGSIb3DQEBAQUAA4GNADCBiQKBgQC1n8QOqkDXkFEOC62kiqZcBCN3
l/DmD+0BGvjg8h1fFJD2Fla1ibcnmKb9Vok+PmR6jm1JX0yu8JHXPw1om01RwQWe
nehl2VzGfdEdNaRoKhW5oVsnnfmxlWJ/qWuV2rDK8DK/6UK9sC/duMkRWaRGdhyl
l+8/fuJc9JDRVzx7HwIDAQAB
-----END PUBLIC KEY-----`;

test.beforeEach(() => {
  store.clear();
  useExternalProvidersStore.getState().setConnectionsEnabled(true);
});

test("a title on a saved connection is routed to it, and streamed", async () => {
  stageConnection();
  const request = await buildTitleRequest(
    "external::conn-1::qwen3-30b",
    "User: hi",
  );

  assert.deepEqual(
    [
      request?.model,
      request?.provider_id,
      request?.provider_type,
      request?.external_model,
      request?.provider_base_url,
      request?.provider_api_type,
      request?.stream,
    ],
    [
      "external::conn-1::qwen3-30b",
      "conn-1",
      "llama_cpp",
      "qwen3-30b",
      "http://127.0.0.1:8080/v1",
      "chat_completions",
      true,
    ],
  );
  stageConnection({ apiType: "responses" });
  const responses = await buildTitleRequest("external::conn-1::m", "x");
  assert.equal(responses?.provider_api_type, "responses");
  stageConnection({ baseUrl: "", hasApiKey: true });
  store.set(
    "unsloth_chat_external_provider_keys",
    JSON.stringify({ "conn-1": "sk-stale" }),
  );
  const saved = await buildTitleRequest("external::conn-1::m", "x");
  assert.deepEqual(
    [saved?.provider_base_url, saved && "encrypted_api_key" in saved],
    [null, false],
  );
  globalThis.fetch = (async () => ({
    ok: true,
    json: async () => ({ public_key: PUBLIC_KEY_PEM }),
  })) as unknown as typeof fetch;
  stageConnection({ providerType: "openai", hasApiKey: false });
  store.set(
    "unsloth_chat_external_provider_keys",
    JSON.stringify({ "conn-1": "sk-browser-held" }),
  );
  const held = await buildTitleRequest("external::conn-1::gpt-5.4", "x");
  assert.notEqual(held?.encrypted_api_key, "sk-browser-held");
  assert.equal(atob((held?.encrypted_api_key ?? "").split(".")[1] ?? "").length, 128);
  const local = await buildTitleRequest(
    "unsloth/gemma-4-E2B-it-GGUF",
    "User: hi",
  );
  assert.deepEqual(
    [local?.model, local?.stream, local && "provider_id" in local],
    ["unsloth/gemma-4-E2B-it-GGUF", true, false],
  );
  assert.deepEqual(
    local?.messages?.map((m) => m.role),
    ["system", "user"],
  );
  assert.equal(local?.messages?.[1]?.content, "User: hi");
  assert.deepEqual(
    [
      local?.enable_tools,
      local?.enable_thinking,
      local?.reasoning_effort,
      local?.max_tokens,
    ],
    [false, false, "none", 24],
  );
  assert.match(
    String(local?.messages?.[0]?.content),
    /2-6 words, no quotes, no punctuation, do not echo input\. For English titles, use Title Case\. Write the title in the same language as the conversation\./,
  );
});

test("a connection that cannot serve the title yields no request at all", async () => {
  stageConnection({ providerType: "openai", hasApiKey: false });
  assert.equal(await buildTitleRequest("external::conn-1::gpt-5.4", "x"), null);
  assert.equal(await buildTitleRequest("external::gone::m", "x"), null);
  stageConnection({ providerType: "openai", hasApiKey: false });
  store.set(
    "unsloth_chat_external_provider_keys",
    JSON.stringify({ "conn-1": "   " }),
  );
  assert.equal(await buildTitleRequest("external::conn-1::gpt-5.4", "x"), null);
  store.set("unsloth_chat_external_provider_keys", JSON.stringify({}));
  stageConnection({
    providerType: "openai",
    hasApiKey: false,
    authKind: "chatgpt_oauth",
  });
  assert.ok(await buildTitleRequest("external::conn-1::gpt-5.4", "x"));
  stageConnection({
    providerType: "gemini",
    hasApiKey: false,
    baseUrl: "https://gw.example/v1",
  });
  assert.ok(await buildTitleRequest("external::conn-1::gemini-2.5-pro", "x"));

  stageConnection();
  useExternalProvidersStore.getState().setConnectionsEnabled(false);
  assert.equal(
    await buildTitleRequest("external::conn-1::qwen3-30b", "x"),
    null,
  );
  assert.ok(await buildTitleRequest("unsloth/gemma-4-E2B-it-GGUF", "x"));
});

test("reasoning is asked off only where the connection's model allows it", async () => {
  async function effortFor(providerType: string, model: string) {
    stageConnection({ providerType, hasApiKey: true, models: [model] });
    return (await buildTitleRequest(`external::conn-1::${model}`, "x"))
      ?.reasoning_effort;
  }

  for (const [providerType, model, expected] of [
    ["openai", "gpt-5", "minimal"],
    ["openai", "o3", "low"],
    ["openai_codex", "gpt-5", "minimal"],
    // Either field would reach OpenAI as reasoning.effort, which 400s.
    ["openai", "gpt-4o", undefined],
    ["openai", "gpt-5-chat-latest", undefined],
    ["gemini", "gemini-2.5-pro", "none"],
    ["llama_cpp", "qwen3-30b", "none"],
    ["mistral", "magistral-medium-latest", "none"],
  ] as const) {
    assert.equal(
      await effortFor(providerType, model),
      expected,
      `${providerType}/${model}`,
    );
  }
});

test("what answered is read from the reply, whichever kind of turn it was", () => {
  const external = {
    providerId: "conn-a",
    providerType: "openai",
    externalModel: "gpt-5.5",
  };
  const research = (
    inferenceRequest: Record<string, unknown>,
    status = "completed",
  ) =>
    answeringCheckpoint({
      researchRun: { status, config: { inferenceRequest } },
    });
  const withRun = (modelId: string, status = "completed") =>
    answeringCheckpoint({
      responseDetails: { modelId },
      researchRun: { status, config: { inferenceRequest: external } },
    });

  assert.equal(
    answeringCheckpoint({
      responseDetails: { modelId: "external::conn-a::m" },
    }),
    "external::conn-a::m",
  );
  assert.equal(
    research({ model: "gpt-5.5", ...external }),
    "external::conn-a::gpt-5.5",
  );
  assert.equal(
    research({ model: "unsloth/gemma-4-E2B-it-GGUF" }),
    "unsloth/gemma-4-E2B-it-GGUF",
  );
  assert.equal(research({ model: "external::conn-a::m" }), "");
  for (const missing of [
    "providerId",
    "providerType",
    "externalModel",
  ] as const) {
    const partial: Record<string, unknown> = { model: "m", ...external };
    delete partial[missing];
    assert.equal(research(partial), "m", `missing ${missing}`);
    assert.equal(
      research({ ...partial, model: "external::conn-a::m" }),
      "",
      `missing ${missing}, external id`,
    );
    assert.equal(
      research({ model: "m", ...external, [missing]: "" }),
      "m",
      `blank ${missing}`,
    );
  }
  for (const status of ["running", "cancelled", "failed"]) {
    assert.equal(research({ model: "m", ...external }, status), "", status);
  }
  assert.equal(
    withRun("unsloth/gemma-4-E2B-it-GGUF"),
    "unsloth/gemma-4-E2B-it-GGUF",
  );
  assert.equal(withRun("external::conn-b::m"), "external::conn-b::m");
  assert.equal(withRun("external::conn-b::m", "failed"), "external::conn-b::m");
  assert.equal(withRun(""), "external::conn-a::gpt-5.5");
  assert.deepEqual(
    [
      answeringCheckpoint(undefined),
      answeringCheckpoint({ responseDetails: { modelId: 7 } }),
    ],
    ["", ""],
  );
});

test("a title is asked of the connection that answered, or of no connection", () => {
  const A = "external::conn-a::m";
  const B = "external::conn-b::m";
  const local = "unsloth/gemma-4-E2B-it-GGUF";
  for (const [answered, active, expected] of [
    [A, B, A],
    [A, local, A],
    [A, "", A],
    ["", B, ""],
    [local, B, ""],
    ["", local, local],
    [local, local, local],
    [local, "", ""],
    ["", "", ""],
  ] as const) {
    assert.equal(
      titleCheckpoint(answered, active),
      expected,
      `${answered || "-"} + ${active || "-"}`,
    );
  }
});

test("the title is assembled from the deltas, unless it was cut short or reasoned", async () => {
  const part = (text: string): Chunk => ({
    choices: [{ delta: { content: [{ type: "text", text }] } }],
  });

  assert.equal(
    await title(deltas('"Matrix Inversion" — Steps')),
    "Matrix Inversion Steps",
  );
  assert.equal(
    await title([part("Matrix Inversion"), part(" Steps"), ...deltas("")]),
    "Matrix Inversion Steps",
  );

  const cut = deltas("Inverting A Three By Three Matri", "length");
  assert.equal(await title(cut), null);
  assert.equal(
    await title([...cut, { choices: [] }, { choices: [{ delta: {} }] }]),
    null,
  );
  assert.equal(
    await title([
      {
        choices: [
          { delta: { content: [{ type: "thinking", thinking: "hmm" }] } },
        ],
      },
      ...deltas(""),
    ]),
    null,
  );
  assert.equal(
    await title(deltas("<think>The user asks about gardens.</think>Spring Garden Plan")),
    "Spring Garden Plan",
  );
  assert.equal(await title(deltas("greeting exchange")), "Greeting Exchange");
  for (const raw of [
    "<think>hmm</think>",
    "<THINK>hmm Ok",
    "hmm</ThInK> Ok",
    "",
  ]) {
    assert.equal(await title(deltas(raw)), null, raw);
  }
});

test("emoji-only output still falls back instead of saving an invisible title", async () => {
  for (const raw of [
    "\u2764\uFE0F",
    "\u2615\uFE0F",
  ]) {
    assert.equal(normalizeTitle(raw), null);
    async function* chunks(): AsyncIterable<Chunk> {
      yield { choices: [{ delta: { content: raw }, finish_reason: "stop" }] } as Chunk;
    }
    assert.equal(await titleFromStream(chunks()), null);
  }
});

test("the answer is reduced to a short, plain line in its own language", () => {
  for (const [raw, expected] of [
    ['  "Matrix Inversion" — Steps  ', "Matrix Inversion Steps"],
    [
      "Title: How To Invert A Three By Three Matrix Quickly",
      "How To Invert A Three By",
    ],
    ["Matrix Steps\nExplanation follows", "Matrix Steps"],
    ["`Matrix` 'Inversion' Steps", "Matrix Inversion Steps"],
    ["A.! B? C; D, E: F", "A B C D E F"],
    ["   Title: Matrix Steps", "Matrix Steps"],
    ["Assistant: what is this", null],
    ["   User: what is this", null],
    [`${"a".repeat(59)} b`, "a".repeat(59)],
    ["Base: what is this", null],
    ["Café — Résumé Matrix", "Café Résumé Matrix"],
    ["Recette des crêpes à l’orange", "Recette des crêpes à l orange"],
    ["行列の逆行列の求め方", "行列の逆行列の求め方"],
    ["Привет мир", "Привет мир"],
    ["هندسه\u200Cی ماشین", "هندسه\u200Cی ماشین"],
    ["🚀 Rocket Launch ✨ Plan", "Rocket Launch Plan"],
    ["Ünïcödé — ✓ Done", "Ünïcödé Done"],
    [`${"é".repeat(59)}😀x`, "é".repeat(59)],
    ["語".repeat(80), "語".repeat(60)],
    ["x".repeat(80), "x".repeat(60)],
    ["Inverting Title: A Matrix", "Inverting Title A Matrix"],
    ["Title : Matrix Steps", "Matrix Steps"],
    ["Asking User: what is", "Asking User what is"],
    ["   ", null],
    ["User: what is this", null],
    ["LoRA: what is this", null],
  ] as const) {
    assert.equal(normalizeTitle(raw), expected, JSON.stringify(raw));
  }
});

test("english titles are formatted in title case, other languages keep their casing", () => {
  for (const [raw, expected] of [
    ["greeting exchange", "Greeting Exchange"],
    ["Imran Khan location", "Imran Khan Location"],
    ["salt and pepper", "Salt and Pepper"],
    ["the art of war", "The Art of War"],
    ["how to invert a matrix", "How to Invert a Matrix"],
    ["fine-tuning Llama models with LoRA", "Fine-Tuning Llama Models With LoRA"],
    ["using iPhone and QLoRA", "Using iPhone and QLoRA"],
    ["the CSV importer in python", "The CSV Importer in Python"],
    ["Matrix Inversion Steps", "Matrix Inversion Steps"],
    ["HOW TO INVERT A MATRIX", "HOW to INVERT a MATRIX"],
    ["café menu planning", "café menu planning"],
    ["recette des crêpes à l'orange", "recette des crêpes à l'orange"],
    ["Recette de tarte aux pommes", "Recette de tarte aux pommes"],
    ["Fragen und Antworten", "Fragen und Antworten"],
    ["guia de instalacion con fotos", "guia de instalacion con fotos"],
    ["front door lock repair", "Front Door Lock Repair"],
    ["why cells die under stress", "Why Cells Die Under Stress"],
    ["los angeles travel guide", "Los Angeles Travel Guide"],
    ["the perfect con job", "The Perfect Con Job"],
    ["don\u2019t panic about deadlines", "Don\u2019t Panic About Deadlines"],
    ["state-of-the-art design trends", "State-of-the-Art Design Trends"],
    ["how to get an A in chemistry", "How to Get an A in Chemistry"],
    ["receta de pollo al horno", "receta de pollo al horno"],
    ["привет мир", "привет мир"],
    ["行列の逆行列の求め方", "行列の逆行列の求め方"],
  ] as const) {
    assert.equal(toTitleCase(raw), expected, JSON.stringify(raw));
  }
});

test("a forced refresh re-fetches the public key instead of reusing the cached one", async () => {
  let fetched = 0;
  globalThis.fetch = (async () => {
    fetched += 1;
    return { ok: true, json: async () => ({ public_key: PUBLIC_KEY_PEM }) };
  }) as unknown as typeof fetch;
  stageConnection({ providerType: "openai", hasApiKey: false });
  store.set(
    "unsloth_chat_external_provider_keys",
    JSON.stringify({ "conn-1": "sk-browser-held" }),
  );
  const target = resolveExternalRouting("external::conn-1::gpt-5.4");
  if (target.kind !== "external") throw new Error("expected external");

  await buildExternalRoutingFields(target);
  const cached = fetched;
  await buildExternalRoutingFields(target);
  assert.equal(fetched, cached, "an ordinary build reuses the cached key");
  await buildExternalRoutingFields(target, { forceRefreshPublicKey: true });
  assert.equal(fetched, cached + 1, "a forced one refetches");
});

test("the title is wired to what answered, and built inside the fallback boundary", () => {
  const provider = readFileSync(
    new URL("../src/features/chat/runtime-provider.tsx", import.meta.url),
    "utf8",
  ).replace(/\s+/g, " ");
  for (const rule of [
    /const answeredWith = answeringCheckpoint\( firstAssistant\?\.metadata\?\.custom, \);/,
    /if \(!payload\.checkpoint\) return null;/,
    /checkpoint: titleCheckpoint\( answeredWith, useChatRuntimeStore\.getState\(\)\.params\.checkpoint, \),/,
    /try \{ [^{}]*?const request = await buildTitleRequest\( payload\.checkpoint, parts\.join\("\\n"\), \); if \(!request\) return null; [^{}]*?return await requestTitle\([^{}]*?\); \} catch \{ [^{}]*?return null; \}/,
  ]) {
    assert.match(provider, rule);
  }
});

// The backend forwards these verbatim, so unsupported fields 400 on strict endpoints.
test("title sampling fields follow the provider's capabilities", async () => {
  const fields = (r: Awaited<ReturnType<typeof buildTitleRequest>>) =>
    ["temperature", "top_p", "top_k", "repetition_penalty"].filter(
      (k) => r !== null && k in r,
    );
  const local = await buildTitleRequest("unsloth/gemma-4-E2B-it-GGUF", "x");
  assert.deepEqual(fields(local), [
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
  ]);
  stageConnection({ providerType: "mistral", hasApiKey: true });
  const mistral = await buildTitleRequest("external::conn-1::mistral-small", "x");
  assert.deepEqual(fields(mistral), ["temperature", "top_p"]);
  stageConnection({ providerType: "openai", hasApiKey: true });
  const openai = await buildTitleRequest("external::conn-1::gpt-5.4", "x");
  assert.deepEqual(fields(openai), []);
});

test("a Responses custom connection still asks reasoning off", async () => {
  for (const [model, expected] of [
    ["gpt-5.4", "none"],
    ["gpt-5", "minimal"],
  ] as const) {
    stageConnection({ providerType: "custom", apiType: "responses", models: [model] });
    const request = await buildTitleRequest(`external::conn-1::${model}`, "x");
    assert.equal(request?.reasoning_effort, expected, model);
  }
});

test("the title budget is floored at the provider's minimum output", async () => {
  const local = await buildTitleRequest("unsloth/gemma-4-E2B-it-GGUF", "x");
  assert.equal(local?.max_tokens, 24);
  stageConnection({ providerType: "kimi", hasApiKey: true });
  const kimi = await buildTitleRequest("external::conn-1::kimi-k2-thinking", "x");
  assert.equal(kimi?.max_tokens, 16000);
  for (const [providerType, model, expected] of [
    ["gemini", "gemini-2.5-pro", 1024],
    ["gemini", "gemini-2.5-flash", 64],
    ["openai", "o3", 1024],
    ["openai", "gpt-5.4", 64],
  ] as const) {
    stageConnection({ providerType, baseUrl: "", hasApiKey: true, models: [model] });
    const request = await buildTitleRequest(`external::conn-1::${model}`, "x");
    assert.equal(request?.max_tokens, expected, model);
  }
});

test("a Custom connection that cannot turn thinking off leaves room for it (#17332)", async () => {
  const budget = async (overrides: Record<string, unknown>) => {
    stageConnection({ providerType: "custom", models: ["qwen3"], ...overrides });
    return (await buildTitleRequest("external::conn-1::qwen3", "x"))?.max_tokens;
  };
  assert.equal(await budget({}), 1024);
  assert.equal(await budget({ reasoningConfig: { enabled: false, style: "reasoning_effort" } }), 1024);
  // An enabled dialect sends thinking off, so the plain cap stands.
  assert.equal(await budget({ reasoningConfig: { enabled: true, style: "chat_template_kwargs.enable_thinking" } }), 64);
  for (const providerType of ["llama_cpp", "vllm", "ollama"]) {
    assert.equal(await budget({ providerType }), 64, providerType);
  }
});
