// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { numberedSourceMarks, withoutSourceMarks } from "../src/components/assistant-ui/citation-refs.ts";
import { characterChatTranscript } from "../src/features/characters/export-transcript.ts";
import vm from "node:vm";
import ts from "./helpers/typescript.mjs";

import * as liveThreadHead from "../src/features/chat/utils/live-thread-head.ts";
import {
  orderByParentChain,
  resolveSavedBranchHead,
} from "../src/features/chat/utils/message-order.ts";
import { unwrapPastedTextContent } from "../src/features/chat/utils/pasted-text.ts";
import { readSrc } from "./helpers/kit.ts";

type StoredMessage = {
  id: string;
  parentId: string | null;
  createdAt: number;
  role: string;
  content: unknown;
  attachments?: unknown;
};

type FineTuneExport = {
  lines: string[];
  conversations: number;
  skipped: number;
  mediaOnlyExchanges: number;
};

const SOURCE = readSrc(
  "features/chat/prompt-storage/prompt-storage-dialog.tsx",
);

function sliceSource(startMarker: string, endMarker: string): string {
  const start = SOURCE.indexOf(startMarker);
  const end = SOURCE.indexOf(endMarker, start);
  assert.notEqual(start, -1, `${startMarker} must exist`);
  assert.notEqual(end, -1, `${endMarker} must exist`);
  return SOURCE.slice(start, end);
}

function storedMessages(
  rows: [id: string, parentId: string | null, role: string, content: string][],
): StoredMessage[] {
  return rows.map(([id, parentId, role, content], index) => ({
    id,
    parentId,
    createdAt: index + 1,
    role,
    content,
  }));
}

function loadBuilder(
  chats: Record<string, StoredMessage[]>,
  savedHeads: Record<string, string> = {},
) {
  const javascript = ts.transpileModule(
    [
      sliceSource(
        "async function loadConversationMessages(",
        "function exportTs(",
      ),
      sliceSource(
        "// One JSONL line per conversation",
        "/** Download the fine-tuning JSONL",
      ),
      "globalThis.__build = buildFineTuneJsonl;",
    ].join("\n"),
    {
      compilerOptions: {
        module: ts.ModuleKind.CommonJS,
        target: ts.ScriptTarget.ES2022,
      },
    },
  ).outputText;
  const context = {
    exports: {},
    toast: { info: () => {} },
    listStoredChatThreads: async () =>
      Object.keys(chats).map((id) => ({ id })),
    listStoredChatMessages: async (id: string) => chats[id],
    getStoredChatThread: async () => undefined,
    settleThreadScopedSettingsForCopy: async () => {},
    ...liveThreadHead,
    savedBranchHead: (id: string, raw: StoredMessage[]) =>
      resolveSavedBranchHead(raw, savedHeads[id]),
    orderByParentChain,
    characterChatTranscript,
    numberedSourceMarks,
    withoutSourceMarks,
    unwrapPastedTextContent,
  } as Record<string, unknown>;
  vm.runInNewContext(javascript, context);
  return context.__build as (format: string) => Promise<FineTuneExport>;
}

async function fineTuneMessages(
  chats: Record<string, StoredMessage[]>,
  liveBranch: string[] | null = null,
  openedEarlier: string[] = [],
  savedHeads: Record<string, string> = {},
) {
  const build = loadBuilder(chats, savedHeads);
  const unregisters = liveBranch
    ? [...openedEarlier, "open"].map((remoteId) =>
        liveThreadHead.registerLiveThreadView({
          threads: () => ({ getState: () => ({ mainThreadId: "open" }) }),
          threadListItem: () => ({ getState: () => ({ id: remoteId, remoteId }) }),
          thread: () => ({
            getState: () => ({ messages: liveBranch.map((id) => ({ id })) }),
          }),
        }),
      )
    : [];
  try {
    const { lines } = await build("openai");
    return [...lines].map((line) => JSON.parse(line).messages);
  } finally {
    for (const unregister of unregisters) unregister();
  }
}

const regenerated = (prefix = "") =>
  storedMessages([
    [`${prefix}u1`, null, "user", "Name one fruit."],
    [`${prefix}a1`, `${prefix}u1`, "assistant", "Apples."],
    [`${prefix}a1-retry`, `${prefix}u1`, "assistant", "Pears."],
  ]);

test("chat fine-tune data uses the reply picked in the branch picker", async () => {
  assert.deepEqual(
    await fineTuneMessages(
      { open: regenerated(), other: regenerated() },
      ["u1", "a1"],
    ),
    [
      [
        { role: "user", content: "Name one fruit." },
        { role: "assistant", content: "Apples." },
      ],
      [
        { role: "user", content: "Name one fruit." },
        { role: "assistant", content: "Pears." },
      ],
    ],
  );
});

test("chat fine-tune data uses the newest reply when no chat is open", async () => {
  assert.deepEqual(await fineTuneMessages({ open: regenerated() }), [
    [
      { role: "user", content: "Name one fruit." },
      { role: "assistant", content: "Pears." },
    ],
  ]);
});

test("chat fine-tune data keeps chats opened earlier on their newest reply", async () => {
  assert.deepEqual(
    await fineTuneMessages(
      { open: regenerated(), other: regenerated("other-") },
      ["u1", "a1"],
      ["other"],
    ),
    [
      [
        { role: "user", content: "Name one fruit." },
        { role: "assistant", content: "Apples." },
      ],
      [
        { role: "user", content: "Name one fruit." },
        { role: "assistant", content: "Pears." },
      ],
    ],
  );
});

test("chat fine-tune data uses the reply a closed chat was left on", async () => {
  assert.deepEqual(
    await fineTuneMessages({ open: regenerated() }, null, [], { open: "a1" }),
    [
      [
        { role: "user", content: "Name one fruit." },
        { role: "assistant", content: "Apples." },
      ],
    ],
  );
});

const PIXEL =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aXxoAAAAASUVORK5CYII=";

const mediaOnlyPrompts: Record<string, Partial<StoredMessage>> = {
  "an image": { content: [{ type: "image", image: PIXEL }] },
  "an attached image": {
    content: [],
    attachments: [
      {
        id: "pixel",
        type: "image",
        name: "pixel.png",
        contentType: "image/png",
        content: [{ type: "image", image: PIXEL }],
      },
    ],
  },
  audio: {
    content: [{ type: "audio", audio: { data: "AAAA", format: "wav" } }],
  },
};

function chatWithMediaOnlyPrompt(prompt: Partial<StoredMessage>) {
  const messages = storedMessages([
    ["u1", null, "user", "Name one animal."],
    ["a1", "u1", "assistant", "Penguins."],
    ["u2", "a1", "user", ""],
    ["a2", "u2", "assistant", "The picture shows a white pixel."],
    ["u3", "a2", "user", "Name another."],
    ["a3", "u3", "assistant", "Tigers."],
  ]);
  Object.assign(messages[2], prompt);
  return messages;
}

for (const [name, prompt] of Object.entries(mediaOnlyPrompts)) {
  test(`chat fine-tune data leaves out a prompt with only ${name}, and its reply, in every format`, async () => {
    const build = loadBuilder({ chat: chatWithMediaOnlyPrompt(prompt) });
    const results = await Promise.all(
      ["openai", "sharegpt", "alpaca"].map(async (format) => [
        format,
        await build(format),
      ] as const),
    );
    const exported = Object.fromEntries(
      results.map(([format, result]) => [
        format,
        [...result.lines].map((line) => JSON.parse(line)),
      ]),
    );
    assert.deepEqual(exported, {
      openai: [
        {
          messages: [
            { role: "user", content: "Name one animal." },
            { role: "assistant", content: "Penguins." },
            { role: "user", content: "Name another." },
            { role: "assistant", content: "Tigers." },
          ],
        },
      ],
      sharegpt: [
        {
          conversations: [
            { from: "human", value: "Name one animal." },
            { from: "gpt", value: "Penguins." },
            { from: "human", value: "Name another." },
            { from: "gpt", value: "Tigers." },
          ],
        },
      ],
      alpaca: [
        { instruction: "Name one animal.", input: "", output: "Penguins." },
        {
          instruction: "Name another.",
          input: "User: Name one animal.\nAssistant: Penguins.",
          output: "Tigers.",
        },
      ],
    });
    for (const [, result] of results) {
      assert.equal(result.conversations, 1);
      assert.equal(result.skipped, 0);
      assert.equal(result.mediaOnlyExchanges, 1);
    }
  });
}

test("chat fine-tune data leaves out a text prompt sent together with a media-only one", async () => {
  const messages = storedMessages([
    ["u1", null, "user", "Name one animal."],
    ["a1", "u1", "assistant", "Penguins."],
    ["u2", "a1", "user", "What is in this picture?"],
    ["u2b", "u2", "user", ""],
    ["a2", "u2b", "assistant", "A white pixel."],
    ["u3", "a2", "user", "Name another."],
    ["a3", "u3", "assistant", "Tigers."],
  ]);
  Object.assign(messages[3], mediaOnlyPrompts["an image"]);
  const result = await loadBuilder({ chat: messages })("openai");
  assert.deepEqual(
    [...result.lines].map((line) => JSON.parse(line).messages),
    [
      [
        { role: "user", content: "Name one animal." },
        { role: "assistant", content: "Penguins." },
        { role: "user", content: "Name another." },
        { role: "assistant", content: "Tigers." },
      ],
    ],
  );
  assert.equal(result.mediaOnlyExchanges, 1);
});

test("chat fine-tune data leaves out a text prompt left pending across a system instruction before a media-only one", async () => {
  const messages = storedMessages([
    ["u1", null, "user", "Describe this picture"],
    ["s1", "u1", "system", "Answer in Spanish."],
    ["u2", "s1", "user", ""],
    ["a2", "u2", "assistant", "Un píxel blanco."],
    ["u3", "a2", "user", "2+2?"],
    ["a3", "u3", "assistant", "4"],
  ]);
  Object.assign(messages[2], mediaOnlyPrompts["an image"]);
  const result = await loadBuilder({ chat: messages })("openai");
  assert.deepEqual(JSON.parse(result.lines[0]).messages, [
    { role: "system", content: "Answer in Spanish." },
    { role: "user", content: "2+2?" },
    { role: "assistant", content: "4" },
  ]);
});

for (const role of ["system", "assistant"]) {
  test(`chat fine-tune data does not merge the next prompt into a media-only exchange split by a blank ${role} turn`, async () => {
    const messages = storedMessages([
      ["u1", null, "user", "Describe this picture"],
      ["b1", "u1", role, ""],
      ["u2", "b1", "user", ""],
      ["a2", "u2", "assistant", "A white pixel."],
      ["u3", "a2", "user", "2+2?"],
      ["a3", "u3", "assistant", "4"],
    ]);
    Object.assign(messages[2], mediaOnlyPrompts["an image"]);
    const result = await loadBuilder({ chat: messages })("openai");
    assert.deepEqual(
      [...result.lines].map((line) => JSON.parse(line).messages),
      [
        [
          { role: "user", content: "2+2?" },
          { role: "assistant", content: "4" },
        ],
      ],
    );
    assert.equal(result.mediaOnlyExchanges, 1);
  });
}

test("chat fine-tune data keeps the next exchange after a media-only prompt with a blank reply", async () => {
  const messages = storedMessages([
    ["u1", null, "user", ""],
    ["a1", "u1", "assistant", ""],
    ["u2", "a1", "user", "2+2?"],
    ["a2", "u2", "assistant", "4"],
  ]);
  Object.assign(messages[0], mediaOnlyPrompts["an image"]);
  const result = await loadBuilder({ chat: messages })("openai");
  assert.deepEqual(JSON.parse(result.lines[0]).messages, [
    { role: "user", content: "2+2?" },
    { role: "assistant", content: "4" },
  ]);
  assert.equal(result.mediaOnlyExchanges, 1);
});

test("chat fine-tune data keeps a system instruction sent after a media-only exchange", async () => {
  const messages = storedMessages([
    ["u1", null, "user", "Name one animal."],
    ["a1", "u1", "assistant", "Penguins."],
    ["u2", "a1", "user", ""],
    ["a2", "u2", "assistant", "A white pixel."],
    ["s1", "a2", "system", "Answer in Spanish."],
    ["u3", "s1", "user", "Hello"],
    ["a3", "u3", "assistant", "Hola"],
  ]);
  Object.assign(messages[2], mediaOnlyPrompts["an image"]);
  const build = loadBuilder({ chat: messages });
  const parse = async (format: string) =>
    [...(await build(format)).lines].map((line) => JSON.parse(line));
  assert.deepEqual(await parse("openai"), [
    {
      messages: [
        { role: "user", content: "Name one animal." },
        { role: "assistant", content: "Penguins." },
        { role: "system", content: "Answer in Spanish." },
        { role: "user", content: "Hello" },
        { role: "assistant", content: "Hola" },
      ],
    },
  ]);
  assert.deepEqual((await parse("sharegpt"))[0].conversations[2], {
    from: "system",
    value: "Answer in Spanish.",
  });
  assert.deepEqual((await parse("alpaca"))[1], {
    instruction: "Hello",
    input: "Answer in Spanish.\n\nUser: Name one animal.\nAssistant: Penguins.",
    output: "Hola",
  });
});

test("chat fine-tune data counts media-only exchanges in chats it skips", async () => {
  const imageOnly = storedMessages([
    ["u1", null, "user", ""],
    ["a1", "u1", "assistant", "A white pixel."],
    ["u2", "a1", "user", ""],
    ["u2b", "u2", "user", ""],
    ["a2", "u2b", "assistant", "Two white pixels."],
  ]);
  for (const i of [0, 2, 3]) {
    Object.assign(imageOnly[i], mediaOnlyPrompts["an image"]);
  }
  const result = await loadBuilder({
    image: imageOnly,
    text: storedMessages([
      ["u1", null, "user", "Name one animal."],
      ["a1", "u1", "assistant", "Penguins."],
    ]),
  })("openai");
  assert.equal(result.conversations, 1);
  assert.equal(result.skipped, 1);
  assert.equal(result.mediaOnlyExchanges, 2);
});

test("chat fine-tune data keeps a prompt with text and an attached image", async () => {
  const messages = storedMessages([
    ["u1", null, "user", "Describe this picture."],
    ["a1", "u1", "assistant", "A white pixel."],
  ]);
  messages[0].attachments = mediaOnlyPrompts["an attached image"].attachments;
  const result = await loadBuilder({ chat: messages })("openai");
  assert.deepEqual(JSON.parse(result.lines[0]).messages, [
    { role: "user", content: "Describe this picture." },
    { role: "assistant", content: "A white pixel." },
  ]);
  assert.equal(result.mediaOnlyExchanges, 0);
});

for (const [name, reply] of Object.entries({
  image: [{ type: "image", image: PIXEL }],
  tool: [{ type: "tool-call", toolName: "draw", toolCallId: "draw-1", args: {} }],
})) {
  test(`chat fine-tune data omits the prompt with only ${name} output in every format`, async () => {
    const messages = storedMessages([
      ["u1", null, "user", "Draw a tree"],
      ["a1", "u1", "assistant", ""],
      ["u2", "a1", "user", "2+2?"],
      ["a2", "u2", "assistant", "4"],
    ]);
    messages[1].content = reply;
    const build = loadBuilder({ chat: messages });
    const expected = {
      openai: [{ messages: [
        { role: "user", content: "2+2?" },
        { role: "assistant", content: "4" },
      ] }],
      sharegpt: [{ conversations: [
        { from: "human", value: "2+2?" },
        { from: "gpt", value: "4" },
      ] }],
      alpaca: [{ instruction: "2+2?", input: "", output: "4" }],
    };
    for (const [format, lines] of Object.entries(expected)) {
      const result = await build(format);
      assert.deepEqual([...result.lines].map((line) => JSON.parse(line)), lines);
      assert.equal(result.mediaOnlyExchanges, 1);
      assert.equal(result.conversations, 1);
      assert.equal(result.skipped, 0);
    }
  });
}

test("chat fine-tune data keeps a textual answer after a tool-only assistant turn", async () => {
  const messages = storedMessages([
    ["u1", null, "user", "What is 2+2?"],
    ["a1", "u1", "assistant", ""],
    ["a2", "a1", "assistant", "4"],
    ["u2", "a2", "user", "And 3+3?"],
    ["a3", "u2", "assistant", "6"],
  ]);
  messages[1].content = [{ type: "tool-call", toolName: "calculate", toolCallId: "calc-1", args: {} }];
  const result = await loadBuilder({ chat: messages })("openai");
  assert.deepEqual(JSON.parse(result.lines[0]).messages, [
    { role: "user", content: "What is 2+2?" },
    { role: "assistant", content: "4" },
    { role: "user", content: "And 3+3?" },
    { role: "assistant", content: "6" },
  ]);
  assert.equal(result.mediaOnlyExchanges, 0);
});

test("chat fine-tune data preserves an earlier textual reply followed by an image", async () => {
  const messages = storedMessages([
    ["u1", null, "user", "Name a tree."],
    ["a1", "u1", "assistant", "Oak."],
    ["a2", "a1", "assistant", ""],
    ["u2", "a2", "user", "2+2?"],
    ["a3", "u2", "assistant", "4"],
  ]);
  Object.assign(messages[2], mediaOnlyPrompts["an image"]);
  const result = await loadBuilder({ chat: messages })("openai");
  assert.deepEqual(JSON.parse(result.lines[0]).messages, [
    { role: "user", content: "Name a tree." },
    { role: "assistant", content: "Oak." },
    { role: "user", content: "2+2?" },
    { role: "assistant", content: "4" },
  ]);
  assert.equal(result.mediaOnlyExchanges, 0);
});

test("chat fine-tune data discards all prompts in an image-only reply exchange but keeps system instructions", async () => {
  const messages = storedMessages([
    ["u1", null, "user", "Name an animal."],
    ["a1", "u1", "assistant", "Penguin."],
    ["u2", "a1", "user", "Draw a tree"],
    ["s1", "u2", "system", "Answer briefly."],
    ["u3", "s1", "user", "Make it green"],
    ["a2", "u3", "assistant", ""],
    ["u4", "a2", "user", "2+2?"],
    ["a3", "u4", "assistant", "4"],
  ]);
  Object.assign(messages[5], mediaOnlyPrompts["an image"]);
  const result = await loadBuilder({ chat: messages })("openai");
  assert.deepEqual(JSON.parse(result.lines[0]).messages, [
    { role: "user", content: "Name an animal." },
    { role: "assistant", content: "Penguin." },
    { role: "system", content: "Answer briefly." },
    { role: "user", content: "2+2?" },
    { role: "assistant", content: "4" },
  ]);
  assert.equal(result.mediaOnlyExchanges, 1);
});

test("chat fine-tune data counts skipped chats ending with an image-only reply", async () => {
  const messages = storedMessages([
    ["u1", null, "user", "Draw a tree"],
    ["a1", "u1", "assistant", ""],
  ]);
  Object.assign(messages[1], mediaOnlyPrompts["an image"]);
  const result = await loadBuilder({ chat: messages })("openai");
  assert.equal(result.lines.length, 0);
  assert.equal(result.conversations, 0);
  assert.equal(result.skipped, 1);
  assert.equal(result.mediaOnlyExchanges, 1);
});

test("chat fine-tune data counts multiple nontext assistant turns as one skipped exchange", async () => {
  const messages = storedMessages([
    ["u1", null, "user", "Draw a tree"],
    ["a1", "u1", "assistant", ""],
    ["a2", "a1", "assistant", ""],
    ["u2", "a2", "user", "2+2?"],
    ["a3", "u2", "assistant", "4"],
  ]);
  Object.assign(messages[1], mediaOnlyPrompts["an image"]);
  Object.assign(messages[2], mediaOnlyPrompts["an image"]);
  const result = await loadBuilder({ chat: messages })("openai");
  assert.deepEqual(JSON.parse(result.lines[0]).messages, [
    { role: "user", content: "2+2?" },
    { role: "assistant", content: "4" },
  ]);
  assert.equal(result.mediaOnlyExchanges, 1);
});

test("chat fine-tune data does not count a media-only prompt and reply twice", async () => {
  const messages = storedMessages([
    ["u1", null, "user", ""],
    ["a1", "u1", "assistant", ""],
    ["u2", "a1", "user", "2+2?"],
    ["a2", "u2", "assistant", "4"],
  ]);
  Object.assign(messages[0], mediaOnlyPrompts["an image"]);
  Object.assign(messages[1], mediaOnlyPrompts["an image"]);
  const result = await loadBuilder({ chat: messages })("openai");
  assert.deepEqual(JSON.parse(result.lines[0]).messages, [
    { role: "user", content: "2+2?" },
    { role: "assistant", content: "4" },
  ]);
  assert.equal(result.mediaOnlyExchanges, 1);
});
