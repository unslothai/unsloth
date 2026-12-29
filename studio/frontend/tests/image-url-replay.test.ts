// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import ts from "./helpers/typescript.mjs";

import { isHiddenRoleplayTurn } from "../src/features/characters/meta.ts";
import { readSrc } from "./helpers/kit.ts";

const adapterSource = readSrc("features/chat/api/chat-adapter.ts");

function liftAdapterFunction(opener: string): string {
  const start = adapterSource.indexOf(opener);
  assert.ok(start >= 0, `${opener} is no longer defined in chat-adapter.ts`);
  const end = adapterSource.indexOf("\n}", start);
  assert.ok(end > start, `could not find the end of ${opener}`);
  return adapterSource.slice(start, end + 2);
}

const serializeJs = ts.transpileModule(
  [
    "function modelVisibleMessage(message) { return message; }",
    "function serializeAssistantReplayMessages(message) { return [{ role: 'assistant', content: collectTextParts(message).join('\\n') }]; }",
    "function fillStoppedAssistantReplay(_message, serialized) { return serialized; }",
    liftAdapterFunction("function collectTextParts("),
    liftAdapterFunction("function collectImageParts("),
    liftAdapterFunction("function buildReplayContent("),
    liftAdapterFunction("function toOpenAIMessages("),
    "return { toOpenAIMessages };",
  ].join("\n\n"),
  { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
).outputText;

const { toOpenAIMessages } = new Function("isHiddenRoleplayTurn", serializeJs)(isHiddenRoleplayTurn) as {
  toOpenAIMessages: (
    message: unknown,
    includeReasoningContent?: boolean,
    expandGeminiContinuations?: boolean,
    includeMessageTimestamps?: boolean,
  ) => Array<{ role: string; content: unknown }>;
};

function replayedImageUrl(image: string): string {
  const [serialized] = toOpenAIMessages({
    role: "user",
    content: [
      { type: "text", text: "what is this?" },
      { type: "image", image },
    ],
  });
  const parts = serialized.content as Array<{
    type: string;
    image_url?: { url: string };
  }>;
  return parts[1].image_url!.url;
}

test("an imported https image is replayed as the same url", () => {
  const url = "https://example.com/photos/cat.jpg";
  assert.equal(replayedImageUrl(url), url);
});

test("an http image url is replayed unchanged too", () => {
  const url = "HTTP://example.com/cat.png";
  assert.equal(replayedImageUrl(url), url);
});

test("a data url image is replayed unchanged", () => {
  const url = "data:image/jpeg;base64,aGVsbG8=";
  assert.equal(replayedImageUrl(url), url);
});

test("bare base64 is still wrapped as a png data url", () => {
  assert.equal(replayedImageUrl("aGVsbG8="), "data:image/png;base64,aGVsbG8=");
});

const { firstLonePicture } = new Function(
  ts.transpileModule(
    [
      liftAdapterFunction("function isMcpImageToolResult("),
      "function modelVisibleMessage(message) { return message; }",
      liftAdapterFunction("function collectImageParts("),
      liftAdapterFunction("function hasImagePart("),
      liftAdapterFunction("function firstLonePicture("),
      "return { firstLonePicture };",
    ].join("\n\n"),
    { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
  ).outputText,
)() as { firstLonePicture: (messages: unknown[], model: string) => { id: string } | undefined };

const GEMMA = "unsloth/gemma-4-E2B-it-GGUF";
const text = { type: "text", text: "what is this?" };
const photo = { type: "image", content: [{ type: "image", image: "aGk=" }] };
const paper = { type: "document", content: [{ type: "text", text: "[PDF: notes.pdf]" }] };
const said = { id: "said", role: "user", content: [text] };
const asked = (id: string, ...attachments: unknown[]) => ({ id, role: "user", content: [text], attachments });
const lone = (chat: unknown[], model = GEMMA) => firstLonePicture(chat, model)?.id;

test("Gemma 4 gets the first picture of a chat before its question", () => {
  assert.equal(lone([said, asked("a", photo), said, asked("b", photo)]), "a");
  assert.equal(lone([said]), undefined);
  for (const model of ["unsloth/Qwen3.5-0.8B-GGUF", "external::p::gpt-5", "unsloth/gemma-3-4b-it-GGUF"]) {
    assert.equal(lone([asked("a", photo)], model), undefined);
  }
  assert.match(adapterSource, /firstLonePicture\(survivingMessages, params\.checkpoint\)/);
  assert.match(adapterSource, /message\.id === lonePicture\.id[^{]*\{\s*turn\.content\.sort\(/);
});

test("a picture beside another file, or after one the chat already showed, stays after its question", () => {
  for (const other of [paper, photo]) assert.equal(lone([asked("a", photo, other), asked("b", photo)]), undefined);
  const drawn = { id: "drawn", role: "assistant", content: [text, { type: "image", image: "aGk=" }] };
  const opened = {
    id: "opened",
    role: "assistant",
    content: [{ type: "tool-call", toolName: "view_image", result: { text: "Opened a.png.", images: [{ data: "aGk=", mimeType: "image/png" }] } }],
  };
  for (const shown of [drawn, opened]) assert.equal(lone([shown, asked("a", photo)]), undefined);
});

const sentAt = "2026-12-25T01:30:00.000Z";
const datedUser = {
  role: "user",
  createdAt: new Date(sentAt),
  content: [{ type: "text", text: "What did we decide yesterday?" }],
};

const timestamped = (message: unknown, enabled = true) =>
  toOpenAIMessages(message, false, false, enabled)[0];

test("user send times are opt-in and do not modify the original chat", () => {
  const original = structuredClone(datedUser);
  assert.equal(timestamped(datedUser, false).content, datedUser.content[0].text);
  assert.equal(
    timestamped(datedUser).content,
    `[Sent at ${sentAt}]\n${datedUser.content[0].text}`,
  );
  assert.deepEqual(datedUser, original);
});

test("reloaded and retried messages retain their original timestamp across time zones", () => {
  const reloaded = {
    ...datedUser,
    createdAt: new Date(datedUser.createdAt.getTime()),
  };
  const sameInstant = { ...datedUser, createdAt: new Date("2026-12-24T17:30:00-08:00") };
  const before = [timestamped(datedUser)];
  const after = [
    timestamped(reloaded),
    timestamped({ ...datedUser, createdAt: new Date("2026-12-26T01:30:00Z") }),
  ];
  assert.deepEqual(after.slice(0, 1), before);
  assert.deepEqual(timestamped(sameInstant), before[0]);
  assert.notEqual(after[1].content, before[0].content);
  assert.match(String(before[0].content), /2026-12-25T01:30:00.000Z/);
});

test("unknown dates and synthetic roleplay turns are not assigned fabricated send times", () => {
  const skipped = [
    { ...datedUser, createdAt: undefined },
    { ...datedUser, createdAt: new Date(NaN) },
    { ...datedUser, createdAt: new Date(0) },
    { ...datedUser, metadata: { custom: { roleplay: { kind: "opening" } } } },
    { ...datedUser, metadata: { custom: { roleplay: { kind: "turn", speakerId: "character" } } } },
    { ...datedUser, role: "system" },
    { ...datedUser, role: "assistant" },
  ];
  for (const message of skipped) {
    assert.deepEqual(timestamped(message), timestamped(message, false));
  }
});

test("timestamped image and attachment messages keep their original media and text", () => {
  const message = {
    ...datedUser,
    content: [{ type: "image", image: "https://example.com/image.jpg" }],
    attachments: [{ content: [{ type: "text", text: "Attachment text" }] }],
  };
  const original = structuredClone(message);
  assert.deepEqual(timestamped(message).content, [
    { type: "text", text: `[Sent at ${sentAt}]\nAttachment text` },
    { type: "image_url", image_url: { url: "https://example.com/image.jpg" } },
  ]);
  assert.deepEqual(message, original);
  assert.deepEqual(timestamped({ ...message, attachments: [] }).content, [
    { type: "text", text: `[Sent at ${sentAt}]` },
    { type: "image_url", image_url: { url: "https://example.com/image.jpg" } },
  ]);
});

test("local token counting serializes the same timestamped history as a chat send", async () => {
  let enabled = false;
  const buildCount = new Function(
    "toOpenAIMessages",
    "getIncludeMessageTimestamps",
    ts.transpileModule(
      [
        "const useChatRuntimeStore = { getState: () => ({ params: {}, models: [] }) };",
        "const useChatPreferencesStore = { getState: () => ({ includeMessageTimestamps: getIncludeMessageTimestamps() }) };",
        "const localTargetReadsImages = () => true;",
        "const compactingLlamaCppChat = () => false;",
        "const boundMcpImageResults = (messages) => messages;",
        "const pruneOutboundHistory = (messages) => messages;",
        "const addNamedLines = () => {};",
        "const prepareCharacterCountRun = async () => null;",
        "const characterOutbound = (_run, messages) => messages;",
        "const localCountChatInstructions = async () => '';",
        "const studioToolHistoryRequestFieldsAfterReplay = () => ({});",
        adapterSource.slice(
          adapterSource.indexOf("async function buildLocalTokenCountHistory("),
          adapterSource.indexOf("async function localCountChatInstructions("),
        ),
        "return buildLocalTokenCountHistory;",
      ].join("\n"),
      { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
    ).outputText,
  )(toOpenAIMessages, () => enabled) as (
    messages: unknown[],
    threadId?: string,
  ) => Promise<{ messages: unknown[] }>;
  assert.deepEqual((await buildCount([datedUser])).messages, [timestamped(datedUser, false)]);
  enabled = true;
  assert.deepEqual((await buildCount([datedUser])).messages, [timestamped(datedUser)]);
  assert.match(
    adapterSource,
    /characterOutbound\(characterRun, renderedMessages\)[\s\S]*?isGeminiApiProviderType\(externalProvider\?\.providerType\),\s*includeMessageTimestamps,/,
  );
});
