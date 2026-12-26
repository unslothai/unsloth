// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import ts from "./helpers/typescript.mjs";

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
    "function serializeAssistantReplayMessages() { throw new Error('not under test'); }",
    liftAdapterFunction("function collectTextParts("),
    liftAdapterFunction("function collectImageParts("),
    liftAdapterFunction("function buildReplayContent("),
    liftAdapterFunction("function toOpenAIMessages("),
    "return { toOpenAIMessages };",
  ].join("\n\n"),
  { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
).outputText;

const { toOpenAIMessages } = new Function(serializeJs)() as {
  toOpenAIMessages: (
    message: unknown,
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
