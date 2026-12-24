// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { modelVisibleMessage } from "../src/features/chat/api/mcp-image.ts";
import { readSrc } from "./helpers/kit.ts";

const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");

function adapterFunction(name: string): (...args: unknown[]) => unknown {
  const start = ADAPTER.indexOf(`function ${name}(`);
  assert.notEqual(start, -1, `no function ${name}`);
  const end = ADAPTER.indexOf("\n}\n", start) + 2;
  const js = stripTypeScriptTypes(ADAPTER.slice(start, end));
  return new Function("modelVisibleMessage", `${js}; return ${name};`)(modelVisibleMessage);
}

const image = (src: string) => ({ type: "image", image: src });

test("a model without vision gets the chat's earlier images dropped, not the new one", () => {
  const omitEarlierImages = adapterFunction("omitEarlierImages");
  const messages = [
    { role: "user", content: [{ type: "text", text: "What color?" }, image("red")] },
    { role: "assistant", content: [{ type: "text", text: "Red" }, image("generated")] },
    {
      role: "user",
      content: [{ type: "text", text: "And this file?" }],
      attachments: [{ type: "image", content: [image("old")] }],
    },
    { role: "assistant", content: [{ type: "text", text: "Blue" }] },
    { role: "user", content: [{ type: "text", text: "Now say hi" }, image("new")] },
  ];

  const sent = [...messages];
  assert.equal(omitEarlierImages(sent), true);

  assert.deepEqual(sent[0].content, [{ type: "text", text: "What color?" }]);
  assert.deepEqual(sent[1].content, [{ type: "text", text: "Red" }]);
  assert.deepEqual(sent[2].attachments, [{ type: "image", content: [] }]);
  assert.equal(sent[4], messages[4]);
  assert.deepEqual(messages[0].content[1], image("red"));
});

test("an image-only earlier message keeps a note so its turn is not dropped", () => {
  const omitEarlierImages = adapterFunction("omitEarlierImages");
  const sent = [
    { role: "user", content: [{ type: "text", text: "Draw a square" }] },
    { role: "assistant", content: [image("generated")] },
    { role: "user", content: [{ type: "text", text: "Now say hi" }] },
  ];
  assert.equal(omitEarlierImages(sent), true);
  assert.deepEqual(sent[1].content, [
    { type: "text", text: "[image omitted: this model cannot view images]" },
  ]);
});

test("the entire current turn is gated, including adjacent prompts and trailing images", () => {
  const omit = adapterFunction("omitEarlierImages");
  const hasImage = adapterFunction("hasImagePart");
  for (const turn of [
    [{ role: "user", content: [image("input")] }, { role: "user", content: [] }],
    [{ role: "user", content: [] }, { role: "assistant", content: [image("reply")] }],
    [{ role: "assistant", content: [image("reply")] }],
    [{ role: "user", content: [], attachments: [{ content: [image("input")] }] }],
  ]) {
    const original = structuredClone(turn);
    assert.equal(omit(turn), false);
    assert.deepEqual(turn, original);
    assert.equal(hasImage(turn), true);
  }
  assert.match(ADAPTER, /dropEarlierImages && omitEarlierImages\(survivingMessages\)/);
  assert.match(ADAPTER, /if \(omittedImages\) \{\s*toast.info/);
});

test("MCP-only images bypass the vision gate without hiding model inputs", () => {
  const hasImage = adapterFunction("hasImagePart");
  const toolImage = { ...image("tool"), mcpToolOnly: true };
  const message = {
    role: "user",
    content: [toolImage],
    attachments: [{ mcpToolOnly: true, content: [image("attachment")] }],
  };
  assert.equal(hasImage([message]), false);
  assert.equal(hasImage([{ ...message, content: [toolImage, image("visible")] }]), true);
});
