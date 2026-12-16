// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");

function adapterFunction(name: string): (...args: unknown[]) => unknown {
  const start = ADAPTER.indexOf(`function ${name}(`);
  assert.notEqual(start, -1, `no function ${name}`);
  const end = ADAPTER.indexOf("\n}\n", start) + 2;
  const js = stripTypeScriptTypes(ADAPTER.slice(start, end));
  return new Function(`${js}; return ${name};`)();
}

const image = (src: string) => ({ type: "image", image: src });

test("a model without vision gets the chat's earlier images dropped, not the new one", () => {
  const withoutEarlierImages = adapterFunction("withoutEarlierImages");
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

  const sent = withoutEarlierImages(messages) as typeof messages;

  assert.deepEqual(sent[0].content, [{ type: "text", text: "What color?" }]);
  assert.deepEqual(sent[1].content, [{ type: "text", text: "Red" }]);
  assert.deepEqual(sent[2].attachments, [{ type: "image", content: [] }]);
  assert.equal(sent[4], messages[4]);
  assert.deepEqual(messages[0].content[1], image("red"));
});

test("the image gate refuses only an image in the new message, and drops earlier ones", () => {
  assert.match(
    ADAPTER,
    /const imageBase64 = findLatestUserImageBase64\(\s*generationUserMessage \? \[generationUserMessage\] : \[\],\s*\);/,
  );
  assert.match(
    ADAPTER,
    /dropEarlierImages =\s*imageGateReason !== null && \(isExternalRequest \|\| imageModelLoaded\);/,
  );
  assert.match(
    ADAPTER,
    /boundMcpImageResults\(\s*dropEarlierImages \? withoutEarlierImages\(rawMessages\) : rawMessages,/,
  );
  assert.match(ADAPTER, /if \(imageBase64 && imageGateReason\) \{\s*blockAttachmentRun\(imageGateReason\);/);
});
