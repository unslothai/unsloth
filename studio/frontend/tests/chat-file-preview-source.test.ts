// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  MAX_TEXT_PREVIEW_BYTES,
  chatFilePreviewKind,
  chatFilePreviewSource,
  inlineImageExceedsLimit,
} from "../src/features/chat/lib/chat-file-preview-source.ts";
import type { ChatFile } from "../src/features/chat/lib/chat-files.ts";

const image: ChatFile = { id: "img", kind: "image", name: "view.png", messageId: null, prompt: null };
const previewPath = (name: string) =>
  chatFilePreviewSource({ ...image, sandbox: { sessionId: "chat", name } });

test("preview uses the original sandbox path, including nested folders and URL punctuation", () => {
  assert.equal(previewPath("tmp/plot #1.PNG"), "/api/inference/sandbox/chat/tmp/plot%20%231.PNG");
  assert.equal(previewPath("tmp/../plot.png"), null);
  assert.equal(previewPath("tmp/plot.svg"), null);
});

test("only inline raster image data can bypass the authenticated sandbox loader", () => {
  const png = "data:image/png;base64,AA==";
  assert.equal(chatFilePreviewSource({ ...image, dataUrl: png }), png);
  for (const url of [
    "https://example.com/plot.png",
    "data:image/svg+xml,<svg/>",
    "data:text/html,test",
  ]) {
    assert.equal(chatFilePreviewSource({ ...image, dataUrl: url }), null);
  }
  assert.equal(chatFilePreviewSource({ ...image, kind: "file", dataUrl: png }), null);
});

test("inline previews accept images at the byte limit and reject larger payloads before decoding", () => {
  for (const [payload, bytes] of [
    [";base64,YQ==", 1],
    [";BASE64,YWI=", 2],
    [";base64,YWJj", 3],
    [",%00%01%02", 3],
    [",%G1%", 4],
    [",a🌱", 5],
    [",Kſ", 5],
  ] as const) {
    const source = `data:image/png${payload}`;
    assert.equal(inlineImageExceedsLimit(source, bytes), false);
    assert.equal(inlineImageExceedsLimit(source, bytes - 1), true);
  }
});

test("the Files popover previews images, snippets, pages and readable sandbox files only", () => {
  const sandbox = (name: string, sizeBytes?: number) =>
    chatFilePreviewKind({
      ...image,
      kind: "file",
      name,
      sizeBytes,
      sandbox: { sessionId: "chat", name },
    });
  assert.equal(chatFilePreviewKind({ ...image, sandbox: { sessionId: "chat", name: "a.png" } }), "image");
  assert.equal(chatFilePreviewKind({ ...image, kind: "code", text: "x = 1" }), "text");
  assert.equal(chatFilePreviewKind({ ...image, kind: "html", text: "<p></p>" }), "html");
  assert.equal(sandbox("game.html"), "html");
  assert.equal(sandbox("nested/train.py"), "text");
  assert.equal(sandbox("notes.md", MAX_TEXT_PREVIEW_BYTES), "text");
  assert.equal(sandbox("huge.log", MAX_TEXT_PREVIEW_BYTES + 1), null);
  assert.equal(sandbox("model.gguf"), null);
  assert.equal(sandbox("archive.zip"), null);
  // An image the loader refuses (an SVG) is not read as text either.
  assert.equal(chatFilePreviewKind({ ...image, kind: "image", dataUrl: "data:image/svg+xml,<svg/>" }), null);
});
