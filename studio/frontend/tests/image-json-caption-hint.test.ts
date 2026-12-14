// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import {
  JSON_CAPTION_GUIDE_URL,
  JSON_CAPTION_HINT,
  JSON_CAPTION_INVALID_HINT,
  jsonCaptionNote,
  jsonCaptionTemplate,
  wantsJsonCaption,
} from "../src/features/images/lib/json-caption.ts";

test("only Ideogram 4 asks for JSON captions", () => {
  assert.equal(wantsJsonCaption("ideogram-4"), true);
  for (const family of ["flux.1", "qwen-image-2.1", "minimax-h3-image", "ideogram", "", null, undefined]) {
    assert.equal(wantsJsonCaption(family), false, String(family));
  }
});

test("a plain Ideogram 4 prompt gets the note; JSON, empty and other families do not", () => {
  assert.equal(jsonCaptionNote("ideogram-4", "A red fox in the snow"), "plain");
  assert.equal(jsonCaptionNote("ideogram-4", '  {"compositional_deconstruction":{}}  '), null);
  assert.equal(jsonCaptionNote("ideogram-4", "   "), null);
  assert.equal(jsonCaptionNote("ideogram-4", ""), null);
  // A JSON array or string is not a caption object.
  assert.equal(jsonCaptionNote("ideogram-4", '["a", "b"]'), "plain");
  assert.equal(jsonCaptionNote("ideogram-4", '"a fox"'), "plain");
  // Half-written JSON says so, rather than offering to wrap the broken text again.
  assert.equal(jsonCaptionNote("ideogram-4", '{"high_level_description": "a fox"'), "invalid");
  assert.equal(jsonCaptionNote("flux.1", "A red fox in the snow"), null);
  assert.equal(jsonCaptionNote(null, "A red fox in the snow"), null);
});

test("the template is a compact caption in the verifier's key order with the prompt as the description", () => {
  const text = jsonCaptionTemplate('  A neon sign that says "OPEN 24 HOURS" café  ');
  assert.equal(text.includes("\n"), false);
  assert.equal(text.includes("\\u"), false, "literal non-ASCII, as ensure_ascii=False");
  const caption = JSON.parse(text);
  assert.deepEqual(Object.keys(caption), ["high_level_description", "style_description", "compositional_deconstruction"]);
  assert.equal(caption.high_level_description, 'A neon sign that says "OPEN 24 HOURS" café');
  // Non-photo order: aesthetics, lighting, medium, art_style (exactly one of photo / art_style).
  assert.deepEqual(Object.keys(caption.style_description), ["aesthetics", "lighting", "medium", "art_style"]);
  assert.deepEqual(Object.keys(caption.compositional_deconstruction), ["background", "elements"]);
  assert.deepEqual(caption.compositional_deconstruction.elements, [{ type: "obj", desc: "" }]);
  // The result is a JSON object, so the note goes away once it is applied.
  assert.equal(jsonCaptionNote("ideogram-4", text), null);
});

test("the copy is short, plain and links the upstream guide", () => {
  assert.match(JSON_CAPTION_HINT, /JSON captions/);
  assert.match(JSON_CAPTION_HINT, /blocked by safety filter/);
  assert.equal(JSON_CAPTION_GUIDE_URL, "https://github.com/ideogram-oss/ideogram4/blob/main/docs/prompting.md");
  for (const copy of [JSON_CAPTION_HINT, JSON_CAPTION_INVALID_HINT]) {
    assert.ok(copy.length <= 140, copy);
    assert.doesNotMatch(copy, /—/);
  }
});

test("the images page shows the note under the prompt for a loaded local model only", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /const jsonNote = external \|\| !status\?\.loaded \? null : jsonCaptionNote\(status\.family, prompt\);/);
  assert.match(page, /\{jsonNote && \([\s\S]{0,1600}href=\{JSON_CAPTION_GUIDE_URL\}[\s\S]{0,900}setPrompt\(\(p\) => jsonCaptionTemplate\(p\)\)[\s\S]{0,200}Use JSON template/);
  // Non-blocking: nothing in the generate gate reads it.
  assert.doesNotMatch(page, /disabled=\{[^}]*jsonNote/);
});
