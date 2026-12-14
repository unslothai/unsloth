// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import {
  JSON_CAPTION_GUIDE_URL,
  JSON_CAPTION_HINT,
  JSON_CAPTION_INVALID_HINT,
  JSON_CAPTION_PLACEHOLDERS,
  JSON_CAPTION_UNFILLED_HINT,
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
  // A filled caption (one of the captions that rendered on the official code and Studio) gets no note.
  const filled = JSON.stringify({
    high_level_description: "A golden retriever riding a skateboard down a sunny sidewalk.",
    style_description: { aesthetics: "warm, playful", lighting: "afternoon sun", photo: "85mm", medium: "photograph",
      color_palette: ["#F5C542", "#87CEEB"] },
    compositional_deconstruction: { background: "A suburban sidewalk.", elements: [
      { type: "obj", bbox: [200, 300, 800, 900], desc: "A golden retriever on a red skateboard." }] },
  });
  assert.equal(jsonCaptionNote("ideogram-4", `  ${filled}  `), null);
  // style_description is optional in the schema; a filled composition alone is enough.
  assert.equal(jsonCaptionNote("ideogram-4",
    '{"compositional_deconstruction":{"background":"A diner at night.","elements":[{"type":"text","text":"OPEN","desc":""}]}}'), null);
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
  // Placeholders the user replaces; until then the note stays, worded for the empty fields.
  assert.deepEqual(caption.style_description, {
    aesthetics: JSON_CAPTION_PLACEHOLDERS.aesthetics, lighting: JSON_CAPTION_PLACEHOLDERS.lighting,
    medium: JSON_CAPTION_PLACEHOLDERS.medium, art_style: JSON_CAPTION_PLACEHOLDERS.art_style,
  });
  assert.deepEqual(caption.compositional_deconstruction.elements, [{ type: "obj", desc: JSON_CAPTION_PLACEHOLDERS.desc }]);
  assert.equal(jsonCaptionNote("ideogram-4", text), "unfilled");
});

test("a caption with only a description keeps the note until style and elements are filled in", () => {
  const fill = (c: Record<string, any>) => JSON.stringify(c);
  const base = () => JSON.parse(jsonCaptionTemplate("A fox in the snow"));
  // Only the description (the measured 8/8 safety-card case), empty strings, or missing sections.
  assert.equal(jsonCaptionNote("ideogram-4", '{"high_level_description":"A fox in the snow"}'), "unfilled");
  assert.equal(jsonCaptionNote("ideogram-4", '{"compositional_deconstruction":{}}'), "unfilled");
  assert.equal(jsonCaptionNote("ideogram-4", fill({ high_level_description: "x", style_description: { aesthetics: "",
    lighting: "", medium: "", art_style: "" }, compositional_deconstruction: { background: "", elements: [{ type: "obj", desc: "" }] } })), "unfilled");
  // Filling only part of it still warns: style left, then background left, then no element described.
  let c = base();
  c.compositional_deconstruction = { background: "Snowy pine forest at dusk.", elements: [{ type: "obj", desc: "A red fox." }] };
  assert.equal(jsonCaptionNote("ideogram-4", fill(c)), "unfilled");
  c.style_description = { aesthetics: "calm", lighting: "blue hour", medium: "illustration", art_style: "gouache" };
  assert.equal(jsonCaptionNote("ideogram-4", fill(c)), null);
  c.compositional_deconstruction.background = "  ";
  assert.equal(jsonCaptionNote("ideogram-4", fill(c)), "unfilled");
  c.compositional_deconstruction = { background: "Snowy pine forest.", elements: [] };
  assert.equal(jsonCaptionNote("ideogram-4", fill(c)), "unfilled");
  // A placeholder the user edited but left in brackets still counts as unfilled.
  c.compositional_deconstruction = { background: "Snowy pine forest.", elements: [{ type: "obj", desc: "<a fox>" }] };
  assert.equal(jsonCaptionNote("ideogram-4", fill(c)), "unfilled");
  // Other families never see it.
  assert.equal(jsonCaptionNote("flux.1", '{"high_level_description":"A fox"}'), null);
});

test("the copy is short, plain and links the upstream guide", () => {
  assert.match(JSON_CAPTION_HINT, /JSON captions/);
  assert.match(JSON_CAPTION_HINT, /blocked by safety filter/);
  assert.equal(JSON_CAPTION_GUIDE_URL, "https://github.com/ideogram-oss/ideogram4/blob/main/docs/prompting.md");
  assert.match(JSON_CAPTION_UNFILLED_HINT, /style_description[\s\S]*elements[\s\S]*safety card/);
  for (const copy of [JSON_CAPTION_HINT, JSON_CAPTION_INVALID_HINT, JSON_CAPTION_UNFILLED_HINT]) {
    assert.ok(copy.length <= 160, copy);
    assert.doesNotMatch(copy, /—/);
  }
});

test("the images page shows the note under the prompt for a loaded local model only", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /const jsonNote = external \|\| !status\?\.loaded \? null : jsonCaptionNote\(status\.family, prompt\);/);
  assert.match(page, /jsonNote === "unfilled"\s*\? JSON_CAPTION_UNFILLED_HINT/);
  assert.match(page, /\{jsonNote && \([\s\S]{0,1600}href=\{JSON_CAPTION_GUIDE_URL\}[\s\S]{0,900}setPrompt\(\(p\) => jsonCaptionTemplate\(p\)\)[\s\S]{0,200}Use JSON template/);
  // Non-blocking: nothing in the generate gate reads it.
  assert.doesNotMatch(page, /disabled=\{[^}]*jsonNote/);
});
