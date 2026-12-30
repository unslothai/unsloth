// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const adapter = readSrc("features/chat/api/chat-adapter.ts");
function section(from: string, to: string) {
  const start = adapter.indexOf(from);
  const end = adapter.indexOf(to, start);
  assert.ok(start >= 0 && end > start, from);
  return stripTypeScriptTypes(adapter.slice(start, end));
}

// Run the adapter's actual guard and system-message assembly with hosted
// search and code paused, as they are for a research turn.
const systemPrompt = new Function(
  "providerType", "deepResearchArmed", "user", "createImageEnabled = false",
  `
    const externalProvider = { providerType };
    const providerShipsWebFetch = providerType === "anthropic";
    const webSearchEnabledForThisTurn = false;
    const webFetchEnabledForThisTurn = false;
    const codeExecEnabledForThisTurn = false;
    const hostedImageGenerationForThisTurn = providerType === "openai";
    const selectedImageEditReference = null;
    const outboundMessages = [
      { role: "system", content: "Use metric units." },
      { role: "user", content: user },
    ];
    ${section("const imageGenerationEnabledForThisTurn =", "const residentMediaTools =")}
    ${section("let disabledToolGuard:", "const generationUserMessage =")}
    addSystemInstruction(outboundMessages, disabledToolGuard);
    return outboundMessages[0].content;
  `,
);

for (const provider of ["openai", "anthropic"]) {
  test(`${provider} defers to the research tool's scope only if it is offered`, () => {
    for (const user of ["Hello", "Compare today's prices and cite sources."]) {
      const prompt = systemPrompt(provider, true, user, true);
      assert.match(prompt, /^Use metric units\.\n\n/);
      assert.match(prompt, /if deep_research is available/i);
      assert.match(prompt, /If it is unavailable, explain/);
      assert.match(prompt, /web search.*code execution.*image generation/);
      if (provider === "anthropic") assert.match(prompt, /web fetch/);
      assert.match(prompt, /Do not return tool-call syntax/);
      assert.doesNotMatch(prompt, /Answer from your own knowledge|live data fetch/);
    }
  });

  test(`${provider} retains the disabled-tool guard on ordinary turns`, () => {
    const prompt = systemPrompt(provider, false, "Compare today's prices.");
    assert.match(prompt, /Answer from your own knowledge/);
    assert.match(prompt, /inform the user that you do not have access/);
    assert.doesNotMatch(prompt, /deep_research/);
  });
}

test("OpenAI image generation stays available outside research", () => {
  const prompt = systemPrompt("openai", false, "Draw a map.", true);
  assert.match(prompt, /You may still use image generation/);
  assert.doesNotMatch(prompt, /deep_research/);
});
