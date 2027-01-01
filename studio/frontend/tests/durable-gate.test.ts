// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const {
  BROWSER_EXECUTED_TOOLS,
  isDurableRunCandidate,
  noteRequestNotStored,
  requestIsNotStored,
  turnRequiresLegacyStream,
} = await import("../src/features/chat/api/durable-gate.ts");

// A turn stays durable unless a browser-executed tool is enabled; requestPayload.tools is not that.

test("a local agentic turn with server-executed tools stays durable", () => {
  assert.equal(
    turnRequiresLegacyStream({
      enable_tools: true,
      enabled_tools: ["web_search", "python", "terminal", "edit_file"],
    }),
    false,
  );
});

test("a passthrough turn carrying the caller's schema catalog stays durable", () => {
  assert.equal(
    turnRequiresLegacyStream({
      enable_tools: true,
      enabled_tools: ["web_search"],
      tools: [{ type: "function", function: { name: "get_weather" } }],
    }),
    false,
  );
});

test("a plain text turn stays durable", () => {
  assert.equal(turnRequiresLegacyStream({ enable_tools: false }), false);
});

test("only a browser-executed tool forces the legacy stream", () => {
  // The browser tools drive this tab's browser panel, so the turn can't outlive it.
  assert.ok(BROWSER_EXECUTED_TOOLS.has("browser_click"));
  assert.ok(BROWSER_EXECUTED_TOOLS.has("browser_screenshot"));
  assert.ok(![...BROWSER_EXECUTED_TOOLS].some((name) => !name.startsWith("browser_")));
  assert.equal(
    turnRequiresLegacyStream({ enable_tools: true, enabled_tools: ["web_search", "browser_navigate"] }),
    true,
  );
});

const durableTurn = {
  externalKeyInBrowser: false,
  modelIsAudio: false,
  loadedIsDiffusion: false,
  turnCarriesMedia: false,
  continuation: false,
  threadId: "thread-1",
  incognito: false,
  assistantMessageId: "assistant-1",
  hasUserMessage: true,
};

test("a plain text turn on a persisted thread is a durable-run candidate", () => {
  assert.equal(isDurableRunCandidate(durableTurn), true);
});

const legacyCases: [string, Record<string, unknown>, string][] = [
  [
    "a connection turn whose key lives only in this browser",
    { externalKeyInBrowser: true },
    "a run persists its request, so it cannot carry the browser's key",
  ],
  [
    "an audio model",
    { modelIsAudio: true },
    "audio runs on its own path regardless of the gate",
  ],
  [
    "a loaded diffusion model",
    { loadedIsDiffusion: true },
    "the diffusion path has no durable run to join",
  ],
  [
    "THIS turn carrying an attachment",
    { turnCarriesMedia: true },
    "a media turn stays subscriber-owned; a text follow-up to an earlier screenshot must NOT (see the next case)",
  ],
  [
    "a continuation",
    { continuation: true },
    "the seeded partial is autosaved before the request starts, and admission 409s a placeholder that already has content",
  ],
  [
    "an incognito thread",
    { incognito: true },
    "an incognito run has no stored history to resume from",
  ],
  [
    "no thread to reattach to",
    { threadId: undefined },
    "a durable run is found again by its thread; with none, nothing reattaches",
  ],
  [
    "no assistant message to write into",
    { assistantMessageId: null },
    "a follower needs a row to resume, not invent one",
  ],
  [
    "no user message for the run to answer",
    { hasUserMessage: false },
    "there is no turn yet, so nothing survives the tab closing",
  ],
];

for (const [name, override, why] of legacyCases) {
  test(`${name} stays on the subscriber-owned stream`, () => {
    assert.equal(
      isDurableRunCandidate({ ...durableTurn, ...override }),
      false,
      `${name}: ${why}`,
    );
  });
}

test("a connection turn whose key the server holds is a durable-run candidate", () => {
  assert.equal(isDurableRunCandidate({ ...durableTurn, externalKeyInBrowser: false }), true);
});

test("the gate reads the turn's own media, never the thread's history", () => {
  assert.equal(isDurableRunCandidate({ ...durableTurn, turnCarriesMedia: false }), true);
});

test("a long chat the server would not store is not offered again until it is shorter", () => {
  const sent = (length: number, size = 200_000) => ({
    messages: Array.from({ length }, () => ({
      role: "assistant",
      tool_calls: [{ function: { arguments: "x".repeat(size) } }],
    })),
  });
  assert.equal(requestIsNotStored("t1", sent(10)), false);
  noteRequestNotStored("t1", sent(10));
  assert.equal(requestIsNotStored("t1", sent(10)), true);
  assert.equal(requestIsNotStored("t1", sent(12)), true);
  assert.equal(requestIsNotStored("t2", sent(12)), false);
  noteRequestNotStored("t4", sent(10));
  assert.equal(requestIsNotStored("t4", sent(50, 100)), false);
  assert.equal(requestIsNotStored("t1", sent(9)), false);
  assert.equal(requestIsNotStored("t1", sent(12)), false);
  noteRequestNotStored("t3", sent(10, 10));
  assert.equal(requestIsNotStored("t3", sent(10, 10)), false);
});

test("a chat above the server's limit is not offered at all", () => {
  const routes = readFileSync(new URL("../../backend/routes/chat_generation_runs.py", import.meta.url), "utf8");
  const limit = Number(/^_ENVELOPE_MAX_JSON_CHARS = ([\d_]+)$/m.exec(routes)?.[1].replaceAll("_", ""));
  const sent = (chars: number, char = "x") => ({
    messages: [{ role: "assistant", tool_calls: [{ function: { arguments: char.repeat(chars) } }] }],
  });
  assert.equal(requestIsNotStored("new", sent(limit)), false);
  assert.equal(requestIsNotStored("new", sent(limit + 1)), true);
  assert.equal(requestIsNotStored("new", sent(limit, "\u{1f600}")), false);
  assert.equal(requestIsNotStored("new", sent(limit + 1, "\u{1f600}")), true);
});
