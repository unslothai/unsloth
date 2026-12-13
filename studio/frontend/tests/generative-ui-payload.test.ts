// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  readOpenUiPayload,
  stripOpenUiFence,
} from "../src/features/generative-ui/payload.ts";
import { readFileSync } from "node:fs";
import {
  isOpenUiAccepted,
  MAX_OPENUI_CHARS,
  OPENUI_ACCEPTED_RESULT,
} from "../src/features/generative-ui/types.ts";

test("reads a plain ui argument", () => {
  const result = readOpenUiPayload({
    ui: 'root = Stack([TextContent("hello")])',
  });
  assert.equal(result.error, null);
  assert.match(result.ui, /root = Stack/);
});

test("strips a markdown fence the model was told not to add", () => {
  const result = readOpenUiPayload({
    ui: '```openui\nroot = Stack([title])\ntitle = TextContent("hi")\n```',
  });
  assert.equal(result.error, null);
  assert.equal(result.ui, 'root = Stack([title])\ntitle = TextContent("hi")');
});

test("accepts code and openui as near-miss keys", () => {
  assert.equal(
    readOpenUiPayload({ code: "root = Stack([])" }).ui,
    "root = Stack([])",
  );
  assert.equal(
    readOpenUiPayload({ openui: "root = Stack([])" }).ui,
    "root = Stack([])",
  );
});

test("rejects missing, empty, non-object and oversized payloads", () => {
  assert.match(readOpenUiPayload(null).error ?? "", /not an object/);
  assert.match(readOpenUiPayload({}).error ?? "", /no ui string/);
  assert.match(readOpenUiPayload({ ui: "   " }).error ?? "", /empty/);
  assert.match(
    readOpenUiPayload({ ui: "x".repeat(MAX_OPENUI_CHARS + 1) }).error ?? "",
    /too large/,
  );
  assert.match(
    readOpenUiPayload({ ui: "root = Stack([])\u0000" }).error ?? "",
    /invalid character/,
  );
});

test("fence stripping leaves ordinary text alone", () => {
  assert.equal(stripOpenUiFence("root = Stack([])"), "root = Stack([])");
  assert.equal(
    stripOpenUiFence("```\nroot = Stack([])\n```"),
    "root = Stack([])",
  );
});

test("only the server's acceptance receipt authorizes a settled interface", () => {
  const backend = (file: string) =>
    readFileSync(new URL(`../../backend/core/inference/${file}`, import.meta.url), "utf8");
  // The backend writes this receipt; a reworded receipt must fail here, not silently hide every interface.
  assert.ok(backend("tools.py").includes(JSON.stringify(OPENUI_ACCEPTED_RESULT).slice(1, -1)));
  assert.equal(isOpenUiAccepted(`${OPENUI_ACCEPTED_RESULT} Rendering and calculations are unverified.`), true);
  const loop = backend("studio_tool_loop.py");
  for (const name of ["_TOOL_BUDGET_EXHAUSTED", "_TOOL_CHOICE_NONE", "_TOOL_CANCELLED", "_TOOL_TRUNCATED"]) {
    const receipt = loop.split(`${name} = (`)[1]!.split("\n)")[0]!;
    const text = [...receipt.matchAll(/(["'])((?:\\.|(?!\1).)*)\1/g)].map(m => m[2]).join("");
    assert.ok(text.startsWith("Unsloth "), name);
    assert.equal(isOpenUiAccepted(text), false, name);
  }
  for (const result of [
    undefined, null, "", 42, { ok: true }, [OPENUI_ACCEPTED_RESULT],
    "OpenUI submission skipped.",
    "Error: render_openui program rejected: chart values 999.99 do not appear",
    "Unsloth did not execute this tool call because the tool is disabled.",
    "render_openui is closed for this response.",
    `Note: ${OPENUI_ACCEPTED_RESULT}`,
    OPENUI_ACCEPTED_RESULT.toLowerCase(),
  ]) {
    assert.equal(isOpenUiAccepted(result), false, String(result));
  }
});
