// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  readOpenUiPayload,
  stripOpenUiFence,
} from "../src/features/generative-ui/payload.ts";
import { MAX_OPENUI_CHARS } from "../src/features/generative-ui/types.ts";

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
