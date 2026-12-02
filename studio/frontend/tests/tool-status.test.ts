// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  NUDGE_TOOL_CALLS_STATUS,
  toolStatusKind,
  toolStatusLabel,
} from "../src/features/chat/utils/tool-status.ts";

test("the nudge status is the exact string the backend sends", () => {
  // Mirrors tool_call_parser.py; a reword on either side must break here.
  assert.equal(NUDGE_TOOL_CALLS_STATUS, "Nudging tool calls");
  assert.equal(toolStatusKind(NUDGE_TOOL_CALLS_STATUS), "nudge");
});

test("sandbox tools keep the terminal glyph", () => {
  for (const status of [
    "Running Python: print(1)",
    "Running Python...",
    "Running: ls -la",
    "Running command...",
    "Editing: chart.py",
    "Editing file...",
  ]) {
    assert.equal(toolStatusKind(status), "terminal", status);
  }
});

test("search and page-reading statuses keep the globe", () => {
  for (const status of [
    "Searching: red square",
    "Reading: unsloth.ai",
    "Reading page...",
    "Searching documents: quarterly report",
  ]) {
    assert.equal(toolStatusKind(status), "web", status);
  }
});

test("media tools use image and video glyphs", () => {
  for (const status of [
    "Calling: Unsloth · generate_image",
    "Generating image: A mountain cabin",
    "Viewing image: result.png",
  ]) {
    assert.equal(toolStatusKind(status), "image", status);
  }
  assert.equal(toolStatusKind("Calling: Media · generate_video"), "video");
  assert.equal(toolStatusKind("Generating video: A mountain cabin"), "video");
});

test("generic calls use the neutral tool glyph", () => {
  assert.equal(toolStatusKind("Calling: get_weather"), "tool");
  assert.equal(toolStatusKind("Calling: Weather · get_forecast"), "tool");
});

test("a status that merely mentions nudging is not the nudge itself", () => {
  assert.equal(toolStatusKind("Calling: Nudging tool calls"), "tool");
  assert.equal(toolStatusKind("Nudging tool calls again"), "web");
});

test("running tool labels show the action without the server name", () => {
  assert.equal(
    toolStatusLabel("Calling: Unsloth · generate_image"),
    "Generating image",
  );
  assert.equal(
    toolStatusLabel("Calling: Media · workspace · generate_video"),
    "Generating video",
  );
  assert.equal(toolStatusLabel("Calling: Weather · get_forecast"), "Get forecast");
  assert.equal(toolStatusLabel("Calling: get_weather"), "Get weather");
});

test("other status descriptions keep their details", () => {
  for (const status of [
    "Nudging tool calls",
    "Running Python: print(1)",
    "Searching: red square",
    "Waiting for approval: Weather · get_forecast",
  ]) {
    assert.equal(toolStatusLabel(status), status);
  }
});
