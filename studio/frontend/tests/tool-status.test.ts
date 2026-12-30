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


test("admission waits keep the clock glyph", () => {
  assert.equal(toolStatusKind("Waiting for shared context capacity"), "queue");
  assert.equal(toolStatusKind("Waiting for a serving slot"), "queue");
});

test("recognizable web search and browser statuses use the globe", () => {
  for (const status of [
    "Searching: red square",
    "Reading: unsloth.ai",
    "Reading page...",
    "Finding images: clouds",
    "Reading the page",
    "Running a script on the page",
    "Listing browser tabs",
    "Calling: web_search",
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

test("computer use and approval have distinct glyphs", () => {
  assert.equal(toolStatusKind("Using the computer"), "computer");
  assert.equal(toolStatusKind("Looking at the screen (+2 more)"), "computer");
  assert.equal(toolStatusKind("Waiting for approval: Python"), "approval");
  assert.equal(
    toolStatusKind("Waiting for approval: Weather · get_forecast"),
    "approval",
  );
});

test("unclassified tool activity uses the neutral tool glyph", () => {
  for (const status of [
    "Calling: get_weather",
    "Calling: Weather · get_forecast",
    "Calling: search_knowledge_base",
    "Searching documents: quarterly report",
    "Calling: read_skill",
    "Calling: update_memory",
    "Calling: render_html",
    "Opening: report.pdf",
    "Typing",
    "Clicking: Save",
    "Running another tool",
  ]) {
    assert.equal(toolStatusKind(status), "tool", status);
  }
});

test("a status that merely mentions nudging is not the nudge itself", () => {
  assert.equal(toolStatusKind("Calling: Nudging tool calls"), "tool");
  assert.equal(toolStatusKind("Nudging tool calls again"), "tool");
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
  assert.equal(toolStatusKind("Editing picture: make it night"), "image");
  assert.equal(toolStatusLabel("Editing picture: make it night"), "Editing picture");
  assert.equal(toolStatusLabel("Calling: Weather · get_forecast"), "Get forecast");
  assert.equal(toolStatusLabel("Calling: get_weather"), "Get weather");
});

test("terminal and Python labels describe the action without the code preview", () => {
  assert.equal(toolStatusLabel("Running Python: print(1)"), "Running Python");
  assert.equal(toolStatusLabel("Running Python..."), "Running Python");
  assert.equal(toolStatusLabel("Running: ls -la"), "Running command");
  assert.equal(toolStatusLabel("Running command..."), "Running command");
});

test("media generation and browser typing labels omit argument previews", () => {
  assert.equal(
    toolStatusLabel("Generating image: A mountain cabin beside a lake"),
    "Generating image",
  );
  assert.equal(
    toolStatusLabel("Generating video: A mountain cabin beside a lake"),
    "Generating video",
  );
  assert.equal(toolStatusLabel("Typing: Text being entered on the page"), "Typing");
});

test("other status descriptions keep their details", () => {
  for (const status of [
    "Nudging tool calls",
    "Editing: chart.py",
    "Searching: red square",
    "Waiting for approval: Weather · get_forecast",
  ]) {
    assert.equal(toolStatusLabel(status), status);
  }
});
