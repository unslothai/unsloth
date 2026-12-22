// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { pathMatches, pathStartsWith, plusSearchMatches } from "../src/components/assistant-ui/plus-search-match.ts";
import { rankMentionSkills } from "../src/components/assistant-ui/skill-mention-token.ts";

// Each row's searchable text: its label, English name and keywords, as matchesPlusQuery joins them.
const WEB = "Web search Web search internet browse google online";
const IMAGE =
  "Create image Create image picture image generate draw art visualize mcp";
const RESEARCH = "Deep research Deep research research report sources";
const TOOLS = "Tools Tools code python terminal run execute";
const PERMISSIONS = "Tool permissions sandbox approve access";

test("spacing and punctuation do not matter", () => {
  for (const query of [
    "websearch",
    "WebSearch",
    "web-search",
    "web search",
    "web   search",
    "websea",
  ]) {
    assert.ok(plusSearchMatches(WEB, query), query);
  }
  assert.ok(plusSearchMatches(RESEARCH, "deepresearch"));
  assert.ok(plusSearchMatches(IMAGE, "createimage"));
});

// The panel searches per keystroke and closes on no match, so every prefix on the way must match too.
const typedOut = (text: string, query: string, label?: string) =>
  [...query].every((_, i) =>
    plusSearchMatches(text, query.slice(0, i + 1), label),
  );

test("a slip survives every keystroke of the way, not just the finished word", () => {
  assert.ok(typedOut(WEB, "serch", "Web search Web search"));
  assert.ok(typedOut(IMAGE, "imgae", "Create image Create image"));
  assert.ok(typedOut(RESEARCH, "reserch", "Deep research Deep research"));
  assert.ok(typedOut(WEB, "websearch", "Web search Web search"));
});

test("one typo in a longer word still matches, whole or half typed", () => {
  assert.ok(plusSearchMatches(WEB, "serch"));
  assert.ok(plusSearchMatches(WEB, "web serch"));
  assert.ok(plusSearchMatches(IMAGE, "imgae"));
  assert.ok(plusSearchMatches(RESEARCH, "reserch"));
  assert.ok(plusSearchMatches(RESEARCH, "reserc"));
});

test("short words and real misses stay exact", () => {
  assert.ok(plusSearchMatches(TOOLS, "code"));
  assert.ok(!plusSearchMatches(PERMISSIONS, "mode"));
  assert.ok(
    !plusSearchMatches(WEB, "set", "Web search Web search"),
    "3 letters: no typo leeway",
  );
  assert.ok(
    !plusSearchMatches(TOOLS, "wb", "Tools Tools"),
    "2 letters never abbreviate",
  );
  assert.ok(!plusSearchMatches(WEB, "image"));
  assert.ok(!plusSearchMatches(WEB, "zzqq"));
  assert.ok(!plusSearchMatches(TOOLS, "web search"));
  assert.ok(plusSearchMatches(WEB, ""));
});

test("skill names match with their hyphens left out", () => {
  const skill = (name: string) => ({
    name,
    description: "",
    valid: true,
    shadowed: false,
    enabled: true,
  });
  const ranked = rankMentionSkills(
    [skill("other"), skill("release-notes")],
    "releasenotes",
    5,
  );
  assert.deepEqual(
    ranked.map((s) => s.name),
    ["release-notes"],
  );
});

test("a project file is found by any part of its path, and asked for by the start of its name", () => {
  assert.ok(pathMatches("src/App/Main.tsx", "app main"));
  assert.ok(!pathMatches("src/App/Main.tsx", "app test"));
  assert.ok(pathStartsWith("src/App/Main.tsx", "ma"));
  assert.ok(pathStartsWith("src/App/Main.tsx", "src/a"));
  assert.ok(!pathStartsWith("src/App/Main.tsx", "app"));
});
