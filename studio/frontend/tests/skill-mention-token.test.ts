// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import assert from "node:assert/strict";
import test from "node:test";
import {
  mentionTokenAt,
  mentionableSkills,
  rankMentionSkills,
  replaceMentionToken,
  skillMentionText,
} from "../src/components/assistant-ui/skill-mention-token.ts";
import { readSrc } from "./helpers/kit.ts";

test("the token runs from the @ to the end of the name, whichever side of the caret", () => {
  assert.deepEqual(mentionTokenAt("@calc", 5), { start: 0, end: 5, query: "calc" });
  assert.deepEqual(mentionTokenAt("@calculator", 5), { start: 0, end: 11, query: "calc" });
  assert.deepEqual(mentionTokenAt("@calculator", 1), { start: 0, end: 11, query: "" });
  assert.deepEqual(mentionTokenAt("use @calculator now", 8), {
    start: 4,
    end: 15,
    query: "cal",
  });
  assert.equal(mentionTokenAt("@calculator", 1)?.query, "");
});

test("no token without an @ at a word start, or with a name character the rule refuses", () => {
  assert.equal(mentionTokenAt("mail foo@example", 16), null);
  assert.equal(mentionTokenAt("plain text", 5), null);
  assert.equal(mentionTokenAt("@calc.md", 8), null);
  assert.notEqual(mentionTokenAt("x @b", 3), null);
});

test("replacing the token keeps one space after the mention and puts the caret past it", () => {
  const token = mentionTokenAt("@calculator", 5);
  assert.ok(token);
  assert.deepEqual(replaceMentionToken("@calculator", token, "@calculator"), {
    text: "@calculator ",
    caret: 12,
  });
  const mid = mentionTokenAt("ask @calc for it", 9);
  assert.ok(mid);
  assert.deepEqual(replaceMentionToken("ask @calc for it", mid, "@calculator"), {
    text: "ask @calculator for it",
    caret: 16,
  });
  const wholeWord = mentionTokenAt("@calculator tor", 11);
  assert.ok(wholeWord);
  assert.equal(
    replaceMentionToken("@calculator tor", wholeWord, "@calculator").text,
    "@calculator tor",
  );
});

test("the textarea picker replaces the whole token", () => {
  const mentions = readSrc("components/assistant-ui/skill-mention-token.ts");
  assert.match(mentions, /const tail = \/\^\[a-z0-9-\]\*\/i\.exec\(text\.slice\(caret\)\)/);
  const picker = readSrc("components/assistant-ui/skill-mentions.tsx");
  assert.match(picker, /const next = mentionTokenAt\(nextText, caret\);/);
  assert.match(picker, /const next = replaceMentionToken\(text, range, directive\);/);
});

const skill = (name: string, description = "", extra = {}) => ({
  name,
  description,
  valid: true,
  shadowed: false,
  enabled: true,
  ...extra,
});

test("only enabled, valid, winning skills are offered", () => {
  const offered = mentionableSkills([
    skill("on"),
    skill("off", "", { enabled: false }),
    skill("broken", "", { valid: false }),
    skill("shadowed", "", { shadowed: true }),
  ]);
  assert.deepEqual(
    offered.map((entry) => entry.name),
    ["on"],
  );
});

test("an agent-only skill (user-invocable: false) is not offered in the @ menu", () => {
  const offered = mentionableSkills([
    skill("agent-only", "", { user_invocable: false }),
    skill("explicit", "", { user_invocable: true }),
    skill("unset"),
  ]);
  assert.deepEqual(
    offered.map((entry) => entry.name),
    ["explicit", "unset"],
  );
});

test("suggestions rank name prefixes, then names, then descriptions", () => {
  const skills = [
    skill("release-notes", "Write a changelog"),
    skill("notes", "Plain notes"),
    skill("pdf", "Read notes from a PDF"),
    skill("unrelated", "Nothing here"),
  ];
  const names = (query: string, limit = 50) =>
    rankMentionSkills(skills, query, limit).map((entry) => entry.name);
  assert.deepEqual(names("notes"), ["notes", "release-notes", "pdf"]);
  assert.deepEqual(names("NOTES"), ["notes", "release-notes", "pdf"]);
  assert.deepEqual(names("re"), ["release-notes", "unrelated", "pdf"]);
  // a bare @ preserves catalog order and applies the cap.
  assert.deepEqual(names(""), skills.map((entry) => entry.name));
  assert.deepEqual(names("", 2), ["release-notes", "notes"]);
  assert.deepEqual(names("zzz"), []);
});

test("picking a suggestion inserts the exact token the send path resolves", () => {
  const token = mentionTokenAt("summarize with @rel", 19);
  assert.ok(token);
  const [picked] = rankMentionSkills([skill("release-notes")], token.query, 50);
  const next = replaceMentionToken("summarize with @rel", token, `@${picked.name}`);
  assert.equal(next.text, "summarize with @release-notes ");
  assert.equal(next.caret, next.text.length);
});

test("the textarea picker and the + menu share the ranked filter; the + menu also finds skills that are off", () => {
  for (const file of ["components/assistant-ui/skill-mentions.tsx", "components/assistant-ui/plus-menu-skills.tsx"]) {
    assert.match(readSrc(file), /rankMentionSkills\(/, file);
  }
  assert.match(readSrc("components/assistant-ui/skill-mentions.tsx"), /mentionableSkills\(/);
  const plus = readSrc("components/assistant-ui/plus-menu-skills.tsx");
  assert.doesNotMatch(plus, /mentionableSkills/);
  assert.match(plus, /const usable = skills\.filter\(\(skill\) => skill\.valid && !skill\.shadowed && skill\.user_invocable !== false\);/);
});

test("a skill picked in the + menu lands as @name, spaced off the draft", () => {
  assert.equal(skillMentionText("", "calc"), "@calc ");
  assert.equal(skillMentionText("use", "calc"), "use @calc ");
  assert.equal(skillMentionText("use ", "calc"), "use @calc ");
});

test("repeated + menu skill picks append cleanly without duplicating prior tokens or dropping prefixes", () => {
  const first = skillMentionText("", "draft-1");
  assert.equal(first, "@draft-1 ");
  const second = skillMentionText(first, "draft-2");
  assert.equal(second, "@draft-1 @draft-2 ");
  assert.equal(skillMentionText("review this ", "draft-1"), "review this @draft-1 ");
  assert.equal(skillMentionText("review this", "draft-1"), "review this @draft-1 ");
});

test("tapState updates require flushResourcesSync before a synchronous skillMentionText read sees the restored draft", async () => {
  // Match assistant-ui-tap-resources.test.ts: avoid a live MessageChannel port keeping Node open.
  delete (globalThis as { MessageChannel?: unknown }).MessageChannel;
  const { createResourceRoot, flushResourcesSync, resource, tapState } = await import(
    "../node_modules/@assistant-ui/tap/dist/index.js"
  );
  const ComposerDraft = resource(() => {
    const [value, setValue] = tapState("@dra");
    return { value, setValue };
  });
  const root = createResourceRoot();
  try {
    type Sub = { getValue: () => { value: string; setValue: (next: string) => void } };
    const sub = flushResourcesSync(() => root.render(ComposerDraft())) as Sub;
    assert.equal(sub.getValue().value, "@dra");

    // Without flushResourcesSync, a synchronous read still sees "@dra" and duplicates it.
    sub.getValue().setValue("");
    assert.equal(sub.getValue().value, "@dra");
    assert.equal(skillMentionText(sub.getValue().value, "draft-1"), "@dra @draft-1 ");

    // Restoring inside flushResourcesSync updates the snapshot synchronously before insertion.
    flushResourcesSync(() => sub.getValue().setValue("@dra"));
    flushResourcesSync(() => sub.getValue().setValue(""));
    assert.equal(sub.getValue().value, "");
    assert.equal(skillMentionText(sub.getValue().value, "draft-1"), "@draft-1 ");
  } finally {
    root.unmount();
  }
});
