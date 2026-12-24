// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (file: string) => readFileSync(new URL(`../src/${file}`, import.meta.url), "utf8");

test("the sleep dialog fits each month's weeks, lists times without arrow bands and names the time zone", () => {
  const dialog = read("features/chat/components/sleep-until-dialog.tsx");
  assert.match(dialog, /showOutsideDays=\{false\}/);
  assert.doesNotMatch(dialog, /fixedWeeks/);
  assert.match(dialog, /<SelectContent\s+scrollButtons=\{false\}/);
  assert.match(dialog, /`\$\{timeFormat\.format\(until\)\} \$\{zone\}`/);
  const select = read("components/ui/select.tsx");
  assert.match(select, /\{scrollButtons && <SelectScrollUpButton \/>\}/);
  assert.match(select, /\{scrollButtons && <SelectScrollDownButton \/>\}/);
});

test("the character reply chips sit inside the composer, not on a band above it", () => {
  const thread = read("components/assistant-ui/thread.tsx");
  const content = thread.slice(thread.indexOf("const composerContent = ("));
  assert.match(content.slice(0, 400), /<CharacterSpeakerBar \/>/);
  assert.equal(thread.match(/<CharacterSpeakerBar \/>/g)?.length, 1);
  assert.doesNotMatch(read("index.css"), /\.character-speaker-bar::before/);
  const bar = read("features/characters/chat/speaker-bar.tsx");
  assert.match(bar, /if \(!thread \|\| !threadId \|\| !suggestions\) return null;/);
  assert.match(bar, /const faded = hasDraft && !writing;/);
  assert.match(bar, /faded && "pointer-events-none opacity-0"/);
});

test("every play glyph is the shared play icon", () => {
  const icon = read("lib/play-icon.ts");
  assert.match(icon, /Play \(linear\) from the Solar icon set, CC BY 4\.0/);
  assert.doesNotMatch(icon, /vectorEffect|transform:/);
  for (const file of [
    "features/chat/editor-preview/editor-preview-panel.tsx",
    "features/characters/chat/speaker-bar.tsx",
    "features/browser/video-file.tsx",
  ]) {
    const source = read(file);
    assert.match(source, /import \{ PlayIcon \} from "@\/lib\/play-icon";/, file);
    assert.doesNotMatch(source, /icon=\{PlayIcon\}/, file);
  }
});

test("Settings has a Characters page wired to the character preferences", () => {
  const tab = read("features/settings/tabs/characters-tab.tsx");
  for (const key of ["cardShape", "chatAvatars", "exampleDialogue", "replyOrder"]) {
    assert.match(tab, new RegExp(`choice\\("${key}"`), key);
  }
  for (const key of ["timestamps", "replySuggestions", "trimIncomplete", "collapseBlankLines", "allowSelfReplies"]) {
    assert.match(tab, new RegExp(`toggle\\("${key}"`), key);
  }
  for (const key of ["loreScanDepth", "loreBudget"]) assert.match(tab, new RegExp(`number\\("${key}"`), key);
  assert.match(read("features/characters/chat-runtime.ts"), /const options = characterPromptOptions\(\);[\s\S]*const cleanup = cleanupFor\(built\.assistant, options\);\s*return shapeReplayMessage\(.*recorded, cleanup\)/);
  assert.match(read("features/characters/chat/write-my-reply.ts"), /options: characterPromptOptions\(\)/);
  assert.match(read("features/characters/components/character-card.tsx"), /square \? "aspect-square[^"]*" : "aspect-\[2\/3\]"/);
  assert.match(read("features/characters/chat/message-parts.tsx"), /\{portraits \? portrait : null\}/);
});

test("the Knowledge page also carries the Documents and RAG settings, under the list only", () => {
  assert.match(read("features/settings/tabs/knowledge-tab.tsx"), /listFooter=\{isOwner \? <DocumentsRagSection \/> : null\}/);
  assert.match(read("features/rag/components/knowledge-base-dialog.tsx"), /\{view\.kind === "list" \? listFooter : null\}/);
});

test("the chat title menu offers Sleep right under Add scheduled task", () => {
  const menu = read("features/chat/components/chat-header-menu.tsx");
  assert.match(menu, /\{t\("chatMenu\.addScheduledTask"\)\}\s*<\/Item>\s*\{menu\.sleep \? <SleepSubmenu sleep=\{menu\.sleep\} \/> : null\}/);
  assert.match(read("components/app-sidebar.tsx"), /sleep: sleepSupported\s*\?/);
});

test("API page: the label opens the options with its chevron before the info glyph, hover-only hints, and a per-request menu with Delete", () => {
  assert.match(
    read("features/api-monitor/components/multi-model-panel.tsx"),
    /disclosure=\{\{ open: panelOpen, onToggle: togglePanel \}\}/,
  );
  const row = read("features/settings/components/settings-row.tsx");
  assert.match(row, /onClick=\{disclosure\.onToggle\}\s*aria-expanded=\{disclosure\.open\}/);
  assert.ok(row.indexOf("icon={ChevronDownStandardIcon}") < row.indexOf("icon={InformationCircleIcon}"));
  assert.match(
    read("features/settings/components/settings-row.tsx"),
    /if \(!event\.currentTarget\.matches\(":focus-visible"\)\) event\.preventDefault\(\);/,
  );
  const page = read("features/api-monitor/api-monitor-page.tsx");
  assert.match(page, /aria-label="Request options"/);
  assert.match(page, /onSelect=\{\(\) => onDelete\(entry\.id\)\}/);
  assert.match(read("features/chat/api/chat-api.ts"), /\/api\/inference\/monitor\/\$\{encodeURIComponent\(id\)\}`, \{\s*method: "DELETE"/);
});

test("neither Settings nor the sidebar marks Characters as New", () => {
  assert.match(read("features/settings/settings-dialog.tsx"), /labelKey: "settings\.tabs\.characters",\s*icon: MaskTheater02Icon,\s*\},/);
  assert.doesNotMatch(read("components/app-sidebar.tsx"), /shell\.navigation\.characters"\),\s*badge:/);
});

test("Characters and Assistants each have a settings button beside Select that opens their own Settings tab", () => {
  const library = read("features/characters/components/characters-library.tsx");
  assert.match(library, /aria-label=\{t\(assistants \? "characters\.assistantSettings" : "characters\.settings"\)\}/);
  assert.match(library, /openDialog\(assistants \? "assistants" : "characters"\)/);
  assert.match(library, /\? "grid-cols-\[repeat\(auto-fill,minmax\(190px,1fr\)\)\]"/);
});
