// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The two menu entries, read as source: what they are wired to, and what they must never do.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const menu = readSrc("features/characters/components/character-actions-menu.tsx");
const run = readSrc("features/characters/translate-run.ts");

test("the menu offers translating the settings and restoring the original", () => {
  assert.match(menu, /characters\.actions\.translateSettings/);
  assert.match(menu, /characters\.actions\.restoreOriginal/);
  assert.match(menu, /translateCharacterSettings\(/);
  assert.match(menu, /restoreCharacterSettings\(/);
});

test("restoring is offered only once a character has been translated", () => {
  assert.match(menu, /hasOriginal\(character\)\s*\?[\s\S]{0,200}restoreOriginal/);
});

test("the entries sit with the character-only actions, above Delete", () => {
  const translate = menu.indexOf("translateSettings");
  const replace = menu.indexOf("characters.actions.replace");
  const remove = menu.indexOf("common.delete");
  assert.ok(replace < translate, "translate belongs after the card actions");
  assert.ok(translate < remove, "translate belongs above Delete");
  // An assistant is not a card: nothing to translate. Both entries must fall inside the block
  // that is only rendered for a character.
  const block = menu.slice(menu.lastIndexOf("character.assistant ? null", translate));
  assert.ok(block.includes("translateSettings"), "translate belongs in the non-assistant block");
  assert.ok(block.includes("restoreOriginal"), "restore belongs in the non-assistant block");
  assert.ok(block.includes("translateSettings") && block.indexOf("assistant ? null") >= 0);
});

test("a translation never downloads a model", () => {
  // A menu click must not start a multi-gigabyte download on a connection or a disk the user
  // did not choose to spend.
  assert.doesNotMatch(run, /downloadModel|download_model/);
  assert.match(run, /translateModelDownloaded\([^)]*\{\s*remote:\s*false\s*\}/);
  assert.match(run, /CHAT_TRANSLATE_MODEL/);
});

test("the original is captured only by the first translation", () => {
  assert.match(run, /character\.translateOriginal\s*\?[\s\S]{0,120}originalSnapshot\(character\)/);
});

test("the snapshot and the translation are written in one request", () => {
  // Two writes could leave a character translated with no way back if the second failed.
  assert.match(run, /updateCharacter\(\s*character\.id,\s*\{\s*\.\.\.patch,\s*\.\.\.capture\s*\}\s*\)/);
});

test("no model and an unsupported language are told apart", () => {
  assert.match(run, /noChatModel[\s\S]{0,80}noModel/);
  assert.match(run, /unsupportedLanguage/);
});

test("the settings are written through the character API, never the database", () => {
  assert.match(run, /from "\.\/api"/);
  assert.doesNotMatch(run, /studio\.db|sqlite|better-sqlite/i);
});
