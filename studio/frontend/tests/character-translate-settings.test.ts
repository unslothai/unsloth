// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// 角色设定翻译的纯函数部分：不碰网络、不碰模型、不碰 store。
// 菜单接线与 i18n 的断言在 character-translate-menu.test.ts。

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const {
  applyTranslations,
  collectTexts,
  hasOriginal,
  originalSnapshot,
  restorePatch,
  targetLanguageFor,
  translateableEntries,
  translationSource,
} = await import("../src/features/characters/translate-settings.ts");

type Character = import("../src/features/characters/types.ts").Character;
type Lorebook = import("../src/features/characters/types.ts").Lorebook;
type LorebookEntry = import("../src/features/characters/types.ts").LorebookEntry;

function entry(extra: Partial<LorebookEntry> = {}): LorebookEntry {
  return {
    id: 1,
    keys: ["dragon"],
    secondary_keys: [],
    content: "A dragon guards the gate.",
    comment: "Dragon lore",
    enabled: true,
    constant: false,
    selective: false,
    case_sensitive: false,
    insertion_order: 0,
    position: "before_char",
    depth: 4,
    selective_logic: "and_any",
    ...extra,
  };
}

function book(entries: LorebookEntry[]): Lorebook {
  return {
    name: "Bestiary",
    scan_depth: 4,
    token_budget: 512,
    recursive_scanning: false,
    extensions: {},
    entries,
  };
}

function character(extra: Partial<Character> = {}): Character {
  return {
    id: "c1",
    name: "Scott",
    description: "A patient tutor.",
    personality: "Calm, precise.",
    scenario: "A quiet library.",
    firstMes: "Hello, I am Leo.",
    alternateGreetings: ["Hi there.", ""],
    mesExample: "<START>\n{{user}}: hi\n{{char}}: hello",
    systemPrompt: "{{original}}\nBe brief.",
    postHistoryInstructions: "[Stay in character]",
    creatorNotes: "A starter character from Unsloth.",
    creator: "Unsloth",
    characterVersion: "1.0",
    tags: ["education", "language"],
    talkativeness: 0.5,
    favorite: false,
    depthPrompt: { prompt: "Remember the level.", depth: 4, role: "system" },
    characterBook: book([entry()]),
    extensions: {},
    hasAvatar: false,
    avatarType: null,
    avatarRev: 0,
    createdAt: 1,
    updatedAt: 1,
    lastChatAt: null,
    chatCount: 0,
    cardSpec: null,
    ...extra,
  };
}

// ---------------------------------------------------------------- 目标语言

test("the target language follows the UI locale", () => {
  assert.equal(targetLanguageFor("en"), "en");
  assert.equal(targetLanguageFor("ja"), "ja");
  assert.equal(targetLanguageFor("ko"), "ko");
  assert.equal(targetLanguageFor("zh-CN"), "zh");
  assert.equal(targetLanguageFor("zh-TW"), "zh-Hant");
  assert.equal(targetLanguageFor("fr"), "fr");
  assert.equal(targetLanguageFor("pt-BR"), "pt");
});

test("a UI locale the translator cannot write refuses instead of falling back to English", () => {
  // Swedish is a UI locale with no Translate language: English would be a silent wrong answer.
  assert.equal(targetLanguageFor("sv"), null);
  assert.equal(targetLanguageFor("xx"), null);
});

// ---------------------------------------------------------------- 收集 / 回填

test("collecting then applying with the same texts writes back exactly the source", () => {
  const source = character();
  const texts = collectTexts(source);
  const patch = applyTranslations(source, texts, texts) as Record<string, unknown>;
  // A no-op translation must not quietly reshape a field: every value is the one it started as.
  assert.equal(patch.description, source.description);
  assert.equal(patch.personality, source.personality);
  assert.equal(patch.scenario, source.scenario);
  assert.equal(patch.firstMes, source.firstMes);
  assert.equal(patch.mesExample, source.mesExample);
  assert.equal(patch.systemPrompt, source.systemPrompt);
  assert.equal(patch.postHistoryInstructions, source.postHistoryInstructions);
  assert.equal(patch.creatorNotes, source.creatorNotes);
  assert.deepEqual(patch.alternateGreetings, source.alternateGreetings);
  assert.deepEqual(patch.tags, source.tags);
  assert.deepEqual(patch.depthPrompt, source.depthPrompt);
  assert.deepEqual(patch.characterBook, source.characterBook);
});

test("every visible field is collected, and the name is not", () => {
  const texts = collectTexts(character());
  const joined = texts.join("\n");
  for (const text of [
    "A patient tutor.",
    "Calm, precise.",
    "A quiet library.",
    "Hello, I am Leo.",
    "Hi there.",
    "<START>\n{{user}}: hi\n{{char}}: hello",
    "{{original}}\nBe brief.",
    "[Stay in character]",
    "A starter character from Unsloth.",
    "Remember the level.",
    "education",
    "language",
    "Bestiary",
    "Dragon lore",
    "A dragon guards the gate.",
  ]) {
    assert.ok(texts.includes(text), `missing: ${text}`);
  }
  assert.ok(!joined.includes("Scott"));
  assert.ok(!joined.includes("Unsloth\n"));
});

test("a blank field is never sent to a model, and stays blank", () => {
  const source = character({ alternateGreetings: ["Hi there.", "", "   "] });
  const texts = collectTexts(source);
  assert.ok(!texts.includes(""));
  assert.ok(!texts.includes("   "));
  const patch = applyTranslations(source, texts, texts.map((text) => `JA:${text}`));
  assert.deepEqual(patch.alternateGreetings, ["JA:Hi there.", "", "   "]);
});

test("an index-count mismatch is refused rather than shifting every field", () => {
  const source = character();
  const texts = collectTexts(source);
  assert.throws(() => applyTranslations(source, texts, texts.slice(1)), /length/i);
});

test("tags keep their count and order", () => {
  const source = character({ tags: ["education", "language", "roleplay"] });
  const texts = collectTexts(source);
  const translated = texts.map((text) => text.toUpperCase());
  const patch = applyTranslations(source, texts, translated);
  assert.deepEqual(patch.tags, ["EDUCATION", "LANGUAGE", "ROLEPLAY"]);
});

test("the patch leaves the name, creator and version untouched", () => {
  const source = character();
  const texts = collectTexts(source);
  const patch = applyTranslations(source, texts, texts.map((text) => `JA:${text}`)) as Record<string, unknown>;
  assert.equal(patch.name, undefined);
  assert.equal(patch.creator, undefined);
  assert.equal(patch.characterVersion, undefined);
});

test("the depth prompt's placement survives, only its text is translated", () => {
  const source = character();
  const texts = collectTexts(source);
  const patch = applyTranslations(source, texts, texts.map((text) => `JA:${text}`));
  assert.deepEqual(patch.depthPrompt, { prompt: "JA:Remember the level.", depth: 4, role: "system" });
});

test("the lorebook keeps every field but the translated ones", () => {
  const source = character();
  const texts = collectTexts(source);
  const patch = applyTranslations(source, texts, texts.map((text) => `JA:${text}`));
  const patched = patch.characterBook as Lorebook;
  assert.equal(patched.name, "JA:Bestiary");
  assert.equal(patched.scan_depth, 4);
  assert.equal(patched.token_budget, 512);
  assert.equal(patched.entries.length, 1);
  assert.equal(patched.entries[0].comment, "JA:Dragon lore");
  assert.equal(patched.entries[0].content, "JA:A dragon guards the gate.");
  assert.equal(patched.entries[0].position, "before_char");
  assert.equal(patched.entries[0].insertion_order, 0);
});

test("a character with no lorebook or no depth prompt patches neither", () => {
  const source = character({ characterBook: null, depthPrompt: null });
  const texts = collectTexts(source);
  const patch = applyTranslations(source, texts, texts.map((text) => `JA:${text}`)) as Record<string, unknown>;
  assert.equal(patch.characterBook, undefined);
  assert.equal(patch.depthPrompt, undefined);
});

// ---------------------------------------------------------------- 世界书关键词

test("a translated keyword joins the original instead of replacing it", () => {
  const source = character();
  const texts = collectTexts(source);
  const translated = texts.map((text) => (text === "dragon" ? "ドラゴン" : `JA:${text}`));
  const patch = applyTranslations(source, texts, translated);
  const keys = (patch.characterBook as Lorebook).entries[0].keys;
  // The original keeps working for anyone still writing in the source language.
  assert.ok(keys.includes("dragon"));
  assert.ok(keys.includes("ドラゴン"));
});

test("a keyword the model returns unchanged is not added twice", () => {
  const source = character();
  const texts = collectTexts(source);
  const patch = applyTranslations(source, texts, texts);
  assert.deepEqual((patch.characterBook as Lorebook).entries[0].keys, ["dragon"]);
});

test("a keyword is not added twice whatever its case", () => {
  const source = character({ characterBook: book([entry({ keys: ["Dragon"] })]) });
  const texts = collectTexts(source);
  const translated = texts.map((text) => (text === "Dragon" ? "dragon" : text));
  const patch = applyTranslations(source, texts, translated);
  assert.deepEqual((patch.characterBook as Lorebook).entries[0].keys, ["Dragon"]);
});

test("a regex keyword is never translated, so its pattern stays valid", () => {
  const source = character({ characterBook: book([entry({ keys: ["^drag(on|un)$"], use_regex: true })]) });
  const texts = collectTexts(source);
  assert.ok(!texts.includes("^drag(on|un)$"));
  const patch = applyTranslations(source, texts, texts.map((text) => `JA:${text}`));
  assert.deepEqual((patch.characterBook as Lorebook).entries[0].keys, ["^drag(on|un)$"]);
});

test("secondary keywords follow the same rules as primary ones", () => {
  const source = character({
    characterBook: book([entry({ keys: ["dragon"], secondary_keys: ["hoard", "^g(old|ems)$"], use_regex: false })]),
  });
  const texts = collectTexts(source);
  const translated = texts.map((text) =>
    text === "hoard" ? "宝物" : text === "dragon" ? "ドラゴン" : text,
  );
  const patch = applyTranslations(source, texts, translated);
  const patched = (patch.characterBook as Lorebook).entries[0];
  assert.ok(patched.keys.includes("dragon") && patched.keys.includes("ドラゴン"));
  assert.ok(patched.secondary_keys.includes("hoard") && patched.secondary_keys.includes("宝物"));
});

test("a blank or whitespace keyword is dropped rather than translated", () => {
  const source = character({ characterBook: book([entry({ keys: ["dragon", "  ", ""] })]) });
  const texts = collectTexts(source);
  assert.ok(!texts.includes(""));
  assert.ok(!texts.includes("  "));
  const patch = applyTranslations(source, texts, texts.map((text) => `JA:${text}`));
  const keys = (patch.characterBook as Lorebook).entries[0].keys;
  assert.ok(keys.includes("dragon"));
  assert.ok(!keys.includes(""));
});

test("only translatable lorebook entries are walked, without losing the others", () => {
  const source = character({
    characterBook: book([entry({ id: 1 }), entry({ id: 2, keys: ["sword"] })]),
  });
  assert.equal(translateableEntries(source.characterBook).length, 2);
  const texts = collectTexts(source);
  const patch = applyTranslations(source, texts, texts.map((text) => `JA:${text}`));
  assert.equal((patch.characterBook as Lorebook).entries.length, 2);
});

// ---------------------------------------------------------------- 原文快照

test("the snapshot holds the original settings, not a translation", () => {
  const source = character();
  const snapshot = originalSnapshot(source);
  assert.equal(snapshot.description, "A patient tutor.");
  assert.equal(snapshot.firstMes, "Hello, I am Leo.");
  assert.deepEqual(snapshot.tags, ["education", "language"]);
  assert.equal(snapshot.characterBook?.name, "Bestiary");
  assert.equal(snapshot.characterBook?.entries[0].keys[0], "dragon");
  // The name is not translated, so it is not snapshotted.
  assert.equal((snapshot as Record<string, unknown>).name, undefined);
});

test("a character that was never translated has no original", () => {
  assert.equal(hasOriginal(character()), false);
  assert.equal(hasOriginal(character({ translateOriginal: null })), false);
});

test("a character that was translated has one", () => {
  const translated = character({ translateOriginal: originalSnapshot(character()) });
  assert.equal(hasOriginal(translated), true);
});

test("restoring puts every snapshotted field back", () => {
  const original = character();
  const translated = character({
    description: "忍耐強いチューター。",
    firstMes: "こんにちは、Leo です。",
    tags: ["教育", "言語"],
    translateOriginal: originalSnapshot(original),
  });
  const patch = restorePatch(translated);
  assert.equal(patch.description, "A patient tutor.");
  assert.equal(patch.firstMes, "Hello, I am Leo.");
  assert.deepEqual(patch.tags, ["education", "language"]);
  assert.equal((patch.characterBook as Lorebook).name, "Bestiary");
  assert.equal(patch.depthPrompt?.prompt, "Remember the level.");
});

test("restoring a character with no original is refused, not a silent no-op", () => {
  assert.throws(() => restorePatch(character()), /original/i);
});

test("a restored snapshot does not write the snapshot field back as settings", () => {
  const original = character();
  const translated = character({ translateOriginal: originalSnapshot(original) });
  const patch = restorePatch(translated) as Record<string, unknown>;
  assert.equal(patch.name, undefined);
  assert.equal(patch.translateOriginal, undefined);
});

// ---------------------------------------------------------------- 宏保护

test("a field whose macro the model dropped falls back to the original", () => {
  const source = character({ mesExample: "<START>\n{{user}}: hi\n{{char}}: hello" });
  const texts = collectTexts(source);
  const translated = texts.map((text) => (text === source.mesExample ? "こんにちは" : text));
  const patch = applyTranslations(source, texts, translated);
  // Dropping {{char}} would silently change what the prompt builder sends.
  assert.equal(patch.mesExample, source.mesExample);
});

test("a field that keeps its macros takes the translation", () => {
  const source = character({ mesExample: "<START>\n{{user}}: hi\n{{char}}: hello" });
  const texts = collectTexts(source);
  const translated = texts.map((text) =>
    text === source.mesExample ? "<START>\n{{user}}: やあ\n{{char}}: こんにちは" : text,
  );
  const patch = applyTranslations(source, texts, translated);
  assert.equal(patch.mesExample, "<START>\n{{user}}: やあ\n{{char}}: こんにちは");
});

test("a field that gained a macro the original never had falls back too", () => {
  const source = character({ description: "A patient tutor." });
  const texts = collectTexts(source);
  const translated = texts.map((text) => (text === source.description ? "{{char}} は優しい" : text));
  const patch = applyTranslations(source, texts, translated);
  assert.equal(patch.description, source.description);
});

test("the macro check covers every macro the prompt builder expands", () => {
  for (const macro of [
    "{{user}}",
    "{{original}}",
    "<START>",
    "{{group}}",
    "<GROUP>",
    "{{charifnotgroup}}",
    "<CHARIFNOTGROUP>",
    "<BOT>",
    "{{time}}",
    "{{date}}",
    "{{weekday}}",
    "{{isotime}}",
    "{{isodate}}",
    "{{newline}}",
    "{{noop}}",
    "{{trim}}",
    "{{random::red::blue}}",
    "{{pick:a,b}}",
    "{{roll:2d6}}",
    "{{reverse:abc}}",
  ]) {
    const source = character({ description: `A ${macro} tutor.` });
    const texts = collectTexts(source);
    const translated = texts.map((text) => (text === source.description ? "ただのチューター。" : text));
    const patch = applyTranslations(source, texts, translated);
    assert.equal(patch.description, source.description, `lost ${macro}`);
  }
});

// ---------------------------------------------------------------- 翻译的源

test("an untranslated character is its own source", () => {
  const source = character();
  assert.deepEqual(translationSource(source), originalSnapshot(source));
});

test("a translated character is translated from the original, never from the translation", () => {
  const original = character();
  const translated = character({
    description: "忍耐強いチューター。",
    firstMes: "こんにちは、Leo です。",
    tags: ["教育"],
    translateOriginal: originalSnapshot(original),
  });
  const source = translationSource(translated);
  assert.equal(source.description, "A patient tutor.");
  assert.equal(source.firstMes, "Hello, I am Leo.");
  assert.deepEqual(source.tags, ["education", "language"]);
});

test("a hand-edit to a translation is not treated as the source", () => {
  const original = character();
  // The user refined the Japanese, then asked for another translation.
  const edited = character({
    description: "忍耐強い先生（修正版）。",
    translateOriginal: originalSnapshot(original),
  });
  assert.equal(translationSource(edited).description, "A patient tutor.");
});

test("translating twice in a row does not compound", () => {
  const original = character();
  const first = character({
    description: "JA:A patient tutor.",
    translateOriginal: originalSnapshot(original),
  });
  // A second run reads the same original, so its output replaces the first rather than stacking.
  const second = applyTranslations(
    translationSource(first),
    collectTexts(translationSource(first)),
    collectTexts(translationSource(first)).map((text) => `KO:${text}`),
  );
  assert.equal(second.description, "KO:A patient tutor.");
});

test("a snapshot with a missing field leaves that field alone", () => {
  // A character translated before it had a lorebook: restoring must not wipe the later one.
  const original = character();
  const snapshot = originalSnapshot(original);
  delete snapshot.characterBook;
  const translated = character({
    characterBook: book([entry({ id: 9, keys: ["added later"] })]),
    translateOriginal: snapshot,
  });
  const patch = restorePatch(translated) as Record<string, unknown>;
  assert.equal(patch.characterBook, undefined);
  assert.equal(patch.clear, undefined);
});

test("a translation that rewrites a macro argument falls back to the original", () => {
  const source = character({ description: "Roll {{random::red::blue}} for luck." });
  const texts = collectTexts(source);
  const translated = texts.map((text) =>
    text === source.description ? "幸運のために {{random::赤::青}} を振る。" : text,
  );
  const patch = applyTranslations(source, texts, translated);
  assert.equal(patch.description, source.description);
});

test("a comment in a field does not block its translation", () => {
  const source = character({ description: "{{// note}} A patient tutor." });
  const texts = collectTexts(source);
  const translated = texts.map((text) =>
    text === source.description ? "{{// 注記}} 忍耐強いチューター。" : text,
  );
  const patch = applyTranslations(source, texts, translated);
  assert.equal(patch.description, "{{// 注記}} 忍耐強いチューター。");
});

test("restoring clears fields the original did not have", () => {
  const original = character({ depthPrompt: null, characterBook: null });
  const translated = character({
    depthPrompt: { prompt: "Added later.", depth: 2, role: "system" },
    characterBook: book([entry({ id: 9, keys: ["added later"] })]),
    translateOriginal: originalSnapshot(original),
  });
  const patch = restorePatch(translated) as Record<string, unknown>;
  assert.deepEqual(patch.clear, ["depthPrompt", "characterBook"]);
  assert.equal(patch.depthPrompt, undefined);
  assert.equal(patch.characterBook, undefined);
});
