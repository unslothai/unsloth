// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";
import { blankDraft, cleanAssistant, toSavePayload } from "../src/features/characters/draft.ts";
import {
  ASSISTANT_FRAME,
  buildCharacterPrompt,
  type PromptCharacter,
} from "../src/features/characters/prompt/build.ts";

function character(overrides: Partial<PromptCharacter> & { id: string; name: string }): PromptCharacter {
  return {
    description: "",
    personality: "",
    scenario: "",
    mesExample: "",
    systemPrompt: "",
    postHistoryInstructions: "",
    depthPrompt: null,
    characterBook: null,
    ...overrides,
  };
}

const teacher = character({ id: "t", name: "Teacher", description: "You explain things step by step.", assistant: true });
const rin = character({ id: "r", name: "Rin", description: "{{char}} is a swordswoman." });
const options = { trimIncomplete: true, collapseBlankLines: true };

test("a one-on-one assistant gets the helper frame, untouched answers and no stop strings", () => {
  const answer = "Here is a table:\n\n\n\n| a | b |\n|---|---|\n| 1 | 2 |";
  const built = buildCharacterPrompt({
    cast: [teacher],
    speakerId: "t",
    persona: { name: "Sam", description: "" },
    scene: {},
    history: [
      { role: "user", text: "Show me a table" },
      { role: "assistant", text: answer },
      { role: "user", text: "Thanks" },
    ],
    options,
  });
  assert.equal(built.assistant, true);
  assert.ok(built.system.startsWith(ASSISTANT_FRAME.replace("{{char}}", "Teacher").replace("{{user}}", "Sam")));
  assert.ok(!built.system.includes("roleplay"));
  assert.ok(built.system.includes("You explain things step by step."));
  assert.deepEqual(built.stop, []);
  assert.equal(built.texts[1], answer);
});

test("an assistant's context limit sends only its latest turns, starting on a user message", () => {
  const history = [
    { role: "assistant" as const, text: "Hello!" },
    { role: "user" as const, text: "q1" },
    { role: "assistant" as const, text: "a1" },
    { role: "user" as const, text: "q2" },
    { role: "assistant" as const, text: "a2" },
    { role: "user" as const, text: "q3" },
  ];
  const run = (contextMessages: number) =>
    buildCharacterPrompt({
      cast: [{ ...teacher, contextMessages }],
      speakerId: "t",
      persona: { name: "Sam", description: "" },
      scene: {},
      history,
      options,
    }).sent;
  assert.deepEqual(run(3), [false, false, false, true, true, true]);
  assert.deepEqual(run(2), [false, false, false, false, false, true]);
  assert.deepEqual(run(50), [true, true, true, true, true, true]);
  const resumed = buildCharacterPrompt({
    cast: [{ ...teacher, contextMessages: 1 }],
    speakerId: "t",
    persona: { name: "Sam", description: "" },
    scene: {},
    history: [...history, { role: "assistant" as const, text: "partial" }],
    options,
  }).sent;
  assert.deepEqual(resumed.slice(-2), [true, true]);
  const roleplay = buildCharacterPrompt({
    cast: [{ ...rin, contextMessages: 1 }],
    speakerId: "r",
    persona: { name: "Sam", description: "" },
    scene: {},
    history,
    options,
  }).sent;
  assert.ok(roleplay.every(Boolean));
});

test("a model's draft is read from its JSON reply, thinking and fences ignored", async () => {
  const { parseAssistantDraft } = await import("../src/features/characters/draft-assistant.ts");
  const reply =
    '<think>planning</think>Here you go:\n```json\n{"name": "Chem Tutor", "emoji": "🧪", "summary": "Chemistry help.", ' +
    '"instructions": "You are a chemistry tutor.", "greeting": "Hi {{user}}!", "starters": ["Balance H2 + O2", "", 5]}\n```';
  assert.deepEqual(parseAssistantDraft(reply), {
    name: "Chem Tutor",
    emoji: "🧪",
    summary: "Chemistry help.",
    instructions: "You are a chemistry tutor.",
    starters: ["Balance H2 + O2"],
  });
  assert.equal(parseAssistantDraft("Sorry, I can't do that."), null);
  assert.equal(parseAssistantDraft('{"name": "No instructions"}'), null);
  assert.equal(parseAssistantDraft("{not json}"), null);
});

test("assistant settings save only what is set, and a character draft clears them", () => {
  const draft = { ...blankDraft("assistant"), name: " Tutor ", assistant: { emoji: " 📚 ", starters: ["  Quiz me ", " ", "Explain"] } };
  const { fields, clear } = toSavePayload(draft);
  assert.deepEqual(fields.assistant, { emoji: "📚", starters: ["Quiz me", "Explain"] });
  assert.ok(!clear.includes("assistant"));
  const plain = toSavePayload({ ...blankDraft(), name: "Rin" });
  assert.equal(plain.fields.assistant, undefined);
  assert.ok(plain.clear.includes("assistant"));
  assert.equal(cleanAssistant({ emoji: "", starters: Array.from({ length: 12 }, (_, i) => `p${i}`) }).starters.length, 8);
  assert.deepEqual(
    cleanAssistant({ emoji: "", starters: [], temperature: 0, webSearch: false, codeTools: true, contextMessages: 500, replyLanguage: "  " }),
    { emoji: "", starters: [], temperature: 0, codeTools: true, contextMessages: 200 },
  );
  assert.deepEqual(cleanAssistant({ emoji: "", starters: [], thinking: false, thinkingEffort: "high", mcpTools: true, preferredModel: " m " }), {
    emoji: "",
    starters: [],
    mcpTools: true,
    thinking: false,
    preferredModel: "m",
  });
  assert.deepEqual(cleanAssistant({ emoji: "", starters: [], thinkingEffort: "low", mcpTools: false }), {
    emoji: "",
    starters: [],
    thinkingEffort: "low",
  });
});

test("assistant sampling and research defaults survive a save, rounded and clamped", () => {
  assert.deepEqual(
    cleanAssistant({
      emoji: "",
      starters: [],
      topK: 250.4,
      minP: 0.05,
      repetitionPenalty: 1.1,
      presencePenalty: 0,
      webFetch: true,
      deepResearch: false,
    }),
    { emoji: "", starters: [], topK: 100, minP: 0.05, repetitionPenalty: 1.1, presencePenalty: 0, webFetch: true },
  );
});

test("assistants have their own settings page, linked from the profile", async () => {
  const { readFileSync } = await import("node:fs");
  const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
  const router = read("app/router.tsx");
  assert.match(router, /assistantSettingsRoute,/);
  assert.match(read("app/routes/characters.$characterId.settings.tsx"), /path: "\/characters\/\$characterId\/settings"/);
  const profile = read("features/characters/pages/character-profile-page.tsx");
  assert.match(profile, /character\.assistant \? \(\s*<Button[\s\S]{0,200}to: "\/characters\/\$characterId\/settings"/);
  const page = read("features/characters/pages/assistant-settings-page.tsx");
  for (const section of ["AssistantToolSettings", "ThinkingPicker", "AssistantContextSettings", "AssistantSamplingSettings", "SpeakerModelEditor"]) {
    assert.match(page, new RegExp(`<${section}\\b`), section);
  }
  assert.match(page, /draft\.model \? \{ assistant, model: draft\.model \} : \{ assistant, clear: \["model"\] \}/);
});

test("Settings has an Assistants page: default assistant, chat chips, import and a link to each one", async () => {
  const { readFileSync } = await import("node:fs");
  const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
  const dialog = read("features/settings/settings-dialog.tsx");
  assert.match(dialog, /assistants: \(\) =>\s*import\("\.\/tabs\/assistants-tab"\)/);
  assert.match(dialog, /headingKey: "settings\.navGroups\.assistants",\s*ids: \["computer-use", "characters", "assistants"\]/);
  const tab = read("features/settings/tabs/assistants-tab.tsx");
  for (const piece of ["AssistantToolSettings", "ThinkingPicker"]) {
    assert.match(tab, new RegExp(`<${piece}\\b`), piece);
  }
  assert.doesNotMatch(tab, /<AssistantSamplingSettings\b/);
  assert.match(read("features/characters/assistant-preferences-store.ts"), /const NEW_DEFAULT_KEYS = \["webSearch", "webFetch", "deepResearch", "codeTools", "mcpTools", "thinking", "thinkingEffort"\] as const;/);
  assert.match(read("features/characters/hooks/use-character-draft.ts"), /assistant: newAssistantSettings\(\)/);
  assert.match(tab, /prefs\.set\(\{ defaultAssistantId: value === PLAIN_CHAT \? null : value \}\)/);
  assert.match(tab, /if \(character\.assistant\) continue;\s*const updated = await updateCharacter\(character\.id, \{ assistant: \{ emoji: "", starters: \[\] \} \}\)/);
  assert.match(tab, /exportCharacter\(assistant, "json", t\)/);
  assert.match(tab, /navigate\(\{ to: "\/characters\/\$characterId\/settings", params: \{ characterId \} \}\)/);
  const bar = read("features/characters/chat/speaker-bar.tsx");
  assert.match(bar, /const starters = showStarters \? \(settings\?\.starters \?\? \[\]\) : \[\];/);
  assert.match(bar, /showModelHint && wanted && !chatModelIsResident/);
});

test("New chat opens the default assistant, but never for a project or temporary chat", async () => {
  const { readFileSync } = await import("node:fs");
  const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
  const root = read("app/routes/__root.tsx");
  assert.match(root, /!projectId &&\s*!incognito &&\s*newChatAsDefaultAssistant\(/);
  const sidebar = read("components/app-sidebar.tsx");
  assert.match(sidebar, /if \(!\(!projectId && !incognito && newChatAsDefaultAssistant\(/);
  const helper = read("lib/default-assistant.ts");
  assert.match(helper, /void import\("@\/features\/characters\/actions"\)/);
  // The key the shell reads must stay the store's own.
  assert.match(read("features/characters/assistant-preferences-store.ts"), /name: "unsloth_assistant_preferences"/);
  assert.match(helper, /const ASSISTANT_PREFERENCES_KEY = "unsloth_assistant_preferences";/);
  assert.match(helper, /toast\.error\([\s\S]*?plain\(\);/);
});

test("an assistant limited to some MCP servers sends only those with its chats", async () => {
  const { readFileSync } = await import("node:fs");
  const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
  const adapter = read("features/chat/api/chat-adapter.ts");
  assert.equal(adapter.match(/\.\.\.mcpServerScope\(/g)?.length, 3);
  const scope = read("features/characters/assistant-mcp.ts");
  assert.match(scope, /if \(!scene \|\| scene\.cast\.length !== 1\) return undefined;/);
  assert.match(scope, /return assistant\?\.mcpTools && assistant\.mcpServers \? assistant\.mcpServers : undefined;/);
  assert.deepEqual(
    cleanAssistant({ emoji: "", starters: [], mcpTools: false, mcpServers: ["a"] }),
    { emoji: "", starters: [] },
  );
  assert.deepEqual(
    cleanAssistant({ emoji: "", starters: [], mcpTools: true, mcpServers: ["a"] }),
    { emoji: "", starters: [], mcpTools: true, mcpServers: ["a"] },
  );
});

test("saving the settings page keeps a preferred model unless the model picker changes it", async () => {
  const { readFileSync } = await import("node:fs");
  const page = readFileSync(new URL("../src/features/characters/pages/assistant-settings-page.tsx", import.meta.url), "utf8");
  assert.match(page, /cleanAssistant\(draft\.assistant\)/);
  assert.doesNotMatch(page, /preferredModel: preferredModelOf\(draft\.model\)/);
  assert.match(page, /preferredModel: preferredModelOf\(model\)/);
});

test("the new-assistant defaults hide the per-assistant MCP server picker", async () => {
  const { readFileSync } = await import("node:fs");
  const tab = readFileSync(new URL("../src/features/settings/tabs/assistants-tab.tsx", import.meta.url), "utf8");
  assert.match(tab, /<AssistantToolSettings \{\.\.\.editor\} mcpPicker=\{false\} \/>/);
});

test("starting a chat loads cast members the library has not fetched yet", async () => {
  const { readFileSync } = await import("node:fs");
  const actions = readFileSync(new URL("../src/features/characters/actions.ts", import.meta.url), "utf8");
  const start = actions.slice(actions.indexOf("async function characterChatInput"));
  assert.ok(start.indexOf("charactersApi.getCharacter(id)") < start.indexOf("const { characters } = useCharactersStore.getState()"));
  assert.match(start, /if \(full\) useCharactersStore\.getState\(\)\.upsert\(full\)/);
});

test("the settings page seeds its draft from the fetched assistant, not a cached copy", async () => {
  const { readFileSync } = await import("node:fs");
  const page = readFileSync(new URL("../src/features/characters/pages/assistant-settings-page.tsx", import.meta.url), "utf8");
  assert.match(page, /upsert\(loaded\);\s*setFresh\(true\)/);
  assert.match(page, /if \(draft \|\| !fresh \|\| !character\?\.assistant\) return;/);
});

test("Characters and Assistants share one set of tabs, and Assistants keeps its address", () => {
  const src = (path: string) => readSrc(`features/characters/${path}`);
  assert.match(src("pages/assistants-page.tsx"), /<CharactersTabs tab="assistants">/);
  assert.match(src("pages/characters-page.tsx"), /<CharactersTabs tab=\{tab\}>/);
  assert.match(src("components/characters-tabs.tsx"), /navigate\(\{ to: "\/assistants", replace: true \}\)/);
  assert.match(src("components/characters-page-header.tsx"), /value: "assistants"/);
});
